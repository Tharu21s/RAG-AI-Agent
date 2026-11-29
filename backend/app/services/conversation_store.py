"""In-memory conversation store for conversational RAG sessions.

Maintains multi-turn conversation sessions with configurable memory limits and LRU eviction.

NOTE ON PERSISTENCE:
This is an in-memory storage implementation for Phase 3B. All conversation histories
reset when the FastAPI backend restarts. Persistent database storage (e.g., Redis, SQLite,
PostgreSQL) may be introduced in a future phase.
"""

from collections import OrderedDict
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

from app.config import settings

logger = logging.getLogger("reasoning_agent.conversation_store")


class ConversationSession:
    """Represents an active multi-turn conversational session."""

    def __init__(self, conversation_id: str):
        self.conversation_id: str = conversation_id
        self.messages: List[Dict[str, Any]] = []
        self.created_at: float = time.time()
        self.updated_at: float = self.created_at

    def add_user_message(self, content: str) -> Dict[str, Any]:
        """Appends a user message to the session history.

        Args:
            content: User query text.

        Returns:
            The created message dictionary.
        """
        msg = {
            "role": "user",
            "content": content.strip(),
            "timestamp": time.time(),
        }
        self.messages.append(msg)
        self.updated_at = msg["timestamp"]
        return msg

    def add_assistant_message(
        self,
        content: str,
        sources: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Appends an assistant answer to the session history.

        Args:
            content: Synthesized answer text.
            sources: Optional source chunk metadata attributed to the answer.

        Returns:
            The created message dictionary.
        """
        msg = {
            "role": "assistant",
            "content": content.strip(),
            "timestamp": time.time(),
            **({"sources": sources} if sources else {}),
        }
        self.messages.append(msg)
        self.updated_at = msg["timestamp"]
        return msg

    def get_history(self, max_messages: Optional[int] = None) -> List[Dict[str, Any]]:
        """Returns the conversation history up to max_messages (most recent).

        Args:
            max_messages: Optional limit on message count returned.

        Returns:
            List of message dictionaries.
        """
        if max_messages is None or max_messages >= len(self.messages):
            return list(self.messages)
        return list(self.messages[-max_messages:])

    def trim(self, max_messages: int) -> None:
        """Trims older messages in place to keep history within memory limits.

        Args:
            max_messages: Maximum messages to retain.
        """
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def clear(self) -> None:
        """Clears all messages in the session."""
        self.messages.clear()
        self.updated_at = time.time()


class InMemoryConversationStore:
    """Thread-safe in-memory store for managing conversation sessions with LRU eviction."""

    def __init__(
        self,
        max_conversations: Optional[int] = None,
        max_messages_per_conversation: Optional[int] = None,
    ):
        self.max_conversations = max(
            1,
            max_conversations
            if max_conversations is not None
            else settings.MAX_CONVERSATIONS,
        )
        self.max_messages = max(
            1,
            max_messages_per_conversation
            if max_messages_per_conversation is not None
            else settings.MAX_CONVERSATION_MESSAGES,
        )
        self._sessions: OrderedDict[str, ConversationSession] = OrderedDict()
        self._lock = threading.RLock()

    def get_or_create(
        self,
        conversation_id: Optional[str] = None,
    ) -> Tuple[ConversationSession, bool]:
        """Retrieves an existing conversation session or creates a new one.

        If conversation_id is None, empty, or whitespace, generates a new UUID4 hex ID.
        If the conversation limit is exceeded, the least recently used session is evicted.

        Args:
            conversation_id: Optional user-supplied conversation ID.

        Returns:
            Tuple of (session, is_new).
        """
        with self._lock:
            cid = conversation_id.strip() if conversation_id and conversation_id.strip() else None

            if cid and cid in self._sessions:
                session = self._sessions[cid]
                # Mark as recently used by moving to the end of OrderedDict
                self._sessions.move_to_end(cid)
                return session, False

            # Create a new session
            new_id = cid or uuid.uuid4().hex
            session = ConversationSession(conversation_id=new_id)

            # Evict least recently used session if capacity is reached
            if len(self._sessions) >= self.max_conversations:
                oldest_id, _ = self._sessions.popitem(last=False)
                logger.info(
                    f"Max conversations ({self.max_conversations}) reached. Evicted LRU session: {oldest_id}"
                )

            self._sessions[new_id] = session
            return session, True

    def get(self, conversation_id: str) -> Optional[ConversationSession]:
        """Retrieves a session by ID if it exists and updates its LRU position."""
        with self._lock:
            if conversation_id in self._sessions:
                self._sessions.move_to_end(conversation_id)
                return self._sessions[conversation_id]
            return None

    def save(self, session: ConversationSession) -> None:
        """Saves or updates a conversation session, applying message trimming."""
        with self._lock:
            session.trim(self.max_messages)
            self._sessions[session.conversation_id] = session
            self._sessions.move_to_end(session.conversation_id)

    def delete(self, conversation_id: str) -> bool:
        """Deletes a conversation session by ID."""
        with self._lock:
            if conversation_id in self._sessions:
                del self._sessions[conversation_id]
                return True
            return False

    def clear_all(self) -> None:
        """Clears all active conversation sessions from memory."""
        with self._lock:
            self._sessions.clear()

    def count(self) -> int:
        """Returns the total number of active conversation sessions."""
        with self._lock:
            return len(self._sessions)

    def get_all_ids(self) -> List[str]:
        """Returns a list of all active conversation IDs."""
        with self._lock:
            return list(self._sessions.keys())


# Singleton instance
_global_conversation_store: Optional[InMemoryConversationStore] = None
_global_store_lock = threading.Lock()


def get_conversation_store() -> InMemoryConversationStore:
    """Returns the process-wide singleton InMemoryConversationStore."""
    global _global_conversation_store
    if _global_conversation_store is None:
        with _global_store_lock:
            if _global_conversation_store is None:
                _global_conversation_store = InMemoryConversationStore()
    return _global_conversation_store


def reset_conversation_store() -> InMemoryConversationStore:
    """Resets the singleton conversation store (primarily for unit tests)."""
    global _global_conversation_store
    with _global_store_lock:
        if _global_conversation_store is not None:
            _global_conversation_store.clear_all()
        _global_conversation_store = InMemoryConversationStore()
        return _global_conversation_store
