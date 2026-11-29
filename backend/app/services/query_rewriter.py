"""Dedicated query rewriting service for conversational RAG.

Detects conversational follow-up questions and rewrites contextual queries into complete,
standalone retrieval queries using the conversation history and local Ollama model.
Gracefully falls back to the original query on any rewriting failure or error.
"""

import logging
import re
import time
from typing import Any, Dict, List, Sequence, Tuple
import httpx

from app.agents.planner import is_greeting
from app.config import settings

logger = logging.getLogger("reasoning_agent.query_rewriter")

# Defensive regex to remove any thinking tags if produced
THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

# Common prefix labels that local models might occasionally emit
PREFIX_STRIP_PATTERNS = [
    re.compile(r"^(?:standalone\s+(?:search\s+)?query|rewritten\s+query|standalone\s+question|query):\s*", flags=re.IGNORECASE),
]

# Patterns indicative of follow-up questions needing conversation context
PRONOUN_PATTERN = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those)\b",
    flags=re.IGNORECASE,
)
ORDINAL_REFERENCE_PATTERN = re.compile(
    r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|last|former|latter|next|previous|other|another)\b",
    flags=re.IGNORECASE,
)
FOLLOWUP_STARTER_PATTERN = re.compile(
    r"^(tell me more|explain more|explain its|what about|how about|elaborate|elaborate on|more details|what else|and |also |can you explain its)\b",
    flags=re.IGNORECASE,
)
CONTEXTUAL_PHRASE_PATTERN = re.compile(
    r"\b(in it|for it|about it|of it|with it|in that|for that|about that|of that|with that|in the project|in this project|for that project|about that project)\b",
    flags=re.IGNORECASE,
)

REWRITE_SYSTEM_PROMPT = (
    "You are an expert search query rewriting assistant for an information retrieval system.\n"
    "Your task is to rewrite a follow-up question into a complete, standalone, self-contained search query "
    "using the provided conversation history.\n\n"
    "Strict Rules:\n"
    "1. Resolve all pronouns (it, its, this, that, they, them) and references (the second one, former, latter, etc.) "
    "using specific entity names, project titles, and details from the conversation history.\n"
    "2. Preserve the user's specific intent, technical terms, skills, and metrics.\n"
    "3. Output ONLY the rewritten standalone query as a single line.\n"
    "4. Do NOT output greetings, explanations, markdown, or quotation marks.\n"
    "5. If the question is already complete and self-contained, return it unchanged."
)


def clean_rewritten_query(text: str) -> str:
    """Cleans raw output from LLM into a clean single-line query string.

    Args:
        text: Raw LLM output string.

    Returns:
        Cleaned standalone query.
    """
    if not text:
        return ""
    # Strip thinking tags
    cleaned = THINK_TAG_PATTERN.sub("", text).strip()
    # Take the first non-empty line
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""
    result = lines[0].strip("\"'`* ")
    # Strip common prefix labels
    for pattern in PREFIX_STRIP_PATTERNS:
        result = pattern.sub("", result).strip()
    # Strip surrounding quotation marks or backticks again if exposed after prefix removal
    result = result.strip("\"'`* ")
    return result.strip()


def is_followup_question(query: str, history: Sequence[Dict[str, Any]]) -> bool:
    """Determines whether a user query depends on previous conversation history.

    Rules:
    - If conversation history is empty, query is always standalone (not a follow-up).
    - Checks for pronouns without local antecedent (it, its, they, them, this, that).
    - Checks for ordinals and positional references (first, second, 2nd, latter, another).
    - Checks for continuation phrases (tell me more, what about, elaborate).
    - Checks for short elliptical questions (<= 3 words, e.g. "Why?", "What technologies?").
    - Standalone questions with explicit complete nouns return False to prevent unnecessary rewrites.

    Args:
        query: Incoming user query string.
        history: Sequence of previous message dictionaries.

    Returns:
        True if the query is a follow-up needing context resolution, False otherwise.
    """
    if not history:
        return False

    q = query.strip()
    if not q:
        return False

    # Simple conversational greetings are never follow-up retrieval questions
    if is_greeting(q):
        return False

    # Check for continuation starters (e.g. "Tell me more about...", "What about...")
    if FOLLOWUP_STARTER_PATTERN.search(q):
        return True

    # Check for ordinal / sequence references (e.g. "second project", "the first one")
    if ORDINAL_REFERENCE_PATTERN.search(q):
        return True

    # Check for contextual prepositional phrases (e.g. "in it", "about that")
    if CONTEXTUAL_PHRASE_PATTERN.search(q):
        return True

    # Check for pronouns (e.g. "What technologies did I use in it?")
    if PRONOUN_PATTERN.search(q):
        return True

    # Short elliptical questions in a multi-turn conversation
    words = [w for w in re.split(r"\s+", q) if w]
    if len(words) <= 3 and q.endswith("?"):
        # e.g. "Why?", "How?", "Which one?", "What tech stack?"
        return True

    return False


def format_history_for_rewriter(history: Sequence[Dict[str, Any]], max_turns: int = 4) -> str:
    """Formats recent conversation history for inclusion in the rewriter prompt.

    Args:
        history: List of message dictionaries with 'role' and 'content'.
        max_turns: Number of recent messages to include.

    Returns:
        Formatted history text block.
    """
    recent = history[-max_turns:] if len(history) > max_turns else history
    lines: List[str] = []
    for msg in recent:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = msg.get("content", "").strip()
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_rewrite_payload(
    query: str,
    history: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Constructs the JSON request payload for Ollama rewriting.

    Args:
        query: Follow-up user query.
        history: Previous conversation messages.

    Returns:
        Ollama /api/chat payload dictionary.
    """
    formatted_history = format_history_for_rewriter(history)
    user_prompt = (
        f"Conversation History:\n"
        f"--------------------\n"
        f"{formatted_history}\n"
        f"--------------------\n\n"
        f"Follow-up Question: {query}\n\n"
        f"Standalone Query:"
    )

    return {
        "model": settings.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": settings.OLLAMA_REWRITE_TEMPERATURE,
            "num_predict": settings.OLLAMA_REWRITE_NUM_PREDICT,
        },
    }


async def rewrite_query_async(
    query: str,
    history: Sequence[Dict[str, Any]],
) -> str:
    """Asynchronously rewrites a contextual follow-up question into a standalone query.

    Gracefully falls back to the original query if Ollama is unreachable, times out,
    returns an empty response, or encounters an HTTP error.

    Args:
        query: Original user query.
        history: Conversation history list.

    Returns:
        Rewritten standalone query string, or original query on failure.
    """
    if not history or not query.strip():
        return query

    payload = build_rewrite_payload(query, history)
    start_time = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
            response = await client.post(
                settings.OLLAMA_CHAT_ENDPOINT,
                json=payload,
            )

        if response.status_code != 200:
            logger.warning(
                f"Query rewriter received non-200 status {response.status_code}. "
                f"Falling back to original query: {query!r}"
            )
            return query

        data = response.json()
        message = data.get("message") or {}
        raw_text = message.get("content", "")
        cleaned = clean_rewritten_query(raw_text)

        elapsed_ms = int(round((time.perf_counter() - start_time) * 1000))
        if cleaned:
            logger.info(
                f"Query rewritten in {elapsed_ms}ms: {query!r} -> {cleaned!r}"
            )
            return cleaned
        else:
            logger.warning("Query rewriter produced empty output. Falling back to original query.")
            return query

    except httpx.ConnectError as exc:
        logger.warning(f"Query rewriter connection error ({exc}). Falling back to original query.")
        return query
    except httpx.TimeoutException as exc:
        logger.warning(f"Query rewriter timed out ({exc}). Falling back to original query.")
        return query
    except Exception as exc:
        logger.warning(f"Query rewriter encountered unexpected error: {exc}. Falling back to original query.")
        return query


def rewrite_query(
    query: str,
    history: Sequence[Dict[str, Any]],
) -> str:
    """Synchronous variant of query rewriting.

    Gracefully falls back to original query on any network or parsing error.

    Args:
        query: Original user query.
        history: Conversation history list.

    Returns:
        Rewritten standalone query string, or original query on failure.
    """
    if not history or not query.strip():
        return query

    payload = build_rewrite_payload(query, history)

    try:
        with httpx.Client(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
            response = client.post(
                settings.OLLAMA_CHAT_ENDPOINT,
                json=payload,
            )

        if response.status_code != 200:
            logger.warning(
                f"Sync query rewriter received non-200 status {response.status_code}. Falling back."
            )
            return query

        data = response.json()
        message = data.get("message") or {}
        raw_text = message.get("content", "")
        cleaned = clean_rewritten_query(raw_text)

        return cleaned if cleaned else query

    except Exception as exc:
        logger.warning(f"Sync query rewriter failed ({exc}). Falling back to original query.")
        return query
