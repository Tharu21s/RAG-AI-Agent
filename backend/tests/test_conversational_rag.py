"""Tests for Phase 3B Conversational RAG: sessions, follow-up detection, and query rewriting."""

from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_agent, run_agent_async
from app.config import settings
from app.main import app
from app.models.schemas import AgentRunRequest, AgentRunResponse
from app.services.conversation_store import (
    ConversationSession,
    InMemoryConversationStore,
    get_conversation_store,
    reset_conversation_store,
)
from app.services.query_rewriter import (
    clean_rewritten_query,
    is_followup_question,
    rewrite_query,
    rewrite_query_async,
)


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


def test_first_message_in_conversation() -> None:
    """Verifies that the first message generates a conversation_id and treats query as standalone."""
    query = "What projects are in my resume?"
    result = run_agent(query)

    assert result["conversation_id"] is not None
    assert len(result["conversation_id"]) > 0
    assert result["trace"]["conversation_id"] == result["conversation_id"]
    assert result["trace"]["is_followup"] is False
    assert result["trace"]["rewritten_query"] is None
    assert result["trace"]["original_query"] == query

    # Check conversation history in store
    store = get_conversation_store()
    session = store.get(result["conversation_id"])
    assert session is not None
    history = session.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == query
    assert history[1]["role"] == "assistant"
    assert len(history[1]["content"]) > 0


def test_followup_question_resolution() -> None:
    """Verifies that follow-up questions resolve conversational references using previous context."""
    store = reset_conversation_store()
    session, _ = store.get_or_create("test-followup-conv")
    session.add_user_message("What projects are in my resume?")
    session.add_assistant_message(
        "1. Health Coach Application System\n2. Disease Information Chatbot\n3. Real-Time Closed Captioning System"
    )
    store.save(session)

    followup_query = "What technologies did I use in the second one?"
    result = run_agent(followup_query, conversation_id="test-followup-conv")

    assert result["conversation_id"] == "test-followup-conv"
    assert result["trace"]["is_followup"] is True
    assert result["trace"]["rewritten_query"] is not None
    assert "Disease Information Chatbot" in result["trace"]["rewritten_query"]

    # History should now have 4 messages
    updated_session = store.get("test-followup-conv")
    assert updated_session is not None
    assert len(updated_session.get_history()) == 4


def test_query_rewriting_service_clean_and_logic() -> None:
    """Tests query cleaner and synchronous/asynchronous rewriting methods."""
    # Test cleaning helper
    raw = '<think>Let me think</think>"Standalone Query: What tech stack is used in Disease Bot?"'
    cleaned = clean_rewritten_query(raw)
    assert cleaned == "What tech stack is used in Disease Bot?"

    history = [
        {"role": "user", "content": "Tell me about my resume projects."},
        {"role": "assistant", "content": "You worked on Health Coach App and Disease Information Chatbot."},
    ]

    # Test sync rewriter
    rewritten_sync = rewrite_query("What tech stack did I use in it?", history)
    assert len(rewritten_sync) > 0

    # Test empty history returns query unchanged
    assert rewrite_query("Any standalone query", []) == "Any standalone query"


@pytest.mark.anyio
async def test_query_rewriting_async_success() -> None:
    """Tests async query rewriting method with mocked response."""
    history = [
        {"role": "user", "content": "What is in my resume?"},
        {"role": "assistant", "content": "Projects and technical skills."},
    ]
    rewritten = await rewrite_query_async("Tell me more about the second project.", history)
    assert len(rewritten) > 0


def test_rewriting_failure_fallback_on_network_errors() -> None:
    """Gracefully falls back to the original query if Ollama is unreachable, times out, or errors."""
    history = [{"role": "user", "content": "Previous question"}, {"role": "assistant", "content": "Previous answer"}]
    orig_query = "What technologies did I use in it?"

    # 1. ConnectError
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.ConnectError("Connection refused")

    with patch("app.services.query_rewriter.httpx.Client", return_value=mock_client):
        fallback_res = rewrite_query(orig_query, history)
    assert fallback_res == orig_query

    # 2. TimeoutException
    mock_client.post.side_effect = httpx.TimeoutException("Read timed out")
    with patch("app.services.query_rewriter.httpx.Client", return_value=mock_client):
        fallback_res = rewrite_query(orig_query, history)
    assert fallback_res == orig_query

    # 3. HTTP 500 error
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_client.post.side_effect = None
    mock_client.post.return_value = mock_resp
    with patch("app.services.query_rewriter.httpx.Client", return_value=mock_client):
        fallback_res = rewrite_query(orig_query, history)
    assert fallback_res == orig_query


def test_separate_conversation_sessions_never_mix() -> None:
    """Verifies that separate conversation sessions maintain isolated message histories."""
    cid_alpha = "session-alpha-123"
    cid_beta = "session-beta-456"

    # Query in Alpha
    res_a = run_agent("What technical skills are in my resume?", conversation_id=cid_alpha)
    assert res_a["conversation_id"] == cid_alpha

    # Query in Beta
    res_b = run_agent("What is the capital of France?", conversation_id=cid_beta)
    assert res_b["conversation_id"] == cid_beta

    store = get_conversation_store()
    history_a = store.get(cid_alpha).get_history()
    history_b = store.get(cid_beta).get_history()

    # Verify no cross-talk
    assert len(history_a) == 2
    assert "technical skills" in history_a[0]["content"]
    assert len(history_b) == 2
    assert "capital of France" in history_b[0]["content"]


def test_conversation_history_limits_and_lru_eviction() -> None:
    """Verifies max_messages limit trimming and max_conversations LRU eviction."""
    # 1. Message limit trimming
    session = ConversationSession(conversation_id="limit-test")
    for i in range(15):
        session.add_user_message(f"User message {i}")
        session.add_assistant_message(f"Assistant message {i}")

    assert len(session.messages) == 30
    session.trim(max_messages=10)
    assert len(session.messages) == 10
    assert session.messages[0]["content"] == "User message 10"
    assert session.messages[-1]["content"] == "Assistant message 14"

    # 2. Store LRU capacity eviction
    store = InMemoryConversationStore(max_conversations=3, max_messages_per_conversation=10)
    store.get_or_create("conv-1")
    store.get_or_create("conv-2")
    store.get_or_create("conv-3")
    assert store.count() == 3

    # Access conv-1 so conv-2 becomes LRU
    store.get("conv-1")

    # Add conv-4, should evict conv-2
    store.get_or_create("conv-4")
    assert store.count() == 3
    assert store.get("conv-2") is None
    assert store.get("conv-1") is not None
    assert store.get("conv-3") is not None
    assert store.get("conv-4") is not None


def test_empty_conversation_history_handling() -> None:
    """Verifies is_followup_question returns False and rewrites are bypassed on empty history."""
    assert is_followup_question("Tell me more about it", []) is False
    assert is_followup_question("Explain the second project", []) is False

    result = run_agent("What projects have I worked on?", conversation_id="fresh-session")
    assert result["trace"]["is_followup"] is False
    assert result["trace"]["rewritten_query"] is None


def test_standalone_questions_not_rewritten() -> None:
    """Verifies that clear standalone questions in an ongoing conversation are not marked as follow-ups."""
    history = [
        {"role": "user", "content": "What is Python?"},
        {"role": "assistant", "content": "Python is a programming language."},
    ]

    # Explicit, complete standalone questions should not be classified as follow-ups
    assert is_followup_question("What certifications do I have?", history) is False
    assert is_followup_question("Explain neural networks and machine learning.", history) is False
    assert is_followup_question("What technical skills are in my resume?", history) is False


def test_api_agent_run_backward_compatibility(client: TestClient) -> None:
    """POST /api/agent/run without conversation_id must work seamlessly and return conversation_id."""
    response = client.post(
        "/api/agent/run",
        json={"query": "How do AI agents work?"},
    )
    assert response.status_code == 200
    data = response.json()

    # Must validate cleanly as AgentRunResponse
    validated = AgentRunResponse(**data)
    assert validated.conversation_id is not None
    assert len(validated.conversation_id) > 0
    assert validated.planner_decision in ("semantic_search", "keyword_search", "hybrid")
    assert validated.best_match is not None
    assert validated.generated_answer is not None
    assert isinstance(validated.sources, list)


def test_multiturn_conversational_api_flow(client: TestClient) -> None:
    """Simulates a multi-turn conversation across multiple POST /api/agent/run requests."""
    # Turn 1: Initial query
    resp1 = client.post(
        "/api/agent/run",
        json={"query": "What projects are in my resume?"},
    )
    assert resp1.status_code == 200
    data1 = resp1.json()
    cid = data1["conversation_id"]
    assert cid is not None
    assert data1["trace"]["is_followup"] is False

    # Turn 2: Contextual follow-up using returned conversation_id
    resp2 = client.post(
        "/api/agent/run",
        json={
            "query": "What technologies did I use in the second one?",
            "conversation_id": cid,
        },
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["conversation_id"] == cid
    assert data2["trace"]["is_followup"] is True
    assert data2["trace"]["rewritten_query"] is not None

    # Turn 3: Unrelated fallback query in same conversation
    resp3 = client.post(
        "/api/agent/run",
        json={
            "query": "What is the capital of Iceland and what is the current weather there?",
            "conversation_id": cid,
        },
    )
    assert resp3.status_code == 200
    data3 = resp3.json()
    assert data3["conversation_id"] == cid
    assert data3["used_fallback_tool"] is True
    assert data3["generation"]["status"] == "skipped"
    assert data3["trace"]["closest_local_match"] is not None
