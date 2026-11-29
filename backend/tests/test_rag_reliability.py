"""Regression tests for Phase 3C - Batch B: RAG Reliability Improvements.

Covers:
1. Preventing failed/empty LLM responses (timeout, unavailable, HTTP error, empty content)
   from entering conversation history.
2. Preserving valid prior conversation history across failed turns for follow-up resolution.
3. Context selection preferring direct section evidence over generic SUMMARY chunks,
   avoiding unrelated padding, preserving strong supporting chunks, and never manufacturing context.
4. Configurable MAX_CONTEXT_CHUNKS (default 3) with safe validation of invalid values.
"""

from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest

from app.agents.orchestrator import run_agent, run_agent_async, select_context_chunks
from app.config import (
    DEFAULT_MAX_CONTEXT_CHUNKS,
    MAX_ALLOWED_CONTEXT_CHUNKS,
    parse_max_context_chunks,
    settings,
)
from app.services.conversation_store import get_conversation_store, reset_conversation_store


# ============================================================================
# 1. Conversation History Protection Against Failed / Empty Generations
# ============================================================================

def test_failed_timeout_response_not_saved_to_history() -> None:
    """Ollama timeout error message must NOT be saved into conversation history."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.TimeoutException("Timed out after 60s")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-timeout")

    assert result["generation"]["status"] == "timeout"
    assert "timed out" in result["generated_answer"].lower()

    session = get_conversation_store().get("conv-timeout")
    assert session is not None
    assert session.get_history() == []


def test_failed_connection_error_not_saved_to_history() -> None:
    """Ollama connection failure message must NOT be saved into conversation history."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.ConnectError("Connection refused")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-conn-err")

    assert result["generation"]["status"] == "unavailable"
    session = get_conversation_store().get("conv-conn-err")
    assert session is not None
    assert session.get_history() == []


def test_failed_http_error_not_saved_to_history() -> None:
    """Ollama HTTP 500 generation error must NOT be saved into conversation history."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_resp.text = "Internal Server Error"

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-http-err")

    assert result["generation"]["status"] == "failed"
    session = get_conversation_store().get("conv-http-err")
    assert session is not None
    assert session.get_history() == []


def test_empty_generation_not_saved_to_history() -> None:
    """Empty or thinking-only LLM responses must NOT be saved into conversation history."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {"role": "assistant", "content": "<think>internal thoughts</think>   "},
        "done": True,
        "done_reason": "stop",
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-empty")

    assert result["generation"]["status"] == "empty_response"
    assert "empty response" in result["generated_answer"].lower()
    session = get_conversation_store().get("conv-empty")
    assert session is not None
    assert session.get_history() == []


@pytest.mark.anyio
async def test_async_failed_generation_not_saved_and_prior_context_survives() -> None:
    """Previous valid conversation context survives an async Ollama failure and powers the next follow-up."""
    cid = "conv-async-survive"

    # Turn 1: Valid generation succeeds
    res1 = await run_agent_async("What projects are in my resume?", conversation_id=cid)
    assert res1["generation"]["status"] == "success"
    history_after_t1 = get_conversation_store().get(cid).get_history()
    assert len(history_after_t1) == 2

    # Turn 2: Query rewriting succeeds, then Ollama times out during answer generation
    mock_rewrite_resp = MagicMock(spec=httpx.Response)
    mock_rewrite_resp.status_code = 200
    mock_rewrite_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {
            "role": "assistant",
            "content": "What technologies did I use in my Disease Information Chatbot project?",
        },
        "done": True,
    }

    mock_async_client = MagicMock()
    mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
    mock_async_client.__aexit__ = AsyncMock(return_value=None)
    mock_async_client.post = AsyncMock(
        side_effect=[mock_rewrite_resp, httpx.TimeoutException("Timed out")]
    )

    with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_async_client):
        res2 = await run_agent_async("What technologies did I use in the second one?", conversation_id=cid)

    assert res2["generation"]["status"] == "timeout"
    # History must remain untouched with only Turn 1's valid messages
    history_after_t2 = get_conversation_store().get(cid).get_history()
    assert len(history_after_t2) == 2
    assert history_after_t2 == history_after_t1
    for msg in history_after_t2:
        assert "timed out" not in msg["content"].lower()

    # Turn 3: Follow-up succeeds using Turn 1's preserved valid context
    res3 = await run_agent_async("What technologies did I use in the second one?", conversation_id=cid)
    assert res3["generation"]["status"] == "success"
    assert res3["trace"]["is_followup"] is True
    assert res3["trace"]["rewritten_query"] is not None

    history_after_t3 = get_conversation_store().get(cid).get_history()
    assert len(history_after_t3) == 4


def test_successful_answers_are_still_saved() -> None:
    """Successful LLM answers continue to be saved accurately in conversation history."""
    cid = "conv-success-check"
    res = run_agent("What technical skills are mentioned in my resume?", conversation_id=cid)
    assert res["generation"]["status"] == "success"

    history = get_conversation_store().get(cid).get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == res["generated_answer"]


# ============================================================================
# 2. Context Selection Improvements
# ============================================================================

def test_project_chunks_preferred_over_generic_summary() -> None:
    """Direct PROJECTS chunks must be selected without padding generic SUMMARY chunks."""
    res = run_agent("What projects have I worked on?")
    assert res["used_fallback_tool"] is False

    sources = res["sources"]
    assert len(sources) >= 2
    sections = [s["section"] for s in sources]
    assert all(sec == "PROJECTS" for sec in sections)
    assert "SUMMARY" not in sections


def test_irrelevant_documents_not_added_to_fill_context_limit() -> None:
    """Low-scoring unrelated documents must not be added merely to fill max_chunks."""
    candidates = [
        {
            "text": "Distributed systems rely on Raft and Paxos consensus algorithms.",
            "score": 0.72,
            "metadata": {"filename": "consensus.txt", "section": None, "chunk_index": 0},
        },
        {
            "text": "Unrelated robotics hardware note.",
            "score": 0.18,
            "metadata": {"filename": "robotics.pdf", "section": None, "chunk_index": 0},
        },
        {
            "text": "Unrelated career summary.",
            "score": 0.12,
            "metadata": {"filename": "resume.pdf", "section": "SUMMARY", "chunk_index": 1},
        },
    ]

    selected = select_context_chunks(candidates, target_sections=set(), max_chunks=3, threshold=0.40)
    assert len(selected) == 1
    assert selected[0]["metadata"]["filename"] == "consensus.txt"


def test_no_relevant_chunks_does_not_manufacture_context() -> None:
    """When all candidates are below relevance threshold, select_context_chunks returns empty list."""
    candidates = [
        {"text": "Irrelevant A", "score": 0.15, "metadata": {"filename": "a.txt"}},
        {"text": "Irrelevant B", "score": 0.10, "metadata": {"filename": "b.txt"}},
    ]

    selected = select_context_chunks(candidates, target_sections=set(), max_chunks=3, threshold=0.40)
    assert selected == []


def test_supporting_non_summary_chunk_preserved_when_genuinely_relevant() -> None:
    """A strongly relevant same-document non-SUMMARY chunk is preserved when slots remain."""
    candidates = [
        {
            "text": "[Section: PROJECTS] Health Coach Application System",
            "score": 0.032,
            "rrf_score": 0.032,
            "normalized_score": 0.98,
            "ranks": [1, 1],
            "raw_scores": [3.5, 0.75],
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS", "chunk_index": 4},
        },
        {
            "text": "[Section: SUMMARY] Generic career summary",
            "score": 0.031,
            "rrf_score": 0.031,
            "normalized_score": 0.95,
            "ranks": [2, 2],
            "raw_scores": [1.5, 0.50],
            "metadata": {"filename": "resume.pdf", "section": "SUMMARY", "chunk_index": 1},
        },
        {
            "text": "[Section: TECHNICAL SKILLS] Spring Boot, MySQL, JPA, REST API",
            "score": 0.030,
            "rrf_score": 0.030,
            "normalized_score": 0.92,
            "ranks": [3, 3],
            "raw_scores": [2.2, 0.62],
            "metadata": {"filename": "resume.pdf", "section": "TECHNICAL SKILLS", "chunk_index": 3},
        },
        {
            "text": "Unrelated consensus algorithms",
            "score": 0.015,
            "rrf_score": 0.015,
            "normalized_score": 0.45,
            "ranks": [4],
            "raw_scores": [0.22],
            "metadata": {"filename": "consensus.txt", "section": None, "chunk_index": 0},
        },
    ]

    selected = select_context_chunks(candidates, target_sections={"PROJECTS"}, max_chunks=3, threshold=0.40)
    sections = [c["metadata"]["section"] for c in selected]
    filenames = [c["metadata"]["filename"] for c in selected]

    assert sections == ["PROJECTS", "TECHNICAL SKILLS"]
    assert "SUMMARY" not in sections
    assert "consensus.txt" not in filenames


# ============================================================================
# 3. Configurable MAX_CONTEXT_CHUNKS & Validation
# ============================================================================

def test_default_max_context_chunks_is_three() -> None:
    """Default MAX_CONTEXT_CHUNKS configuration must remain 3."""
    assert DEFAULT_MAX_CONTEXT_CHUNKS == 3
    assert settings.MAX_CONTEXT_CHUNKS == 3


def test_parse_max_context_chunks_validation() -> None:
    """Invalid values safely fall back to default 3; excessive values are capped."""
    assert parse_max_context_chunks("3") == 3
    assert parse_max_context_chunks(5) == 5
    assert parse_max_context_chunks("1") == 1
    assert parse_max_context_chunks("0") == 3
    assert parse_max_context_chunks("-4") == 3
    assert parse_max_context_chunks("invalid") == 3
    assert parse_max_context_chunks(None) == 3
    assert parse_max_context_chunks(False) == 3
    assert parse_max_context_chunks(True) == 3
    assert parse_max_context_chunks("999") == MAX_ALLOWED_CONTEXT_CHUNKS


def test_context_selection_respects_configured_max_chunks() -> None:
    """Context selection and run_agent must respect settings.MAX_CONTEXT_CHUNKS."""
    candidates = [
        {"text": "[Section: PROJECTS] Project 1", "score": 0.90, "metadata": {"filename": "r.pdf", "section": "PROJECTS", "chunk_index": 1}},
        {"text": "[Section: PROJECTS] Project 2", "score": 0.85, "metadata": {"filename": "r.pdf", "section": "PROJECTS", "chunk_index": 2}},
        {"text": "[Section: PROJECTS] Project 3", "score": 0.80, "metadata": {"filename": "r.pdf", "section": "PROJECTS", "chunk_index": 3}},
        {"text": "[Section: PROJECTS] Project 4", "score": 0.75, "metadata": {"filename": "r.pdf", "section": "PROJECTS", "chunk_index": 4}},
    ]

    with patch.object(settings, "MAX_CONTEXT_CHUNKS", 2):
        selected = select_context_chunks(candidates, target_sections={"PROJECTS"})
        assert len(selected) == 2

    with patch.object(settings, "MAX_CONTEXT_CHUNKS", 1):
        res = run_agent("What projects have I worked on?")
        assert len(res["sources"]) == 1
        assert res["sources"][0]["section"] == "PROJECTS"
