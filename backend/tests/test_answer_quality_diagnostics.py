"""Regression tests for Phase 3C - Batch C: Answer Quality and Diagnostics Improvements.

Covers:
1. Explicit Ollama error handling (unavailable, HTTP 404 model_not_found, timeout,
   HTTP errors, empty/whitespace completion, malformed JSON/structure).
2. User-friendly fallback messages without leaking stack traces or internal errors.
3. Diagnostic preservation in generation metadata and execution trace.
4. Prevention of failed generations from entering conversation history.
5. Source score metadata (score_type, normalized_score) while preserving backward-compatible score.
6. End-to-end API serialization with AgentRunResponse.
"""

from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_agent, run_agent_async
from app.config import settings
from app.main import app
from app.models.schemas import AgentRunResponse, SourceDocument
from app.services.conversation_store import get_conversation_store
from app.services.llm_service import (
    FALLBACK_EMPTY_RESPONSE_MESSAGE,
    FALLBACK_MALFORMED_RESPONSE_MESSAGE,
    extract_sources,
    generate_answer,
    generate_answer_async,
    parse_ollama_response,
)


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


# ============================================================================
# 1. Explicit Ollama Error Handling & Diagnostics
# ============================================================================

def test_ollama_http_404_model_not_found() -> None:
    """HTTP 404 from Ollama returns status='model_not_found' and is not saved to history."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 404
    mock_resp.text = '{"error": "model \'qwen3.5:4b\' not found, try pulling it first"}'

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-404")

    assert result["generation"]["status"] == "model_not_found"
    assert result["generation"]["finish_reason"] == "model_not_found"
    assert settings.OLLAMA_MODEL in result["generated_answer"]
    assert "not found" in result["generated_answer"].lower()
    assert "Traceback" not in result["generated_answer"]

    # Trace preserves diagnostic details
    assert result["trace"]["generation_status"] == "model_not_found"
    assert "404" in result["trace"]["generation_error"]

    # Failed generation must not enter conversation history
    assert get_conversation_store().get("conv-404").get_history() == []


def test_ollama_empty_completion_returns_empty_response_status() -> None:
    """Empty string completion returns status='empty_response' with user-friendly fallback."""
    candidates = [{"text": "Sample context.", "score": 0.8, "score_type": "semantic", "metadata": {}}]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "stop",
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer("Any question?", candidates)

    assert result["generation"]["status"] == "empty_response"
    assert result["generation"]["finish_reason"] == "empty_response"
    assert result["generated_answer"] == FALLBACK_EMPTY_RESPONSE_MESSAGE
    assert result["generation"]["error"] is not None


def test_ollama_whitespace_only_completion_returns_empty_response_status() -> None:
    """Whitespace-only completion returns status='empty_response' and is not saved to history."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {"role": "assistant", "content": "   \n\t   "},
        "done": True,
        "done_reason": "stop",
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-ws")

    assert result["generation"]["status"] == "empty_response"
    assert result["generated_answer"] == FALLBACK_EMPTY_RESPONSE_MESSAGE
    assert result["trace"]["generation_status"] == "empty_response"
    assert get_conversation_store().get("conv-ws").get_history() == []


def test_ollama_timeout_diagnostics_and_no_leak() -> None:
    """Timeout produces status='timeout', friendly message, trace diagnostic, and no raw traceback."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.TimeoutException("ReadTimeout internal socket detail")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-to")

    assert result["generation"]["status"] == "timeout"
    assert "timed out" in result["generated_answer"].lower()
    assert "internal socket detail" not in result["generated_answer"]
    assert result["trace"]["generation_status"] == "timeout"
    assert "timed out" in result["trace"]["generation_error"].lower()
    assert get_conversation_store().get("conv-to").get_history() == []


def test_ollama_unavailable_diagnostics_and_no_leak() -> None:
    """ConnectError produces status='unavailable', friendly message, and no raw internals."""
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.ConnectError("WinError 10061 internal addr")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-unavail")

    assert result["generation"]["status"] == "unavailable"
    assert "unavailable" in result["generated_answer"].lower()
    assert "WinError 10061" not in result["generated_answer"]
    assert "Could not connect" in result["generation"]["error"]
    assert result["trace"]["generation_status"] == "unavailable"
    assert get_conversation_store().get("conv-unavail").get_history() == []


@pytest.mark.parametrize(
    "malformed_payload",
    [
        "not-a-dict",
        ["unexpected", "list"],
        {"unexpected_key": "no message"},
        {"message": "string instead of dict"},
        {"message": {"role": "assistant"}},  # missing content
        {"message": {"role": "assistant", "content": 12345}},  # non-string content
    ],
)
def test_ollama_malformed_response_structures(malformed_payload: object) -> None:
    """Unexpected payload structures are safely handled with status='malformed_response'."""
    answer, gen = parse_ollama_response(malformed_payload, latency_ms=12)
    assert gen["status"] == "malformed_response"
    assert gen["finish_reason"] == "malformed_response"
    assert answer == FALLBACK_MALFORMED_RESPONSE_MESSAGE
    assert gen["error"] is not None


def test_ollama_malformed_invalid_json_not_saved_to_history() -> None:
    """Invalid JSON body from Ollama yields status='malformed_response' and does not pollute history."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.side_effect = ValueError("Expecting value: line 1 column 1")

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = run_agent("What projects have I worked on?", conversation_id="conv-badjson")

    assert result["generation"]["status"] == "malformed_response"
    assert result["generated_answer"] == FALLBACK_MALFORMED_RESPONSE_MESSAGE
    assert "Expecting value" not in result["generated_answer"]
    assert result["trace"]["generation_status"] == "malformed_response"
    assert get_conversation_store().get("conv-badjson").get_history() == []


@pytest.mark.anyio
async def test_async_successful_generation_unchanged() -> None:
    """Successful async LLM generation preserves answer, status='success', and token metadata."""
    candidates = [
        {
            "text": "[Section: PROJECTS] Health Coach Application System",
            "score": 0.032,
            "rrf_score": 0.032,
            "normalized_score": 0.98,
            "score_type": "rrf",
            "metadata": {"filename": "Tharun_Resume.pdf", "section": "PROJECTS", "chunk_index": 4},
        }
    ]
    res = await generate_answer_async("What projects?", candidates)
    assert res["generation"]["status"] == "success"
    assert res["generation"]["error"] is None
    assert len(res["generated_answer"]) > 0
    assert res["sources"][0]["score_type"] == "rrf"
    assert res["sources"][0]["normalized_score"] == 0.98


# ============================================================================
# 2. Source Score Metadata & Normalization Semantics
# ============================================================================

def test_extract_sources_score_types_and_normalization_rules() -> None:
    """Verifies score_type attribution, backward-compatible score, and honest normalization."""
    candidates = [
        # 1. RRF candidate with valid normalized_score
        {
            "text": "RRF doc",
            "score": 0.030612,
            "rrf_score": 0.030612,
            "normalized_score": 0.9337,
            "metadata": {"filename": "a.pdf"},
        },
        # 2. Semantic candidate bounded in [0.0, 1.0]
        {
            "text": "Semantic doc",
            "score": 0.8375,
            "score_type": "semantic",
            "metadata": {"filename": "b.pdf"},
        },
        # 3. BM25 candidate (unbounded -> normalized_score must be None)
        {
            "text": "BM25 doc",
            "score": 2.4156,
            "score_type": "bm25",
            "metadata": {"filename": "c.txt"},
        },
        # 4. Keyword candidate (unbounded integer count -> normalized_score must be None)
        {
            "text": "Keyword doc",
            "score": 3.0,
            "score_type": "keyword",
            "metadata": {"filename": "d.txt"},
        },
    ]

    sources = extract_sources(candidates)
    assert len(sources) == 4

    # RRF
    assert sources[0]["score"] == 0.0306
    assert sources[0]["score_type"] == "rrf"
    assert sources[0]["normalized_score"] == 0.9337
    assert 0.0 <= sources[0]["normalized_score"] <= 1.0

    # Semantic
    assert sources[1]["score"] == 0.8375
    assert sources[1]["score_type"] == "semantic"
    assert sources[1]["normalized_score"] == 0.8375
    assert 0.0 <= sources[1]["normalized_score"] <= 1.0

    # BM25 (no fabricated normalization)
    assert sources[2]["score"] == 2.4156
    assert sources[2]["score_type"] == "bm25"
    assert sources[2]["normalized_score"] is None

    # Keyword (no fabricated normalization)
    assert sources[3]["score"] == 3.0
    assert sources[3]["score_type"] == "keyword"
    assert sources[3]["normalized_score"] is None

    # All must validate cleanly via SourceDocument schema
    for s in sources:
        doc = SourceDocument(**s)
        assert doc.score == s["score"]
        assert doc.score_type == s["score_type"]
        assert doc.normalized_score == s["normalized_score"]


def test_end_to_end_source_score_types_across_strategies() -> None:
    """End-to-end queries assign correct score_type across hybrid, semantic, and keyword modes."""
    # Hybrid (RRF)
    res_hybrid = run_agent("What projects have I worked on?")
    assert res_hybrid["planner_decision"] == "hybrid"
    assert len(res_hybrid["sources"]) >= 1
    for src in res_hybrid["sources"]:
        assert src["score_type"] == "rrf"
        assert src["normalized_score"] is not None
        assert 0.0 <= src["normalized_score"] <= 1.0

    # Semantic-only
    res_sem = run_agent("Explain consensus algorithms in distributed systems.")
    assert res_sem["planner_decision"] == "semantic_search"
    assert len(res_sem["sources"]) >= 1
    for src in res_sem["sources"]:
        assert src["score_type"] == "semantic"
        assert src["normalized_score"] is not None
        assert 0.0 <= src["normalized_score"] <= 1.0

    # Keyword-only
    res_kw = run_agent("AI agents")
    assert res_kw["planner_decision"] == "keyword_search"
    assert len(res_kw["sources"]) >= 1
    for src in res_kw["sources"]:
        assert src["score_type"] == "keyword"
        assert src["normalized_score"] is None
        assert src["score"] >= 1.0


def test_api_response_serialization_with_source_score_metadata(client: TestClient) -> None:
    """POST /api/agent/run serializes AgentRunResponse cleanly with score_type & normalized_score."""
    response = client.post(
        "/api/agent/run",
        json={"query": "What projects have I worked on?"},
    )
    assert response.status_code == 200
    data = response.json()

    validated = AgentRunResponse(**data)
    assert validated.generation is not None
    assert validated.generation.status == "success"
    assert validated.trace.generation_status == "success"
    assert len(validated.sources) >= 1

    first_src = validated.sources[0]
    assert first_src.score > 0.0
    assert first_src.score_type == "rrf"
    assert first_src.normalized_score is not None
    assert 0.0 <= first_src.normalized_score <= 1.0
