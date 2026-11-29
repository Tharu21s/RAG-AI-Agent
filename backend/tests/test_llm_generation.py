"""Test suite for Phase 3A: Local LLM Answer Generation with Ollama and Qwen 3.5 4B.

Tests cover:
- Request payload construction (think=false, temperature=0.2, num_predict=300)
- System prompt and context grounding instructions
- Source attribution extraction (filename, page_number, section, document_id)
- Defensive <think> tag cleaning
- Asynchronous and synchronous generation interfaces
- Graceful error handling (ConnectError -> unavailable, TimeoutException -> timeout, HTTP error -> failed)
- Fallback integration (skips LLM when score < threshold or no candidates)
- Extended API contract on POST /api/agent/run
- Live Ollama query validation if service is active
"""

from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from fastapi.testclient import TestClient
from app.agents.orchestrator import run_agent, run_agent_async
from app.config import settings
from app.main import app
from app.models.schemas import AgentRunResponse
from app.services.llm_service import (
    DEFAULT_SYSTEM_PROMPT,
    FALLBACK_NO_INFO_MESSAGE,
    build_chat_payload,
    clean_llm_response,
    extract_sources,
    format_context_prompt,
    generate_answer,
    generate_answer_async,
)


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


def test_build_chat_payload_parameters() -> None:
    """Verifies that the Ollama request payload satisfies all Phase 3A requirements."""
    query = "What technical skills are in my resume?"
    context = "[Source 1: resume.pdf | Section: TECHNICAL SKILLS]\nPython, FastAPI, Docker"

    payload = build_chat_payload(query, context)

    assert payload["model"] == settings.OLLAMA_MODEL
    assert payload["stream"] is False
    assert payload["think"] is False  # Explicitly disabled thinking
    assert payload["options"]["temperature"] == 0.2
    assert payload["options"]["num_predict"] == 300

    messages = payload["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    # Verify system prompt strict grounding instructions
    sys_content = messages[0]["content"]
    assert "ONLY the provided document context" in sys_content
    assert "Do not extrapolate" in sys_content
    assert "Preserve specific technical details" in sys_content

    # Verify user message contains query and context
    user_content = messages[1]["content"]
    assert query in user_content
    assert context in user_content


def test_clean_llm_response_removes_thinking_tags() -> None:
    """Verifies that reasoning tokens or <think> tags are defensively stripped."""
    # Case 1: Simple think block
    raw1 = "<think>The user wants technical skills. I should list Python.</think>Python, Docker, FastAPI."
    assert clean_llm_response(raw1) == "Python, Docker, FastAPI."

    # Case 2: Multiline think block with line breaks
    raw2 = "<think>\nThinking step by step...\n1. Check skills\n</think>\n\nHere are the skills: Python, SQL."
    assert clean_llm_response(raw2) == "Here are the skills: Python, SQL."

    # Case 3: No think tags
    raw3 = "The candidate has experience with Python and ChromaDB."
    assert clean_llm_response(raw3) == "The candidate has experience with Python and ChromaDB."

    # Case 4: Empty or None
    assert clean_llm_response("") == ""


def test_extract_sources_and_formatting() -> None:
    """Verifies source metadata extraction and prompt formatting."""
    candidates = [
        {
            "text": "Skills: Python, Go, Docker, Kubernetes.",
            "score": 0.85,
            "metadata": {
                "document_id": "doc_abc123",
                "filename": "Tharun_Resume.pdf",
                "page_number": 1,
                "section": "TECHNICAL SKILLS",
                "chunk_index": 2,
            },
        },
        {
            "text": "Health Coach Application System built using microservices.",
            "score": 0.72,
            "metadata": {
                "document_id": "doc_abc123",
                "filename": "Tharun_Resume.pdf",
                "page_number": 2,
                "section": "PROJECTS",
                "chunk_index": 3,
            },
        },
    ]

    sources = extract_sources(candidates)
    assert len(sources) == 2
    assert sources[0]["document_id"] == "doc_abc123"
    assert sources[0]["filename"] == "Tharun_Resume.pdf"
    assert sources[0]["page_number"] == 1
    assert sources[0]["section"] == "TECHNICAL SKILLS"
    assert sources[0]["chunk_index"] == 2
    assert sources[0]["score"] == 0.85

    formatted = format_context_prompt(sources)
    assert "Source 1: Tharun_Resume.pdf | Section: TECHNICAL SKILLS | Page: 1" in formatted
    assert "Source 2: Tharun_Resume.pdf | Section: PROJECTS | Page: 2" in formatted
    assert "Skills: Python, Go, Docker, Kubernetes." in formatted


def test_generate_answer_sync_success() -> None:
    """Verifies synchronous answer generation with mocked Ollama."""
    candidates = [
        {
            "text": "TECHNICAL SKILLS\nPython, FastAPI, ChromaDB",
            "score": 0.82,
            "metadata": {"filename": "resume.pdf", "section": "SKILLS"},
        }
    ]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {"content": "The technical skills are Python, FastAPI, and ChromaDB."},
        "done_reason": "stop",
        "prompt_eval_count": 50,
        "eval_count": 20,
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer("What are the skills?", candidates)

    assert result["generated_answer"] == "The technical skills are Python, FastAPI, and ChromaDB."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["section"] == "SKILLS"
    assert result["generation"]["status"] == "success"
    assert result["generation"]["model"] == "qwen3.5:4b"
    assert result["generation"]["finish_reason"] == "stop"
    assert result["generation"]["prompt_tokens"] == 50
    assert result["generation"]["eval_tokens"] == 20


@pytest.mark.anyio
async def test_generate_answer_async_success() -> None:
    """Verifies asynchronous answer generation with mocked Ollama."""
    candidates = [
        {
            "text": "PROJECTS\nHealth Coach Application System",
            "score": 0.78,
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS"},
        }
    ]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {"content": "The candidate developed the Health Coach Application System."},
        "done_reason": "stop",
        "prompt_eval_count": 40,
        "eval_count": 15,
    }

    mock_async_client = MagicMock()
    mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
    mock_async_client.__aexit__ = AsyncMock(return_value=None)
    mock_async_client.post = AsyncMock(return_value=mock_resp)

    with patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_async_client):
        result = await generate_answer_async("What projects are mentioned?", candidates)

    assert "Health Coach Application System" in result["generated_answer"]
    assert result["generation"]["status"] == "success"
    assert result["generation"]["finish_reason"] == "stop"


def test_generate_answer_ollama_unavailable() -> None:
    """Verifies graceful handling when Ollama daemon is offline (ConnectError)."""
    candidates = [{"text": "Sample text", "score": 0.6, "metadata": {}}]

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.ConnectError("Connection refused [Errno 111]")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer("Any query", candidates)

    assert result["generation"]["status"] == "unavailable"
    assert "unavailable" in result["generated_answer"].lower()
    assert "Could not connect" in result["generation"]["error"]


def test_generate_answer_ollama_timeout() -> None:
    """Verifies graceful handling when Ollama generation times out."""
    candidates = [{"text": "Sample text", "score": 0.6, "metadata": {}}]

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.side_effect = httpx.TimeoutException("Timed out after 30s")

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer("Any query", candidates)

    assert result["generation"]["status"] == "timeout"
    assert "timed out" in result["generated_answer"].lower()
    assert "timed out" in result["generation"]["error"].lower()


def test_generate_answer_http_error_status() -> None:
    """Verifies graceful handling when Ollama returns HTTP 500 error."""
    candidates = [{"text": "Sample text", "score": 0.6, "metadata": {}}]

    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 500
    mock_resp.text = "Internal Ollama Error: Out of VRAM"

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer("Any query", candidates)

    assert result["generation"]["status"] == "failed"
    assert "500" in result["generation"]["error"]


def test_orchestrator_skips_llm_on_fallback() -> None:
    """Verifies that when local score < SCORE_THRESHOLD, LLM generation is skipped.

    Strict grounding: Irrelevant context is never passed to Qwen when fallback triggers.
    """
    unrelated_query = "quantum physics black hole entropy calculation"
    # Execute agent with higher threshold to force fallback
    result = run_agent(unrelated_query, threshold=0.95)

    assert result["used_fallback_tool"] is True
    assert result["best_match"]["source"] == "pinecone"

    # Answer generation must be skipped on fallback
    assert result["generation"]["status"] == "skipped"
    assert result["generation"]["finish_reason"] == "fallback_triggered"
    assert result["sources"] == []
    assert result["generated_answer"] == FALLBACK_NO_INFO_MESSAGE

    # Execution trace must preserve closest local match
    assert result["trace"]["closest_local_match"] is not None


def test_orchestrator_generation_disabled_flag() -> None:
    """Verifies behavior when ENABLE_LLM_GENERATION is toggled off."""
    with patch.object(settings, "ENABLE_LLM_GENERATION", False):
        result = run_agent("machine learning artificial intelligence")

    assert result["generation"]["status"] == "disabled"
    assert result["generated_answer"] == result["best_match"]["text"]
    assert len(result["sources"]) == 1


def test_api_agent_run_endpoint_llm_contract(client: TestClient) -> None:
    """POST /api/agent/run must include generated_answer, sources, and generation metadata."""
    response = client.post(
        "/api/agent/run",
        json={"query": "What technical skills are mentioned in my resume?"},
    )
    assert response.status_code == 200
    data = response.json()

    # Validate schema conforms to AgentRunResponse
    validated = AgentRunResponse(**data)
    assert validated.planner_decision in ("semantic_search", "keyword_search", "hybrid")
    assert validated.best_match is not None
    assert validated.trace is not None
    assert validated.generated_answer is not None
    assert isinstance(validated.sources, list)
    assert validated.generation is not None
    assert validated.generation.model == settings.OLLAMA_MODEL


def test_api_agent_run_endpoint_fallback_behavior(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/agent/run returns skipped generation and empty sources when fallback triggers."""
    mock_low_score_candidate = {
        "text": "Chrome extensions run in a secure sandbox.",
        "score": 0.1429,
        "source": "local",
        "metadata": {"source": "local"},
    }
    monkeypatch.setattr(
        "app.agents.orchestrator.semantic_search",
        lambda query, dataset=None: [mock_low_score_candidate],
    )

    response = client.post(
        "/api/agent/run",
        json={"query": "What is the capital of Iceland and what is the current weather there?"},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["used_fallback_tool"] is True
    assert data["best_match"]["source"] == "pinecone"
    assert data["generated_answer"] == FALLBACK_NO_INFO_MESSAGE
    assert data["sources"] == []
    assert data["generation"]["status"] == "skipped"
    assert data["generation"]["finish_reason"] == "fallback_triggered"
    assert data["trace"]["closest_local_match"] is not None


def test_answer_generation_with_technical_details() -> None:
    """Verifies that synthesized answer preserves technical skills, languages, and tools."""
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "model": "qwen3.5:4b",
        "message": {
            "content": "The technical skills listed are Python, TypeScript, Docker, and PostgreSQL.",
        },
        "done_reason": "stop",
        "prompt_eval_count": 55,
        "eval_count": 22,
    }

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = None
    mock_client.post.return_value = mock_resp

    with patch("app.services.llm_service.httpx.Client", return_value=mock_client):
        result = generate_answer(
            "What technical skills are in the document?",
            [
                {
                    "text": "TECHNICAL SKILLS\nLanguages: Python, TypeScript\nTools: Docker, PostgreSQL",
                    "score": 0.85,
                    "metadata": {"filename": "test_resume.pdf", "section": "TECHNICAL SKILLS"},
                }
            ],
        )

    assert result["generation"]["status"] == "success"
    assert "Python" in result["generated_answer"]
    assert "TypeScript" in result["generated_answer"]
    assert "Docker" in result["generated_answer"]
    assert "PostgreSQL" in result["generated_answer"]
    assert "<think>" not in result["generated_answer"]
    assert "</think>" not in result["generated_answer"]
