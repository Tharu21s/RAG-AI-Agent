"""Pytest configuration and global fixtures for backend tests."""

from unittest.mock import AsyncMock, MagicMock, patch
import pytest
import httpx

MOCK_OLLAMA_RESPONSE = {
    "model": "qwen3.5:4b",
    "created_at": "2026-11-17T15:45:00Z",
    "message": {
        "role": "assistant",
        "content": "This is a grounded answer synthesized from the provided documents.",
    },
    "done_reason": "stop",
    "done": True,
    "total_duration": 42000000,
    "load_duration": 1200000,
    "prompt_eval_count": 45,
    "prompt_eval_duration": 18000000,
    "eval_count": 28,
    "eval_duration": 22000000,
}

MOCK_REWRITE_RESPONSE = {
    "model": "qwen3.5:4b",
    "created_at": "2026-11-17T15:45:00Z",
    "message": {
        "role": "assistant",
        "content": "What technologies did I use in my Disease Information Chatbot project?",
    },
    "done_reason": "stop",
    "done": True,
}


@pytest.fixture(autouse=True)
def reset_conversation_store_fixture():
    """Resets the singleton conversation store before each test for complete test isolation."""
    from app.services.conversation_store import reset_conversation_store
    store = reset_conversation_store()
    yield store
    store.clear_all()


def pytest_configure(config: pytest.Config) -> None:
    """Register custom pytest markers for separating mocked unit tests from live integration tests."""
    config.addinivalue_line(
        "markers",
        "live_ollama: real end-to-end integration tests calling live local Ollama (unmocked).",
    )


@pytest.fixture(autouse=True)
def mock_ollama_service(request: pytest.FixtureRequest):
    """Autouse fixture providing fast mocked Ollama responses for offline unit/component tests.

    Skipped automatically for tests marked with @pytest.mark.live_ollama so live integration
    tests execute against the real Ollama server without any HTTP mocks.
    """
    if request.node.get_closest_marker("live_ollama") is not None:
        yield None
        return
    # Create mock response for LLM service
    mock_resp = MagicMock(spec=httpx.Response)
    mock_resp.status_code = 200
    mock_resp.json.return_value = dict(MOCK_OLLAMA_RESPONSE)
    mock_resp.text = '{"message": {"content": "This is a grounded answer synthesized from the provided documents."}}'

    # Mock sync client for LLM service
    mock_sync_client = MagicMock()
    mock_sync_client.__enter__.return_value = mock_sync_client
    mock_sync_client.__exit__.return_value = None
    mock_sync_client.post.return_value = mock_resp

    # Mock async client for LLM service
    mock_async_client = MagicMock()
    mock_async_client.__aenter__ = AsyncMock(return_value=mock_async_client)
    mock_async_client.__aexit__ = AsyncMock(return_value=None)
    mock_async_client.post = AsyncMock(return_value=mock_resp)

    # Create mock response for Query Rewriter service
    mock_rewrite_resp = MagicMock(spec=httpx.Response)
    mock_rewrite_resp.status_code = 200
    mock_rewrite_resp.json.return_value = dict(MOCK_REWRITE_RESPONSE)
    mock_rewrite_resp.text = '{"message": {"content": "What technologies did I use in my Disease Information Chatbot project?"}}'

    # Mock sync client for Query Rewriter
    mock_rewrite_sync_client = MagicMock()
    mock_rewrite_sync_client.__enter__.return_value = mock_rewrite_sync_client
    mock_rewrite_sync_client.__exit__.return_value = None
    mock_rewrite_sync_client.post.return_value = mock_rewrite_resp

    # Mock async client for Query Rewriter
    mock_rewrite_async_client = MagicMock()
    mock_rewrite_async_client.__aenter__ = AsyncMock(return_value=mock_rewrite_async_client)
    mock_rewrite_async_client.__aexit__ = AsyncMock(return_value=None)
    mock_rewrite_async_client.post = AsyncMock(return_value=mock_rewrite_resp)

    with patch("app.services.llm_service.httpx.Client", return_value=mock_sync_client), \
         patch("app.services.llm_service.httpx.AsyncClient", return_value=mock_async_client), \
         patch("app.services.query_rewriter.httpx.Client", return_value=mock_rewrite_sync_client), \
         patch("app.services.query_rewriter.httpx.AsyncClient", return_value=mock_rewrite_async_client):
        yield {
            "sync_client": mock_sync_client,
            "async_client": mock_async_client,
            "mock_response": mock_resp,
            "response_data": MOCK_OLLAMA_RESPONSE,
            "rewrite_sync_client": mock_rewrite_sync_client,
            "rewrite_async_client": mock_rewrite_async_client,
            "rewrite_response": mock_rewrite_resp,
            "rewrite_data": MOCK_REWRITE_RESPONSE,
        }
