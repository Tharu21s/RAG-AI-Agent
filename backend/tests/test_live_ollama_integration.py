"""Phase 4: Real End-to-End Live Integration Tests (Unmocked Ollama + Real Isolated ChromaDB).

These tests are marked with @pytest.mark.live_ollama, which instructs conftest.py NOT to
patch httpx. Every test here executes against:
- Real Sentence Transformers (all-MiniLM-L6-v2)
- Real isolated temporary ChromaDB persistent vector store
- Real DynamicBM25Index + Reciprocal Rank Fusion
- Real local Ollama server (http://localhost:11434) running qwen3.5:4b

Run explicitly with:
    python -m pytest tests/test_live_ollama_integration.py -v -m live_ollama

Skip during offline CI runs with:
    python -m pytest tests -v -m "not live_ollama"
"""

from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from app.agents.orchestrator import run_agent_async
from app.config import settings
from app.ingestion.service import ingest_document_file
from app.retrieval.bm25_search import DynamicBM25Index
from app.retrieval.vector_store import ChromaVectorStore


LIVE_TEST_RESUME = """\
ALICE DEVELOPER
alice@example.com

SUMMARY
Backend systems engineer focused on distributed pipelines and grounded AI.

TECHNICAL SKILLS
Languages: Python, Rust, TypeScript, SQL
Frameworks: FastAPI, PyTorch, Spring Boot

PROJECTS
Alpha Telemetry Platform | Rust, Kafka, ClickHouse
- Built a high-throughput event ingestion service processing 200k events/sec.
- Reduced p99 ingestion latency from 420ms to 38ms across three zones.

Beta Clinical Triage Assistant | Python, FastAPI, PostgreSQL, Qwen
- Engineered a grounded RAG assistant for clinical guideline lookup with strict source attribution.
- Implemented hybrid BM25 + dense vector retrieval using Reciprocal Rank Fusion.

Gamma Edge Vision Inspector | C++, TensorRT, OpenCV, ONNX
- Created an industrial defect detection pipeline running at 60 FPS on Jetson Orin.
"""


def _ollama_model_ready() -> tuple[bool, str]:
    """Checks whether local Ollama is reachable and has settings.OLLAMA_MODEL installed."""
    try:
        resp = httpx.get(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=3.0)
        if resp.status_code != 200:
            return False, f"Ollama /api/tags returned HTTP {resp.status_code}"
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        if settings.OLLAMA_MODEL not in models:
            return False, f"Configured model '{settings.OLLAMA_MODEL}' not found in Ollama ({models})"
        return True, "ok"
    except Exception as exc:
        return False, f"Ollama unreachable at {settings.OLLAMA_BASE_URL}: {exc}"


@pytest.fixture
def live_isolated_env(tmp_path: Path):
    """Sets up an isolated ChromaDB + BM25 corpus for live Ollama tests."""
    ready, reason = _ollama_model_ready()
    if not ready:
        pytest.skip(f"Live Ollama service unavailable: {reason}")

    store = ChromaVectorStore(
        persist_directory=tmp_path / "live_chroma",
        collection_name="live_integration_collection",
    )
    bm25 = DynamicBM25Index()
    store.ensure_dataset_loaded()
    bm25.reload_from_store(store)

    ingest_res = ingest_document_file(
        file_bytes=LIVE_TEST_RESUME.encode("utf-8"),
        filename="alice_live_resume.txt",
        vector_store=store,
        bm25_index=bm25,
    )
    assert ingest_res["status"] == "success"

    def _live_semantic(query: str, dataset=None, top_k: int = 3):
        if dataset is not None:
            store.add_documents(dataset)
            return store.query_similar(query=query, n_results=top_k, filter_dataset=dataset)
        return store.query_similar(query=query, n_results=top_k)

    def _live_bm25(query: str, dataset=None, top_k: int = 3):
        if dataset is not None:
            from app.retrieval.bm25_search import BM25Searcher
            return BM25Searcher(corpus=dataset).search(query=query, top_k=top_k)
        return bm25.search(query=query, top_k=top_k)

    with patch("app.agents.orchestrator.semantic_search", side_effect=_live_semantic), \
         patch("app.agents.orchestrator.bm25_search", side_effect=_live_bm25), \
         patch("app.agents.orchestrator.get_dynamic_bm25_index", return_value=bm25):
        yield {"store": store, "bm25": bm25}


@pytest.mark.live_ollama
@pytest.mark.anyio
async def test_live_multiturn_projects_followup_and_topic_switch(live_isolated_env) -> None:
    """Real unmocked Ollama test: Turn 1 multi-project -> Turn 2 follow-up rewrite -> Turn 3 topic switch."""
    # Turn 1: Multi-project query
    res1 = await run_agent_async("What projects are mentioned in my resume?")
    cid = res1["conversation_id"]
    assert res1["used_fallback_tool"] is False
    assert res1["generation"]["status"] == "success"
    assert res1["generation"]["prompt_tokens"] is not None
    assert res1["generation"]["eval_tokens"] is not None
    assert "<think>" not in res1["generated_answer"].lower()

    ans1 = res1["generated_answer"]
    assert "Alpha Telemetry Platform" in ans1
    assert "Beta Clinical Triage Assistant" in ans1
    assert "Gamma Edge Vision Inspector" in ans1
    assert all(src["section"] == "PROJECTS" for src in res1["sources"])
    assert all(src["score_type"] == "rrf" for src in res1["sources"])

    # Turn 2: Real Ollama follow-up query rewriting + grounded answer generation
    res2 = await run_agent_async(
        "What technologies did I use in the second one?",
        conversation_id=cid,
    )
    assert res2["conversation_id"] == cid
    assert res2["trace"]["is_followup"] is True
    assert res2["trace"]["rewritten_query"] is not None
    assert "beta" in res2["trace"]["rewritten_query"].lower() or "clinical" in res2["trace"]["rewritten_query"].lower()
    assert res2["generation"]["status"] == "success"
    ans2_lower = res2["generated_answer"].lower()
    assert "python" in ans2_lower and "fastapi" in ans2_lower

    # Turn 3: Standalone topic switch (must NOT rewrite or mix resume projects)
    res3 = await run_agent_async(
        "Tell me about cosine similarity in vector embeddings.",
        conversation_id=cid,
    )
    assert res3["trace"]["is_followup"] is False
    assert res3["trace"]["rewritten_query"] is None
    assert res3["generation"]["status"] == "success"
    assert "angle" in res3["generated_answer"].lower() or "cosine" in res3["generated_answer"].lower()


@pytest.mark.live_ollama
@pytest.mark.anyio
async def test_live_hallucination_prevention_unsupported_detail(live_isolated_env) -> None:
    """Real unmocked Ollama must refuse to invent facts absent from retrieved resume chunks."""
    res = await run_agent_async("What was the budget and funding amount for my Alpha Telemetry Platform project?")
    assert res["generation"]["status"] == "success"
    ans_lower = res["generated_answer"].lower()
    assert any(
        phrase in ans_lower
        for phrase in ("do not contain", "not mentioned", "does not provide", "no information", "not specified")
    )


@pytest.mark.live_ollama
@pytest.mark.anyio
async def test_live_out_of_corpus_query_triggers_fallback_without_calling_llm(live_isolated_env) -> None:
    """Out-of-corpus hybrid query ('Tell me about Mars weather') triggers fallback and skips Ollama."""
    res = await run_agent_async("Tell me about Mars weather")
    assert res["used_fallback_tool"] is True
    assert res["generation"]["status"] == "skipped"
    assert res["sources"] == []
