"""Comprehensive technical audit & QA test suite (Phase 2 & Phase 3 regressions).

Tests run against real isolated temporary ChromaDB instances, real SentenceTransformer
embeddings, real BM25Okapi indices, and real RRF fusion. Only Ollama HTTP calls are mocked
by conftest.py in this module (unmocked live Ollama integration tests live separately in
tests/test_live_ollama_integration.py).

Covers:
- Isolated multi-project resume ingestion (PDF + TXT) and persistence across reopen
- Project-specific retrieval (earlier chunk AND later chunk precision)
- Multiple-project queries
- Topic switching within a conversation without history leakage
- Follow-up detection accuracy (no false positives on "Tell me about <new topic>")
- Unsupported 4-5 word hybrid queries triggering fallback (BUG-01 Mars weather fix)
- Non-destructive re-indexing when extraction/chunking fails (BUG-03)
- Encrypted PDF rejection with explicit message (BUG-06)
- Within-batch duplicate ID deduplication in ChromaDB (BUG-07)
- Planner canonical section alignment for LEADERSHIP & ACHIEVEMENTS (BUG-08)
- Input length validation (query > 4000 chars, conversation_id > 128 chars) (BUG-09)
- File size limit enforcement (< 1MB formatting + bounded read) (BUG-04)
- Concurrent async agent requests, concurrent BM25 search+reload, and concurrent session isolation (BUG-05)
"""

import asyncio
import io
from pathlib import Path
import threading
from unittest.mock import patch

from fastapi.testclient import TestClient
import pypdf
import pytest

from app.agents.orchestrator import run_agent, run_agent_async
from app.agents.planner import detect_target_sections
from app.config import settings
from app.ingestion.extractor import extract_text_from_file
from app.ingestion.service import ingest_document_file, reindex_document_by_id
from app.main import app
from app.retrieval.bm25_search import DynamicBM25Index
from app.retrieval.vector_store import ChromaVectorStore
from app.services.conversation_store import InMemoryConversationStore, get_conversation_store
from app.services.query_rewriter import is_followup_question


SAMPLE_MULTI_PROJECT_RESUME = """\
ALICE DEVELOPER
alice@example.com

SUMMARY
Backend engineer specializing in distributed systems and applied machine learning.

TECHNICAL SKILLS
Languages: Python, Rust, TypeScript, SQL
Frameworks: FastAPI, React, PyTorch, Spring Boot

PROJECTS
Alpha Telemetry Platform | Rust, Kafka, ClickHouse
- Built a high-throughput event ingestion service processing 200k events/sec with backpressure control.
- Designed schema-versioned telemetry pipelines and alerting dashboards for SRE teams.
- Reduced tail p99 ingestion latency from 420ms to 38ms across three availability zones.
- Implemented automated replay tooling and dead-letter queue recovery jobs for schema drift.

Beta Clinical Triage Assistant | Python, FastAPI, PostgreSQL, Qwen
- Engineered a grounded RAG assistant for clinical guideline lookup with strict citation checks.
- Implemented hybrid BM25 + dense vector retrieval using Reciprocal Rank Fusion and section filtering.
- Added automated hallucination guardrails rejecting unsupported medical queries below confidence threshold.
- Deployed containerized inference workers with latency telemetry and structured audit logs.

Gamma Edge Vision Inspector | C++, TensorRT, OpenCV, ONNX
- Created an industrial defect detection system running real-time inference at 60 FPS on Jetson Orin.
- Quantized convolutional neural networks to FP16/INT8 reducing power consumption by 44 percent.
- Built calibration scripts and automated golden-image regression tests for factory floor releases.

LEADERSHIP
Cloud Native Study Group Lead — Organized weekly systems architecture workshops.

ACHIEVEMENTS
Winner of Systems Engineering Track at National DevHack 2025.
"""


def _build_pdf_bytes(text: str, password: str | None = None) -> bytes:
    """Creates a minimal valid PDF containing text (optionally password-encrypted)."""
    writer = pypdf.PdfWriter()
    page = writer.add_blank_page(width=612, height=792)

    # Inject a simple text content stream using standard Helvetica font
    safe_lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in text.splitlines()
        if line.strip()
    ]
    stream_ops = ["BT", "/F1 10 Tf", "50 750 Td", "12 TL"]
    for idx, line in enumerate(safe_lines[:45]):
        if idx == 0:
            stream_ops.append(f"({line}) Tj")
        else:
            stream_ops.append(f"T* ({line}) Tj")
    stream_ops.append("ET")

    content_stream = pypdf.generic.DecodedStreamObject()
    content_stream.set_data("\n".join(stream_ops).encode("latin-1", errors="ignore"))
    font_dict = pypdf.generic.DictionaryObject({
        pypdf.generic.NameObject("/Type"): pypdf.generic.NameObject("/Font"),
        pypdf.generic.NameObject("/Subtype"): pypdf.generic.NameObject("/Type1"),
        pypdf.generic.NameObject("/BaseFont"): pypdf.generic.NameObject("/Helvetica"),
    })
    page[pypdf.generic.NameObject("/Resources")] = pypdf.generic.DictionaryObject({
        pypdf.generic.NameObject("/Font"): pypdf.generic.DictionaryObject({
            pypdf.generic.NameObject("/F1"): font_dict
        })
    })
    page[pypdf.generic.NameObject("/Contents")] = writer._add_object(content_stream)

    if password is not None:
        writer.encrypt(password)

    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture
def isolated_rag_env(tmp_path: Path):
    """Provides an isolated temporary ChromaDB + DynamicBM25Index seeded with a multi-project resume."""
    store = ChromaVectorStore(
        persist_directory=tmp_path / "chroma_audit",
        collection_name="audit_isolated_collection",
    )
    bm25 = DynamicBM25Index()
    store.ensure_dataset_loaded()
    bm25.reload_from_store(store)

    ingest_res = ingest_document_file(
        file_bytes=SAMPLE_MULTI_PROJECT_RESUME.encode("utf-8"),
        filename="alice_resume.txt",
        vector_store=store,
        bm25_index=bm25,
    )
    assert ingest_res["status"] == "success"
    assert ingest_res["chunks_created"] >= 3

    def _isolated_semantic(query: str, dataset=None, top_k: int = 3):
        if dataset is not None:
            store.add_documents(dataset)
            return store.query_similar(query=query, n_results=top_k, filter_dataset=dataset)
        return store.query_similar(query=query, n_results=top_k)

    def _isolated_bm25(query: str, dataset=None, top_k: int = 3):
        if dataset is not None:
            from app.retrieval.bm25_search import BM25Searcher
            return BM25Searcher(corpus=dataset).search(query=query, top_k=top_k)
        return bm25.search(query=query, top_k=top_k)

    with patch("app.agents.orchestrator.semantic_search", side_effect=_isolated_semantic), \
         patch("app.agents.orchestrator.bm25_search", side_effect=_isolated_bm25), \
         patch("app.agents.orchestrator.get_dynamic_bm25_index", return_value=bm25):
        yield {
            "store": store,
            "bm25": bm25,
            "doc_id": ingest_res["document_id"],
            "persist_dir": tmp_path / "chroma_audit",
        }


# ============================================================================
# 1. Project-Specific & Multiple-Project Retrieval (Isolated ChromaDB + BM25)
# ============================================================================

def test_project_specific_retrieval_ranks_later_project_first(isolated_rag_env) -> None:
    """Querying a later-chunk project (Gamma Edge Vision) must rank its chunk #1, not chunk 0."""
    res = run_agent("Explain my Gamma Edge Vision Inspector project in detail")
    assert res["planner_decision"] == "hybrid"
    assert res["used_fallback_tool"] is False

    assert res["best_match"]["metadata"]["section"] == "PROJECTS"
    assert "Gamma Edge Vision Inspector" in res["best_match"]["text"]
    assert "TensorRT" in res["best_match"]["text"]
    assert res["sources"][0]["filename"] == "alice_resume.txt"
    assert res["sources"][0]["score_type"] == "rrf"


def test_multiple_project_query_retrieves_all_project_chunks(isolated_rag_env) -> None:
    """Asking about all projects retrieves multiple PROJECTS chunks without SUMMARY padding."""
    res = run_agent("What projects have I worked on?")
    assert res["used_fallback_tool"] is False
    assert len(res["sources"]) >= 2

    combined = "\n".join(s["text"] for s in res["sources"])
    assert "Alpha Telemetry Platform" in combined
    assert "Gamma Edge Vision Inspector" in combined
    for src in res["sources"]:
        assert src["section"] == "PROJECTS"
        assert src["section"] != "SUMMARY"


# ============================================================================
# 2. Unsupported Questions, Hybrid Fallback Fix (BUG-01), & Topic Switching (BUG-02)
# ============================================================================

def test_unsupported_hybrid_query_triggers_fallback_bug01(isolated_rag_env) -> None:
    """4-5 word unrelated query with zero BM25 matches and low semantic score must trigger fallback."""
    res = run_agent("Tell me about Mars weather")
    assert res["planner_decision"] == "hybrid"
    assert res["used_fallback_tool"] is True
    assert res["best_match"]["source"] == "pinecone"
    assert res["sources"] == []
    assert res["generation"]["status"] == "skipped"
    assert res["trace"]["closest_local_match"] is not None


def test_topic_switching_within_conversation_does_not_leak_history(isolated_rag_env) -> None:
    """Switching from resume projects to a standalone topic must not rewrite or leak old history."""
    cid = "conv-topic-switch"

    # Turn 1: Resume projects
    res1 = run_agent("What projects have I worked on?", conversation_id=cid)
    assert res1["used_fallback_tool"] is False
    assert res1["trace"]["is_followup"] is False

    # Turn 2: Completely unrelated standalone topic starting with "Tell me about..."
    assert is_followup_question(
        "Tell me about cosine similarity in vector embeddings.",
        get_conversation_store().get(cid).get_history(),
    ) is False

    captured_calls = []
    from app.services.llm_service import generate_answer as real_generate_answer

    def _spy_generate_answer(query, candidates, conversation_history=None, default_score_type=None):
        captured_calls.append({"query": query, "conversation_history": conversation_history})
        return real_generate_answer(
            query,
            candidates,
            conversation_history=conversation_history,
            default_score_type=default_score_type,
        )

    with patch("app.agents.orchestrator.generate_answer", side_effect=_spy_generate_answer):
        res2 = run_agent(
            "Tell me about cosine similarity in vector embeddings.",
            conversation_id=cid,
        )

    assert res2["trace"]["is_followup"] is False
    assert res2["trace"]["rewritten_query"] is None
    assert "Cosine similarity" in res2["best_match"]["text"]
    assert len(captured_calls) == 1
    # Standalone topic switch must receive conversation_history=None (zero leakage)
    assert captured_calls[0]["conversation_history"] is None


def test_followup_passes_rewritten_effective_query_to_llm(isolated_rag_env) -> None:
    """When a follow-up query is rewritten, the resolved effective_query is sent to LLM."""
    cid = "conv-effective-query"
    session, _ = get_conversation_store().get_or_create(cid)
    session.add_user_message("What projects are in my resume?")
    session.add_assistant_message("Alpha Telemetry Platform, Beta Clinical Triage Assistant, Gamma Edge Vision Inspector.")
    get_conversation_store().save(session)

    captured_queries = []
    from app.services.llm_service import generate_answer as real_generate_answer

    def _spy_generate(query, candidates, conversation_history=None, default_score_type=None):
        captured_queries.append((query, conversation_history))
        return real_generate_answer(query, candidates, conversation_history=conversation_history)

    with patch(
        "app.agents.orchestrator.rewrite_query",
        return_value="What technologies did I use in Beta Clinical Triage Assistant project?",
    ), patch("app.agents.orchestrator.generate_answer", side_effect=_spy_generate):
        res = run_agent("What technologies did I use in the second one?", conversation_id=cid)

    assert res["trace"]["is_followup"] is True
    assert res["trace"]["rewritten_query"] == "What technologies did I use in Beta Clinical Triage Assistant project?"
    assert "Beta Clinical Triage Assistant" in res["best_match"]["text"]
    assert len(captured_queries) == 1
    assert "Beta Clinical Triage Assistant" in captured_queries[0][0]
    assert captured_queries[0][1] is not None


# ============================================================================
# 3. Document Ingestion Reliability, Security & Validation (BUG-03, 04, 06, 07, 08, 09)
# ============================================================================

def test_non_destructive_reindex_preserves_existing_chunks_on_failure(tmp_path: Path) -> None:
    """If reindex=True fails during extraction, previous ChromaDB chunks must NOT be deleted (BUG-03)."""
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_nondestructive", collection_name="test_nd")
    bm25 = DynamicBM25Index()

    valid_bytes = b"PROJECTS\nAlpha Service built with FastAPI and PostgreSQL."
    first = ingest_document_file(valid_bytes, "notes.txt", vector_store=store, bm25_index=bm25)
    doc_id = first["document_id"]
    initial_count = store.count()
    assert initial_count >= 1

    with patch("app.ingestion.service.extract_text_from_file", side_effect=ValueError("Simulated extraction crash")):
        with pytest.raises(ValueError, match="Simulated extraction crash"):
            ingest_document_file(valid_bytes, "notes.txt", vector_store=store, bm25_index=bm25, reindex=True)

    # Previous chunks must still exist intact!
    assert store.document_exists(doc_id) is True
    assert store.count() == initial_count


def test_encrypted_pdf_rejected_with_specific_error_bug06() -> None:
    """Password-protected PDF must raise explicit encrypted PDF error (BUG-06)."""
    encrypted_pdf = _build_pdf_bytes("Confidential resume content", password="secret-password")
    with pytest.raises(ValueError, match="Password-protected or encrypted PDF"):
        extract_text_from_file(encrypted_pdf, "locked.pdf")


def test_valid_pdf_upload_and_persistence_across_reopen(tmp_path: Path) -> None:
    """Real generated PDF ingests cleanly and persists across ChromaVectorStore reopen."""
    pdf_bytes = _build_pdf_bytes(
        "PROJECTS\nQuantum Scheduler built with Rust and gRPC for low latency workloads."
    )
    persist_dir = tmp_path / "chroma_pdf_persist"
    store1 = ChromaVectorStore(persist_directory=persist_dir, collection_name="pdf_persist_col")
    bm25_1 = DynamicBM25Index()

    res = ingest_document_file(pdf_bytes, "quantum_project.pdf", vector_store=store1, bm25_index=bm25_1)
    assert res["status"] == "success"
    assert res["chunks_created"] >= 1

    # Duplicate upload returns already_exists
    dup = ingest_document_file(pdf_bytes, "quantum_project.pdf", vector_store=store1, bm25_index=bm25_1)
    assert dup["status"] == "already_exists"
    assert dup["chunks_created"] == 0

    # Reindex by ID succeeds without duplicating chunk count
    count_before = store1.count()
    reindexed = reindex_document_by_id(res["document_id"], vector_store=store1, bm25_index=bm25_1)
    assert reindexed["status"] == "reindexed"
    assert store1.count() == count_before

    # Reopen ChromaDB from disk in a brand-new instance
    store2 = ChromaVectorStore(persist_directory=persist_dir, collection_name="pdf_persist_col")
    assert store2.document_exists(res["document_id"]) is True
    hits = store2.query_similar("Quantum Scheduler Rust gRPC", n_results=3)
    assert len(hits) >= 1
    assert "Quantum Scheduler" in hits[0]["text"]
    assert 0.0 <= hits[0]["score"] <= 1.0


def test_within_batch_duplicate_documents_do_not_crash_chromadb_bug07(tmp_path: Path) -> None:
    """Passing duplicate texts in a single add_documents call must deduplicate instead of crashing."""
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_dup_batch", collection_name="dup_batch")
    added = store.add_documents(["Identical sentence.", "Identical sentence.", "Unique sentence."])
    assert len(added) == 2
    assert store.count() == 2


def test_planner_detects_leadership_and_achievements_canonical_sections_bug08() -> None:
    """Planner section mapping must align with chunker canonical names LEADERSHIP and ACHIEVEMENTS."""
    leadership_secs = detect_target_sections("What leadership and hackathon roles have I held?")
    assert "LEADERSHIP" in leadership_secs

    achievement_secs = detect_target_sections("List my awards and achievements.")
    assert "ACHIEVEMENTS" in achievement_secs


def test_api_input_validation_overlength_query_and_sub_mb_upload_limit() -> None:
    """Over-length queries (>4000 chars) return 422; sub-1MB upload limit formats cleanly (BUG-04/09)."""
    client = TestClient(app)

    # Health check
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Over-length query rejected with HTTP 422
    huge_query = "a" * 4001
    resp = client.post("/api/agent/run", json={"query": huge_query})
    assert resp.status_code == 422

    # Over-length conversation_id rejected with HTTP 422
    resp_cid = client.post(
        "/api/agent/run",
        json={"query": "AI agents", "conversation_id": "x" * 129},
    )
    assert resp_cid.status_code == 422

    # Sub-1MB upload limit error message should report KB/bytes, NOT "0MB"
    with patch.object(settings, "MAX_UPLOAD_SIZE_BYTES", 2048):
        resp_size = client.post(
            "/api/documents/upload",
            files={"file": ("big.txt", b"x" * 3000, "text/plain")},
        )
    assert resp_size.status_code == 413
    assert "0MB" not in resp_size.json()["detail"]
    assert "2KB" in resp_size.json()["detail"]


# ============================================================================
# 4. Concurrency & Thread-Safety Tests (BUG-05)
# ============================================================================

@pytest.mark.anyio
async def test_concurrent_async_agent_requests_and_session_isolation(isolated_rag_env) -> None:
    """Concurrent run_agent_async calls across separate sessions complete cleanly without cross-talk."""
    queries = [
        ("What projects have I worked on?", "conc-session-1"),
        ("Explain my Gamma Edge Vision Inspector project", "conc-session-2"),
        ("What technical skills are mentioned in my resume?", "conc-session-3"),
        ("AI agents", "conc-session-4"),
    ]

    results = await asyncio.gather(
        *(run_agent_async(q, conversation_id=cid) for q, cid in queries)
    )

    assert len(results) == 4
    store = get_conversation_store()
    for (q, cid), res in zip(queries, results):
        assert res["conversation_id"] == cid
        assert res["generation"]["status"] == "success"
        history = store.get(cid).get_history()
        assert len(history) == 2
        assert history[0]["content"] == q


def test_concurrent_bm25_search_during_atomic_reload(tmp_path: Path) -> None:
    """Concurrent BM25 searches during reload_from_store must never see an empty index or crash."""
    store = ChromaVectorStore(persist_directory=tmp_path / "chroma_conc_bm25", collection_name="conc_bm25")
    store.ensure_dataset_loaded()
    bm25 = DynamicBM25Index()
    bm25.reload_from_store(store)

    errors: list[Exception] = []
    empty_observations: list[int] = []

    def _reader():
        try:
            for _ in range(30):
                hits = bm25.search("AI agents reasoning", top_k=3)
                if len(hits) == 0:
                    empty_observations.append(1)
        except Exception as exc:
            errors.append(exc)

    def _reloader():
        try:
            for _ in range(10):
                bm25.reload_from_store(store)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_reader) for _ in range(3)] + [threading.Thread(target=_reloader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert empty_observations == []


def test_conversation_store_guards_invalid_non_positive_limits() -> None:
    """InMemoryConversationStore safely enforces minimum limit of 1."""
    store = InMemoryConversationStore(max_conversations=0, max_messages_per_conversation=-5)
    assert store.max_conversations == 1
    assert store.max_messages == 1
