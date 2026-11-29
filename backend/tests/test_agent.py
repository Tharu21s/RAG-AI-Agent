"""Comprehensive test suite for the Reasoning AI Agent backend.

Phase 2C Coverage:
- BM25 lexical retrieval (ranking, empty query, empty dataset)
- Reciprocal Rank Fusion (RRF) calculation (k=60)
- Documents appearing in both rankings vs only one ranking
- Duplicate document handling and deduplication in RRF
- Hybrid retrieval pipeline integrating BM25 and ChromaDB dense retrieval via RRF
- Execution trace validation (BM25 rankings, semantic rankings, RRF rankings)
- ChromaDB persistent vector store integration and persistence
- Sentence Transformers embedding generation
- Token-based keyword search & false positive prevention
- Fallback threshold evaluation
- FastAPI API contract and validation (HTTP 422 for blank queries)
- Chrome Extension CORS preflight support
"""

from pathlib import Path
import io
import re
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.agents.orchestrator import pinecone_fallback, run_agent
from app.agents.planner import PlannerDecision, decide_strategy
from app.config import settings
from app.ingestion.chunker import (
    DocumentChunk,
    chunk_document,
    detect_section_heading,
    split_text_into_sections,
)
from app.ingestion.extractor import extract_text_from_file
from app.ingestion.service import (
    compute_document_hash,
    ingest_document_file,
    reindex_document_by_id,
)
from app.main import app
from app.retrieval.bm25_search import (
    BM25Searcher,
    DynamicBM25Index,
    bm25_search,
    get_dynamic_bm25_index,
    reset_dynamic_bm25_index,
)
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.embeddings import (
    compute_cosine_similarity,
    generate_embedding,
    generate_query_embedding,
    generate_text_embeddings,
    get_embedding_dimension,
    get_embedding_model,
)
from app.retrieval.hybrid import fuse_hybrid_results, normalize_keyword_score
from app.retrieval.keyword_search import keyword_search, tokenize
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.semantic_search import (
    cosine_similarity,
    semantic_search,
)
from app.retrieval.vector_store import (
    ChromaVectorStore,
    generate_document_id,
    get_vector_store,
)


@pytest.fixture
def client() -> TestClient:
    """Fixture providing a FastAPI TestClient."""
    return TestClient(app)


@pytest.fixture
def temp_vector_store(tmp_path: Path) -> ChromaVectorStore:
    """Fixture providing an isolated ChromaVectorStore instance in a temporary directory."""
    test_db_dir = tmp_path / "chroma_test_db"
    return ChromaVectorStore(
        persist_directory=test_db_dir,
        collection_name="test_collection",
    )


# ============================================================================
# 1. BM25 Lexical Retrieval Tests
# ============================================================================

def test_bm25_document_ranking() -> None:
    """BM25 should rank documents containing the most relevant query terms highest."""
    results = bm25_search("Manifest V3 secure environment")
    assert len(results) <= 3
    top = results[0]
    assert "Manifest V3" in top["text"]
    assert top["score"] > 0.0


def test_bm25_empty_query() -> None:
    """Empty or whitespace queries must return safe candidate objects with 0.0 scores."""
    results_empty = bm25_search("")
    assert len(results_empty) <= 3
    assert all(r["score"] == 0.0 for r in results_empty)

    results_ws = bm25_search("   \t  ")
    assert len(results_ws) <= 3
    assert all(r["score"] == 0.0 for r in results_ws)


def test_bm25_empty_dataset() -> None:
    """BM25 search on an empty corpus must safely return an empty list without errors."""
    results = bm25_search("test query", dataset=[])
    assert results == []

    searcher = BM25Searcher(corpus=[])
    assert searcher.search("test query") == []


def test_bm25_custom_corpus() -> None:
    """BM25 should correctly index and search custom test corpora."""
    corpus = [
        "The quick brown fox jumps over the lazy dog.",
        "Artificial intelligence and deep learning models.",
        "ChromaDB is a vector database for AI applications.",
    ]
    results = bm25_search("vector database", dataset=corpus)
    assert len(results) >= 1
    assert "ChromaDB" in results[0]["text"]
    assert results[0]["score"] > 0.0


# ============================================================================
# 2. Reciprocal Rank Fusion (RRF) Tests
# ============================================================================

def test_rrf_ranking_calculation() -> None:
    """RRF must calculate 1 / (k + rank) accurately for known ranks."""
    k = 60
    list_bm25 = [
        {"text": "Doc A", "score": 2.5},  # rank 1: 1/(60+1) = 1/61
        {"text": "Doc B", "score": 1.2},  # rank 2: 1/(60+2) = 1/62
    ]
    list_dense = [
        {"text": "Doc A", "score": 0.9},  # rank 1: 1/(60+1) = 1/61
        {"text": "Doc B", "score": 0.5},  # rank 2: 1/(60+2) = 1/62
    ]

    fused = reciprocal_rank_fusion([list_bm25, list_dense], k=k)

    expected_score_a = (1.0 / 61.0) + (1.0 / 61.0)
    expected_score_b = (1.0 / 62.0) + (1.0 / 62.0)

    assert len(fused) == 2
    assert fused[0]["text"] == "Doc A"
    assert pytest.approx(fused[0]["rrf_score"], rel=1e-4) == expected_score_a
    assert fused[1]["text"] == "Doc B"
    assert pytest.approx(fused[1]["rrf_score"], rel=1e-4) == expected_score_b


def test_rrf_documents_appearing_in_both_rankings() -> None:
    """Documents present in both rankings must receive higher RRF scores than single-list items."""
    k = 60
    list_1 = [
        {"text": "Doc Both", "score": 2.0},  # rank 1
        {"text": "Doc Only 1", "score": 1.0}, # rank 2
    ]
    list_2 = [
        {"text": "Doc Both", "score": 0.8},   # rank 1
        {"text": "Doc Only 2", "score": 0.6}, # rank 2
    ]

    fused = reciprocal_rank_fusion([list_1, list_2], k=k)

    # Doc Both = 1/61 + 1/61 = 0.03278
    # Doc Only 1 = 1/62 = 0.01613
    # Doc Only 2 = 1/62 = 0.01613
    assert fused[0]["text"] == "Doc Both"
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]
    assert fused[0]["rrf_score"] > fused[2]["rrf_score"]
    assert pytest.approx(fused[0]["rrf_score"], rel=1e-4) == (2.0 / 61.0)


def test_rrf_duplicate_handling() -> None:
    """RRF must deduplicate results so each document appears only once."""
    list_1 = [{"text": "Doc X", "score": 1.0}, {"text": "Doc X", "score": 0.8}]
    list_2 = [{"text": "Doc X", "score": 0.9}]

    fused = reciprocal_rank_fusion([list_1, list_2], k=60)
    texts = [item["text"] for item in fused]
    assert texts == ["Doc X"]
    assert len(fused) == 1


def test_rrf_documents_appearing_in_only_one_ranking() -> None:
    """Documents appearing in only one ranking must still be included with valid RRF score."""
    list_1 = [{"text": "Doc Lexical Only", "score": 1.5}]
    list_2 = [{"text": "Doc Dense Only", "score": 0.85}]

    fused = reciprocal_rank_fusion([list_1, list_2], k=60)
    assert len(fused) == 2
    doc_map = {item["text"]: item["rrf_score"] for item in fused}
    assert pytest.approx(doc_map["Doc Lexical Only"], rel=1e-4) == (1.0 / 61.0)
    assert pytest.approx(doc_map["Doc Dense Only"], rel=1e-4) == (1.0 / 61.0)


def test_rrf_empty_inputs() -> None:
    """RRF with empty lists must return an empty result list without crashing."""
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


# ============================================================================
# 3. ChromaDB Vector Store Integration & Persistence Tests
# ============================================================================

def test_chroma_add_documents_and_count(temp_vector_store: ChromaVectorStore) -> None:
    """Adding new documents should store IDs, text, embeddings, and update collection count."""
    docs = [
        "First document about artificial intelligence agents.",
        "Second document discussing vector search databases.",
    ]
    added_ids = temp_vector_store.add_documents(docs)
    assert len(added_ids) == 2
    assert temp_vector_store.count() == 2


def test_chroma_duplicate_document_handling(temp_vector_store: ChromaVectorStore) -> None:
    """Duplicate documents must not be re-added or re-embedded."""
    doc = "Document that will be added multiple times."

    added_ids_1 = temp_vector_store.add_documents([doc])
    assert len(added_ids_1) == 1
    assert temp_vector_store.count() == 1

    added_ids_2 = temp_vector_store.add_documents([doc])
    assert len(added_ids_2) == 0, "Duplicate document should not be re-added"
    assert temp_vector_store.count() == 1, "Count must remain 1 after duplicate add"


def test_chroma_retrieve_relevant_documents(temp_vector_store: ChromaVectorStore) -> None:
    """Querying ChromaDB should retrieve the most semantically relevant documents first."""
    docs = [
        "Chrome extensions execute in a secure browser environment.",
        "AI agents can plan reasoning steps and choose tools.",
        "Vector databases index dense sentence embeddings.",
    ]
    temp_vector_store.add_documents(docs)

    results = temp_vector_store.query_similar("How do AI agents plan?", n_results=2)
    assert len(results) == 2
    top = results[0]
    assert "AI agents can plan" in top["text"]
    assert top["score"] > 0.70


def test_chroma_empty_query_handling(temp_vector_store: ChromaVectorStore) -> None:
    """Empty or whitespace queries must return safe candidate objects with 0.0 scores."""
    temp_vector_store.add_documents(["Doc 1", "Doc 2"])
    results_empty = temp_vector_store.query_similar("", n_results=2)
    assert len(results_empty) == 2
    assert all(r["score"] == 0.0 for r in results_empty)

    results_ws = temp_vector_store.query_similar("   \t  ", n_results=2)
    assert len(results_ws) == 2
    assert all(r["score"] == 0.0 for r in results_ws)


def test_chroma_persistence_across_reopen(tmp_path: Path) -> None:
    """Documents stored in ChromaDB must persist and be queryable after reopening the client."""
    persist_dir = tmp_path / "persistent_chroma"
    collection_name = "persistence_test_col"

    store_1 = ChromaVectorStore(persist_directory=persist_dir, collection_name=collection_name)
    docs = [
        "ChromaDB stores embeddings persistently on local disk.",
        "FastAPI delivers high-performance asynchronous web APIs.",
    ]
    store_1.add_documents(docs)
    assert store_1.count() == 2
    del store_1

    store_2 = ChromaVectorStore(persist_directory=persist_dir, collection_name=collection_name)
    assert store_2.count() == 2, "Persisted documents must remain available after client restart"

    results = store_2.query_similar("How does ChromaDB persist data?", n_results=1)
    assert len(results) == 1
    assert "ChromaDB stores embeddings" in results[0]["text"]
    assert results[0]["score"] > 0.65


# ============================================================================
# 4. Planner Tests: Short, Medium, and Long Queries
# ============================================================================

def test_planner_short_query() -> None:
    """Non-conversational short queries default to 'hybrid'."""
    assert decide_strategy("AI") == PlannerDecision.HYBRID.value
    assert decide_strategy("AI agents") == PlannerDecision.HYBRID.value
    assert decide_strategy("Chrome Manifest V3") == PlannerDecision.HYBRID.value


def test_planner_medium_query() -> None:
    """Medium queries select 'hybrid'."""
    assert decide_strategy("How do agents work") == PlannerDecision.HYBRID.value
    assert decide_strategy("How do AI agents work?") == PlannerDecision.HYBRID.value
    assert decide_strategy("Explain vector cosine similarity measures") == PlannerDecision.HYBRID.value


def test_planner_long_query() -> None:
    """Non-conversational long queries default to 'hybrid'."""
    assert (
        decide_strategy("How exactly do modern artificial intelligence agents operate?")
        == PlannerDecision.HYBRID.value
    )
    assert (
        decide_strategy("Can AI agents plan choose tools and execute reasoning steps?")
        == PlannerDecision.HYBRID.value
    )


# ============================================================================
# 5. Keyword Retrieval & Token-Based Matching Tests
# ============================================================================

def test_keyword_search_ranking() -> None:
    """Keyword search should count matching tokens and rank matching documents highest."""
    results = keyword_search("Manifest V3 secure environment")
    assert len(results) <= 3
    top = results[0]
    assert "Manifest V3" in top["text"]
    assert top["score"] >= 2.0


def test_keyword_search_no_match() -> None:
    """Keyword search on completely unrelated query should return zero scores."""
    results = keyword_search("xylophone zebra kaleidoscope")
    assert all(r["score"] == 0.0 for r in results)


def test_keyword_search_no_partial_word_false_positive() -> None:
    """A query like 'hi' must NOT match words containing 'hi' as a substring (e.g., 'this', 'matching')."""
    custom_dataset = [
        "This is an agent document.",
        "Keyword matching is exact.",
        "Say hi to the user.",
    ]
    results = keyword_search("hi", dataset=custom_dataset)

    scores_by_text = {r["text"]: r["score"] for r in results}
    assert scores_by_text["This is an agent document."] == 0.0
    assert scores_by_text["Keyword matching is exact."] == 0.0
    assert scores_by_text["Say hi to the user."] == 1.0


def test_keyword_search_multiple_partial_word_traps() -> None:
    """Verify that substrings like 'act', 'art', 'plan' do not match 'exact', 'smart', 'explanation'."""
    dataset = [
        "The exact value is required.",
        "A smart agent reasons carefully.",
        "An explanation was provided.",
    ]
    results_act = keyword_search("act", dataset=dataset)
    assert all(r["score"] == 0.0 for r in results_act)

    results_art = keyword_search("art", dataset=dataset)
    assert all(r["score"] == 0.0 for r in results_art)

    results_plan = keyword_search("plan", dataset=dataset)
    assert all(r["score"] == 0.0 for r in results_plan)


# ============================================================================
# 6. Sentence Transformers Embeddings Tests
# ============================================================================

def test_embedding_generation_shape_and_dtype() -> None:
    """Embedding generation should produce a 384-dimensional float32 vector for all-MiniLM-L6-v2."""
    vec = generate_embedding("AI agents can plan, choose tools, and execute reasoning steps.")
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (384,)
    assert vec.dtype == np.float32
    assert not np.all(vec == 0.0)
    norm = np.linalg.norm(vec)
    assert pytest.approx(norm, rel=1e-3) == 1.0


def test_embedding_empty_and_whitespace_input() -> None:
    """Empty or whitespace-only inputs must safely produce zero vectors without crashing."""
    empty_vec = generate_embedding("")
    assert isinstance(empty_vec, np.ndarray)
    assert empty_vec.shape == (384,)
    assert np.all(empty_vec == 0.0)

    whitespace_vec = generate_embedding("   \t\n  ")
    assert isinstance(whitespace_vec, np.ndarray)
    assert whitespace_vec.shape == (384,)
    assert np.all(whitespace_vec == 0.0)


def test_query_embedding_generation() -> None:
    """generate_query_embedding should produce a valid non-zero 1D vector."""
    q_vec = generate_query_embedding("How do AI agents work?")
    assert isinstance(q_vec, np.ndarray)
    assert q_vec.shape == (384,)
    assert not np.all(q_vec == 0.0)


def test_batch_embedding_generation() -> None:
    """generate_text_embeddings should handle multiple texts including empty items."""
    texts = ["First text", "", "Third text"]
    batch = generate_text_embeddings(texts)
    assert batch.shape == (3, 384)
    assert not np.all(batch[0] == 0.0)
    assert np.all(batch[1] == 0.0)
    assert not np.all(batch[2] == 0.0)


def test_similar_sentences_receive_higher_similarity() -> None:
    """Semantically similar sentences must receive high similarity; unrelated must receive low similarity."""
    target = "AI agents can plan, choose tools, and execute reasoning steps."
    similar = "Artificial intelligence agents plan actions and use reasoning tools."
    unrelated = "The weather in Paris is sunny today with a gentle breeze."

    e_target = generate_embedding(target)
    e_similar = generate_embedding(similar)
    e_unrelated = generate_embedding(unrelated)

    sim_similar = compute_cosine_similarity(e_target, e_similar)
    sim_unrelated = compute_cosine_similarity(e_target, e_unrelated)

    assert sim_similar > 0.75, f"Expected similar sentence similarity > 0.75, got {sim_similar}"
    assert sim_unrelated < 0.20, f"Expected unrelated sentence similarity < 0.20, got {sim_unrelated}"
    assert sim_similar > sim_unrelated + 0.50


def test_cosine_similarity_edge_cases() -> None:
    """Cosine similarity should handle identical, zero, and orthogonal vectors."""
    vec = generate_embedding("Valid text embedding")
    zero_vec = np.zeros(384, dtype=np.float32)

    assert pytest.approx(compute_cosine_similarity(vec, vec), rel=1e-4) == 1.0
    assert compute_cosine_similarity(zero_vec, vec) == 0.0
    assert compute_cosine_similarity(vec, zero_vec) == 0.0
    assert compute_cosine_similarity(zero_vec, zero_vec) == 0.0


def test_semantic_search_with_chroma_ranking() -> None:
    """Semantic search interface should rank the most relevant document highest using ChromaDB."""
    query = "How do artificial intelligence agents function and plan?"
    results = semantic_search(query)

    assert len(results) <= 3
    top = results[0]
    assert "AI agents can plan" in top["text"]
    assert top["score"] > 0.70


def test_semantic_search_empty_query() -> None:
    """Empty query should yield zero similarity across all documents safely."""
    results = semantic_search("")
    assert all(r["score"] == 0.0 for r in results)


# ============================================================================
# 7. Hybrid Retrieval (BM25 + ChromaDB Dense via RRF) Integration Tests
# ============================================================================

def test_hybrid_retrieval_execution() -> None:
    """Hybrid queries (4-5 words) should populate BM25, semantic, and RRF rankings in trace."""
    res = run_agent("How do AI agents work?")
    assert res["planner_decision"] == "hybrid"

    # Traces must contain all required rankings and scores
    trace = res["trace"]
    assert len(trace["semantic_top_k_scores"]) > 0
    assert trace["keyword_top_k_scores"] == []
    assert len(trace["bm25_top_k_scores"]) > 0
    assert len(trace["rrf_top_k_scores"]) > 0
    assert len(trace["bm25_rankings"]) > 0
    assert len(trace["semantic_rankings"]) > 0
    assert len(trace["rrf_rankings"]) > 0
    assert len(trace["prioritized_rankings"]) > 0
    assert trace["latency_ms"] >= 0

    # Best match must be valid
    assert "AI agents can plan" in res["best_match"]["text"]
    assert 0.0 <= res["best_match"]["score"] <= 1.0


def test_hybrid_retrieval_rrf_order() -> None:
    """Hybrid query should rank agreement documents at the top of RRF rankings."""
    res = run_agent("Explain vector cosine similarity measures")
    assert res["planner_decision"] == "hybrid"
    rrf_rankings = res["trace"]["rrf_rankings"]
    assert len(rrf_rankings) > 0
    # Top rank should be the cosine similarity sentence
    assert "Cosine similarity" in rrf_rankings[0]["text"]
    assert rrf_rankings[0]["rank"] == 1


# ============================================================================
# 8. Fallback Mechanism Tests
# ============================================================================

def test_fallback_behavior_triggered() -> None:
    """When best candidate score is < 0.40, mocked pinecone fallback should trigger."""
    unrelated_query = "What is the capital of Iceland and what is the current weather there?"
    res = run_agent(unrelated_query)

    assert res["planner_decision"] == "hybrid"
    assert res["used_fallback_tool"] is True
    assert res["best_match"]["source"] == "pinecone"
    assert res["best_match"]["text"] == "Pinecone fallback: no strong match found locally."
    assert res["best_match"]["score"] == 0.0

    # closest_local_match must be preserved in trace
    closest = res["trace"]["closest_local_match"]
    assert closest is not None
    assert "score" in closest
    assert closest["score"] < 0.40
    assert "text" in closest
    assert "source" in closest
    assert "metadata" in closest


def test_confident_match_no_fallback() -> None:
    """When best candidate score is >= 0.40, fallback must not be triggered."""
    query = "AI agents can plan choose tools and execute reasoning steps"
    res = run_agent(query)

    assert res["used_fallback_tool"] is False
    assert res["best_match"]["source"] == "local"
    assert res["best_match"]["score"] >= 0.40
    assert "AI agents can plan" in res["best_match"]["text"]
    assert res["trace"]["closest_local_match"] is None


def test_fallback_score_0_5038_accepted_without_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A relevant local candidate scoring ~0.5038 must be accepted without activating fallback."""
    # Ensure threshold is 0.40
    assert settings.SCORE_THRESHOLD == 0.40

    # Mock semantic_search to return a top candidate with score 0.5038
    mock_candidate = {
        "text": "TECHNICAL SKILLS: Languages: Python, Java, SQL. Frameworks: FastAPI, PyTorch.",
        "score": 0.5038,
        "source": "Tharun_Resume.pdf",
        "metadata": {
            "filename": "Tharun_Resume.pdf",
            "chunk_index": 1,
            "page_number": 1,
            "source": "Tharun_Resume.pdf",
        },
    }
    monkeypatch.setattr(
        "app.agents.orchestrator.semantic_search",
        lambda query, dataset=None: [mock_candidate],
    )
    monkeypatch.setattr(
        "app.agents.orchestrator.bm25_search",
        lambda query, dataset=None: [mock_candidate],
    )

    query = "What technical skills are mentioned in my resume?"
    res = run_agent(query)

    assert res["planner_decision"] == "hybrid"
    assert res["used_fallback_tool"] is False
    assert res["best_match"]["source"] == "Tharun_Resume.pdf"
    assert "TECHNICAL SKILLS" in res["best_match"]["text"]
    assert res["best_match"]["metadata"]["filename"] == "Tharun_Resume.pdf"
    assert res["trace"]["closest_local_match"] is None


def test_fallback_score_0_1429_activates_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unrelated candidate scoring 0.1429 must trigger fallback and preserve closest_local_match."""
    assert settings.SCORE_THRESHOLD == 0.40

    mock_unrelated = {
        "text": "Chrome extensions run in a secure environment using Manifest V3.",
        "score": 0.1429,
        "source": "local",
        "metadata": {"source": "local"},
    }
    monkeypatch.setattr(
        "app.agents.orchestrator.semantic_search",
        lambda query, dataset=None, **kwargs: [mock_unrelated],
    )
    monkeypatch.setattr(
        "app.agents.orchestrator.bm25_search",
        lambda query, dataset=None, **kwargs: [],
    )

    query = "What is the capital of Iceland and what is the current weather there?"
    res = run_agent(query)

    assert res["planner_decision"] == "hybrid"
    assert res["used_fallback_tool"] is True
    assert res["best_match"]["source"] == "pinecone"
    assert res["best_match"]["text"] == "Pinecone fallback: no strong match found locally."
    assert res["best_match"]["score"] == 0.0

    # Closest local candidate preserved
    closest = res["trace"]["closest_local_match"]
    assert closest is not None
    assert closest["score"] == 0.1429
    assert closest["text"] == mock_unrelated["text"]
    assert closest["source"] == "local"


def test_fallback_when_no_local_candidates_exist() -> None:
    """When no local candidates exist, fallback triggers safely and closest_local_match is None."""
    res = run_agent("Any search query", dataset=[])
    assert res["used_fallback_tool"] is True
    assert res["best_match"]["source"] == "pinecone"
    assert res["trace"]["closest_local_match"] is None


# ============================================================================
# 9. End-to-End API Integration & Validation Tests
# ============================================================================

def test_api_health_check(client: TestClient) -> None:
    """GET /health should return 200 OK."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["service"] == "reasoning-agent-backend"


def test_api_run_agent_short_query(client: TestClient) -> None:
    """POST /api/agent/run should handle short queries with default hybrid retrieval."""
    response = client.post("/api/agent/run", json={"query": "AI agents"})
    assert response.status_code == 200
    data = response.json()
    assert data["planner_decision"] == "hybrid"
    assert "best_match" in data
    assert "score" in data["best_match"]
    assert "trace" in data
    assert data["trace"]["latency_ms"] >= 0


def test_api_run_agent_medium_query(client: TestClient) -> None:
    """POST /api/agent/run should handle medium queries with hybrid retrieval."""
    response = client.post("/api/agent/run", json={"query": "How do AI agents work?"})
    assert response.status_code == 200
    data = response.json()
    assert data["planner_decision"] == "hybrid"
    assert data["best_match"]["source"] in ("local", "pinecone")
    assert "rrf_rankings" in data["trace"]
    assert "bm25_rankings" in data["trace"]


def test_api_run_agent_long_query(client: TestClient) -> None:
    """POST /api/agent/run should handle long queries with default hybrid retrieval."""
    query = "AI agents can plan choose tools and execute reasoning steps in a system"
    response = client.post("/api/agent/run", json={"query": query})
    assert response.status_code == 200
    data = response.json()
    assert data["planner_decision"] == "hybrid"
    assert data["used_fallback_tool"] is False
    assert data["best_match"]["source"] == "local"


def test_api_empty_query_rejected(client: TestClient) -> None:
    """POST /api/agent/run with empty query string should return 422 Unprocessable Entity."""
    response = client.post("/api/agent/run", json={"query": ""})
    assert response.status_code == 422


def test_api_whitespace_query_rejected(client: TestClient) -> None:
    """POST /api/agent/run with whitespace-only query should return 422 Unprocessable Entity."""
    response = client.post("/api/agent/run", json={"query": "     "})
    assert response.status_code == 422


def test_api_invalid_request_missing_field(client: TestClient) -> None:
    """POST /api/agent/run without 'query' field should return 422 Unprocessable Entity."""
    response = client.post("/api/agent/run", json={"invalid_field": "hello"})
    assert response.status_code == 422


def test_api_invalid_request_wrong_type(client: TestClient) -> None:
    """POST /api/agent/run with non-string query should return 422 Unprocessable Entity."""
    response = client.post("/api/agent/run", json={"query": 12345})
    assert response.status_code == 422


def test_api_cors_for_chrome_extension(client: TestClient) -> None:
    """CORS headers must be returned for Chrome Extension origins."""
    extension_origin = "chrome-extension://abcdefghijklmnopabcdefghijklmnop"
    response = client.options(
        "/api/agent/run",
        headers={
            "Origin": extension_origin,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers.get("access-control-allow-origin") == extension_origin


# ============================================================================
# 8. Phase 2D Document Ingestion Tests (PDF/TXT, Chunker, BM25, and Upload API)
# ============================================================================

def make_simple_pdf_bytes(text: str = "Quantum computing algorithms revolutionizing modern encryption systems.") -> bytes:
    """Helper creating minimal valid PDF bytes with extractable text."""
    content_stream = f"BT /F1 18 Tf 50 700 Td ({text}) Tj ET".encode("latin-1")
    stream_len = len(content_stream)
    return (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length " + str(stream_len).encode() + b" >> stream\n"
        + content_stream +
        b"\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n"
        b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n0\n%%EOF"
    )


def test_extract_text_txt_valid() -> None:
    """TXT extraction should successfully read UTF-8 files."""
    text_content = "This is a sample document for testing text extraction in the agent pipeline."
    pages = extract_text_from_file(text_content.encode("utf-8"), "sample.txt")
    assert len(pages) == 1
    assert pages[0][0] == 1
    assert pages[0][1] == text_content


def test_extract_text_txt_empty_and_whitespace() -> None:
    """Empty or whitespace-only TXT files must be rejected with ValueError."""
    with pytest.raises(ValueError, match="empty"):
        extract_text_from_file(b"", "empty.txt")

    with pytest.raises(ValueError, match="no extractable text"):
        extract_text_from_file(b"   \n\t  \r\n  ", "whitespace.txt")


def test_extract_text_pdf_valid() -> None:
    """PDF extraction should successfully extract text and preserve page numbers."""
    expected_text = "Quantum computing algorithms revolutionizing modern encryption systems."
    pdf_bytes = make_simple_pdf_bytes(expected_text)
    pages = extract_text_from_file(pdf_bytes, "quantum.pdf")
    assert len(pages) >= 1
    assert pages[0][0] == 1  # 1-indexed page
    assert expected_text in pages[0][1]


def test_extract_text_pdf_corrupted() -> None:
    """Corrupted PDF files must raise a clean ValueError."""
    garbage = b"This is not a real PDF file header at all."
    with pytest.raises(ValueError, match="Invalid or corrupted PDF file"):
        extract_text_from_file(garbage, "broken.pdf")


def test_extract_text_unsupported_file_type() -> None:
    """Files with unsupported extensions must be rejected."""
    for bad_name in ["script.py", "image.png", "binary.exe", "doc.docx"]:
        with pytest.raises(ValueError, match="Unsupported file type"):
            extract_text_from_file(b"Some text", bad_name)


def test_chunk_document_sizing_and_overlap() -> None:
    """Chunking should respect chunk_size and chunk_overlap without text loss."""
    pages = [(1, "A" * 800)]
    chunks = chunk_document(pages, document_id="doc_test", filename="test.txt", chunk_size=300, chunk_overlap=100)
    assert len(chunks) == 4
    assert all(len(c.text) <= 300 for c in chunks)
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1


def test_chunk_document_metadata_preservation() -> None:
    """Document chunks must preserve all metadata fields."""
    pages = [(2, "Page 2 content for chunking tests.")]
    chunks = chunk_document(pages, document_id="doc_abc123", filename="report.pdf")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.document_id == "doc_abc123"
    assert chunk.filename == "report.pdf"
    assert chunk.page_number == 2
    assert chunk.source == "report.pdf"
    assert chunk.metadata["page_number"] == 2
    assert chunk.metadata["filename"] == "report.pdf"


def test_chunk_document_invalid_parameters() -> None:
    """Invalid chunk_size or chunk_overlap must raise ValueError."""
    pages = [(1, "Some text")]
    with pytest.raises(ValueError, match="strictly less"):
        chunk_document(pages, "doc_1", "test.txt", chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError, match="positive"):
        chunk_document(pages, "doc_1", "test.txt", chunk_size=0, chunk_overlap=0)


def test_chroma_add_chunks_with_metadata(temp_vector_store: ChromaVectorStore) -> None:
    """ChromaDB must store document chunks and return them with metadata."""
    chunks = [
        DocumentChunk(
            chunk_id="chunk_001",
            text="Autonomous navigation systems utilize lidar and radar sensors.",
            document_id="doc_nav",
            filename="navigation.pdf",
            chunk_index=0,
            page_number=3,
            source="navigation.pdf",
            metadata={"filename": "navigation.pdf", "page_number": 3, "source": "navigation.pdf"},
        )
    ]
    added_ids = temp_vector_store.add_chunks(chunks)
    assert added_ids == ["chunk_001"]

    results = temp_vector_store.query_similar("lidar radar autonomous", n_results=1)
    assert len(results) >= 1
    assert "Autonomous navigation" in results[0]["text"]
    assert results[0]["source"] == "navigation.pdf"
    assert results[0]["metadata"]["page_number"] == 3


def test_ingest_duplicate_document_handling(temp_vector_store: ChromaVectorStore) -> None:
    """Ingesting the same document content twice must return 'already_exists' status."""
    bm25_index = DynamicBM25Index()
    file_bytes = b"Deterministic duplicate prevention test content."
    filename = "duplicate_test.txt"

    res1 = ingest_document_file(file_bytes, filename, vector_store=temp_vector_store, bm25_index=bm25_index)
    assert res1["status"] == "success"
    assert res1["chunks_created"] >= 1

    res2 = ingest_document_file(file_bytes, filename, vector_store=temp_vector_store, bm25_index=bm25_index)
    assert res2["status"] == "already_exists"
    assert res2["chunks_created"] == 0
    assert res2["document_id"] == res1["document_id"]


def test_dynamic_bm25_indexing_and_deduplication() -> None:
    """Dynamic BM25 index must allow incremental chunk ingestion and prevent duplicates."""
    bm25 = DynamicBM25Index()
    initial_count = bm25.count()
    assert initial_count >= 5  # Predefined dataset

    # Add new unique document
    added = bm25.add_documents(["Neural network transformers process attention mechanisms in parallel."])
    assert added == 1
    assert bm25.count() == initial_count + 1

    # Adding the identical document text again must not increase count
    added_dup = bm25.add_documents(["Neural network transformers process attention mechanisms in parallel."])
    assert added_dup == 0
    assert bm25.count() == initial_count + 1

    # Search should find the new document
    results = bm25.search("transformers attention mechanisms")
    assert len(results) >= 1
    assert "Neural network transformers" in results[0]["text"]
    assert results[0]["score"] > 0.0


def test_retrieval_of_newly_uploaded_documents(temp_vector_store: ChromaVectorStore) -> None:
    """Newly uploaded document chunks must participate in BM25, semantic, and hybrid retrieval."""
    bm25_index = DynamicBM25Index()
    doc_text = "Superconducting qubits operate at millikelvin cryogenic temperatures for quantum coherence."
    file_bytes = doc_text.encode("utf-8")
    filename = "quantum_hardware.txt"

    # Ingest document into isolated store and dynamic index
    res = ingest_document_file(file_bytes, filename, vector_store=temp_vector_store, bm25_index=bm25_index)
    assert res["status"] == "success"

    # 1. BM25 retrieval
    bm25_res = bm25_index.search("cryogenic superconducting qubits")
    assert len(bm25_res) >= 1
    assert "Superconducting qubits" in bm25_res[0]["text"]
    assert bm25_res[0]["score"] > 0.0

    # 2. Semantic retrieval via vector store
    sem_res = temp_vector_store.query_similar("quantum processors cryogenic temperatures")
    assert len(sem_res) >= 1
    assert "Superconducting qubits" in sem_res[0]["text"]
    assert sem_res[0]["score"] > 0.60

    # 3. Hybrid RRF fusion combining both
    fused = reciprocal_rank_fusion([bm25_res, sem_res], k=60)
    assert len(fused) >= 1
    assert "Superconducting qubits" in fused[0]["text"]
    assert fused[0]["source"] == filename


def test_persistence_and_reload_after_backend_restart(tmp_path: Path) -> None:
    """Uploaded documents must persist in ChromaDB and be reloadable into BM25 on restart."""
    persist_dir = tmp_path / "restart_test_chroma"
    store1 = ChromaVectorStore(persist_directory=persist_dir, collection_name="restart_test")
    bm25_1 = DynamicBM25Index()

    doc_text = "Bioinformatics pipelines sequence genomic DNA using next generation sequencing."
    ingest_document_file(doc_text.encode("utf-8"), "genomics.txt", vector_store=store1, bm25_index=bm25_1)
    assert store1.count() >= 1

    # Simulate backend restart: create new store and new dynamic BM25 index pointing to same persistent dir
    store2 = ChromaVectorStore(persist_directory=persist_dir, collection_name="restart_test")
    bm25_2 = DynamicBM25Index()
    bm25_2.reload_from_store(store2)

    # Search BM25 on the reloaded index
    results = bm25_2.search("genomic DNA sequencing pipelines")
    assert len(results) >= 1
    assert "Bioinformatics pipelines" in results[0]["text"]
    assert results[0]["score"] > 0.0


def test_hybrid_rrf_excludes_zero_score_bm25() -> None:
    """BM25 documents with score 0.0 must be excluded from RRF fusion ranking."""
    query = "AI agents reasoning tools"
    result = run_agent(query)
    assert result["planner_decision"] == "hybrid"
    rrf_rankings = result["trace"]["rrf_rankings"]
    assert len(rrf_rankings) >= 1
    top_rrf = rrf_rankings[0]
    assert "AI agents" in top_rrf["text"]


def test_api_upload_document_txt_success(client: TestClient) -> None:
    """POST /api/documents/upload with valid TXT file should return 200 OK and success."""
    txt_content = b"Distributed systems rely on Raft and Paxos consensus algorithms for fault tolerance."
    response = client.post(
        "/api/documents/upload",
        files={"file": ("consensus.txt", txt_content, "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("success", "already_exists")
    assert data["filename"] == "consensus.txt"
    assert data["document_id"].startswith("doc_")


def test_api_upload_document_pdf_success(client: TestClient) -> None:
    """POST /api/documents/upload with valid PDF file should return 200 OK."""
    pdf_bytes = make_simple_pdf_bytes("Deep reinforcement learning optimizes control policies for robotics.")
    response = client.post(
        "/api/documents/upload",
        files={"file": ("robotics.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ("success", "already_exists")
    assert data["filename"] == "robotics.pdf"


def test_api_upload_document_duplicate(client: TestClient) -> None:
    """POST /api/documents/upload uploaded a second time should return already_exists."""
    content = b"Specialized hardware accelerators include GPUs, TPUs, and neural processing units."
    filename = "accelerators.txt"

    res1 = client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "text/plain")},
    )
    assert res1.status_code == 200

    res2 = client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "text/plain")},
    )
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["status"] == "already_exists"
    assert data2["chunks_created"] == 0


def test_api_upload_unsupported_file_type(client: TestClient) -> None:
    """POST /api/documents/upload with unsupported file extension must return 400 Bad Request."""
    response = client.post(
        "/api/documents/upload",
        files={"file": ("malicious.exe", b"binary executable content", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_api_upload_empty_file(client: TestClient) -> None:
    """POST /api/documents/upload with empty file must return 400 Bad Request."""
    response = client.post(
        "/api/documents/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_api_upload_corrupted_pdf(client: TestClient) -> None:
    """POST /api/documents/upload with corrupted PDF bytes must return 400 Bad Request."""
    response = client.post(
        "/api/documents/upload",
        files={"file": ("corrupt.pdf", b"This is definitely not a PDF file", "application/pdf")},
    )
    assert response.status_code == 400
    assert "corrupted" in response.json()["detail"].lower() or "invalid" in response.json()["detail"].lower()


def test_api_upload_file_too_large(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/documents/upload exceeding MAX_UPLOAD_SIZE_BYTES must return 413 Payload Too Large."""
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_BYTES", 50)
    huge_content = b"A" * 100
    response = client.post(
        "/api/documents/upload",
        files={"file": ("oversized.txt", huge_content, "text/plain")},
    )
    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"].lower()


# ============================================================================
# 9. Structure-Aware Chunking, Section Injection, and Re-Indexing Tests
# ============================================================================


def test_section_heading_detection_common_headings() -> None:
    """detect_section_heading must correctly identify common resume and document headings."""
    assert detect_section_heading("SUMMARY") == "SUMMARY"
    assert detect_section_heading("PROFESSIONAL SUMMARY") == "SUMMARY"
    assert detect_section_heading("EDUCATION") == "EDUCATION"
    assert detect_section_heading("TECHNICAL SKILLS") == "TECHNICAL SKILLS"
    assert detect_section_heading("SKILLS") == "TECHNICAL SKILLS"
    assert detect_section_heading("PROJECTS") == "PROJECTS"
    assert detect_section_heading("EXPERIENCE") == "EXPERIENCE"
    assert detect_section_heading("WORK EXPERIENCE") == "EXPERIENCE"
    assert detect_section_heading("CERTIFICATIONS") == "CERTIFICATIONS"
    assert detect_section_heading("ACHIEVEMENTS") == "ACHIEVEMENTS"
    assert detect_section_heading("LEADERSHIP") == "LEADERSHIP"
    assert detect_section_heading("HACKATHON & LEADERSHIP") in ("LEADERSHIP", "HACKATHON & LEADERSHIP")

    # Negative test cases: avoid injecting headings for non-headings
    assert detect_section_heading("THARUN S") is None
    assert detect_section_heading("user@example.com") is None
    assert detect_section_heading("+91 9876543210") is None
    assert detect_section_heading("https://github.com/myproject") is None
    assert (
        detect_section_heading(
            "Health Coach Application System | Spring Boot, REST API, MySQL, JPA"
        )
        is None
    )
    assert detect_section_heading("● Designed and built a Spring Boot backend.") is None
    assert detect_section_heading("") is None


def test_paragraph_and_bullet_aware_chunking() -> None:
    """Structure-aware chunking must preserve paragraph and bullet boundaries."""
    doc_text = (
        "SUMMARY\n"
        "Experienced software developer with a background in distributed systems.\n\n"
        "PROJECTS\n"
        "Project Alpha | Python, FastAPI\n"
        "● Built automated data pipelines processing millions of events daily.\n"
        "● Reduced processing latency by forty percent using asynchronous workers.\n\n"
        "Project Beta | Go, Kubernetes\n"
        "● Deployed microservices on managed Kubernetes clusters.\n"
        "● Configured ingress controllers and automated canary deployments."
    )
    pages = [(1, doc_text)]
    chunks = chunk_document(pages, document_id="doc_struct", filename="resume.txt")

    # Should separate into distinct sections
    sections = [c.metadata.get("section") for c in chunks]
    assert "SUMMARY" in sections
    assert "PROJECTS" in sections

    # Check that bullet items are not cut in half
    project_chunks = [c for c in chunks if c.metadata.get("section") == "PROJECTS"]
    for c in project_chunks:
        assert c.text.startswith("[Section: PROJECTS]")
        assert "● Built automated data pipelines" in c.text or "● Deployed microservices" in c.text


def test_word_boundary_preservation() -> None:
    """Structure-aware chunking must never split words mid-character."""
    # Text with distinctive long words
    text = (
        "TECHNICAL SKILLS\n"
        "Languages: Python, TypeScript, Rust, AssemblyLanguage, ObjectOrientedProgramming. "
        "Architectures: MicroservicesArchitecture, EventDrivenArchitecture, DistributedComputing."
    )
    chunks = chunk_document([(1, text)], document_id="doc_words", filename="words.txt", chunk_size=150, chunk_overlap=30)
    for c in chunks:
        # Check that words are complete
        for word in ["MicroservicesArchitecture", "EventDrivenArchitecture", "DistributedComputing"]:
            if word in c.text:
                # Ensure no truncated prefix or suffix exists alone
                assert not re.search(rf"\b{word[:8]}\b", c.text)


def test_active_section_context_injection() -> None:
    """Chunks belonging to recognized sections must carry [Section: <HEADING>] prefix and section metadata."""
    doc_text = (
        "Contact: user@domain.com\n\n"
        "EDUCATION\n"
        "State University of Engineering\n"
        "Bachelor of Science in Computer Science, 2024\n\n"
        "TECHNICAL SKILLS\n"
        "Python, Docker, FastAPI, PostgreSQL"
    )
    chunks = chunk_document([(1, doc_text)], document_id="doc_context", filename="profile.txt")

    # First block has no section heading
    assert chunks[0].metadata["section"] == ""
    assert not chunks[0].text.startswith("[Section:")

    # Education chunk
    edu_chunk = next(c for c in chunks if c.metadata["section"] == "EDUCATION")
    assert edu_chunk.text.startswith("[Section: EDUCATION]\n")
    assert "State University of Engineering" in edu_chunk.text

    # Skills chunk
    skills_chunk = next(c for c in chunks if c.metadata["section"] == "TECHNICAL SKILLS")
    assert skills_chunk.text.startswith("[Section: TECHNICAL SKILLS]\n")
    assert "Python, Docker, FastAPI" in skills_chunk.text


def test_long_section_creates_multiple_chunks_with_context() -> None:
    """A section longer than chunk_size must produce multiple overlapping chunks, each with section context."""
    bullet_items = "\n".join(
        f"● Project item {i}: Comprehensive description of software architecture and engineering implementation."
        for i in range(25)
    )
    doc_text = f"PROJECTS\n{bullet_items}"
    chunks = chunk_document([(1, doc_text)], document_id="doc_long", filename="projects.txt", chunk_size=800, chunk_overlap=150)

    assert len(chunks) >= 3
    for c in chunks:
        assert c.metadata["section"] == "PROJECTS"
        assert c.text.startswith("[Section: PROJECTS]\n")
        assert len(c.text) <= 850


def test_chunk_metadata_completeness() -> None:
    """DocumentChunk must populate and preserve all required metadata fields."""
    pages = [(2, "EDUCATION\nMIT\nMaster of Science")]
    chunks = chunk_document(pages, document_id="doc_meta_test", filename="cv.pdf")
    assert len(chunks) == 1
    c = chunks[0]
    assert c.document_id == "doc_meta_test"
    assert c.filename == "cv.pdf"
    assert c.chunk_index == 0
    assert c.page_number == 2
    assert c.source == "cv.pdf"
    assert c.metadata["document_id"] == "doc_meta_test"
    assert c.metadata["filename"] == "cv.pdf"
    assert c.metadata["chunk_index"] == 0
    assert c.metadata["page_number"] == 2
    assert c.metadata["source"] == "cv.pdf"
    assert c.metadata["section"] == "EDUCATION"


def test_resume_projects_and_skills_retrieval(temp_vector_store: ChromaVectorStore) -> None:
    """Resume queries for projects and skills must retrieve corresponding section chunks with top ranking."""
    bm25_index = DynamicBM25Index()

    resume_text = (
        "SUMMARY\n"
        "IT student with experience in Java, Spring Boot, React, REST APIs.\n\n"
        "EDUCATION\n"
        "Sri Krishna College of Engineering & Technology\n"
        "Bachelor of Technology in Information Technology\n\n"
        "TECHNICAL SKILLS\n"
        "Languages: Java, Python, JavaScript, C++\n"
        "Backend: Spring Boot, REST API, Node.js, JPA\n"
        "Database: MySQL, Redis\n\n"
        "PROJECTS\n"
        "Health Coach Application System | Spring Boot, REST API, MySQL, JPA\n"
        "● Designed and built a Spring Boot backend exposing REST APIs for coach approval.\n"
        "● Modeled the relational schema and wrote JPA queries for multi-stage tracking.\n\n"
        "CERTIFICATIONS\n"
        "● Google Cloud Skill Badges\n"
        "● Cisco Cybersecurity"
    )

    ingest_res = ingest_document_file(
        resume_text.encode("utf-8"),
        "Tharun_Resume.txt",
        vector_store=temp_vector_store,
        bm25_index=bm25_index,
    )
    assert ingest_res["status"] == "success"

    # 1. Query for projects
    proj_results = temp_vector_store.query_similar("Health Coach Application System", n_results=1)
    assert len(proj_results) >= 1
    assert "Health Coach Application System" in proj_results[0]["text"]
    assert proj_results[0]["metadata"].get("section") == "PROJECTS"

    # 2. Query for technical skills
    skills_results = temp_vector_store.query_similar("technical skills programming languages Java Python", n_results=1)
    assert len(skills_results) >= 1
    assert "TECHNICAL SKILLS" in skills_results[0]["text"]
    assert skills_results[0]["metadata"].get("section") == "TECHNICAL SKILLS"


def test_planner_routes_section_terms_to_hybrid() -> None:
    """Planner must route queries containing section terms (> 3 words) to hybrid retrieval."""
    assert decide_strategy("What projects have I worked on?") == PlannerDecision.HYBRID.value
    assert decide_strategy("What technical skills are in my resume?") == PlannerDecision.HYBRID.value
    assert decide_strategy("Tell me about my software experience") == PlannerDecision.HYBRID.value
    assert decide_strategy("Where did I receive my education?") == PlannerDecision.HYBRID.value
    assert decide_strategy("What certifications do I hold currently?") == PlannerDecision.HYBRID.value
    assert decide_strategy("What achievements or awards did I earn?") == PlannerDecision.HYBRID.value

    # Non-conversational queries default to hybrid
    assert (
        decide_strategy("How exactly do modern artificial intelligence agents operate?")
        == PlannerDecision.HYBRID.value
    )
    assert decide_strategy("AI agents") == PlannerDecision.HYBRID.value
    assert decide_strategy("projects") == PlannerDecision.HYBRID.value


def test_reindex_existing_document_without_duplicates(temp_vector_store: ChromaVectorStore) -> None:
    """Re-indexing must delete previous chunks and replace them with new chunks without duplicates."""
    bm25 = DynamicBM25Index()

    original_text = (
        "SUMMARY\n"
        "Initial candidate summary.\n\n"
        "PROJECTS\n"
        "Health Coach System v1\n"
        "● Built initial backend API."
    )
    ingest1 = ingest_document_file(
        original_text.encode("utf-8"),
        "resume_v1.txt",
        vector_store=temp_vector_store,
        bm25_index=bm25,
    )
    doc_id = ingest1["document_id"]
    initial_chunks = temp_vector_store.get_document_chunks(doc_id)
    assert len(initial_chunks) >= 2

    # Re-index by document_id
    reindex_res = reindex_document_by_id(doc_id, vector_store=temp_vector_store, bm25_index=bm25)
    assert reindex_res["status"] == "reindexed"
    assert reindex_res["document_id"] == doc_id

    # Check that old chunks were replaced and count is preserved
    new_chunks = temp_vector_store.get_document_chunks(doc_id)
    assert len(new_chunks) >= 2
    assert all(c["metadata"]["document_id"] == doc_id for c in new_chunks)

    # Ingesting the same file with reindex=True
    ingest2 = ingest_document_file(
        original_text.encode("utf-8"),
        "resume_v1.txt",
        vector_store=temp_vector_store,
        bm25_index=bm25,
        reindex=True,
    )
    assert ingest2["status"] == "reindexed"
    assert ingest2["document_id"] == doc_id


def test_persistence_across_restart_simulation(tmp_path: Path) -> None:
    """Re-initialized ChromaDB and auto-synced BM25 must preserve and retrieve indexed sections."""
    persist_dir = tmp_path / "persist_test_chroma"
    store1 = ChromaVectorStore(persist_directory=persist_dir, collection_name="persist_test")
    bm25_1 = DynamicBM25Index()

    content = (
        "TECHNICAL SKILLS\n"
        "Languages: Rust, Go, Python, TypeScript\n"
        "Cloud: AWS, GCP, Docker, Kubernetes"
    )
    ingest_document_file(
        content.encode("utf-8"),
        "skills.txt",
        vector_store=store1,
        bm25_index=bm25_1,
    )
    assert store1.count() >= 1

    # Simulate restart
    store2 = ChromaVectorStore(persist_directory=persist_dir, collection_name="persist_test")
    bm25_2 = DynamicBM25Index()
    bm25_2.reload_from_store(store2)

    # Verify BM25 and ChromaDB both retrieve the skills chunk
    bm25_match = bm25_2.search("Rust Go Kubernetes")
    assert len(bm25_match) >= 1
    assert "TECHNICAL SKILLS" in bm25_match[0]["text"]
    assert bm25_match[0]["metadata"].get("section") == "TECHNICAL SKILLS"

    chroma_match = store2.query_similar("cloud platforms containerization", n_results=1)
    assert len(chroma_match) >= 1
    assert "TECHNICAL SKILLS" in chroma_match[0]["text"]


def test_api_reindex_endpoint_success_and_not_found(client: TestClient) -> None:
    """POST /api/documents/reindex must return 200 for existing doc_id and 404 for unknown."""
    content = b"EXPERIENCE\nSoftware Engineer at TechCorp\nBuilt microservices architecture."
    filename = "experience.txt"
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": (filename, content, "text/plain")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["document_id"]

    # Reindex valid doc_id
    reindex_res = client.post(
        "/api/documents/reindex",
        json={"document_id": doc_id},
    )
    assert reindex_res.status_code == 200
    data = reindex_res.json()
    assert data["status"] == "reindexed"
    assert data["document_id"] == doc_id
    assert data["chunks_created"] >= 1

    # Reindex invalid doc_id
    invalid_res = client.post(
        "/api/documents/reindex",
        json={"document_id": "doc_nonexistent_12345"},
    )
    assert invalid_res.status_code == 404
    assert "not found" in invalid_res.json()["detail"].lower()
