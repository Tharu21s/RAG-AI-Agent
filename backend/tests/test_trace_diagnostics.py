"""Regression tests for Phase 3C - Batch A: Keyword/BM25 trace mapping and RRF diagnostics."""

from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_agent
from app.main import app
from app.models.schemas import AgentRunResponse


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


def test_hybrid_does_not_duplicate_bm25_into_keyword_scores() -> None:
    """In hybrid mode, keyword search does not run; keyword_top_k_scores must be empty."""
    res = run_agent("What projects have I worked on?")
    assert res["planner_decision"] == "hybrid"

    trace = res["trace"]
    # Keyword search was not executed -> must be empty, NOT a copy of bm25_top_k_scores
    assert trace["keyword_top_k_scores"] == []
    assert len(trace["bm25_top_k_scores"]) > 0
    assert trace["keyword_top_k_scores"] != trace["bm25_top_k_scores"]


def test_bm25_scores_reported_accurately() -> None:
    """BM25 scores in trace.bm25_top_k_scores must match bm25_rankings in descending order."""
    res = run_agent("How do AI agents work?")
    assert res["planner_decision"] == "hybrid"

    trace = res["trace"]
    bm25_scores = trace["bm25_top_k_scores"]
    bm25_rankings = trace["bm25_rankings"]

    assert len(bm25_scores) > 0
    assert len(bm25_scores) == len(bm25_rankings)
    assert bm25_scores == [item["score"] for item in bm25_rankings]
    assert bm25_scores == sorted(bm25_scores, reverse=True)


def test_rrf_rankings_and_scores_strictly_descending() -> None:
    """Mathematical RRF rankings and rrf_top_k_scores must always be sorted descending."""
    # Even when section-aware prioritization reorders candidates (e.g. PROJECTS vs SUMMARY),
    # trace.rrf_rankings and trace.rrf_top_k_scores must remain strictly sorted by rrf_score descending.
    res = run_agent("What projects have I worked on?")
    assert res["planner_decision"] == "hybrid"

    trace = res["trace"]
    rrf_rankings = trace["rrf_rankings"]
    rrf_scores = trace["rrf_top_k_scores"]

    assert len(rrf_rankings) > 0
    assert len(rrf_scores) == len(rrf_rankings)

    extracted_scores = [item["rrf_score"] for item in rrf_rankings]
    assert extracted_scores == rrf_scores
    assert extracted_scores == sorted(extracted_scores, reverse=True)

    # Ranks must be sequential 1..N
    assert [item["rank"] for item in rrf_rankings] == list(range(1, len(rrf_rankings) + 1))


def test_section_prioritization_represented_separately_from_rrf() -> None:
    """Section-aware prioritization must appear in prioritized_rankings without mutating rrf_rankings."""
    mock_bm25 = [
        {
            "text": "[Section: SUMMARY]\nSoftware engineer overview.",
            "score": 2.5,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "SUMMARY", "chunk_index": 0},
        },
        {
            "text": "[Section: PROJECTS]\nProject B continuation details.",
            "score": 1.8,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS", "chunk_index": 5},
        },
        {
            "text": "[Section: PROJECTS]\nProject A architecture and stack.",
            "score": 1.2,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS", "chunk_index": 4},
        },
    ]
    mock_semantic = [
        {
            "text": "[Section: SUMMARY]\nSoftware engineer overview.",
            "score": 0.72,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "SUMMARY", "chunk_index": 0},
        },
        {
            "text": "[Section: PROJECTS]\nProject B continuation details.",
            "score": 0.65,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS", "chunk_index": 5},
        },
        {
            "text": "[Section: PROJECTS]\nProject A architecture and stack.",
            "score": 0.58,
            "source": "resume.pdf",
            "metadata": {"filename": "resume.pdf", "section": "PROJECTS", "chunk_index": 4},
        },
    ]

    with patch("app.agents.orchestrator.bm25_search", return_value=mock_bm25), \
         patch("app.agents.orchestrator.semantic_search", return_value=mock_semantic):
        res = run_agent("What projects have I worked on?")

    trace = res["trace"]
    rrf_rankings = trace["rrf_rankings"]
    prioritized_rankings = trace["prioritized_rankings"]

    # 1. Mathematical RRF ranking must keep SUMMARY at rank 1 (highest RRF score)
    assert rrf_rankings[0]["metadata"]["section"] == "SUMMARY"
    assert rrf_rankings[0]["rank"] == 1
    assert rrf_rankings[1]["metadata"]["chunk_index"] == 5
    assert rrf_rankings[2]["metadata"]["chunk_index"] == 4
    assert trace["rrf_top_k_scores"] == sorted(trace["rrf_top_k_scores"], reverse=True)

    # 2. Prioritized ranking must elevate PROJECTS chunks while preserving their RRF relevance order (chunk 5 then chunk 4), then SUMMARY
    assert prioritized_rankings[0]["metadata"]["section"] == "PROJECTS"
    assert prioritized_rankings[0]["metadata"]["chunk_index"] == 5
    assert prioritized_rankings[0]["rank"] == 1
    assert prioritized_rankings[0]["original_rrf_rank"] == 2

    assert prioritized_rankings[1]["metadata"]["section"] == "PROJECTS"
    assert prioritized_rankings[1]["metadata"]["chunk_index"] == 4
    assert prioritized_rankings[1]["rank"] == 2
    assert prioritized_rankings[1]["original_rrf_rank"] == 3

    assert prioritized_rankings[2]["metadata"]["section"] == "SUMMARY"
    assert prioritized_rankings[2]["rank"] == 3
    assert prioritized_rankings[2]["original_rrf_rank"] == 1

    # 3. Best match must reflect the highest-relevance prioritized candidate (Project B, chunk 5)
    assert "Project B" in res["best_match"]["text"]


def test_keyword_only_trace_behavior() -> None:
    """Short queries (<= 3 words) run keyword_search only; bm25/semantic/rrf scores must be empty."""
    res = run_agent("AI agents")
    assert res["planner_decision"] == "keyword_search"

    trace = res["trace"]
    assert len(trace["keyword_top_k_scores"]) > 0
    assert trace["keyword_top_k_scores"][0] >= 1.0
    assert trace["bm25_top_k_scores"] == []
    assert trace["semantic_top_k_scores"] == []
    assert trace["rrf_top_k_scores"] == []
    assert trace["rrf_rankings"] == []
    assert len(trace["prioritized_rankings"]) > 0


def test_semantic_only_trace_behavior() -> None:
    """Long queries (> 5 words, no section terms) run semantic_search only."""
    res = run_agent("How do modern artificial intelligence agents plan complex reasoning steps?")
    assert res["planner_decision"] == "semantic_search"

    trace = res["trace"]
    assert len(trace["semantic_top_k_scores"]) > 0
    assert trace["keyword_top_k_scores"] == []
    assert trace["bm25_top_k_scores"] == []
    assert trace["rrf_top_k_scores"] == []
    assert trace["rrf_rankings"] == []
    assert len(trace["prioritized_rankings"]) > 0


def test_api_agent_run_trace_contract_with_prioritized_rankings(client: TestClient) -> None:
    """POST /api/agent/run returns valid AgentRunResponse with accurate trace fields."""
    response = client.post(
        "/api/agent/run",
        json={"query": "What projects have I worked on?"},
    )
    assert response.status_code == 200
    data = response.json()

    validated = AgentRunResponse(**data)
    assert validated.planner_decision == "hybrid"
    assert validated.trace.keyword_top_k_scores == []
    assert len(validated.trace.bm25_top_k_scores) > 0
    assert validated.trace.rrf_top_k_scores == sorted(validated.trace.rrf_top_k_scores, reverse=True)
    assert len(validated.trace.prioritized_rankings) > 0
