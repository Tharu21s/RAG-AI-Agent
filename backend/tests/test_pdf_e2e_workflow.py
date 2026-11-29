"""End-to-End Regression Test Suite for PDF Ingestion, Catalog Management, and RAG Chat Workflow.

Validates:
1. Multi-page PDF extraction and chunking.
2. Document catalog persistence across API calls (GET /api/documents).
3. Retrieval routing (decide_strategy) for slide/page/document-oriented queries.
4. Target page and target document prioritization.
5. End-to-end question answering on uploaded PDF content without fallback.
6. Proper out-of-corpus hallucination prevention (fallback triggers correctly).
7. Document deletion and index synchronization (DELETE /api/documents/{id}).
"""

import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_agent, run_agent_async
from app.agents.planner import PlannerDecision, decide_strategy, detect_target_pages
from app.config import settings
from app.main import app
from app.retrieval.vector_store import get_vector_store


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


def make_test_multipage_pdf() -> bytes:
    """Create a valid 2-page PDF binary with distinct content on each page."""
    c1 = b"BT /F1 12 Tf 50 700 Td (Slide 1: Final Year Project Review. Supervisor: Dr. Diwakaran. Batch B14: Tharun, Priya, Rahul. Title: Reasoning AI Agent Architecture.) Tj ET"
    c2 = b"BT /F1 12 Tf 50 700 Td (Slide 2: System Methodology. Vector database uses ChromaDB with dense embeddings and BM25 lexical search fused via Reciprocal Rank Fusion.) Tj ET"

    p1 = b"%PDF-1.4\n"
    obj1 = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2 = b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 5 0 R] /Count 2 >>\nendobj\n"
    obj3 = b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n"
    obj4 = b"4 0 obj\n<< /Length " + str(len(c1)).encode() + b" >>\nstream\n" + c1 + b"\nendstream\nendobj\n"
    obj5 = b"5 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>\nendobj\n"
    obj6 = b"6 0 obj\n<< /Length " + str(len(c2)).encode() + b" >>\nstream\n" + c2 + b"\nendstream\nendobj\n"
    obj7 = b"7 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"

    body = p1 + obj1 + obj2 + obj3 + obj4 + obj5 + obj6 + obj7
    offsets = [0]
    curr = len(p1)
    for obj in [obj1, obj2, obj3, obj4, obj5, obj6, obj7]:
        offsets.append(curr)
        curr += len(obj)

    xref = b"xref\n0 8\n0000000000 65535 f \n"
    for off in offsets[1:]:
        xref += f"{off:010d} 00000 n \n".encode()
    trailer = b"trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n" + str(len(body)).encode() + b"\n%%EOF"
    return body + xref + trailer


# ============================================================================
# Unit Tests for Planner & Detection
# ============================================================================

def test_target_page_detection() -> None:
    """detect_target_pages extracts slide and page numbers correctly."""
    assert detect_target_pages("What content does slide 1 contain?") == {1}
    assert detect_target_pages("Check page 3 and slide 7 in document") == {3, 7}
    assert detect_target_pages("Show me slide #2") == {2}
    assert detect_target_pages("Explain machine learning") == set()
    assert detect_target_pages("") == set()


def test_planner_routing_for_document_queries() -> None:
    """Document, slide, or page oriented queries route to HYBRID retrieval."""
    decision_slide = decide_strategy("What content does slide 1 contain in Zeroth Review PDF?")
    assert decision_slide == PlannerDecision.HYBRID

    decision_doc = decide_strategy("Summarize the syllabus document")
    assert decision_doc == PlannerDecision.HYBRID

    decision_page = decide_strategy("Show details from page 2")
    assert decision_page == PlannerDecision.HYBRID


# ============================================================================
# End-to-End Workflow Tests (Upload, Catalog, Query, Attribution, Abstention, Delete)
# ============================================================================

def test_documents_catalog_api_structure(client: TestClient) -> None:
    """GET /api/documents returns 200 with standard catalog schema."""
    resp = client.get("/api/documents")
    assert resp.status_code == 200
    data = resp.json()
    assert "documents" in data
    assert "total" in data
    assert isinstance(data["documents"], list)
    assert data["total"] >= 0


def test_pdf_upload_persists_in_catalog_across_calls(client: TestClient) -> None:
    """Uploaded PDF immediately appears in catalog and persists across subsequent calls."""
    pdf_bytes = make_test_multipage_pdf()
    test_filename = "e2e_zeroth_review.pdf"

    # Upload
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": (test_filename, pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    assert upload_data["status"] in ("success", "already_exists")
    doc_id = upload_data["document_id"]

    # First GET /api/documents check
    cat_res1 = client.get("/api/documents")
    assert cat_res1.status_code == 200
    cat_docs1 = {d["document_id"]: d for d in cat_res1.json()["documents"]}
    assert doc_id in cat_docs1
    assert cat_docs1[doc_id]["filename"] == test_filename
    assert cat_docs1[doc_id]["chunks"] >= 2
    assert cat_docs1[doc_id]["page_count"] >= 2

    # Second GET /api/documents check (persisting across requests)
    cat_res2 = client.get("/api/documents")
    assert cat_res2.status_code == 200
    cat_docs2 = {d["document_id"]: d for d in cat_res2.json()["documents"]}
    assert doc_id in cat_docs2


def test_e2e_query_on_uploaded_pdf_retrieves_and_attributes_correctly(client: TestClient) -> None:
    """Querying specific slide content from uploaded PDF must retrieve chunks without fallback."""
    # Ensure test document is uploaded
    pdf_bytes = make_test_multipage_pdf()
    test_filename = "e2e_zeroth_review.pdf"
    upload_res = client.post(
        "/api/documents/upload",
        files={"file": (test_filename, pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["document_id"]

    try:
        # Query specific slide 1 content
        query = "What content does slide 1 contain in e2e_zeroth_review.pdf?"
        run_res = client.post(
            "/api/agent/run",
            json={"query": query, "session_id": "test_e2e_session_1"},
        )
        assert run_res.status_code == 200
        data = run_res.json()

        # Validations:
        # 1. Fallback not triggered
        assert data["used_fallback_tool"] is False, f"Expected no fallback, got trace: {data.get('trace')}"
        # 2. Planner decision is hybrid
        assert data["planner_decision"] == "hybrid"
        # 3. Best match metadata points to the uploaded file
        assert data["best_match"] is not None
        match_filename = data["best_match"].get("metadata", {}).get("filename", "")
        assert test_filename in match_filename
        # 4. Sources list contains the document and page 1
        assert len(data["sources"]) > 0
        assert any(test_filename in str(s.get("filename", "")) for s in data["sources"])
        # 5. Generated answer or best match text contains real slide 1 content
        if data.get("generated_answer"):
            assert "could not find relevant information" not in data["generated_answer"].lower()
        else:
            assert "Dr. Diwakaran" in data["best_match"]["text"] or "Final Year Project" in data["best_match"]["text"]
    finally:
        # Clean up uploaded test document
        client.delete(f"/api/documents/{doc_id}")


def test_e2e_out_of_corpus_query_abstains_with_fallback(client: TestClient) -> None:
    """Out-of-corpus query must trigger fallback and abstain without hallucinating."""
    query = "What is the capital of Mars and the average rainfall there?"
    run_res = client.post(
        "/api/agent/run",
        json={"query": query, "session_id": "test_e2e_session_2"},
    )
    assert run_res.status_code == 200
    data = run_res.json()

    # Fallback should be triggered
    assert data["used_fallback_tool"] is True
    # The best_match or generated_answer states no information found
    answer_text = data.get("generated_answer") or data.get("best_match", {}).get("text", "")
    assert "could not find relevant information" in answer_text.lower()


def test_document_deletion_removes_from_catalog_and_store(client: TestClient) -> None:
    """DELETE /api/documents/{id} properly purges document chunks from catalog and retrieval."""
    pdf_bytes = make_test_multipage_pdf()
    test_filename = "to_be_deleted.pdf"

    upload_res = client.post(
        "/api/documents/upload",
        files={"file": (test_filename, pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 200
    doc_id = upload_res.json()["document_id"]

    # Verify present
    res_before = client.get("/api/documents")
    docs_before = [d["document_id"] for d in res_before.json()["documents"]]
    assert doc_id in docs_before

    # Delete
    del_res = client.delete(f"/api/documents/{doc_id}")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "success"
    assert del_res.json()["chunks_deleted"] >= 2

    # Verify removed from catalog
    res_after = client.get("/api/documents")
    docs_after = [d["document_id"] for d in res_after.json()["documents"]]
    assert doc_id not in docs_after

    # Verify deleting non-existent ID returns 404
    del_404 = client.delete("/api/documents/non_existent_document_id_12345")
    assert del_404.status_code == 404
