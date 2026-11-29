"""Test suite for Section-Aware Retrieval and Candidate Prioritization.

Validates that:
- Project queries prioritize chunks from the PROJECTS section over general summaries.
- Health Coach Application System queries prioritize the specific project description chunk.
- Technical skills queries prioritize the TECHNICAL SKILLS section.
- Certification queries prioritize the CERTIFICATIONS section.
- Unrelated queries retrieve general/topic documents or trigger fallback without pulling resume project details.
- Sources supplied to the LLM are clean, document-consistent, and exclude unrelated files.
"""

from unittest.mock import MagicMock, patch
import pytest
from fastapi.testclient import TestClient
from app.agents.orchestrator import run_agent, select_context_chunks
from app.agents.planner import detect_target_sections
from app.main import app
from app.models.schemas import AgentRunResponse


@pytest.fixture
def client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


def test_detect_target_sections() -> None:
    """Verifies that section intent detection identifies the correct canonical section."""
    assert detect_target_sections("What projects have I worked on?") == {"PROJECTS"}
    assert detect_target_sections("Explain my Health Coach Application System project.") == {"PROJECTS"}
    assert detect_target_sections("What technical skills are mentioned in my resume?") == {"TECHNICAL SKILLS"}
    assert detect_target_sections("What certifications do I have?") == {"CERTIFICATIONS"}
    assert detect_target_sections("Where did I go to college for my education?") == {"EDUCATION"}
    assert detect_target_sections("Tell me about my work experience and previous internship.") == {"EXPERIENCE"}

    # General queries must NOT trigger section prioritization
    assert detect_target_sections("How do AI agents plan and execute reasoning steps?") == set()
    assert detect_target_sections("Distributed systems rely on Raft and Paxos consensus.") == set()
    assert detect_target_sections("What is the capital of Iceland?") == set()


def test_query_what_projects_have_i_worked_on() -> None:
    """Query 'What projects have I worked on?' must retrieve PROJECTS section chunks first."""
    query = "What projects have I worked on?"
    result = run_agent(query)

    assert result["planner_decision"] == "hybrid"
    assert result["used_fallback_tool"] is False

    best_match = result["best_match"]
    assert best_match["metadata"].get("section") == "PROJECTS"
    assert best_match["metadata"].get("filename") == "Tharun_Resume.pdf"

    # Context sources supplied to LLM must belong to the resume and include all PROJECTS chunks
    sources = result["sources"]
    assert len(sources) >= 2
    assert sources[0]["section"] == "PROJECTS"
    assert sources[1]["section"] == "PROJECTS"
    combined_source_text = "\n".join(s["text"] for s in sources)
    assert "Health Coach Application System" in combined_source_text
    assert "Real-Time Closed Captioning System" in combined_source_text

    # Unrelated consensus.txt must NEVER pollute sources
    source_filenames = [s["filename"] for s in sources]
    assert "consensus.txt" not in source_filenames
    for fn in source_filenames:
        assert fn == "Tharun_Resume.pdf"


def test_query_explain_health_coach_application_system() -> None:
    """Query 'Explain my Health Coach Application System project.' must prioritize chunk 4."""
    query = "Explain my Health Coach Application System project."
    result = run_agent(query)

    assert result["planner_decision"] == "hybrid"
    assert result["used_fallback_tool"] is False

    best_match = result["best_match"]
    assert best_match["metadata"].get("section") == "PROJECTS"
    assert "Health Coach Application System" in best_match["text"]
    assert best_match["metadata"].get("chunk_index") == 4

    sources = result["sources"]
    assert len(sources) >= 1
    assert sources[0]["section"] == "PROJECTS"
    assert sources[0]["chunk_index"] == 4
    assert "Spring Boot" in sources[0]["text"]


def test_query_what_technical_skills_are_mentioned() -> None:
    """Query 'What technical skills are mentioned in my resume?' must prioritize TECHNICAL SKILLS."""
    query = "What technical skills are mentioned in my resume?"
    result = run_agent(query)

    assert result["planner_decision"] == "hybrid"
    assert result["used_fallback_tool"] is False

    best_match = result["best_match"]
    assert best_match["metadata"].get("section") == "TECHNICAL SKILLS"
    assert "Languages: Java, Python" in best_match["text"]

    sources = result["sources"]
    assert len(sources) >= 1
    assert sources[0]["section"] == "TECHNICAL SKILLS"
    assert "Java" in sources[0]["text"]


def test_query_what_certifications_do_i_have() -> None:
    """Query 'What certifications do I have?' must prioritize CERTIFICATIONS chunk."""
    query = "What certifications do I have?"
    result = run_agent(query)

    assert result["planner_decision"] == "hybrid"
    assert result["used_fallback_tool"] is False

    best_match = result["best_match"]
    assert best_match["metadata"].get("section") == "CERTIFICATIONS"
    assert "Google Cloud" in best_match["text"]

    sources = result["sources"]
    assert len(sources) >= 1
    assert sources[0]["section"] == "CERTIFICATIONS"
    assert "Google Cloud" in sources[0]["text"]


def test_query_unrelated_does_not_retrieve_resume_projects() -> None:
    """Unrelated technical query must retrieve its matching topic and NOT resume projects."""
    query = "Explain consensus algorithms in distributed systems."
    result = run_agent(query)

    assert result["used_fallback_tool"] is False
    best_match = result["best_match"]
    assert "Raft and Paxos" in best_match["text"]
    assert best_match["metadata"].get("section") != "PROJECTS"

    # None of the sources should be PROJECTS
    for s in result["sources"]:
        assert s["section"] != "PROJECTS"


def test_query_unrelated_below_threshold_triggers_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unrelated query scoring below 0.40 must trigger fallback and return zero sources."""
    mock_low_score_candidate = {
        "text": "Chrome extensions run in a secure sandbox.",
        "score": 0.1429,
        "source": "local",
        "metadata": {"source": "local"},
    }
    monkeypatch.setattr(
        "app.agents.orchestrator.semantic_search",
        lambda query, dataset=None, **kwargs: [mock_low_score_candidate],
    )

    result = run_agent("What is the capital of Iceland and what is the current weather?")
    assert result["used_fallback_tool"] is True
    assert result["best_match"]["source"] == "pinecone"
    assert result["sources"] == []
    assert result["generation"]["status"] == "skipped"


def test_select_context_chunks_excludes_unrelated_files() -> None:
    """Unit test for select_context_chunks ensuring cross-document contamination is prevented."""
    candidates = [
        {
            "text": "[Section: PROJECTS] Health Coach Application System",
            "metadata": {"section": "PROJECTS", "filename": "Tharun_Resume.pdf", "chunk_index": 4},
            "score": 0.85,
        },
        {
            "text": "[Section: PROJECTS] Disease Bot",
            "metadata": {"section": "PROJECTS", "filename": "Tharun_Resume.pdf", "chunk_index": 5},
            "score": 0.80,
        },
        {
            "text": "Distributed systems rely on Raft and Paxos",
            "metadata": {"section": None, "filename": "consensus.txt", "chunk_index": 0},
            "score": 0.75,
        },
        {
            "text": "[Section: SUMMARY] IT student with experience in Java",
            "metadata": {"section": "SUMMARY", "filename": "Tharun_Resume.pdf", "chunk_index": 1},
            "score": 0.70,
        },
    ]

    context = select_context_chunks(candidates, target_sections={"PROJECTS"}, max_chunks=3)
    assert len(context) == 2
    filenames = [c["metadata"]["filename"] for c in context]
    sections = [c["metadata"]["section"] for c in context]
    assert "consensus.txt" not in filenames
    assert "SUMMARY" not in sections
    assert filenames == ["Tharun_Resume.pdf", "Tharun_Resume.pdf"]
    assert sections == ["PROJECTS", "PROJECTS"]
