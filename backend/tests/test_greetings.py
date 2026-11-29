"""Focused unit and integration tests for conversational greeting handling.

Verifies:
1. Pure conversational greetings receive natural conversational responses directly.
2. Greetings bypass document retrieval, BM25, semantic search, and Pinecone fallback.
3. Queries with greeting prefixes that contain knowledge questions continue using the RAG pipeline.
4. Multi-turn interactions (greeting -> knowledge query -> follow-up) behave properly.
5. Out-of-corpus queries retain strict hallucination prevention and fallback behavior.
6. API endpoint /api/agent/run maintains backwards compatibility and schema conformity.
"""

import pytest
from fastapi.testclient import TestClient

from app.agents.orchestrator import run_agent, run_agent_async
from app.agents.planner import (
    PlannerDecision,
    decide_strategy,
    get_greeting_response,
    is_greeting,
)
from app.main import app
from app.models.schemas import AgentRunResponse
from app.services.conversation_store import get_conversation_store
from app.services.llm_service import FALLBACK_NO_INFO_MESSAGE
from app.services.query_rewriter import is_followup_question


@pytest.fixture
def client() -> TestClient:
    """Fixture providing a FastAPI TestClient."""
    return TestClient(app)


def test_is_greeting_variations() -> None:
    """Tests various simple greetings across punctuation and casing."""
    valid_greetings = [
        "hi",
        "Hi",
        "HI!",
        "hi!!",
        "hello",
        "Hello.",
        "hey",
        "Hey!",
        "hey there",
        "hi there",
        "hello there",
        "howdy",
        "greetings",
        "good morning",
        "Good Morning!",
        "good afternoon",
        "good evening",
        "good day",
        "how are you",
        "how are you?",
        "how are you doing",
        "how are you doing today?",
        "hows it going",
        "how's it going?",
        "what's up",
        "whats up",
        "what is up",
        "sup",
        "yo",
        "hi assistant",
        "hello bot",
        "hey there how are you?",
        "hello, how are you doing?",
        "hi! how are you?",
    ]

    for greeting in valid_greetings:
        assert is_greeting(greeting) is True, f"Expected '{greeting}' to be recognized as greeting"


def test_is_greeting_non_greetings() -> None:
    """Tests queries containing greeting substrings that must NOT be treated as greetings."""
    non_greetings = [
        "hire",
        "hire date",
        "high",
        "higher performance",
        "high-level architecture",
        "history",
        "history of AI",
        "this is a test",
        "machine learning algorithms",
        "Explain vector cosine similarity",
        "What projects have I worked on?",
        "What technical skills are in my resume?",
        "education",
        "skills",
        "certifications",
        "consensus algorithm",
        "",
        "   ",
        "???",
    ]

    for query in non_greetings:
        assert is_greeting(query) is False, f"Expected '{query}' NOT to be recognized as greeting"


def test_is_greeting_compound_knowledge_queries() -> None:
    """Queries that include a greeting along with a knowledge question must NOT be intercepted as simple greetings."""
    compound_queries = [
        "hi, what projects did I work on?",
        "hello, what are my technical skills?",
        "good morning, can you tell me about the Health Coach project?",
        "hey, where did I go to college?",
        "hi! what certifications do I have?",
    ]

    for query in compound_queries:
        assert is_greeting(query) is False, (
            f"Expected compound query '{query}' NOT to be intercepted as a simple greeting"
        )


def test_decide_strategy_greetings() -> None:
    """Planner decides 'greeting' for greetings while retaining existing strategies for other queries."""
    assert decide_strategy("hi") == PlannerDecision.GREETING.value
    assert decide_strategy("hello") == PlannerDecision.GREETING.value
    assert decide_strategy("good morning") == PlannerDecision.GREETING.value
    assert decide_strategy("how are you?") == PlannerDecision.GREETING.value

    # Verify standard queries retain their existing decisions
    assert decide_strategy("AI") == PlannerDecision.KEYWORD_SEARCH.value
    assert decide_strategy("What projects have I worked on?") == PlannerDecision.HYBRID.value
    assert (
        decide_strategy("How exactly do modern artificial intelligence agents operate?")
        == PlannerDecision.SEMANTIC_SEARCH.value
    )


def test_is_followup_question_ignores_greetings() -> None:
    """Greetings in multi-turn conversations must not be mistaken for follow-up questions."""
    history = [
        {"role": "user", "content": "What projects have I worked on?"},
        {"role": "assistant", "content": "You worked on Health Coach Application and Consensus Engine."},
    ]

    assert is_followup_question("hi", history) is False
    assert is_followup_question("hello", history) is False
    assert is_followup_question("how are you?", history) is False
    assert is_followup_question("good morning", history) is False


def test_get_greeting_response_content() -> None:
    """Tests the natural language responses for various greetings."""
    assert "Good morning" in get_greeting_response("good morning")
    assert "Good afternoon" in get_greeting_response("good afternoon")
    assert "Good evening" in get_greeting_response("good evening")
    assert "doing well" in get_greeting_response("how are you?")
    assert "Hello" in get_greeting_response("hi")


def test_run_agent_greeting_sync() -> None:
    """Tests synchronous run_agent greeting handling."""
    res = run_agent("hi")

    assert res["planner_decision"] == PlannerDecision.GREETING.value
    assert res["used_fallback_tool"] is False
    assert res["best_match"]["source"] == "greeting"
    assert res["best_match"]["score"] == 1.0
    assert res["sources"] == []
    assert res["generated_answer"] is not None
    assert "help" in res["generated_answer"].lower()
    assert res["generation"]["status"] == "success"
    assert res["generation"]["finish_reason"] == "greeting"
    assert res["trace"]["reasoning"] == "Planner identified query as a conversational greeting."
    assert res["trace"]["is_followup"] is False
    assert res["trace"]["semantic_top_k_scores"] == []
    assert res["trace"]["bm25_top_k_scores"] == []


@pytest.mark.anyio
async def test_run_agent_greeting_async() -> None:
    """Tests asynchronous run_agent_async greeting handling."""
    res = await run_agent_async("Good morning!")

    assert res["planner_decision"] == PlannerDecision.GREETING.value
    assert res["used_fallback_tool"] is False
    assert res["best_match"]["source"] == "greeting"
    assert res["sources"] == []
    assert "Good morning" in res["generated_answer"]
    assert res["generation"]["status"] == "success"
    assert res["trace"]["is_followup"] is False


def test_api_agent_run_greeting_endpoint(client: TestClient) -> None:
    """Tests POST /api/agent/run with a greeting query and validates against AgentRunResponse schema."""
    response = client.post("/api/agent/run", json={"query": "hey"})
    assert response.status_code == 200

    data = response.json()
    validated = AgentRunResponse(**data)

    assert validated.planner_decision == PlannerDecision.GREETING.value
    assert validated.used_fallback_tool is False
    assert validated.best_match.source == "greeting"
    assert validated.sources == []
    assert validated.generated_answer is not None
    assert "help" in validated.generated_answer.lower()
    assert validated.generation is not None
    assert validated.generation.status == "success"


def test_greeting_persisted_in_conversation_history() -> None:
    """Tests that greeting exchanges are saved to the conversation session."""
    store = get_conversation_store()
    res = run_agent("hello")
    cid = res["conversation_id"]

    session = store.get(cid)
    assert session is not None
    history = session.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == res["generated_answer"]


def test_multiturn_greeting_followed_by_knowledge_query(client: TestClient) -> None:
    """Tests that a greeting turn does not impair subsequent knowledge retrieval."""
    # Turn 1: Greeting
    resp1 = client.post("/api/agent/run", json={"query": "hi"})
    assert resp1.status_code == 200
    data1 = resp1.json()
    cid = data1["conversation_id"]
    assert data1["planner_decision"] == "greeting"
    assert data1["used_fallback_tool"] is False

    # Turn 2: Knowledge question about resume projects
    resp2 = client.post(
        "/api/agent/run",
        json={"query": "What projects have I worked on?", "conversation_id": cid},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["conversation_id"] == cid
    assert data2["planner_decision"] == "hybrid"
    assert data2["used_fallback_tool"] is False
    assert len(data2["sources"]) > 0


def test_multiturn_greeting_between_questions(client: TestClient) -> None:
    """Tests that a greeting sent mid-conversation is handled gracefully as a greeting."""
    # Turn 1: Knowledge query
    resp1 = client.post("/api/agent/run", json={"query": "What projects have I worked on?"})
    assert resp1.status_code == 200
    cid = resp1.json()["conversation_id"]

    # Turn 2: Greeting
    resp2 = client.post(
        "/api/agent/run",
        json={"query": "how are you?", "conversation_id": cid},
    )
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["planner_decision"] == "greeting"
    assert data2["used_fallback_tool"] is False
    assert "doing well" in data2["generated_answer"]


def test_out_of_corpus_query_still_triggers_fallback(client: TestClient) -> None:
    """Out-of-corpus questions must continue triggering fallback and returning FALLBACK_NO_INFO_MESSAGE."""
    resp = client.post(
        "/api/agent/run",
        json={"query": "What is quantum gravity in cellular biology?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["used_fallback_tool"] is True
    assert data["generated_answer"] == FALLBACK_NO_INFO_MESSAGE
    assert data["generation"]["status"] == "skipped"
