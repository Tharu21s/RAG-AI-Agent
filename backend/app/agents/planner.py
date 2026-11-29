"""Agent planner module.

Determines the retrieval strategy (keyword, semantic, or hybrid)
based on the structure, word count, and intent of the input query.
Enhances section-oriented retrieval by routing structured document queries
(e.g., projects, skills, experience, education, certifications) to hybrid search.
Provides section intent detection for section-aware retrieval and ranking.
"""

import re
from enum import Enum
from typing import Dict, Set


class PlannerDecision(str, Enum):
    """Enumeration of possible planner retrieval strategies."""

    SEMANTIC_SEARCH = "semantic_search"
    KEYWORD_SEARCH = "keyword_search"
    HYBRID = "hybrid"
    GREETING = "greeting"


# Regex pattern to identify conversational openings, greetings, thanks, identity, capabilities, and help
GREETING_PATTERN = re.compile(
    r"^(?:"
    r"h(?:i|ey|ello|owdy)(?:\s+(?:there|everyone|all|assistant|bot|ai|friend))?"
    r"|good\s+(?:morning|afternoon|evening|day)(?:\s+(?:there|everyone|all|assistant|bot|ai|friend))?"
    r"|greetings(?:\s+(?:everyone|all|assistant|bot|ai|friend))?"
    r"|how\s+are\s+you(?:\s+doing)?(?:\s+today)?"
    r"|how(?:[\x27\x60]?s|\s+is)\s+it\s+going"
    r"|how\s+are\s+things(?:\s+going)?(?:\s+today)?"
    r"|what(?:[\x27\x60]?s|\s+is)\s+up"
    r"|sup"
    r"|yo"
    r"|h(?:i|ey|ello)(?:\s+there)?[\s,!.]+(?:how\s+are\s+you(?:\s+doing)?(?:\s+today)?|how(?:[\x27\x60]?s|\s+is)\s+it\s+going|what(?:[\x27\x60]?s|\s+is)\s+up)"
    r"|thanks?(?:\s+(?:you|a\s+lot|very\s+much|so\s+much|mate|assistant|bot))?"
    r"|thank\s+you(?:\s+(?:very\s+much|so\s+much))?"
    r"|thx"
    r"|who\s+(?:are\s+you|r\s+u)"
    r"|what\s+are\s+you"
    r"|tell\s+me\s+about\s+yourself"
    r"|introduce\s+yourself"
    r"|what\s+can\s+(?:you|u)\s+do"
    r"|what\s+do\s+you\s+do"
    r"|what\s+are\s+your\s+(?:capabilities|features)"
    r"|how\s+can\s+you\s+help(?:\s+me)?"
    r"|help(?:\s+me)?"
    r"|can\s+you\s+help(?:\s+me)?"
    r")$",
    re.IGNORECASE,
)


def is_greeting(query: str) -> bool:
    """Determines whether a user query is a conversational turn (greeting, thanks, identity, capabilities, or help).

    Ensures that queries like 'hi', 'who are you', 'what can you do', 'help', 'thank you'
    are routed to direct conversational responses rather than triggering document
    retrieval, BM25, semantic search, or fallback.

    Queries that contain knowledge requests alongside conversational terms (e.g., 'hi, what projects
    did I work on?') return False so that the full retrieval pipeline is executed.

    Args:
        query: Incoming user query string.

    Returns:
        True if the query is solely a conversational turn, False otherwise.
    """
    if not query:
        return False

    cleaned = query.strip()
    # Strip leading/trailing non-alphanumeric punctuation/symbols
    cleaned = re.sub(r"^[^\w]+|[^\w]+$", "", cleaned)
    if not cleaned:
        return False

    return bool(GREETING_PATTERN.match(cleaned))


def get_greeting_response(query: str) -> str:
    """Produces a natural, welcoming conversational response to a conversational turn.

    Provides specific responses for greetings, thanks, identity ('who are you'),
    capabilities ('what can you do'), and help requests.

    Args:
        query: Incoming user query string.

    Returns:
        Natural language conversational response string.
    """
    clean = query.strip().lower()
    if any(q in clean for q in ("who are you", "who r u", "what are you", "about yourself", "introduce yourself")):
        return (
            "I am SIGNAL, an AI assistant powered by local hybrid retrieval (BM25 + ChromaDB fused via RRF) "
            "and local LLM reasoning. I can search, summarize, and answer questions grounded in your uploaded documents."
        )
    if any(q in clean for q in ("what can you do", "what can u do", "what do you do", "capabilities", "features", "how can you help", "help")):
        return (
            "I can help you explore and analyze your uploaded documents using hybrid RAG retrieval. "
            "You can ask me to summarize documents, find specific sections (such as projects, skills, education, experience), "
            "or answer questions about any files you have uploaded."
        )
    if any(q in clean for q in ("thank", "thanks", "thx")):
        return "You're very welcome! Let me know if you need any more help exploring your documents."
    if "good morning" in clean:
        return (
            "Good morning! How can I help you today? You can ask me about your resume, projects, "
            "technical skills, certifications, education, or any documents you have uploaded."
        )
    if "good afternoon" in clean:
        return (
            "Good afternoon! How can I help you today? You can ask me about your resume, projects, "
            "technical skills, certifications, education, or any documents you have uploaded."
        )
    if "good evening" in clean:
        return (
            "Good evening! How can I help you today? You can ask me about your resume, projects, "
            "technical skills, certifications, education, or any documents you have uploaded."
        )
    if any(q in clean for q in ("how are you", "how's it going", "how is it going", "hows it going", "what's up", "whats up")):
        return (
            "Hello! I'm doing well, thank you. How can I assist you today? Feel free to ask "
            "about your resume, projects, technical skills, or any uploaded documents."
        )
    return (
        "Hello! How can I help you today? You can ask me about your resume, projects, "
        "technical skills, certifications, education, or any documents you have uploaded."
    )


# Section-oriented query terms that benefit from combined lexical (BM25) and dense (vector) retrieval
SECTION_ORIENTED_TERMS: Set[str] = {
    "summary",
    "summarize",
    "overview",
    "profile",
    "background",
    "bio",
    "brief",
    "project",
    "projects",
    "skill",
    "skills",
    "experience",
    "education",
    "certification",
    "certifications",
    "certificate",
    "certificates",
    "achievement",
    "achievements",
    "award",
    "awards",
    "leadership",
    "hackathon",
    "hackathons",
    "publication",
    "publications",
}

# Document-oriented query terms indicating structured file, slide, or page retrieval
DOCUMENT_ORIENTED_TERMS: Set[str] = {
    "resume",
    "resumes",
    "cv",
    "cvs",
    "slide",
    "slides",
    "page",
    "pages",
    "pdf",
    "document",
    "documents",
    "doc",
    "docs",
    "file",
    "files",
    "template",
    "review",
    "presentation",
    "report",
    "paper",
    "sheet",
    "content",
    "contents",
}

# Regex pattern for identifying slide or page references in user queries
PAGE_PATTERN = re.compile(
    r"\b(?:slide|page|slides|pages|p\.)\s*#?\s*(\d+)\b",
    re.IGNORECASE,
)


def detect_target_pages(query: str) -> Set[int]:
    """Extracts target slide or page numbers from query (e.g. 'slide 1' -> {1})."""
    if not query:
        return set()
    matches = PAGE_PATTERN.findall(query)
    target_pages: Set[int] = set()
    for m in matches:
        try:
            target_pages.add(int(m))
        except ValueError:
            pass
    return target_pages

# Granular mapping from canonical section names to trigger query keywords
SECTION_TARGET_MAP: Dict[str, Set[str]] = {
    "SUMMARY": {
        "summary",
        "summarize",
        "overview",
        "profile",
        "background",
        "bio",
        "brief",
    },
    "PROJECTS": {
        "project",
        "projects",
        "portfolio",
    },
    "TECHNICAL SKILLS": {
        "skill",
        "skills",
        "technical",
    },
    "EDUCATION": {
        "education",
        "degree",
        "college",
        "university",
        "bachelor",
        "academics",
    },
    "CERTIFICATIONS": {
        "certification",
        "certifications",
        "certificate",
        "certificates",
        "credential",
        "credentials",
        "badges",
    },
    "EXPERIENCE": {
        "experience",
        "internship",
        "employment",
        "career",
    },
    "LEADERSHIP": {
        "hackathon",
        "hackathons",
        "leadership",
    },
    "ACHIEVEMENTS": {
        "achievement",
        "achievements",
        "award",
        "awards",
        "publication",
        "publications",
    },
    "HACKATHON & LEADERSHIP": {
        "hackathon",
        "hackathons",
        "leadership",
        "achievement",
        "achievements",
        "award",
        "awards",
        "publication",
        "publications",
    },
}


def detect_target_sections(query: str) -> Set[str]:
    """Detects target document sections from query terms based on semantic intent.

    Args:
        query: User input query string.

    Returns:
        Set of matching canonical section names (e.g., {'PROJECTS'}).
        Returns an empty set if the query does not target structured sections.
    """
    clean_query = query.strip().lower() if query else ""
    tokens = set(re.findall(r"\b\w+\b", clean_query))
    detected: Set[str] = set()

    for section, keywords in SECTION_TARGET_MAP.items():
        if bool(tokens & keywords):
            detected.add(section)

    return detected


def decide_strategy(query: str) -> str:
    """Plans retrieval strategy based on query intent.

    Strategy heuristics:
    - Conversational queries (greetings, thanks, 'who are you', 'what can you do', 'help'):
      routed directly to 'greeting' (skipping retrieval).
    - All other queries: default to 'hybrid' (BM25 + dense vector search fused via RRF).
      Word-count rules that previously forced short queries to keyword-only or long
      queries to semantic-only have been removed to ensure complete dual-lane retrieval.

    Args:
        query: User input query string.

    Returns:
        Strategy decision string: 'greeting' or 'hybrid'.
    """
    clean_query = query.strip() if query else ""
    if is_greeting(clean_query):
        return PlannerDecision.GREETING.value

    return PlannerDecision.HYBRID.value
