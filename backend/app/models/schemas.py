"""Pydantic schemas for request and response validation."""

from typing import Any, Dict, List
from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentRunRequest(BaseModel):
    """Request model for running an agent query."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "query": "How do AI agents work?"
            }
        },
    )

    query: str = Field(
        ...,
        description="The user query to be processed by the reasoning agent.",
        min_length=1,
        max_length=4000,
    )
    conversation_id: str | None = Field(
        default=None,
        description="Optional conversation session ID. If omitted, a new conversation ID will be generated.",
        max_length=128,
    )

    @field_validator("query")
    @classmethod
    def validate_non_blank_query(cls, value: str) -> str:
        """Ensures the query is not empty or composed solely of whitespace."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Query cannot be empty or whitespace only.")
        return stripped

    @field_validator("conversation_id")
    @classmethod
    def normalize_conversation_id(cls, value: str | None) -> str | None:
        """Normalizes blank conversation_id strings to None."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class BestMatch(BaseModel):
    """Candidate match details."""

    model_config = ConfigDict(extra="allow")

    text: str = Field(..., description="Matched document text.")
    score: float = Field(..., description="Calculated relevance or similarity score.")
    source: str = Field(..., description="Origin of the match ('local' or 'pinecone').")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Associated document metadata (e.g., filename, chunk_index, page_number).",
    )


class Trace(BaseModel):
    """Execution trace information."""

    model_config = ConfigDict(extra="allow")

    reasoning: str = Field(..., description="Description of the planner reasoning.")
    semantic_top_k_scores: List[float] = Field(
        default_factory=list,
        description="Top-k scores from semantic search if executed.",
    )
    keyword_top_k_scores: List[float] = Field(
        default_factory=list,
        description="Top-k scores from token keyword search if executed.",
    )
    bm25_top_k_scores: List[float] = Field(
        default_factory=list,
        description="Top-k scores from BM25 search if executed.",
    )
    rrf_top_k_scores: List[float] = Field(
        default_factory=list,
        description="Top-k scores from Reciprocal Rank Fusion in descending order if executed.",
    )
    bm25_rankings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Ranked candidates from BM25 retrieval.",
    )
    semantic_rankings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Ranked candidates from semantic retrieval.",
    )
    rrf_rankings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Mathematical Reciprocal Rank Fusion rankings sorted by descending rrf_score.",
    )
    prioritized_rankings: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Final candidate rankings after section-aware prioritization.",
    )
    closest_local_match: Dict[str, Any] | None = Field(
        default=None,
        description="Highest-ranked local candidate preserved when fallback is triggered.",
    )
    conversation_id: str | None = Field(
        default=None,
        description="Active conversation session ID.",
    )
    original_query: str | None = Field(
        default=None,
        description="Original user query before contextual query rewriting.",
    )
    rewritten_query: str | None = Field(
        default=None,
        description="Rewritten standalone search query if conversational reference resolution was applied.",
    )
    is_followup: bool = Field(
        default=False,
        description="Whether the query was detected and handled as a conversational follow-up question.",
    )
    generation_status: str | None = Field(
        default=None,
        description="Outcome status of the LLM generation stage if executed.",
    )
    generation_error: str | None = Field(
        default=None,
        description="Sanitized diagnostic error detail if LLM generation failed.",
    )
    latency_ms: int = Field(..., description="Total execution time in milliseconds.")


class SourceDocument(BaseModel):
    """Source document chunk providing context for answer generation."""

    model_config = ConfigDict(extra="allow")

    document_id: str | None = Field(default=None, description="Document ID hash.")
    filename: str | None = Field(default=None, description="Source filename.")
    page_number: int | None = Field(default=None, description="Page number in original document if applicable.")
    section: str | None = Field(default=None, description="Section heading context if detected.")
    chunk_index: int | None = Field(default=None, description="Chunk index within the document.")
    text: str = Field(..., description="Document chunk text snippet.")
    score: float = Field(..., description="Raw retrieval or consensus score (scale depends on score_type).")
    score_type: str | None = Field(
        default=None,
        description="Retrieval scoring method ('semantic', 'bm25', 'rrf', or 'keyword').",
    )
    normalized_score: float | None = Field(
        default=None,
        description="Normalized score in [0.0, 1.0] when a valid normalization method exists; None otherwise.",
    )


class GenerationMetadata(BaseModel):
    """Metadata and diagnostics for the LLM answer generation stage."""

    model_config = ConfigDict(extra="allow")

    model: str = Field(..., description="LLM model identifier used for generation.")
    status: str = Field(
        ...,
        description=(
            "Generation outcome status ('success', 'skipped', 'unavailable', 'model_not_found', "
            "'timeout', 'empty_response', 'malformed_response', 'disabled', or 'failed')."
        ),
    )
    latency_ms: int = Field(default=0, description="LLM generation latency in milliseconds.")
    prompt_tokens: int | None = Field(default=None, description="Prompt token count if reported by LLM.")
    eval_tokens: int | None = Field(default=None, description="Completion token count if reported by LLM.")
    finish_reason: str | None = Field(default=None, description="Completion finish reason.")
    error: str | None = Field(default=None, description="Error message if generation encountered an issue.")


class AgentRunResponse(BaseModel):
    """Complete response model for POST /api/agent/run."""

    conversation_id: str = Field(
        ...,
        description="Active conversation session ID.",
    )
    planner_decision: str = Field(
        ...,
        description="Planner selected strategy: 'semantic_search', 'keyword_search', 'hybrid', or 'greeting'.",
    )
    used_fallback_tool: bool = Field(
        ...,
        description="Flag indicating whether the fallback mechanism was invoked.",
    )
    best_match: BestMatch = Field(
        ...,
        description="The highest-ranking candidate match or fallback result.",
    )
    trace: Trace = Field(
        ...,
        description="Execution trace and latency diagnostics.",
    )
    generated_answer: str | None = Field(
        default=None,
        description="Synthesized natural language answer produced by local LLM (Qwen 3.5).",
    )
    sources: List[SourceDocument] = Field(
        default_factory=list,
        description="Attributed source document chunks used as context for the answer.",
    )
    generation: GenerationMetadata | None = Field(
        default=None,
        description="Diagnostics and performance metadata for LLM answer generation.",
    )


class DocumentUploadResponse(BaseModel):
    """Response model for POST /api/documents/upload and /api/documents/reindex."""

    status: str = Field(..., description="Ingestion status ('success', 'already_exists', or 'reindexed').")
    document_id: str = Field(..., description="Deterministic document identifier (hash).")
    filename: str = Field(..., description="Original filename.")
    chunks_created: int = Field(..., description="Number of text chunks created and indexed.")
    message: str = Field(..., description="Informative status message.")


class DocumentItemResponse(BaseModel):
    """Metadata summary of an indexed document in the knowledge base."""

    model_config = ConfigDict(extra="allow")

    document_id: str = Field(..., description="Unique deterministic document identifier.")
    filename: str = Field(..., description="Filename of the uploaded document.")
    chunks: int = Field(..., description="Total number of chunks stored for this document.")
    page_count: int = Field(default=1, description="Total number of pages in the document.")
    sections: List[str] = Field(default_factory=list, description="Unique section headings detected in this document.")
    status: str = Field(default="indexed", description="Ingestion and indexing status.")
    timestamp: str = Field(default="Persisted in ChromaDB", description="Last indexed or persistence timestamp.")


class DocumentListResponse(BaseModel):
    """Response model for GET /api/documents."""

    documents: List[DocumentItemResponse] = Field(default_factory=list, description="List of all indexed documents.")
    total: int = Field(..., description="Total number of unique documents indexed.")


class DocumentReindexRequest(BaseModel):
    """Request model for POST /api/documents/reindex."""

    model_config = ConfigDict(str_strip_whitespace=True)

    document_id: str = Field(
        ...,
        description="Unique document ID to re-index.",
        min_length=1,
        max_length=128,
    )


class HealthCheckResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    service: str = "reasoning-agent-backend"
    environment: str = "development"
