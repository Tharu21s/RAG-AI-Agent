"""Application configuration loaded from environment variables."""

import os
from pathlib import Path
from typing import Any, List
from dotenv import load_dotenv

# Load .env file from backend root or current working directory
load_dotenv()

# Base backend directory
BACKEND_DIR = Path(__file__).resolve().parent.parent

DEFAULT_MAX_CONTEXT_CHUNKS = 3
MAX_ALLOWED_CONTEXT_CHUNKS = 20


def parse_max_context_chunks(
    value: Any,
    default: int = DEFAULT_MAX_CONTEXT_CHUNKS,
    minimum: int = 1,
    maximum: int = MAX_ALLOWED_CONTEXT_CHUNKS,
) -> int:
    """Safely parses and validates MAX_CONTEXT_CHUNKS.

    Invalid, boolean, non-numeric, zero, or negative values safely fall back to default (3).
    Values above maximum are clamped to maximum.
    """
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(str(value).strip())
    except (ValueError, TypeError):
        return default
    if parsed < minimum:
        return default
    return min(parsed, maximum)


class Settings:
    """Application settings and configuration."""

    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", "8000"))
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    # CORS origins: comma-separated list of allowed HTTP origins (includes local Vite dev servers)
    _cors_raw: str = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173,http://127.0.0.1:5173",
    )
    CORS_ORIGINS: List[str] = [
        origin.strip()
        for origin in _cors_raw.split(",")
        if origin.strip()
    ]

    # Whether to allow Chrome Extension protocol origins via regex
    ALLOW_CHROME_EXTENSION: bool = (
        os.getenv("ALLOW_CHROME_EXTENSION", "true").lower() in ("true", "1", "yes")
    )

    # Retrieval and fallback threshold
    SCORE_THRESHOLD: float = float(os.getenv("SCORE_THRESHOLD", "0.40"))

    # Model configuration for Sentence Transformers
    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

    # ChromaDB persistent vector database settings
    _chroma_raw: str = os.getenv("CHROMA_PERSIST_DIRECTORY", "data/chroma")
    CHROMA_PERSIST_DIRECTORY: str = (
        _chroma_raw
        if Path(_chroma_raw).is_absolute()
        else str((BACKEND_DIR / _chroma_raw).resolve())
    )
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "reasoning_agent_docs")

    # Reciprocal Rank Fusion parameter k
    RRF_K: int = int(os.getenv("RRF_K", "60"))

    # Document Ingestion and Chunking settings
    MAX_UPLOAD_SIZE_BYTES: int = int(
        os.getenv("MAX_UPLOAD_SIZE_BYTES", str(10 * 1024 * 1024))
    )  # 10 MB default
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Placeholder for optional external credentials
    PINECONE_API_KEY: str | None = os.getenv("PINECONE_API_KEY", None)

    # Local LLM Generation (Phase 3A: Ollama + Qwen 3.5 4B)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_CHAT_ENDPOINT: str = os.getenv(
        "OLLAMA_CHAT_ENDPOINT",
        f"{os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434').rstrip('/')}/api/chat",
    )
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
    OLLAMA_TEMPERATURE: float = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
    OLLAMA_NUM_PREDICT: int = int(os.getenv("OLLAMA_NUM_PREDICT", "300"))
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
    OLLAMA_TIMEOUT_SECONDS: float = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60.0"))
    ENABLE_LLM_GENERATION: bool = (
        os.getenv("ENABLE_LLM_GENERATION", "true").lower() in ("true", "1", "yes")
    )

    # Conversational RAG & Memory Settings (Phase 3B)
    MAX_CONVERSATION_MESSAGES: int = int(os.getenv("MAX_CONVERSATION_MESSAGES", "20"))
    MAX_CONVERSATIONS: int = int(os.getenv("MAX_CONVERSATIONS", "100"))
    ENABLE_QUERY_REWRITING: bool = (
        os.getenv("ENABLE_QUERY_REWRITING", "true").lower() in ("true", "1", "yes")
    )
    OLLAMA_REWRITE_NUM_PREDICT: int = int(os.getenv("OLLAMA_REWRITE_NUM_PREDICT", "100"))
    OLLAMA_REWRITE_TEMPERATURE: float = float(os.getenv("OLLAMA_REWRITE_TEMPERATURE", "0.1"))

    # Context Selection Settings (Phase 3C)
    MAX_CONTEXT_CHUNKS: int = parse_max_context_chunks(
        os.getenv("MAX_CONTEXT_CHUNKS", str(DEFAULT_MAX_CONTEXT_CHUNKS)),
        default=DEFAULT_MAX_CONTEXT_CHUNKS,
    )



settings = Settings()
