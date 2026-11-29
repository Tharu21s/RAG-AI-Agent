"""FastAPI application entry point for Reasoning AI Agent backend."""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from app.agents.orchestrator import run_agent, run_agent_async
from app.config import settings
from app.ingestion.service import ingest_document_file, reindex_document_by_id
from app.models.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    DocumentItemResponse,
    DocumentListResponse,
    DocumentReindexRequest,
    DocumentUploadResponse,
    HealthCheckResponse,
)
from app.retrieval.bm25_search import get_dynamic_bm25_index
from app.retrieval.vector_store import get_vector_store

# Configure structured logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("reasoning_agent.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler pre-initializing ChromaDB and the dynamic BM25 index."""
    try:
        store = get_vector_store()
        store.ensure_dataset_loaded()
        bm25_index = get_dynamic_bm25_index()
        bm25_index.reload_from_store(store)
        logger.info(
            f"ChromaDB persistent vector store ready. Total documents: {store.count()}. "
            f"Dynamic BM25 index ready. Total indexed documents: {bm25_index.count()}."
        )
    except Exception as exc:
        logger.warning(f"Startup initialization warning: {exc}")
    yield


app = FastAPI(
    title="Reasoning AI Agent Backend",
    description="Python + FastAPI backend with Sentence Transformers and ChromaDB persistent vector storage.",
    version="1.0.0",
    lifespan=lifespan,
)

# Configure CORS for local development and Chrome Extensions
allow_origin_regex = r"^chrome-extension://.*$" if settings.ALLOW_CHROME_EXTENSION else None

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_origin_regex=allow_origin_regex,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthCheckResponse, tags=["Diagnostics"])
async def health_check() -> HealthCheckResponse:
    """Returns application health and environment status."""
    return HealthCheckResponse(
        status="ok",
        service="reasoning-agent-backend",
        environment=settings.ENVIRONMENT,
    )


@app.post(
    "/api/agent/run",
    response_model=AgentRunResponse,
    status_code=status.HTTP_200_OK,
    tags=["Agent"],
    summary="Execute reasoning agent on a query",
    response_description="Planner decision, best match, fallback status, execution trace, and generated answer with sources.",
)
async def run_agent_endpoint(request: AgentRunRequest) -> AgentRunResponse:
    """Processes a user query through the reasoning agent pipeline.

    - Validates the incoming query string.
    - Decides retrieval strategy (keyword, semantic, or hybrid).
    - Retrieves and ranks candidate documents using ChromaDB and/or BM25/keyword search.
    - Evaluates score threshold and triggers fallback if necessary.
    - Synthesizes grounded answer using local Ollama LLM (Qwen 3.5) with source attribution.
    - Returns the best match, generated answer, sources, generation diagnostics, and execution traces.
    """
    try:
        logger.info(
            f"Received query for agent execution: {request.query!r} "
            f"(conversation_id={request.conversation_id!r})"
        )
        result = await run_agent_async(
            query=request.query,
            conversation_id=request.conversation_id,
        )
        logger.info(
            f"Execution complete. Decision: {result['planner_decision']}, "
            f"Conversation: {result['conversation_id']}, "
            f"Fallback: {result['used_fallback_tool']}, "
            f"Best Match Score: {result['best_match']['score']}, "
            f"Generation: {result.get('generation', {}).get('status', 'unknown')}, "
            f"Latency: {result['trace']['latency_ms']}ms"
        )
        return AgentRunResponse(**result)
    except Exception as exc:
        logger.error(f"Error during agent execution: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing the reasoning agent.",
        ) from exc


@app.post(
    "/api/documents/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Upload and ingest a PDF or TXT document",
    response_description="Document ID, filename, chunks created, and ingestion status.",
)
async def upload_document_endpoint(
    file: UploadFile = File(..., description="PDF or TXT document file to ingest"),
    reindex: bool = False,
) -> DocumentUploadResponse:
    """Ingests a user-provided PDF or TXT document.

    - Validates file extension and MIME type.
    - Rejects unsupported file formats with HTTP 400.
    - Enforces maximum file size limit (default 10MB) with HTTP 413.
    - Extracts text (preserving PDF page numbers or decoding UTF-8 text).
    - Splits text into structure-aware overlapping chunks with section metadata.
    - Stores chunks and dense embeddings into persistent ChromaDB.
    - Dynamically updates the BM25 index for immediate hybrid search availability.
    - Detects and prevents duplicate document uploads using content hashing.
    - Supports reindex=True to safely update existing document chunks.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename must not be empty.",
        )

    clean_filename = Path(file.filename).name
    ext = Path(clean_filename).suffix.lower()

    if ext not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Only .pdf and .txt files are supported.",
        )

    max_bytes = settings.MAX_UPLOAD_SIZE_BYTES
    try:
        # Read at most max_bytes + 1 to prevent unbounded memory consumption (DoS)
        content = await file.read(max_bytes + 1)
    except Exception as exc:
        logger.error(f"Failed reading uploaded file '{clean_filename}': {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read uploaded file.",
        ) from exc
    finally:
        await file.close()

    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(content) > max_bytes:
        if max_bytes >= 1024 * 1024:
            limit_str = f"{max_bytes // (1024 * 1024)}MB"
        elif max_bytes >= 1024:
            limit_str = f"{max_bytes // 1024}KB"
        else:
            limit_str = f"{max_bytes} bytes"
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File size exceeds maximum allowed limit of {limit_str}.",
        )

    try:
        result = await asyncio.to_thread(
            ingest_document_file,
            file_bytes=content,
            filename=clean_filename,
            reindex=reindex,
        )
        return DocumentUploadResponse(**result)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(f"Error ingesting document '{clean_filename}': {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while processing and indexing the document.",
        ) from exc


@app.post(
    "/api/documents/reindex",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Re-index an existing document by document_id",
    response_description="Document ID, filename, chunks created, and re-indexing status.",
)
async def reindex_document_endpoint(
    request: DocumentReindexRequest,
) -> DocumentUploadResponse:
    """Re-indexes an existing document using structure-aware chunking."""
    try:
        result = await asyncio.to_thread(
            reindex_document_by_id,
            document_id=request.document_id,
        )
        return DocumentUploadResponse(**result)
    except ValueError as exc:
        status_code = (
            status.HTTP_404_NOT_FOUND
            if "not found" in str(exc).lower()
            else status.HTTP_400_BAD_REQUEST
        )
        raise HTTPException(
            status_code=status_code,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(f"Error re-indexing document '{request.document_id}': {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while re-indexing the document.",
        ) from exc


@app.get(
    "/api/documents",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="List all indexed documents in the knowledge base",
    response_description="List of indexed documents with chunk count, page count, and sections.",
)
async def list_documents_endpoint() -> DocumentListResponse:
    """Returns a list of all documents currently indexed in ChromaDB and BM25."""
    try:
        store = get_vector_store()
        docs = await asyncio.to_thread(store.get_indexed_documents)
        return DocumentListResponse(
            documents=[DocumentItemResponse(**d) for d in docs],
            total=len(docs),
        )
    except Exception as exc:
        logger.error(f"Error listing indexed documents: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while listing indexed documents.",
        ) from exc


@app.delete(
    "/api/documents/{document_id}",
    status_code=status.HTTP_200_OK,
    tags=["Documents"],
    summary="Delete an indexed document from the knowledge base",
)
async def delete_document_endpoint(document_id: str) -> Dict[str, Any]:
    """Deletes all chunks of a document from ChromaDB and reloads the dynamic BM25 index."""
    try:
        store = get_vector_store()
        deleted_count = await asyncio.to_thread(store.delete_document_chunks, document_id)
        if deleted_count == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document with ID '{document_id}' not found.",
            )
        # Synchronize BM25 index
        bm25_index = get_dynamic_bm25_index()
        await asyncio.to_thread(bm25_index.reload_from_store, store)
        logger.info(f"Deleted document '{document_id}' ({deleted_count} chunks) from ChromaDB and reloaded BM25.")
        return {
            "status": "success",
            "document_id": document_id,
            "chunks_deleted": deleted_count,
            "message": f"Document '{document_id}' successfully removed from knowledge base.",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Error deleting document '{document_id}': {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while deleting the document.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=(settings.ENVIRONMENT == "development"),
    )
