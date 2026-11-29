"""Document ingestion coordination service.

Coordinates file text extraction, structure-aware text chunking, persistent ChromaDB vector storage,
and dynamic BM25 index updating while ensuring deterministic duplicate prevention and safe re-indexing.
"""

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple
from app.ingestion.chunker import chunk_document
from app.ingestion.extractor import extract_text_from_file
from app.retrieval.bm25_search import DynamicBM25Index, get_dynamic_bm25_index
from app.retrieval.vector_store import ChromaVectorStore, get_vector_store

logger = logging.getLogger("reasoning_agent.ingestion.service")


def compute_document_hash(file_bytes: bytes) -> str:
    """Computes a deterministic document identifier from binary content."""
    return f"doc_{hashlib.sha256(file_bytes).hexdigest()[:16]}"


def ingest_document_file(
    file_bytes: bytes,
    filename: str,
    vector_store: ChromaVectorStore | None = None,
    bm25_index: DynamicBM25Index | None = None,
    reindex: bool = False,
) -> Dict[str, Any]:
    """Ingests a PDF or TXT file into the agent knowledge base.

    1. Checks deterministic content hash to prevent duplicate document ingestion.
    2. If reindex is True and document exists, removes previous chunks before re-indexing.
    3. Extracts text preserving page numbers.
    4. Chunks text using structure-aware chunking with section headings.
    5. Generates dense embeddings and saves chunks in persistent ChromaDB.
    6. Updates/reloads the dynamic BM25 index so chunks are immediately retrievable.

    Args:
        file_bytes: Raw binary content of the file.
        filename: Name of the uploaded file.
        vector_store: Optional ChromaVectorStore instance.
        bm25_index: Optional DynamicBM25Index instance.
        reindex: Whether to re-index existing document chunks.

    Returns:
        Dictionary matching DocumentUploadResponse schema.

    Raises:
        ValueError: For extraction or validation errors.
    """
    clean_filename = Path(filename).name
    doc_id = compute_document_hash(file_bytes)

    if vector_store is None:
        vector_store = get_vector_store()
    if bm25_index is None:
        bm25_index = get_dynamic_bm25_index()

    exists = vector_store.document_exists(doc_id)

    # Duplicate prevention: Check if document is already stored
    if exists and not reindex:
        logger.info(f"Document '{clean_filename}' ({doc_id}) is already indexed. Skipping.")
        return {
            "status": "already_exists",
            "document_id": doc_id,
            "filename": clean_filename,
            "chunks_created": 0,
            "message": f"Document '{clean_filename}' is already indexed in the knowledge base.",
        }

    # Extract and chunk BEFORE deleting existing chunks so extraction/chunking errors
    # never cause data loss on re-indexing.
    pages = extract_text_from_file(file_bytes=file_bytes, filename=clean_filename)

    chunks = chunk_document(
        pages=pages,
        document_id=doc_id,
        filename=clean_filename,
    )

    if not chunks:
        raise ValueError("Document contains no chunks after processing.")

    if exists and reindex:
        logger.info(f"Re-indexing requested for '{clean_filename}' ({doc_id}). Deleting previous chunks...")
        vector_store.delete_document_chunks(doc_id)

    # Store chunks and embeddings in ChromaDB
    vector_store.add_chunks(chunks)

    # If reindexing, reload BM25 index cleanly from store to prevent stale or duplicate entries
    if reindex:
        bm25_index.reload_from_store(vector_store)
    else:
        # Incremental BM25 index update
        bm25_index.add_chunks(chunks)

    action_label = "re-indexed" if (exists and reindex) else "indexed"
    logger.info(
        f"Document '{clean_filename}' ({doc_id}) successfully {action_label} "
        f"into {len(chunks)} structure-aware chunk(s)."
    )

    return {
        "status": "reindexed" if (exists and reindex) else "success",
        "document_id": doc_id,
        "filename": clean_filename,
        "chunks_created": len(chunks),
        "message": f"Document '{clean_filename}' successfully processed and {action_label} into {len(chunks)} chunks.",
    }


def reindex_document_by_id(
    document_id: str,
    vector_store: ChromaVectorStore | None = None,
    bm25_index: DynamicBM25Index | None = None,
) -> Dict[str, Any]:
    """Re-indexes an existing document stored in ChromaDB using structure-aware chunking.

    Reconstructs document text per page from existing stored chunks, deletes previous
    chunks from ChromaDB, re-chunks using structure-aware chunking, regenerates embeddings,
    and updates the dynamic BM25 index.

    Args:
        document_id: Document ID to re-index.
        vector_store: Optional ChromaVectorStore instance.
        bm25_index: Optional DynamicBM25Index instance.

    Returns:
        Dictionary matching DocumentUploadResponse schema.

    Raises:
        ValueError: If document_id is not found in the vector store.
    """
    if vector_store is None:
        vector_store = get_vector_store()
    if bm25_index is None:
        bm25_index = get_dynamic_bm25_index()

    existing_chunks = vector_store.get_document_chunks(document_id)
    if not existing_chunks:
        raise ValueError(f"Document with ID '{document_id}' not found in the vector store.")

    filename = existing_chunks[0]["metadata"].get("filename", "unknown_document")

    # Group existing chunks by page_number
    pages_map: Dict[int, List[Dict[str, Any]]] = {}
    for c in existing_chunks:
        page_num = c["metadata"].get("page_number", 1) or 1
        pages_map.setdefault(page_num, []).append(c)

    # Reconstruct text per page
    reconstructed_pages: List[Tuple[int, str]] = []
    for page_num in sorted(pages_map.keys()):
        page_chunks = pages_map[page_num]
        page_chunks.sort(key=lambda x: x.get("chunk_index", 0))

        page_text = ""
        current_sec = None
        for c in page_chunks:
            sec = c["metadata"].get("section", "")
            raw_t = c["text"]
            if raw_t.startswith("[Section:"):
                body_t = raw_t.split("\n", 1)[-1].strip()
            else:
                body_t = raw_t.strip()

            if sec and sec != current_sec:
                page_text += f"\n\n{sec}\n{body_t}"
                current_sec = sec
            else:
                # Merge overlapping body_t
                matched_overlap = False
                for overlap_len in range(min(len(page_text), len(body_t)), 0, -1):
                    if page_text.endswith(body_t[:overlap_len]):
                        page_text += body_t[overlap_len:]
                        matched_overlap = True
                        break
                if not matched_overlap:
                    page_text += "\n" + body_t

        reconstructed_pages.append((page_num, page_text.strip()))

    # Re-chunk BEFORE deleting old chunks so failure cannot cause data loss
    new_chunks = chunk_document(
        pages=reconstructed_pages,
        document_id=document_id,
        filename=filename,
    )

    if not new_chunks:
        raise ValueError("Failed to produce chunks during re-indexing.")

    # Delete previous chunks from ChromaDB only after new chunks are ready
    deleted_count = vector_store.delete_document_chunks(document_id)
    logger.info(f"Removed {deleted_count} old chunk(s) for document_id '{document_id}'.")

    # Save new chunks and embeddings to ChromaDB
    vector_store.add_chunks(new_chunks)

    # Reload BM25 index cleanly from ChromaDB
    bm25_index.reload_from_store(vector_store)

    logger.info(
        f"Document '{filename}' ({document_id}) successfully re-indexed into {len(new_chunks)} chunks."
    )

    return {
        "status": "reindexed",
        "document_id": document_id,
        "filename": filename,
        "chunks_created": len(new_chunks),
        "message": f"Document '{filename}' successfully re-indexed into {len(new_chunks)} structure-aware chunks.",
    }
