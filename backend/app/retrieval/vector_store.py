"""ChromaDB Vector Store module.

Provides persistent vector storage for document embeddings using ChromaDB.
Integrates directly with the Sentence Transformers embedding module,
guarantees persistence across restarts, prevents duplicate documents,
and avoids redundant embedding computation.
"""

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Sequence
import chromadb
from chromadb.api.models.Collection import Collection
from app.config import settings
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.embeddings import generate_query_embedding, generate_text_embeddings

logger = logging.getLogger("reasoning_agent.vector_store")


def generate_document_id(text: str) -> str:
    """Generates a deterministic document ID based on the document text content."""
    clean_text = text.strip()
    return f"doc_{hashlib.sha256(clean_text.encode('utf-8')).hexdigest()[:16]}"


class ChromaVectorStore:
    """Persistent ChromaDB vector database manager."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        if persist_directory is None:
            persist_directory = settings.CHROMA_PERSIST_DIRECTORY
        if collection_name is None:
            collection_name = settings.CHROMA_COLLECTION_NAME

        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        logger.info(
            f"Initializing Persistent ChromaDB client at '{self.persist_directory}' "
            f"for collection '{self.collection_name}'"
        )
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        self.collection: Collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"ChromaDB collection '{self.collection_name}' ready. "
            f"Current document count: {self.collection.count()}"
        )

    def count(self) -> int:
        """Returns the number of documents stored in the collection."""
        return self.collection.count()

    def add_documents(
        self,
        documents: Sequence[str],
        ids: Sequence[str] | None = None,
    ) -> List[str]:
        """Adds documents to ChromaDB if they do not already exist.

        - Stores document IDs, text, and dense embeddings.
        - Prevents duplicate documents.
        - Generates embeddings only for newly added documents.

        Args:
            documents: Sequence of document text strings.
            ids: Optional explicit IDs. If omitted, deterministic hashes are generated.

        Returns:
            List of IDs for newly added documents.
        """
        valid_pairs: List[tuple[str, str]] = []
        seen_batch_ids: set[str] = set()
        for idx, doc in enumerate(documents):
            clean_text = doc.strip() if doc and doc.strip() else ""
            if not clean_text:
                continue
            doc_id = ids[idx] if (ids and idx < len(ids)) else generate_document_id(clean_text)
            if doc_id in seen_batch_ids:
                continue
            seen_batch_ids.add(doc_id)
            valid_pairs.append((doc_id, clean_text))

        if not valid_pairs:
            return []

        candidate_ids = [p[0] for p in valid_pairs]
        existing = self.collection.get(ids=candidate_ids)
        existing_ids = set(existing["ids"]) if existing and "ids" in existing else set()

        new_pairs = [p for p in valid_pairs if p[0] not in existing_ids]
        if not new_pairs:
            logger.debug("All documents already exist in ChromaDB collection. Skipping embedding generation.")
            return []

        new_ids = [p[0] for p in new_pairs]
        new_texts = [p[1] for p in new_pairs]

        logger.info(f"Generating Sentence Transformer embeddings for {len(new_texts)} new document(s)...")
        embeddings = generate_text_embeddings(new_texts)

        self.collection.add(
            ids=new_ids,
            documents=new_texts,
            embeddings=embeddings.tolist(),
        )
        logger.info(f"Successfully added {len(new_ids)} new document(s) to ChromaDB collection.")
        return new_ids

    def add_chunks(
        self,
        chunks: Sequence[Any],
    ) -> List[str]:
        """Adds document chunks and their embeddings to ChromaDB with metadata.

        Args:
            chunks: Sequence of DocumentChunk objects or dicts with text, chunk_id, metadata.

        Returns:
            List of IDs for newly added chunks.
        """
        valid_chunks = []
        seen_batch_ids: set[str] = set()
        for c in chunks:
            text = c.text if hasattr(c, "text") else c["text"]
            chunk_id = c.chunk_id if hasattr(c, "chunk_id") else c["chunk_id"]
            metadata = c.metadata if hasattr(c, "metadata") else c.get("metadata", {})
            if text and text.strip() and chunk_id not in seen_batch_ids:
                seen_batch_ids.add(chunk_id)
                valid_chunks.append((chunk_id, text.strip(), metadata))

        if not valid_chunks:
            return []

        candidate_ids = [c[0] for c in valid_chunks]
        existing = self.collection.get(ids=candidate_ids)
        existing_ids = set(existing["ids"]) if existing and "ids" in existing else set()

        new_chunks = [c for c in valid_chunks if c[0] not in existing_ids]
        if not new_chunks:
            logger.debug("All chunks already exist in ChromaDB collection.")
            return []

        new_ids = [c[0] for c in new_chunks]
        new_texts = [c[1] for c in new_chunks]
        new_metas = [c[2] for c in new_chunks]

        logger.info(f"Generating Sentence Transformer embeddings for {len(new_texts)} new chunk(s)...")
        embeddings = generate_text_embeddings(new_texts)

        self.collection.add(
            ids=new_ids,
            documents=new_texts,
            embeddings=embeddings.tolist(),
            metadatas=new_metas,
        )
        logger.info(f"Successfully added {len(new_ids)} new chunk(s) to ChromaDB collection.")
        return new_ids

    def document_exists(self, document_id: str) -> bool:
        """Checks if a document with the given document_id is already in the collection."""
        try:
            res = self.collection.get(where={"document_id": document_id}, limit=1)
            return bool(res and res.get("ids"))
        except Exception as exc:
            logger.warning(f"Error checking existence of document_id '{document_id}': {exc}")
            return False

    def delete_document_chunks(self, document_id: str) -> int:
        """Deletes all chunks associated with a specific document_id from the collection.

        Args:
            document_id: Unique document identifier whose chunks should be removed.

        Returns:
            Number of deleted chunks.
        """
        try:
            res = self.collection.get(where={"document_id": document_id})
            ids_to_delete = res.get("ids", []) if res else []
            if not ids_to_delete:
                logger.debug(f"No existing chunks found in ChromaDB for document_id '{document_id}'.")
                return 0

            self.collection.delete(ids=ids_to_delete)
            logger.info(
                f"Successfully deleted {len(ids_to_delete)} chunk(s) for document_id '{document_id}' from ChromaDB."
            )
            return len(ids_to_delete)
        except Exception as exc:
            logger.error(f"Error deleting chunks for document_id '{document_id}' from ChromaDB: {exc}")
            raise

    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Retrieves all chunks and metadata for a given document_id, sorted by chunk_index."""
        try:
            res = self.collection.get(
                where={"document_id": document_id},
                include=["documents", "metadatas"],
            )
            if not res or not res.get("documents"):
                return []
            items = []
            docs = res["documents"]
            metas = res.get("metadatas") or [{} for _ in docs]
            ids = res.get("ids") or ["" for _ in docs]
            for doc_id, text, meta in zip(ids, docs, metas):
                items.append({
                    "id": doc_id,
                    "text": text,
                    "metadata": meta or {},
                    "chunk_index": (meta or {}).get("chunk_index", 0),
                })
            items.sort(key=lambda x: x["chunk_index"])
            return items
        except Exception as exc:
            logger.error(f"Error fetching chunks for document_id '{document_id}': {exc}")
            return []

    def get_all_documents_with_metadata(self) -> List[Dict[str, Any]]:
        """Retrieves all documents and their associated metadata from the collection."""
        res = self.collection.get(include=["documents", "metadatas"])
        if not res or not res.get("documents"):
            return []
        docs = res["documents"]
        metas = res.get("metadatas") or [{} for _ in docs]
        ids = res.get("ids") or ["" for _ in docs]
        return [
            {"id": doc_id, "text": text, "metadata": meta or {}}
            for doc_id, text, meta in zip(ids, docs, metas)
        ]

    def get_indexed_documents(self) -> List[Dict[str, Any]]:
        """Returns summarized metadata for all unique indexed documents in the collection."""
        all_docs = self.get_all_documents_with_metadata()
        docs_by_id: Dict[str, Dict[str, Any]] = {}

        for item in all_docs:
            meta = item.get("metadata") or {}
            doc_id = meta.get("document_id")
            filename = meta.get("filename") or meta.get("source")

            # Skip the 5 default sample texts if they don't have document_id
            if not doc_id and not filename:
                continue

            if not doc_id:
                doc_id = f"doc_{str(item['id'])[:16]}"
            if not filename:
                filename = "system_knowledge_base"

            if doc_id not in docs_by_id:
                docs_by_id[doc_id] = {
                    "document_id": doc_id,
                    "filename": filename,
                    "chunks": 0,
                    "page_count": 1,
                    "sections": set(),
                    "status": "indexed",
                    "timestamp": "Persisted in ChromaDB",
                }

            entry = docs_by_id[doc_id]
            entry["chunks"] += 1
            page_num = meta.get("page_number")
            if page_num and isinstance(page_num, int):
                entry["page_count"] = max(entry["page_count"], page_num)
            sec = meta.get("section")
            if sec:
                entry["sections"].add(sec)

        results = []
        for entry in docs_by_id.values():
            entry["sections"] = sorted(list(entry["sections"]))
            results.append(entry)

        return results

    def ensure_dataset_loaded(self, dataset: Sequence[str] | None = None) -> None:
        """Loads the dataset into ChromaDB if not already present."""
        if dataset is None:
            dataset = DEFAULT_DATASET
        self.add_documents(dataset)

    def query_similar(
        self,
        query: str,
        n_results: int = 3,
        filter_dataset: Sequence[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """Queries ChromaDB using Sentence Transformers query embedding.

        Converts ChromaDB cosine distance into normalized similarity scores:
            similarity = max(0.0, 1.0 - distance)

        Args:
            query: User search query.
            n_results: Maximum number of candidate results.
            filter_dataset: Optional sequence of document texts to restrict results to.

        Returns:
            List of candidate dictionaries with 'text' and 'score', sorted descending.
        """
        if not query or not query.strip():
            docs = list(filter_dataset) if filter_dataset is not None else list(DEFAULT_DATASET)
            return [{"text": d, "score": 0.0} for d in docs[:n_results]]

        total_docs = self.collection.count()
        if total_docs == 0:
            return []

        q_emb = generate_query_embedding(query)
        query_k = total_docs if filter_dataset is not None else min(n_results, total_docs)

        chroma_res = self.collection.query(
            query_embeddings=[q_emb.tolist()],
            n_results=query_k,
            include=["documents", "distances", "metadatas"],
        )

        matched_docs = chroma_res["documents"][0] if chroma_res.get("documents") else []
        matched_dists = chroma_res["distances"][0] if chroma_res.get("distances") else []
        matched_metas = chroma_res["metadatas"][0] if chroma_res.get("metadatas") else []

        target_set = set(filter_dataset) if filter_dataset is not None else None

        results: List[Dict[str, Any]] = []
        for idx, (doc_text, dist) in enumerate(zip(matched_docs, matched_dists)):
            if target_set is not None and doc_text not in target_set:
                continue
            # Cosine distance to similarity: clamp strictly to [0.0, 1.0]
            score = min(1.0, max(0.0, float(1.0 - dist)))
            meta = (
                matched_metas[idx]
                if (matched_metas and idx < len(matched_metas) and matched_metas[idx])
                else {}
            )
            source = meta.get("source", meta.get("filename", "local"))
            results.append({
                "text": doc_text,
                "score": round(score, 4),
                "source": source,
                "metadata": meta,
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:n_results]

    def reset_collection(self) -> None:
        """Deletes and recreates the collection (used for test isolation)."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )


_VECTOR_STORE_INSTANCE: ChromaVectorStore | None = None
_VECTOR_STORE_LOCK = threading.Lock()


def get_vector_store(
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
) -> ChromaVectorStore:
    """Returns the singleton ChromaVectorStore instance or creates a configured instance."""
    global _VECTOR_STORE_INSTANCE
    if persist_directory is not None or collection_name is not None:
        return ChromaVectorStore(
            persist_directory=persist_directory,
            collection_name=collection_name,
        )
    if _VECTOR_STORE_INSTANCE is None:
        with _VECTOR_STORE_LOCK:
            if _VECTOR_STORE_INSTANCE is None:
                _VECTOR_STORE_INSTANCE = ChromaVectorStore()
    return _VECTOR_STORE_INSTANCE
