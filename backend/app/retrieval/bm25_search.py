"""BM25 lexical retrieval module using rank-bm25 (BM25Okapi).

Provides token-based probabilistic relevance ranking over document corpora.
Supports dynamic index updates for ingested documents, deduplication,
and reloading from persistent ChromaDB storage on application startup.
"""

import logging
import threading
from typing import Any, Dict, List, Sequence, Set
from rank_bm25 import BM25Okapi
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.keyword_search import tokenize

logger = logging.getLogger("reasoning_agent.retrieval.bm25")


# Query stop words that should not dominate lexical ranking in small document collections
QUERY_STOP_WORDS: Set[str] = {
    "what", "have", "i", "on", "a", "an", "the", "in", "at", "to", "for",
    "of", "with", "is", "are", "was", "were", "do", "does", "did", "my",
    "me", "by", "from", "and", "or", "so", "about", "how", "where", "can",
    "this", "that", "these", "those", "you", "your", "it", "its", "tell",
}


class BM25Searcher:
    """Manages BM25Okapi indexing and search over a text corpus."""

    def __init__(self, corpus: Sequence[str] | None = None) -> None:
        self.corpus: List[str] = list(corpus) if corpus is not None else list(DEFAULT_DATASET)
        self.tokenized_corpus: List[List[str]] = [tokenize(doc) for doc in self.corpus]
        self._bm25: BM25Okapi | None = None
        if self.tokenized_corpus and any(self.tokenized_corpus):
            self._bm25 = BM25Okapi(self.tokenized_corpus)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Searches corpus using BM25Okapi.

        Args:
            query: User search query.
            top_k: Maximum number of top documents to return.

        Returns:
            List of candidate dictionaries with 'text' and 'score', sorted descending.
        """
        if not self.corpus or self._bm25 is None:
            return []

        clean_query = query.strip() if query else ""
        if not clean_query:
            return [{"text": doc, "score": 0.0} for doc in self.corpus[:top_k]]

        query_tokens = tokenize(clean_query)
        if not query_tokens:
            return [{"text": doc, "score": 0.0} for doc in self.corpus[:top_k]]

        # Filter stop words from query if content tokens remain to prevent generic function words from skewing IDF
        content_tokens = [t for t in query_tokens if t not in QUERY_STOP_WORDS]
        effective_tokens = content_tokens if content_tokens else query_tokens

        doc_scores = self._bm25.get_scores(effective_tokens)

        results: List[Dict[str, Any]] = []
        for doc_text, score in zip(self.corpus, doc_scores):
            results.append({
                "text": doc_text,
                "score": round(max(0.0, float(score)), 4),
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]


class DynamicBM25Index:
    """Dynamic BM25 index that supports incremental document/chunk ingestion.

    Maintains document text, source, and chunk metadata. Prevents duplicate
    chunks in the BM25 corpus and can reload persisted documents from ChromaDB.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.entries: List[Dict[str, Any]] = []
        self.seen_texts: Set[str] = set()
        self._bm25: BM25Okapi | None = None
        # Initialize with DEFAULT_DATASET
        self.add_documents(DEFAULT_DATASET, source="local")

    def count(self) -> int:
        """Returns the number of documents in the BM25 index."""
        with self._lock:
            return len(self.entries)

    def add_documents(
        self,
        documents: Sequence[str],
        source: str = "local",
        metadatas: Sequence[Dict[str, Any]] | None = None,
    ) -> int:
        """Adds documents to the corpus without duplicates, then rebuilds the index.

        Args:
            documents: Sequence of document text strings.
            source: Document source label.
            metadatas: Optional sequence of metadata dicts corresponding to documents.

        Returns:
            Number of newly added documents.
        """
        with self._lock:
            added_count = 0
            for idx, doc in enumerate(documents):
                clean_doc = doc.strip() if doc and doc.strip() else ""
                if not clean_doc or clean_doc in self.seen_texts:
                    continue
                self.seen_texts.add(clean_doc)
                meta = (
                    metadatas[idx]
                    if (metadatas and idx < len(metadatas) and metadatas[idx])
                    else {}
                )
                item_source = meta.get("source", meta.get("filename", source))
                self.entries.append({
                    "text": clean_doc,
                    "source": item_source,
                    "metadata": meta,
                })
                added_count += 1

            if added_count > 0 or (self._bm25 is None and self.entries):
                self._rebuild_index()

            return added_count

    def add_chunks(self, chunks: Sequence[Any]) -> int:
        """Adds DocumentChunk objects or chunk dicts with metadata to BM25 index.

        Args:
            chunks: Sequence of DocumentChunk objects or dicts.

        Returns:
            Number of newly added chunks.
        """
        texts = []
        metas = []
        for c in chunks:
            t = c.text if hasattr(c, "text") else c["text"]
            m = c.metadata if hasattr(c, "metadata") else c.get("metadata", {})
            texts.append(t)
            metas.append(m)
        return self.add_documents(texts, source="upload", metadatas=metas)

    def _rebuild_index(self) -> None:
        """Rebuilds the BM25Okapi index from the current entries."""
        if not self.entries:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize(entry["text"]) for entry in self.entries]
        self._bm25 = BM25Okapi(tokenized_corpus)
        logger.debug(f"Dynamic BM25 index rebuilt with {len(self.entries)} document(s).")

    def reload_from_store(self, store: Any) -> None:
        """Atomically reloads all persistent documents and chunks from ChromaDB.

        Builds the new entries and BM25 index off-lock or under lock before swapping
        references so concurrent readers never observe a half-cleared index.

        Args:
            store: ChromaVectorStore instance.
        """
        stored_items = store.get_all_documents_with_metadata()

        new_entries: List[Dict[str, Any]] = []
        new_seen: Set[str] = set()

        def _append_unique(docs: Sequence[str], default_source: str, metas: Sequence[Dict[str, Any]] | None = None) -> None:
            for idx, doc in enumerate(docs):
                clean_doc = doc.strip() if doc and doc.strip() else ""
                if not clean_doc or clean_doc in new_seen:
                    continue
                new_seen.add(clean_doc)
                meta = (
                    metas[idx]
                    if (metas and idx < len(metas) and metas[idx])
                    else {}
                )
                item_source = meta.get("source", meta.get("filename", default_source))
                new_entries.append({
                    "text": clean_doc,
                    "source": item_source,
                    "metadata": meta,
                })

        _append_unique(DEFAULT_DATASET, "local")
        _append_unique(
            [item["text"] for item in stored_items],
            "local",
            [item.get("metadata", {}) for item in stored_items],
        )

        tokenized_corpus = [tokenize(entry["text"]) for entry in new_entries]
        new_bm25 = BM25Okapi(tokenized_corpus) if new_entries else None

        with self._lock:
            self.entries = new_entries
            self.seen_texts = new_seen
            self._bm25 = new_bm25

        logger.info(
            f"Dynamic BM25 index successfully reloaded from ChromaDB. "
            f"Total documents: {len(new_entries)}"
        )

    def get_all_texts(self) -> List[str]:
        """Returns all text documents currently in the BM25 index."""
        with self._lock:
            return [entry["text"] for entry in self.entries]

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Searches the dynamic corpus using BM25Okapi (thread-safe).

        Args:
            query: User search query.
            top_k: Maximum number of top candidates to return.

        Returns:
            List of candidate dictionaries with text, score, source, and metadata.
        """
        with self._lock:
            entries_snapshot = list(self.entries)
            bm25_snapshot = self._bm25

        if not entries_snapshot or bm25_snapshot is None:
            return []

        clean_query = query.strip() if query else ""
        if not clean_query:
            return [
                {
                    "text": entry["text"],
                    "score": 0.0,
                    "source": entry["source"],
                    "metadata": entry["metadata"],
                }
                for entry in entries_snapshot[:top_k]
            ]

        query_tokens = tokenize(clean_query)
        if not query_tokens:
            return [
                {
                    "text": entry["text"],
                    "score": 0.0,
                    "source": entry["source"],
                    "metadata": entry["metadata"],
                }
                for entry in entries_snapshot[:top_k]
            ]

        # Filter stop words from query if content tokens remain to prevent generic function words from skewing IDF
        content_tokens = [t for t in query_tokens if t not in QUERY_STOP_WORDS]
        effective_tokens = content_tokens if content_tokens else query_tokens

        doc_scores = bm25_snapshot.get_scores(effective_tokens)
        results: List[Dict[str, Any]] = []
        for entry, score in zip(entries_snapshot, doc_scores):
            results.append({
                "text": entry["text"],
                "score": round(max(0.0, float(score)), 4),
                "source": entry["source"],
                "metadata": entry["metadata"],
            })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]


_DYNAMIC_BM25_INDEX: DynamicBM25Index | None = None
_DYNAMIC_BM25_LOCK = threading.Lock()


def get_dynamic_bm25_index() -> DynamicBM25Index:
    """Returns the singleton DynamicBM25Index instance, auto-synced with ChromaDB."""
    global _DYNAMIC_BM25_INDEX
    if _DYNAMIC_BM25_INDEX is None:
        with _DYNAMIC_BM25_LOCK:
            if _DYNAMIC_BM25_INDEX is None:
                index = DynamicBM25Index()
                try:
                    from app.retrieval.vector_store import get_vector_store
                    store = get_vector_store()
                    index.reload_from_store(store)
                except Exception as exc:
                    logger.debug(f"Initial BM25 ChromaDB sync skipped: {exc}")
                _DYNAMIC_BM25_INDEX = index
    return _DYNAMIC_BM25_INDEX


def reset_dynamic_bm25_index() -> None:
    """Resets the singleton DynamicBM25Index (used for test isolation)."""
    global _DYNAMIC_BM25_INDEX
    with _DYNAMIC_BM25_LOCK:
        _DYNAMIC_BM25_INDEX = DynamicBM25Index()


def bm25_search(
    query: str,
    dataset: Sequence[str] | None = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Convenience function performing BM25Okapi search.

    If dataset is None, searches the singleton dynamic BM25 index.
    If a custom dataset is provided, builds a temporary BM25Searcher.

    Args:
        query: User search query string.
        dataset: Target document corpus. If None, queries DynamicBM25Index.
        top_k: Maximum number of candidates to return.

    Returns:
        List of candidate dictionaries with 'text' and 'score', sorted descending.
    """
    if dataset is not None and len(dataset) == 0:
        return []

    if dataset is None:
        return get_dynamic_bm25_index().search(query=query, top_k=top_k)

    searcher = BM25Searcher(corpus=dataset)
    return searcher.search(query=query, top_k=top_k)
