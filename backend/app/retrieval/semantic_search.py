"""Semantic search module powered by ChromaDB persistent vector storage.

Uses Sentence Transformers (all-MiniLM-L6-v2) to generate embeddings,
stores and queries them via ChromaDB, and ranks candidates based on cosine similarity.
Preserves the existing semantic search interface for the orchestrator and hybrid retrieval.
"""

from typing import Any, Dict, List, Sequence
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.embeddings import compute_cosine_similarity
from app.retrieval.vector_store import ChromaVectorStore, get_vector_store

# Export alias for backwards compatibility
cosine_similarity = compute_cosine_similarity


def semantic_search(
    query: str,
    dataset: Sequence[str] | None = None,
    top_k: int = 3,
    vector_store: ChromaVectorStore | None = None,
) -> List[Dict[str, Any]]:
    """Performs semantic search using ChromaDB persistent vector storage.

    1. Accesses the ChromaDB persistent vector store.
    2. Ensures the required document collection is stored.
    3. Queries ChromaDB using Sentence Transformer query embedding.
    4. Converts cosine distance to similarity score in [0.0, 1.0].
    5. Returns ranked documents with similarity scores.

    Args:
        query: User search query.
        dataset: Document collection. Defaults to DEFAULT_DATASET.
        top_k: Number of top candidates to return.
        vector_store: Optional vector store instance (useful for testing with custom path).

    Returns:
        List of candidate dictionaries with 'text' and 'score', sorted descending.
    """
    if vector_store is None:
        vector_store = get_vector_store()

    if dataset is None:
        vector_store.ensure_dataset_loaded(DEFAULT_DATASET)
        return vector_store.query_similar(
            query=query,
            n_results=top_k,
            filter_dataset=None,
        )
    else:
        vector_store.add_documents(dataset)
        return vector_store.query_similar(
            query=query,
            n_results=top_k,
            filter_dataset=dataset,
        )
