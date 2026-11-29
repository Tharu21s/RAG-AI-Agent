"""Retrieval algorithms package for keyword, BM25, semantic, and hybrid search with ChromaDB and RRF."""

from app.retrieval.bm25_search import (
    BM25Searcher,
    DynamicBM25Index,
    bm25_search,
    get_dynamic_bm25_index,
    reset_dynamic_bm25_index,
)
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.embeddings import (
    compute_cosine_similarity,
    generate_embedding,
    generate_query_embedding,
    generate_text_embeddings,
    get_embedding_dimension,
    get_embedding_model,
)
from app.retrieval.hybrid import fuse_hybrid_results, normalize_keyword_score
from app.retrieval.keyword_search import keyword_search, tokenize
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.semantic_search import (
    cosine_similarity,
    semantic_search,
)
from app.retrieval.vector_store import (
    ChromaVectorStore,
    generate_document_id,
    get_vector_store,
)

__all__ = [
    "DEFAULT_DATASET",
    "tokenize",
    "keyword_search",
    "bm25_search",
    "BM25Searcher",
    "reciprocal_rank_fusion",
    "normalize_keyword_score",
    "fuse_hybrid_results",
    "get_embedding_model",
    "get_embedding_dimension",
    "generate_embedding",
    "generate_query_embedding",
    "generate_text_embeddings",
    "compute_cosine_similarity",
    "cosine_similarity",
    "semantic_search",
    "ChromaVectorStore",
    "generate_document_id",
    "get_vector_store",
]
