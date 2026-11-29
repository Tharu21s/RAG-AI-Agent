"""Hybrid search rank fusion module.

Combines semantic similarity scores (cosine similarity in [0.0, 1.0])
with normalized keyword search scores (token overlap ratio in [0.0, 1.0])
using an explainable Normalized Score Fusion model.
"""

from typing import Any, Dict, List, Sequence
from app.retrieval.keyword_search import tokenize


def normalize_keyword_score(raw_score: float, query: str) -> float:
    """Normalizes raw keyword hit count to [0.0, 1.0] based on unique query tokens.

    Args:
        raw_score: Number of matching query tokens in the document.
        query: User search query.

    Returns:
        Float score between 0.0 and 1.0 representing keyword recall.
    """
    query_tokens = set(tokenize(query))
    if not query_tokens:
        return 0.0
    return min(1.0, max(0.0, raw_score / len(query_tokens)))


def fuse_hybrid_results(
    semantic_results: Sequence[Dict[str, Any]],
    keyword_results: Sequence[Dict[str, Any]],
    query: str,
    alpha: float = 0.5,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Fuses semantic and keyword retrieval results using Normalized Score Fusion.

    Instead of comparing raw integer term counts directly with cosine similarity scores,
    keyword hits are normalized to [0.0, 1.0] (fraction of query terms matched),
    and a weighted linear combination is computed:

        fused_score = alpha * semantic_score + (1.0 - alpha) * normalized_keyword_score

    Args:
        semantic_results: Candidates from semantic search with cosine similarity in [0.0, 1.0].
        keyword_results: Candidates from keyword search with raw term counts.
        query: User search query used for normalizing keyword scores.
        alpha: Weight given to semantic score (0.0 to 1.0). Defaults to 0.5 (equal balance).
        top_k: Maximum number of top fused candidates to return.

    Returns:
        Deduplicated, ranked candidate list with normalized fused scores in [0.0, 1.0].
    """
    semantic_map: Dict[str, float] = {
        item["text"]: float(item["score"]) for item in semantic_results
    }
    keyword_map: Dict[str, float] = {
        item["text"]: float(item["score"]) for item in keyword_results
    }

    # Unique list of all retrieved candidate documents across both tools
    all_docs = list(dict.fromkeys(list(semantic_map.keys()) + list(keyword_map.keys())))

    fused_candidates: List[Dict[str, Any]] = []
    for doc in all_docs:
        sem_score = semantic_map.get(doc, 0.0)
        raw_kw = keyword_map.get(doc, 0.0)
        norm_kw = normalize_keyword_score(raw_kw, query)

        fused_score = (alpha * sem_score) + ((1.0 - alpha) * norm_kw)
        fused_candidates.append({
            "text": doc,
            "score": round(fused_score, 4),
            "source": "local",
            "semantic_score": round(sem_score, 4),
            "keyword_score_norm": round(norm_kw, 4),
        })

    # Sort candidates by fused score descending
    fused_candidates.sort(key=lambda item: item["score"], reverse=True)
    return fused_candidates[:top_k]
