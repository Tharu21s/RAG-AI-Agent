"""Reciprocal Rank Fusion (RRF) module.

Combines rankings from multiple heterogeneous retrieval systems
(e.g., BM25 lexical ranking and Sentence Transformers dense ranking)
using the reciprocal rank formula:

    RRF_score(d) = sum(1 / (k + rank_m(d)))

Avoids direct score addition of incompatible score distributions,
deduplicates results, and produces robust hybrid rankings.
"""

from typing import Any, Dict, List, Sequence


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Dict[str, Any]]],
    k: int = 60,
    top_k: int = 3,
    min_score_filter: float = 0.0,
) -> List[Dict[str, Any]]:
    """Fuses multiple ranked candidate lists using Reciprocal Rank Fusion.

    Formula:
        RRF_score(d) = sum_{m in ranked_lists} (1 / (k + rank_m(d)))

    Args:
        ranked_lists: Sequence of ranked lists (e.g., [bm25_results, dense_results]).
            Each list contains dicts with at least 'text' and 'score'.
        k: Smoothing constant parameter, default 60.
        top_k: Maximum number of merged results to return.
        min_score_filter: Threshold below which raw scores are not assigned a rank.

    Returns:
        Deduplicated list of candidate dictionaries sorted descending by RRF score.
    """
    if not ranked_lists:
        return []

    rrf_scores: Dict[str, float] = {}
    doc_ranks: Dict[str, List[int]] = {}
    doc_sources: Dict[str, str] = {}
    doc_raw_scores: Dict[str, List[float]] = {}
    doc_metadatas: Dict[str, Dict[str, Any]] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        current_rank = 1
        for item in ranked_list:
            text = item.get("text", "")
            raw_score = float(item.get("score", 0.0))
            source = item.get("source", "local")
            meta = item.get("metadata", {})

            # Documents scoring <= min_score_filter (when positive threshold set) are omitted from ranking
            if min_score_filter > 0.0 and raw_score <= min_score_filter:
                continue

            if text not in rrf_scores:
                rrf_scores[text] = 0.0
                doc_ranks[text] = []
                doc_sources[text] = source
                doc_raw_scores[text] = []
                doc_metadatas[text] = meta
            elif not doc_metadatas[text] and meta:
                doc_metadatas[text] = meta

            rrf_contribution = 1.0 / (k + current_rank)
            rrf_scores[text] += rrf_contribution
            doc_ranks[text].append(current_rank)
            doc_raw_scores[text].append(raw_score)
            current_rank += 1

    # Theoretical maximum RRF score when a document is rank 1 in all non-empty lists
    num_active_lists = max(1, sum(1 for lst in ranked_lists if len(lst) > 0))
    max_possible_rrf = num_active_lists / (k + 1)

    fused_results: List[Dict[str, Any]] = []
    for text, rrf_score in rrf_scores.items():
        norm_score = min(1.0, max(0.0, rrf_score / max_possible_rrf)) if max_possible_rrf > 0 else 0.0
        fused_results.append({
            "text": text,
            "score": round(rrf_score, 6),
            "rrf_score": round(rrf_score, 6),
            "normalized_score": round(norm_score, 4),
            "source": doc_sources.get(text, "local"),
            "metadata": doc_metadatas.get(text, {}),
            "ranks": doc_ranks.get(text, []),
            "raw_scores": doc_raw_scores.get(text, []),
        })

    # Sort descending by RRF score
    fused_results.sort(key=lambda item: item["rrf_score"], reverse=True)
    return fused_results[:top_k]
