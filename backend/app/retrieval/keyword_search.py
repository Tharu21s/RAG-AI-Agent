"""Keyword search module.

Matches query terms against documents in the dataset using token-based matching
and ranks documents by the count of matching query tokens.
Ensures substring false positives (e.g., 'hi' matching 'this') do not occur.
"""

import re
from typing import Any, Dict, List, Sequence, Set
from app.retrieval.dataset import DEFAULT_DATASET


def tokenize(text: str) -> List[str]:
    """Tokenizes text into lowercase alphanumeric words.

    Args:
        text: Input string to tokenize.

    Returns:
        List of non-empty lowercase word tokens.
    """
    return [token for token in re.split(r"\W+", text.lower()) if token]


def keyword_search(
    query: str,
    dataset: Sequence[str] | None = None,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Performs token-based keyword search on the dataset.

    Each document is scored by counting how many unique query tokens are present
    in the document's token set. Substring matching is explicitly prevented.

    Args:
        query: User search query.
        dataset: Target document collection. Defaults to DEFAULT_DATASET.
        top_k: Maximum number of top candidates to return.

    Returns:
        List of candidate dictionaries with 'text' and 'score', sorted descending.
    """
    if dataset is None:
        dataset = DEFAULT_DATASET

    query_tokens = tokenize(query)
    # Use unique query tokens to score how many distinct query terms match
    unique_query_tokens = set(query_tokens)

    results: List[Dict[str, Any]] = []
    for text in dataset:
        doc_tokens: Set[str] = set(tokenize(text))
        if unique_query_tokens:
            score = float(sum(1 for token in unique_query_tokens if token in doc_tokens))
        else:
            score = 0.0
        results.append({"text": text, "score": score})

    # Sort descending by score
    results.sort(key=lambda item: item["score"], reverse=True)
    return results[:top_k]
