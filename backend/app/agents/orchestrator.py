"""Agent orchestrator module.

Coordinates planning, candidate retrieval (BM25, ChromaDB dense, and keyword),
Reciprocal Rank Fusion (RRF), threshold-based tool fallback, execution tracing,
section-aware candidate prioritization, and Phase 3A local LLM answer generation.
"""

import asyncio
import re
import time
from typing import Any, Dict, List, Sequence, Set, Tuple

from app.agents.planner import (
    PlannerDecision,
    decide_strategy,
    detect_target_pages,
    detect_target_sections,
    get_greeting_response,
    is_greeting,
)
from app.config import (
    DEFAULT_MAX_CONTEXT_CHUNKS,
    parse_max_context_chunks,
    settings,
)
from app.retrieval.bm25_search import bm25_search, get_dynamic_bm25_index
from app.retrieval.dataset import DEFAULT_DATASET
from app.retrieval.keyword_search import keyword_search
from app.retrieval.rrf import reciprocal_rank_fusion
from app.retrieval.semantic_search import semantic_search
from app.services.conversation_store import get_conversation_store
from app.services.llm_service import (
    FALLBACK_NO_INFO_MESSAGE,
    extract_sources,
    generate_answer,
    generate_answer_async,
)
from app.services.query_rewriter import (
    is_followup_question,
    rewrite_query,
    rewrite_query_async,
)


def pinecone_fallback(query: str) -> Dict[str, Any]:
    """Fallback handler when local search does not produce a confident match.

    Currently a mocked fallback tool representing a no-match response.
    Pinecone external vector search is not implemented.

    Args:
        query: User input query.

    Returns:
        Fallback candidate dictionary with score 0.0.
    """
    return {
        "text": "Pinecone fallback: no strong match found locally.",
        "score": 0.0,
        "source": "pinecone",
        "metadata": {},
    }


def prioritize_candidates(
    candidates: List[Dict[str, Any]],
    target_sections: Set[str] | None = None,
    target_pages: Set[int] | None = None,
    target_documents: Set[str] | None = None,
) -> List[Dict[str, Any]]:
    """Prioritizes candidates based on detected target sections, pages/slides, and documents.

    - Candidates matching both target document and target page/slide are elevated to the top.
    - Direct section matches are elevated to top ranks.
    - Original retrieval ranking is preserved within matching groups.
    - General overview chunks from the same document follow as supporting context.
    - Unrelated documents are deprioritized.
    - If no target criteria were detected or no candidates matched, original rankings are preserved.

    Args:
        candidates: Ranked candidate dictionaries.
        target_sections: Optional detected canonical section names from query.
        target_pages: Optional detected target page/slide numbers from query.
        target_documents: Optional detected target filenames from query.

    Returns:
        Reordered list of candidate dictionaries.
    """
    if not candidates:
        return candidates

    sections = target_sections or set()
    pages = target_pages or set()
    docs = target_documents or set()

    if not sections and not pages and not docs:
        return candidates

    page_and_doc_matches: List[Dict[str, Any]] = []
    page_matches: List[Dict[str, Any]] = []
    section_matches: List[Dict[str, Any]] = []
    doc_matches: List[Dict[str, Any]] = []
    supporting_matches: List[Dict[str, Any]] = []
    other_candidates: List[Dict[str, Any]] = []

    target_filename = None
    if docs:
        target_filename = next(iter(docs))
    elif sections:
        for candidate in candidates:
            metadata = candidate.get("metadata") or {}
            if metadata.get("section", "") in sections:
                target_filename = metadata.get("filename")
                break
    elif pages:
        for candidate in candidates:
            metadata = candidate.get("metadata") or {}
            if metadata.get("page_number") in pages:
                target_filename = metadata.get("filename")
                break

    for candidate in candidates:
        metadata = candidate.get("metadata") or {}
        section = metadata.get("section", "")
        page_num = metadata.get("page_number")
        fn = metadata.get("filename")

        matches_page = bool(pages and page_num in pages)
        matches_doc = bool(docs and fn in docs)
        matches_sec = bool(sections and section in sections)

        if matches_page and matches_doc:
            page_and_doc_matches.append(candidate)
        elif matches_page:
            page_matches.append(candidate)
        elif matches_sec:
            section_matches.append(candidate)
        elif matches_doc:
            doc_matches.append(candidate)
        elif section == "SUMMARY" and (target_filename and fn == target_filename):
            supporting_matches.append(candidate)
        else:
            other_candidates.append(candidate)

    prioritized = (
        page_and_doc_matches
        + page_matches
        + section_matches
        + doc_matches
        + supporting_matches
    )

    if not prioritized:
        return candidates

    # Preserve retrieval ranking within matching groups
    return prioritized + other_candidates


_FAILED_GENERATION_STATUSES: Set[str] = {
    "timeout",
    "unavailable",
    "model_not_found",
    "malformed_response",
    "empty_response",
    "failed",
    "error",
}


def _should_save_to_conversation_history(
    generation: Dict[str, Any] | None,
    generated_answer: str | None,
) -> bool:
    """Determines whether a turn's generated answer is valid to persist in conversation history.

    Prevents Ollama timeout messages, connection errors, HTTP errors, internal generation
    failures, and empty responses from polluting multi-turn conversation memory.
    """
    if not generated_answer or not generated_answer.strip():
        return False

    if not generation:
        return False

    status = str(generation.get("status", "")).strip().lower()

    if status in _FAILED_GENERATION_STATUSES:
        return False

    return status in ("success", "skipped", "disabled")


def _is_candidate_relevant(
    candidate: Dict[str, Any],
    threshold: float,
) -> bool:
    """Evaluates whether a candidate chunk meets relevance criteria for LLM context."""
    score = float(candidate.get("score", 0.0))

    if score <= 0.0:
        return False

    if "rrf_score" in candidate:
        ranks = candidate.get("ranks")
        raw_scores = candidate.get("raw_scores")

        if ranks is not None and raw_scores is not None:
            # Dual-retriever consensus
            # (both BM25 > 0 and dense search retrieved it).
            if len(ranks) >= 2:
                return True

            # Single-retriever RRF hit:
            # Require semantic score in [0.0, 1.0] to meet threshold.
            # A single BM25 hit without semantic consensus does not meet threshold.
            semantic_scores = [float(s) for s in raw_scores if 0.0 <= float(s) <= 1.0]
            if semantic_scores:
                return max(semantic_scores) >= threshold
            return False

        norm_score = candidate.get("normalized_score")

        if norm_score is not None:
            return float(norm_score) >= threshold

        return score > 0.0

    # Semantic search (cosine similarity) or keyword search
    # (token match count >= 1.0).
    return score >= threshold


def _is_strong_supporting_chunk(
    candidate: Dict[str, Any],
    threshold: float,
) -> bool:
    """Checks whether a same-document non-target-section chunk genuinely adds supporting context."""
    if "rrf_score" in candidate:
        ranks = candidate.get("ranks")
        raw_scores = candidate.get("raw_scores")

        if ranks is not None and raw_scores is not None:
            return (
                len(ranks) >= 2
                and min(float(score_value) for score_value in raw_scores)
                >= threshold
            )

    return float(candidate.get("score", 0.0)) >= max(threshold, 0.65)


def select_context_chunks(
    candidates: List[Dict[str, Any]],
    target_sections: Set[str] | None = None,
    target_pages: Set[int] | None = None,
    target_documents: Set[str] | None = None,
    max_chunks: int | None = None,
    threshold: float | None = None,
) -> List[Dict[str, Any]]:
    """Selects high-relevance context chunks for LLM answer generation.

    - Respects validated MAX_CONTEXT_CHUNKS limit.
    - Filters out irrelevant / below-threshold chunks.
    - When target criteria (sections, pages/slides, documents) are detected and direct matches exist:
      * Prioritizes direct matching chunks first.
      * Does not unnecessarily add generic SUMMARY chunks.
      * Excludes unrelated files/documents.
      * Preserves genuinely relevant supporting chunks from the same document.
    - When target criteria are absent or unmatched, returns only relevant candidates.

    Args:
        candidates: Reordered candidate dictionaries.
        target_sections: Optional detected canonical section names from query.
        target_pages: Optional detected target page/slide numbers from query.
        target_documents: Optional detected target filenames from query.
        max_chunks: Maximum number of chunks to supply to LLM context.
        threshold: Relevance threshold.

    Returns:
        Clean list of relevant context chunk dictionaries.
    """
    if not candidates:
        return []

    effective_max = parse_max_context_chunks(
        max_chunks if max_chunks is not None else settings.MAX_CONTEXT_CHUNKS,
        default=DEFAULT_MAX_CONTEXT_CHUNKS,
    )

    effective_threshold = (
        settings.SCORE_THRESHOLD if threshold is None else threshold
    )

    relevant_candidates = [
        candidate
        for candidate in candidates
        if _is_candidate_relevant(candidate, effective_threshold)
    ]

    if not relevant_candidates:
        return []

    sections = target_sections or set()
    pages = target_pages or set()
    docs = target_documents or set()

    if not sections and not pages and not docs:
        return relevant_candidates[:effective_max]

    direct_matches: List[Dict[str, Any]] = []
    target_filename: str | None = None

    if docs:
        target_filename = next(iter(docs))

    for candidate in relevant_candidates:
        metadata = candidate.get("metadata") or {}
        section = metadata.get("section", "")
        page_num = metadata.get("page_number")
        fn = metadata.get("filename")

        matches_page = bool(pages and page_num in pages)
        matches_doc = bool(docs and fn in docs)
        matches_sec = bool(sections and section in sections)

        if (matches_page and matches_doc) or matches_page or matches_sec or matches_doc:
            direct_matches.append(candidate)
            if target_filename is None and fn:
                target_filename = fn

    if not direct_matches:
        return relevant_candidates[:effective_max]

    selected: List[Dict[str, Any]] = list(
        direct_matches[:effective_max]
    )

    if len(selected) >= effective_max:
        return selected

    # Fill remaining slots only with genuinely relevant,
    # non-SUMMARY chunks from the same document.
    for candidate in relevant_candidates:
        if len(selected) >= effective_max:
            break

        if candidate in selected:
            continue

        metadata = candidate.get("metadata") or {}

        section = metadata.get("section", "")
        filename = metadata.get("filename")

        if section == "SUMMARY":
            continue

        if target_filename and filename != target_filename:
            continue

        if _is_strong_supporting_chunk(
            candidate,
            effective_threshold,
        ):
            selected.append(candidate)

    return selected[:effective_max]


def _build_greeting_response(
    query: str,
    active_cid: str,
    start_time: float,
) -> Dict[str, Any]:
    """Constructs a structured AgentRunResponse dictionary for a conversational greeting.

    Bypasses vector retrieval, BM25 keyword search, and Pinecone fallback.
    """
    latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
    generated_answer = get_greeting_response(query)

    best_match = {
        "text": "Conversational greeting.",
        "score": 1.0,
        "source": "greeting",
        "metadata": {},
    }

    generation = {
        "model": "conversational",
        "status": "success",
        "latency_ms": latency_ms,
        "prompt_tokens": None,
        "eval_tokens": None,
        "finish_reason": "greeting",
        "error": None,
    }

    trace = {
        "reasoning": "Planner identified query as a conversational greeting.",
        "semantic_top_k_scores": [],
        "keyword_top_k_scores": [],
        "bm25_top_k_scores": [],
        "rrf_top_k_scores": [],
        "bm25_rankings": [],
        "semantic_rankings": [],
        "rrf_rankings": [],
        "prioritized_rankings": [],
        "closest_local_match": None,
        "conversation_id": active_cid,
        "original_query": query,
        "rewritten_query": None,
        "is_followup": False,
        "generation_status": "success",
        "latency_ms": latency_ms,
    }

    return {
        "conversation_id": active_cid,
        "planner_decision": PlannerDecision.GREETING.value,
        "used_fallback_tool": False,
        "best_match": best_match,
        "trace": trace,
        "generated_answer": generated_answer,
        "sources": [],
        "generation": generation,
    }


def _detect_target_documents(
    query: str,
    candidates: Sequence[Dict[str, Any]],
) -> Set[str]:
    """Identifies target document filenames referenced explicitly in the query string."""
    if not query or not candidates:
        return set()

    query_toks = set(re.findall(r"\b\w+\b", query.lower()))
    target_docs: Set[str] = set()

    for item in candidates:
        meta = item.get("metadata") or {}
        fn = meta.get("filename") or meta.get("source")
        if not fn or fn in ("local", "pinecone"):
            continue

        clean_fn = fn.lower()
        for ext in (".pdf", ".txt"):
            if clean_fn.endswith(ext):
                clean_fn = clean_fn[:-len(ext)]

        fn_toks = set(re.findall(r"\b\w+\b", clean_fn))
        distinct_toks = [
            t
            for t in fn_toks
            if len(t) >= 4 and t not in ("template", "test", "sample", "copy", "default")
        ]
        if any(t in query_toks for t in distinct_toks):
            target_docs.add(fn)

    return target_docs


def _find_target_indexed_document(
    query: str,
    candidates: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any] | None:
    """Identifies an indexed document whose filename or tokens match query tokens.

    Inspects both persistent ChromaDB document records and candidate metadata.
    """
    if not query:
        return None

    clean_query = query.lower()
    query_toks = set(re.findall(r"\b\w+\b", clean_query))
    stop_words = {
        "my", "the", "a", "an", "this", "that", "in", "on", "at", "for", "of",
        "with", "is", "are", "what", "how", "tell", "me", "about", "file",
        "doc", "document", "pdf", "text", "has", "does", "do", "did", "and",
        "or", "to", "from", "show", "give", "get", "find", "can", "you",
    }
    content_query_toks = query_toks - stop_words
    if not content_query_toks:
        return None

    known_docs: List[Dict[str, Any]] = []
    try:
        from app.retrieval.vector_store import get_vector_store
        store = get_vector_store()
        known_docs = store.get_indexed_documents()
    except Exception:
        known_docs = []

    if not known_docs and candidates:
        for c in candidates:
            meta = c.get("metadata") or {}
            fn = meta.get("filename") or meta.get("source")
            doc_id = meta.get("document_id")
            if fn and fn not in ("local", "pinecone", "system_knowledge_base"):
                known_docs.append({
                    "filename": fn,
                    "document_id": doc_id or f"doc_{fn}",
                })

    for doc in known_docs:
        fn = doc.get("filename", "")
        if not fn or fn in ("system_knowledge_base", "local", "pinecone"):
            continue
        clean_fn = fn.lower()
        for ext in (".pdf", ".txt", ".docx", ".md"):
            if clean_fn.endswith(ext):
                clean_fn = clean_fn[:-len(ext)]
        fn_toks = set(re.findall(r"\b\w+\b", clean_fn))
        distinct_fn_toks = {
            t for t in fn_toks
            if len(t) >= 3 and t not in ("template", "test", "sample", "copy", "default")
        }
        if bool(distinct_fn_toks & content_query_toks):
            return doc
        for q_tok in content_query_toks:
            if len(q_tok) >= 4 and any(q_tok in fn_tok for fn_tok in distinct_fn_toks):
                return doc

    return None


def _is_summary_query(query: str, target_sections: Set[str]) -> bool:
    """Determines whether a query requests a general summary or overview of a document."""
    clean = query.lower()
    summary_words = {
        "summary", "summarize", "overview", "brief", "profile",
        "background", "bio", "synopsis", "about", "describe",
    }
    tokens = set(re.findall(r"\b\w+\b", clean))
    has_summary_intent = bool(tokens & summary_words) or "tell me about" in clean or "overview of" in clean
    non_summary_sections = target_sections - {"SUMMARY"}
    return has_summary_intent and not bool(non_summary_sections)


def _execute_retrieval(
    query: str,
    dataset: Sequence[str] | None = None,
    threshold: float | None = None,
) -> Tuple[
    str,
    List[Dict[str, Any]],
    Dict[str, Any],
    bool,
    Dict[str, Any] | None,
    Dict[str, Any],
    List[Dict[str, Any]],
]:
    """Internal helper executing planning, candidate retrieval, ranking, and fallback evaluation.

    Returns:
        Tuple containing:
        decision, candidates, best_match, used_fallback,
        closest_local_match, trace, context_chunks.
    """
    if threshold is None:
        threshold = settings.SCORE_THRESHOLD

    start_time = time.perf_counter()

    decision = decide_strategy(query)
    target_doc = _find_target_indexed_document(query)
    target_sections = detect_target_sections(query)
    target_pages = detect_target_pages(query)
    is_summary = _is_summary_query(query, target_sections) if target_doc else False

    target_fn = target_doc.get("filename", "") if target_doc else ""
    target_did = target_doc.get("document_id", "") if target_doc else ""

    semantic_results: List[Dict[str, Any]] = []
    keyword_results: List[Dict[str, Any]] = []
    bm25_results: List[Dict[str, Any]] = []

    fused_candidates: List[Dict[str, Any]] = []
    candidates: List[Dict[str, Any]] = []

    bm25_rankings: List[Dict[str, Any]] = []
    semantic_rankings: List[Dict[str, Any]] = []
    rrf_rankings: List[Dict[str, Any]] = []

    original_rrf_rank_map: Dict[str, int] = {}
    is_summary_handled = False
    context_chunks: List[Dict[str, Any]] = []

    pool_size = 10 if dataset is None else min(len(dataset), 10)

    if decision == PlannerDecision.HYBRID.value:

        try:
            bm25_results = bm25_search(
                query,
                dataset=dataset,
                top_k=pool_size,
            )
        except TypeError:
            bm25_results = bm25_search(
                query,
                dataset=dataset,
            )

        try:
            semantic_results = semantic_search(
                query,
                dataset=dataset,
                top_k=pool_size,
            )
        except TypeError:
            semantic_results = semantic_search(
                query,
                dataset=dataset,
            )

        # Restrict retrieval candidates to target document if matched
        if target_doc:
            doc_bm25 = [
                r for r in bm25_results
                if (
                    (r.get("metadata") or {}).get("filename") == target_fn
                    or (r.get("metadata") or {}).get("document_id") == target_did
                    or r.get("source") == target_fn
                )
            ]
            doc_semantic = [
                r for r in semantic_results
                if (
                    (r.get("metadata") or {}).get("filename") == target_fn
                    or (r.get("metadata") or {}).get("document_id") == target_did
                    or r.get("source") == target_fn
                )
            ]
            if doc_bm25 or doc_semantic:
                bm25_results = doc_bm25
                semantic_results = doc_semantic

        # For summary-type questions about a matched document, send all chunks in document order
        summary_doc_chunks: List[Dict[str, Any]] = []
        if target_doc and is_summary and target_did:
            try:
                from app.retrieval.vector_store import get_vector_store
                store = get_vector_store()
                summary_doc_chunks = store.get_document_chunks(target_did)
            except Exception:
                summary_doc_chunks = []

        if summary_doc_chunks:
            summary_cap = max(settings.MAX_CONTEXT_CHUNKS, 10)
            context_chunks = [
                {
                    "text": c["text"],
                    "score": 1.0 if idx == 0 else round(max(0.5, 1.0 - (idx * 0.05)), 4),
                    "source": target_fn,
                    "metadata": c.get("metadata", {}),
                }
                for idx, c in enumerate(summary_doc_chunks[:summary_cap])
            ]
            candidates = list(context_chunks)
            summary_best = next(
                (c for c in context_chunks if (c.get("metadata") or {}).get("section") == "SUMMARY"),
                context_chunks[0],
            )
            best_match = {
                "text": summary_best["text"],
                "score": 1.0,
                "source": target_fn,
                "metadata": summary_best.get("metadata", {}),
            }
            used_fallback = False
            closest_local_match = None
            is_summary_handled = True

            bm25_rankings = [
                {
                    "text": r["text"],
                    "rank": idx + 1,
                    "score": round(float(r.get("score", 1.0)), 4),
                    **({"metadata": r["metadata"]} if r.get("metadata") else {}),
                }
                for idx, r in enumerate(bm25_results if bm25_results else candidates[:5])
            ]
            semantic_rankings = [
                {
                    "text": r["text"],
                    "rank": idx + 1,
                    "score": round(float(r.get("score", 1.0)), 4),
                    **({"metadata": r["metadata"]} if r.get("metadata") else {}),
                }
                for idx, r in enumerate(semantic_results if semantic_results else candidates[:5])
            ]
            rrf_rankings = [
                {
                    "text": r["text"],
                    "rank": idx + 1,
                    "rrf_score": r.get("score", 1.0),
                    **({"metadata": r["metadata"]} if r.get("metadata") else {}),
                }
                for idx, r in enumerate(candidates[:5])
            ]

        else:
            # Avoid including zero-score BM25 documents in RRF fusion.
            bm25_positive = [
                result
                for result in bm25_results
                if float(result.get("score", 0.0)) > 0.0
            ]

            # Fuse rankings using Reciprocal Rank Fusion.
            fused_candidates = reciprocal_rank_fusion(
                ranked_lists=[
                    bm25_positive,
                    semantic_results,
                ],
                k=settings.RRF_K,
                top_k=pool_size,
            )

            # Preserve mathematical RRF ranks before section-aware prioritization.
            original_rrf_rank_map = {
                result["text"]: index + 1
                for index, result in enumerate(fused_candidates)
            }

            # Apply candidate prioritization (pages/slides, documents, sections).
            target_documents = _detect_target_documents(query, bm25_results + semantic_results)
            if target_fn:
                target_documents.add(target_fn)

            candidates = prioritize_candidates(
                fused_candidates,
                target_sections=target_sections,
                target_pages=target_pages,
                target_documents=target_documents,
            )

            bm25_rankings = [
                {
                    "text": result["text"],
                    "rank": index + 1,
                    "score": round(float(result["score"]), 4),
                    **(
                        {"metadata": result["metadata"]}
                        if result.get("metadata")
                        else {}
                    ),
                }
                for index, result in enumerate(bm25_results)
            ]

            semantic_rankings = [
                {
                    "text": result["text"],
                    "rank": index + 1,
                    "score": round(float(result["score"]), 4),
                    **(
                        {"metadata": result["metadata"]}
                        if result.get("metadata")
                        else {}
                    ),
                }
                for index, result in enumerate(semantic_results)
            ]

            # Pure mathematical RRF rankings sorted by descending rrf_score.
            rrf_rankings = [
                {
                    "text": result["text"],
                    "rank": index + 1,
                    "rrf_score": result.get(
                        "rrf_score",
                        result.get("score", 0.0),
                    ),
                    **(
                        {"metadata": result["metadata"]}
                        if result.get("metadata")
                        else {}
                    ),
                }
                for index, result in enumerate(fused_candidates)
            ]

    elif decision == PlannerDecision.SEMANTIC_SEARCH.value:

        try:
            semantic_results = semantic_search(
                query,
                dataset=dataset,
                top_k=pool_size,
            )
        except TypeError:
            semantic_results = semantic_search(
                query,
                dataset=dataset,
            )

        raw_candidates = [
            {
                **item,
                "source": item.get("source", "local"),
                "metadata": item.get("metadata", {}),
                "score_type": item.get("score_type", "semantic"),
            }
            for item in semantic_results
        ]

        target_documents = _detect_target_documents(query, semantic_results)
        candidates = prioritize_candidates(
            raw_candidates,
            target_sections=target_sections,
            target_pages=target_pages,
            target_documents=target_documents,
        )

        semantic_rankings = [
            {
                "text": result["text"],
                "rank": index + 1,
                "score": round(float(result["score"]), 4),
                **(
                    {"metadata": result["metadata"]}
                    if result.get("metadata")
                    else {}
                ),
            }
            for index, result in enumerate(semantic_results)
        ]

    else:  # KEYWORD_SEARCH

        search_dataset = (
            dataset
            if dataset is not None
            else get_dynamic_bm25_index().get_all_texts()
        )

        try:
            keyword_results = keyword_search(
                query,
                dataset=search_dataset,
                top_k=pool_size,
            )
        except TypeError:
            keyword_results = keyword_search(
                query,
                dataset=search_dataset,
            )

        raw_candidates = [
            {
                **item,
                "source": item.get("source", "local"),
                "metadata": item.get("metadata", {}),
                "score_type": item.get("score_type", "keyword"),
            }
            for item in keyword_results
        ]

        target_documents = _detect_target_documents(query, keyword_results)
        candidates = prioritize_candidates(
            raw_candidates,
            target_sections=target_sections,
            target_pages=target_pages,
            target_documents=target_documents,
        )

        bm25_rankings = []

    prioritized_rankings = [
        {
            "text": result["text"],
            "rank": index + 1,
            "score": round(
                float(result.get("score", 0.0)),
                4,
            ),
            **(
                {"rrf_score": result["rrf_score"]}
                if "rrf_score" in result
                else {}
            ),
            **(
                {
                    "original_rrf_rank": original_rrf_rank_map[
                        result["text"]
                    ]
                }
                if result["text"] in original_rrf_rank_map
                else {}
            ),
            **(
                {"metadata": result["metadata"]}
                if result.get("metadata")
                else {}
            ),
        }
        for index, result in enumerate(candidates)
    ]

    top_candidate = candidates[0] if candidates else None

    closest_local_match: Dict[str, Any] | None = None

    # Evaluate fallback condition against SCORE_THRESHOLD if not already handled.
    if not is_summary_handled:
        used_fallback = False

        if not top_candidate:

            if decision == PlannerDecision.GREETING.value:
                best_match = {
                    "text": "Conversational greeting.",
                    "score": 1.0,
                    "source": "greeting",
                    "metadata": {},
                }
                used_fallback = False
                closest_local_match = None
            else:
                best_match = pinecone_fallback(query)
                used_fallback = True
                closest_local_match = None

        elif decision == PlannerDecision.HYBRID.value:

            # For hybrid RRF, evaluate normalized consensus score AND raw relevance
            # (prevents single-list low-similarity semantic noise from inflating normalized_score to 1.0).
            norm_score = top_candidate.get(
                "normalized_score",
                top_candidate["score"],
            )

            if norm_score < threshold or not _is_candidate_relevant(
                top_candidate,
                threshold,
            ):

                best_match = pinecone_fallback(query)
                used_fallback = True

                closest_score = float(top_candidate.get("score", 0.0))
                raw_scores = top_candidate.get("raw_scores")
                if raw_scores:
                    bounded = [float(s) for s in raw_scores if 0.0 <= float(s) <= 1.0]
                    if bounded:
                        closest_score = max(bounded)
                elif top_candidate.get("normalized_score") is not None:
                    closest_score = float(top_candidate["normalized_score"])

                closest_local_match = {
                    "text": top_candidate["text"],
                    "score": round(
                        closest_score,
                        4,
                    ),
                    "source": top_candidate.get("source", "local"),
                    "metadata": top_candidate.get("metadata", {}),
                }

            else:
                best_match = top_candidate

        else:

            # For single retrieval strategy, evaluate score against threshold.
            if top_candidate["score"] < threshold:

                best_match = pinecone_fallback(query)
                used_fallback = True

                closest_local_match = {
                    "text": top_candidate["text"],
                    "score": round(
                        float(top_candidate["score"]),
                        4,
                    ),
                    "source": top_candidate.get("source", "local"),
                    "metadata": top_candidate.get("metadata", {}),
                }

            else:
                best_match = top_candidate

    end_time = time.perf_counter()

    latency_ms = max(
        0,
        int(round((end_time - start_time) * 1000)),
    )

    # Accurate per-retriever score lists.
    # Never alias BM25 into keyword scores.
    semantic_top_k_scores = [
        round(float(result["score"]), 4)
        for result in semantic_results
    ]

    keyword_top_k_scores = [
        round(float(result["score"]), 4)
        for result in keyword_results
    ]

    bm25_top_k_scores = [
        round(float(result["score"]), 4)
        for result in bm25_results
    ]

    rrf_top_k_scores = (
        [
            result["rrf_score"]
            for result in fused_candidates
            if "rrf_score" in result
        ]
        if decision == PlannerDecision.HYBRID.value
        else []
    )

    trace = {
        "reasoning": f"Planner selected: {decision}",
        "semantic_top_k_scores": semantic_top_k_scores,
        "keyword_top_k_scores": keyword_top_k_scores,
        "bm25_top_k_scores": bm25_top_k_scores,
        "rrf_top_k_scores": rrf_top_k_scores,
        "bm25_rankings": bm25_rankings,
        "semantic_rankings": semantic_rankings,
        "rrf_rankings": rrf_rankings,
        "prioritized_rankings": prioritized_rankings,
        "closest_local_match": closest_local_match,
        "latency_ms": latency_ms,
    }

    # Select clean context chunks for LLM answer generation if not already handled for summary.
    if not is_summary_handled:
        final_target_documents = _detect_target_documents(query, candidates)
        if target_fn:
            final_target_documents.add(target_fn)
        context_chunks = select_context_chunks(
            candidates,
            target_sections=target_sections,
            target_pages=target_pages,
            target_documents=final_target_documents,
            max_chunks=settings.MAX_CONTEXT_CHUNKS,
            threshold=threshold,
        )

    return (
        decision,
        candidates,
        best_match,
        used_fallback,
        closest_local_match,
        trace,
        context_chunks,
    )


def run_agent(
    query: str,
    dataset: Sequence[str] | None = None,
    threshold: float | None = None,
    conversation_id: str | None = None,
) -> Dict[str, Any]:
    """Executes the full reasoning agent workflow synchronously.

    1. Retrieves or creates an active conversation session.
    2. Detects whether the query is a contextual follow-up.
    3. Rewrites contextual follow-up queries into standalone search queries.
    4. Uses planner to decide retrieval strategy.
    5. Runs selected retrieval tools.
    6. Evaluates confidence threshold and activates fallback if necessary.
    7. Applies section-aware candidate prioritization.
    8. Generates synthesized answer using local LLM.
    9. Attributes retrieved source documents and updates conversation history.
    10. Compiles execution trace.

    Args:
        query: User input query string.
        dataset: Optional explicit document collection.
        threshold: Score threshold for fallback.
        conversation_id: Optional conversation session identifier.

    Returns:
        Structured dictionary matching AgentRunResponse format.
    """
    start_time = time.perf_counter()
    store = get_conversation_store()

    session, _ = store.get_or_create(conversation_id)

    active_cid = session.conversation_id

    # Handle simple conversational greetings immediately without document retrieval
    if is_greeting(query):
        response = _build_greeting_response(query, active_cid, start_time)
        session.add_user_message(query)
        session.add_assistant_message(
            response["generated_answer"],
            sources=[],
        )
        store.save(session)
        return response

    history = session.get_history()

    # Detect follow-up questions needing conversation context.
    is_followup = is_followup_question(query, history)

    effective_query = query
    rewritten_query: str | None = None

    if is_followup and settings.ENABLE_QUERY_REWRITING:

        rewritten = rewrite_query(query, history)

        if rewritten and rewritten.strip().lower() != query.strip().lower():
            rewritten_query = rewritten.strip()
            effective_query = rewritten_query

    (
        decision,
        candidates,
        best_match,
        used_fallback,
        closest_local_match,
        trace,
        context_chunks,
    ) = _execute_retrieval(
        effective_query,
        dataset=dataset,
        threshold=threshold,
    )

    # Answer generation layer.
    if used_fallback:

        # Strict grounding: do not send irrelevant context to Qwen on fallback.
        generated_answer = FALLBACK_NO_INFO_MESSAGE

        sources: List[Dict[str, Any]] = []

        generation = {
            "model": settings.OLLAMA_MODEL,
            "status": "skipped",
            "latency_ms": 0,
            "prompt_tokens": None,
            "eval_tokens": None,
            "finish_reason": "fallback_triggered",
            "error": None,
        }

    elif not settings.ENABLE_LLM_GENERATION:

        generated_answer = best_match["text"]
        sources = extract_sources([best_match])

        generation = {
            "model": "none",
            "status": "disabled",
            "latency_ms": 0,
            "prompt_tokens": None,
            "eval_tokens": None,
            "finish_reason": "generation_disabled",
            "error": None,
        }

    else:

        # Pass effective (rewritten if follow-up) query and only attach conversation
        # history when handling a follow-up (prevents cross-topic leakage on topic switches).
        llm_output = generate_answer(
            effective_query,
            context_chunks,
            conversation_history=(history if is_followup else None),
        )

        generated_answer = llm_output["generated_answer"]
        sources = llm_output["sources"]
        generation = llm_output["generation"]

    # Only save valid, non-failed answers to conversation history.
    if _should_save_to_conversation_history(
        generation,
        generated_answer,
    ):
        session.add_user_message(query)
        session.add_assistant_message(
            generated_answer,
            sources=sources,
        )
        store.save(session)

    # Attach conversation, rewriting, and generation diagnostics.
    trace["conversation_id"] = active_cid
    trace["original_query"] = query
    trace["rewritten_query"] = rewritten_query
    trace["is_followup"] = is_followup
    trace["generation_status"] = generation.get("status")

    if generation.get("error"):
        trace["generation_error"] = generation.get("error")

    return {
        "conversation_id": active_cid,
        "planner_decision": decision,
        "used_fallback_tool": used_fallback,
        "best_match": {
            "text": best_match["text"],
            "score": round(
                float(best_match.get("normalized_score", best_match["score"])),
                4,
            ),
            "source": best_match.get("source", "local"),
            "metadata": best_match.get("metadata", {}),
        },
        "trace": trace,
        "generated_answer": generated_answer,
        "sources": sources,
        "generation": generation,
    }


async def run_agent_async(
    query: str,
    dataset: Sequence[str] | None = None,
    threshold: float | None = None,
    conversation_id: str | None = None,
) -> Dict[str, Any]:
    """Executes the full reasoning agent workflow asynchronously.

    Asynchronous variant optimized for FastAPI endpoints to avoid blocking
    the event loop during Ollama HTTP network calls.

    Args:
        query: User input query string.
        dataset: Optional explicit document collection.
        threshold: Score threshold for fallback.
        conversation_id: Optional conversation session identifier.

    Returns:
        Structured dictionary matching AgentRunResponse format.
    """
    start_time = time.perf_counter()
    store = get_conversation_store()

    session, _ = store.get_or_create(conversation_id)

    active_cid = session.conversation_id

    # Handle simple conversational greetings immediately without document retrieval
    if is_greeting(query):
        response = _build_greeting_response(query, active_cid, start_time)
        session.add_user_message(query)
        session.add_assistant_message(
            response["generated_answer"],
            sources=[],
        )
        store.save(session)
        return response

    history = session.get_history()

    # Detect follow-up questions needing conversation context.
    is_followup = is_followup_question(query, history)

    effective_query = query
    rewritten_query: str | None = None

    if is_followup and settings.ENABLE_QUERY_REWRITING:

        rewritten = await rewrite_query_async(query, history)

        if rewritten and rewritten.strip().lower() != query.strip().lower():
            rewritten_query = rewritten.strip()
            effective_query = rewritten_query

    (
        decision,
        candidates,
        best_match,
        used_fallback,
        closest_local_match,
        trace,
        context_chunks,
    ) = await asyncio.to_thread(
        _execute_retrieval,
        effective_query,
        dataset=dataset,
        threshold=threshold,
    )

    # Answer generation layer.
    if used_fallback:

        generated_answer = FALLBACK_NO_INFO_MESSAGE
        sources: List[Dict[str, Any]] = []

        generation = {
            "model": settings.OLLAMA_MODEL,
            "status": "skipped",
            "latency_ms": 0,
            "prompt_tokens": None,
            "eval_tokens": None,
            "finish_reason": "fallback_triggered",
            "error": None,
        }

    elif not settings.ENABLE_LLM_GENERATION:

        generated_answer = best_match["text"]
        sources = extract_sources([best_match])

        generation = {
            "model": "none",
            "status": "disabled",
            "latency_ms": 0,
            "prompt_tokens": None,
            "eval_tokens": None,
            "finish_reason": "generation_disabled",
            "error": None,
        }

    else:

        # Pass effective (rewritten if follow-up) query and only attach conversation
        # history when handling a follow-up (prevents cross-topic leakage on topic switches).
        llm_output = await generate_answer_async(
            effective_query,
            context_chunks,
            conversation_history=(history if is_followup else None),
        )

        generated_answer = llm_output["generated_answer"]
        sources = llm_output["sources"]
        generation = llm_output["generation"]

    # Only save valid, non-failed answers to conversation history.
    if _should_save_to_conversation_history(
        generation,
        generated_answer,
    ):
        session.add_user_message(query)
        session.add_assistant_message(
            generated_answer,
            sources=sources,
        )
        store.save(session)

    # Attach conversation, rewriting, and generation diagnostics.
    trace["conversation_id"] = active_cid
    trace["original_query"] = query
    trace["rewritten_query"] = rewritten_query
    trace["is_followup"] = is_followup
    trace["generation_status"] = generation.get("status")

    if generation.get("error"):
        trace["generation_error"] = generation.get("error")

    return {
        "conversation_id": active_cid,
        "planner_decision": decision,
        "used_fallback_tool": used_fallback,
        "best_match": {
            "text": best_match["text"],
            "score": round(
                float(best_match.get("normalized_score", best_match["score"])),
                4,
            ),
            "source": best_match.get("source", "local"),
            "metadata": best_match.get("metadata", {}),
        },
        "trace": trace,
        "generated_answer": generated_answer,
        "sources": sources,
        "generation": generation,
    }