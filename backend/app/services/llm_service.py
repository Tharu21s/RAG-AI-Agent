"""LLM service module for local answer generation using Ollama and Qwen 3.5.

Communicates with Ollama's HTTP API (/api/chat), disables thinking, enforces strict
context grounding, attributes sources, and provides robust async and sync interfaces.
"""

import logging
import re
import time
from typing import Any, Dict, List, Sequence, Tuple
import httpx
from app.config import settings

logger = logging.getLogger("reasoning_agent.llm_service")

# Regex pattern to defensively strip any thinking tags if emitted
THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

DEFAULT_SYSTEM_PROMPT = (
    "You are a factual, concise reasoning AI assistant.\n"
    "Answer the user's question using ONLY the provided document context below.\n\n"
    "Strict Grounding Rules:\n"
    "1. Rely exclusively on the facts explicitly stated in the provided context documents.\n"
    "2. Do not extrapolate, assume, speculate, or introduce external knowledge.\n"
    "3. Conversation history may help clarify conversational context or follow-up references, "
    "but must never replace document evidence. Never invent facts from conversation history.\n"
    "4. If the provided documents do not contain sufficient information to answer the question, "
    "clearly state: 'The provided documents do not contain information to answer this question.'\n"
    "5. Preserve specific technical details, skills, tools, frameworks, and metrics exactly as mentioned.\n"
    "6. Be direct, clear, and concise. Do NOT include greetings, conversational filler, or internal reasoning."
)

FALLBACK_NO_INFO_MESSAGE = (
    "I could not find relevant information in the provided documents to answer your question."
)
FALLBACK_UNAVAILABLE_MESSAGE = (
    "The local LLM service is currently unavailable. Please verify that Ollama is running."
)
FALLBACK_TIMEOUT_MESSAGE = (
    "Answer generation timed out while waiting for the local LLM. Please try again."
)
FALLBACK_EMPTY_RESPONSE_MESSAGE = (
    "The local language model returned an empty response. Please try again."
)
FALLBACK_MALFORMED_RESPONSE_MESSAGE = (
    "The local language model returned an unexpected response format. Please try again."
)
FALLBACK_GENERIC_ERROR_MESSAGE = (
    "An error occurred during answer generation. Please try again."
)


def clean_llm_response(text: str) -> str:
    """Removes any <think> tags or reasoning tokens defensively from the model output.

    Args:
        text: Raw text string from the LLM.

    Returns:
        Cleaned answer string with whitespace stripped.
    """
    if not text:
        return ""
    cleaned = THINK_TAG_PATTERN.sub("", text)
    return cleaned.strip()


def _resolve_score_metadata(
    item: Dict[str, Any],
    default_score_type: str | None = None,
) -> Tuple[float, str | None, float | None]:
    """Extracts (raw_score, score_type, normalized_score) from a candidate dict.

    - Preserves the raw score for backward compatibility.
    - Identifies the retrieval scoring method ('semantic', 'bm25', 'rrf', or 'keyword').
    - Populates normalized_score in [0.0, 1.0] ONLY when a valid normalization method exists:
      * Explicit normalized_score in [0.0, 1.0] (e.g., RRF consensus normalization).
      * Semantic cosine similarity scores naturally bounded in [0.0, 1.0].
      * Leaves normalized_score as None for unbounded raw scores (bm25, keyword) unless
        a valid normalized value was explicitly provided.
    """
    raw_score = item.get("score")
    if raw_score is None:
        raw_score = item.get("rrf_score", 0.0)
    score_float = float(raw_score)

    score_type = item.get("score_type")
    if not score_type:
        if "rrf_score" in item:
            score_type = "rrf"
        elif default_score_type:
            score_type = default_score_type

    normalized_score: float | None = None
    explicit_norm = item.get("normalized_score")
    if explicit_norm is not None:
        try:
            norm_val = float(explicit_norm)
            if 0.0 <= norm_val <= 1.0:
                normalized_score = round(norm_val, 4)
        except (ValueError, TypeError):
            normalized_score = None
    elif score_type == "semantic" and 0.0 <= score_float <= 1.0:
        normalized_score = round(score_float, 4)

    return round(score_float, 4), score_type, normalized_score


def extract_sources(
    candidates: Sequence[Dict[str, Any]],
    default_score_type: str | None = None,
) -> List[Dict[str, Any]]:
    """Extracts source attribution metadata from retrieved document candidate chunks.

    Args:
        candidates: Sequence of retrieved candidate chunk dictionaries.
        default_score_type: Optional fallback score type ('semantic', 'bm25', 'rrf', 'keyword')
            if not explicitly present on individual candidate dicts.

    Returns:
        List of structured source dictionaries with score, score_type, and normalized_score.
    """
    sources: List[Dict[str, Any]] = []
    for item in candidates:
        metadata = item.get("metadata") or {}
        text = item.get("text", "")
        score, score_type, normalized_score = _resolve_score_metadata(
            item,
            default_score_type=default_score_type,
        )

        sources.append(
            {
                "document_id": metadata.get("document_id"),
                "filename": metadata.get("filename"),
                "page_number": metadata.get("page_number"),
                "section": metadata.get("section"),
                "chunk_index": metadata.get("chunk_index"),
                "text": text,
                "score": score,
                "score_type": score_type,
                "normalized_score": normalized_score,
            }
        )
    return sources


def format_context_prompt(sources: Sequence[Dict[str, Any]]) -> str:
    """Formats retrieved sources into a structured context block for the LLM prompt.

    Args:
        sources: Sequence of extracted source dictionaries.

    Returns:
        Formatted context string.
    """
    if not sources:
        return "No relevant context documents available."

    blocks: List[str] = []
    for idx, src in enumerate(sources, start=1):
        filename = src.get("filename") or "Document"
        section = src.get("section")
        page = src.get("page_number")

        header_parts = [f"Source {idx}: {filename}"]
        if section:
            header_parts.append(f"Section: {section}")
        if page is not None:
            header_parts.append(f"Page: {page}")

        header = " | ".join(header_parts)
        text = src.get("text", "").strip()
        blocks.append(f"[{header}]\n{text}")

    return "\n\n---\n\n".join(blocks)


def build_chat_payload(
    query: str,
    context_text: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    conversation_history: Sequence[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Constructs the JSON request payload for Ollama /api/chat.

    Args:
        query: User input query.
        context_text: Formatted context documents.
        system_prompt: System prompt instructions.
        conversation_history: Optional recent conversation turns for reference resolution.

    Returns:
        Dictionary payload ready for serialization.
    """
    history_section = ""
    if conversation_history:
        recent = conversation_history[-4:] if len(conversation_history) > 4 else conversation_history
        lines = [
            f"{'User' if m.get('role') == 'user' else 'Assistant'}: {m.get('content', '').strip()}"
            for m in recent
            if m.get("content")
        ]
        if lines:
            history_text = "\n".join(lines)
            history_section = (
                f"Recent Conversation Context:\n"
                f"---------------------------\n"
                f"{history_text}\n"
                f"---------------------------\n\n"
            )

    user_prompt = (
        f"{history_section}"
        f"Context Documents:\n"
        f"-----------------\n"
        f"{context_text}\n"
        f"-----------------\n\n"
        f"User Question: {query}\n\n"
        f"Answer the question directly and concisely based solely on the context provided above."
    )

    return {
        "model": settings.OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "think": False,  # Explicitly disable thinking tokens in Ollama
        "options": {
            "temperature": settings.OLLAMA_TEMPERATURE,
            "num_predict": settings.OLLAMA_NUM_PREDICT,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }


def parse_ollama_response(
    response_data: Any,
    latency_ms: int,
) -> Tuple[str, Dict[str, Any]]:
    """Parses and validates the response payload from Ollama.

    Handles:
    - Malformed / non-dict JSON payloads or missing/invalid message.content fields.
    - Empty or whitespace-only completions (including think-only output).
    - Successful completions with token and finish_reason diagnostics.

    Args:
        response_data: Parsed JSON object from Ollama.
        latency_ms: Elapsed wall-clock latency in milliseconds.

    Returns:
        Tuple of (user_facing_answer, generation_metadata_dict).
    """
    if not isinstance(response_data, dict):
        logger.warning(f"Malformed Ollama response: expected dict, got {type(response_data).__name__}")
        return FALLBACK_MALFORMED_RESPONSE_MESSAGE, {
            "model": settings.OLLAMA_MODEL,
            "status": "malformed_response",
            "latency_ms": latency_ms,
            "prompt_tokens": None,
            "eval_tokens": None,
            "finish_reason": "malformed_response",
            "error": "Malformed or unexpected response structure from Ollama.",
        }

    message = response_data.get("message")
    if not isinstance(message, dict) or "content" not in message or not isinstance(message.get("content"), str):
        logger.warning("Malformed Ollama response: missing or invalid 'message.content' field.")
        return FALLBACK_MALFORMED_RESPONSE_MESSAGE, {
            "model": response_data.get("model", settings.OLLAMA_MODEL),
            "status": "malformed_response",
            "latency_ms": latency_ms,
            "prompt_tokens": response_data.get("prompt_eval_count"),
            "eval_tokens": response_data.get("eval_count"),
            "finish_reason": "malformed_response",
            "error": "Malformed or unexpected response structure from Ollama.",
        }

    cleaned_answer = clean_llm_response(message["content"])
    if not cleaned_answer:
        logger.warning("Ollama returned an empty or whitespace-only completion.")
        return FALLBACK_EMPTY_RESPONSE_MESSAGE, {
            "model": response_data.get("model", settings.OLLAMA_MODEL),
            "status": "empty_response",
            "latency_ms": latency_ms,
            "prompt_tokens": response_data.get("prompt_eval_count"),
            "eval_tokens": response_data.get("eval_count"),
            "finish_reason": "empty_response",
            "error": "Ollama returned an empty or whitespace-only completion.",
        }

    generation = {
        "model": response_data.get("model", settings.OLLAMA_MODEL),
        "status": "success",
        "latency_ms": latency_ms,
        "prompt_tokens": response_data.get("prompt_eval_count"),
        "eval_tokens": response_data.get("eval_count"),
        "finish_reason": response_data.get("done_reason"),
        "error": None,
    }
    return cleaned_answer, generation


def _handle_ollama_http_response(
    response: httpx.Response,
    latency_ms: int,
    sources: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Processes an HTTP response from Ollama into a standardized answer dictionary."""
    if response.status_code == 404:
        logger.warning(
            f"Ollama returned HTTP 404 (model '{settings.OLLAMA_MODEL}' not found): "
            f"{str(getattr(response, 'text', ''))[:200]}"
        )
        return {
            "generated_answer": (
                f"The configured local model '{settings.OLLAMA_MODEL}' was not found in Ollama. "
                "Please pull or configure the model and try again."
            ),
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "model_not_found",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "model_not_found",
                "error": f"Ollama HTTP 404: Model '{settings.OLLAMA_MODEL}' not found.",
            },
        }

    if response.status_code != 200:
        logger.warning(
            f"Ollama returned HTTP {response.status_code}: {str(getattr(response, 'text', ''))[:200]}"
        )
        return {
            "generated_answer": FALLBACK_GENERIC_ERROR_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "failed",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "http_error",
                "error": f"Ollama returned HTTP {response.status_code}.",
            },
        }

    try:
        data = response.json()
    except (ValueError, TypeError) as exc:
        logger.warning(f"Failed to decode JSON from Ollama response: {exc}")
        return {
            "generated_answer": FALLBACK_MALFORMED_RESPONSE_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "malformed_response",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "malformed_response",
                "error": "Failed to parse JSON response from Ollama.",
            },
        }

    cleaned_answer, generation = parse_ollama_response(data, latency_ms)
    return {
        "generated_answer": cleaned_answer,
        "sources": sources,
        "generation": generation,
    }


async def generate_answer_async(
    query: str,
    candidates: Sequence[Dict[str, Any]],
    conversation_history: Sequence[Dict[str, Any]] | None = None,
    default_score_type: str | None = None,
) -> Dict[str, Any]:
    """Asynchronously generates an answer using local Ollama model.

    Args:
        query: User question.
        candidates: Top retrieved candidate chunks.
        conversation_history: Optional previous conversation messages for reference resolution.
        default_score_type: Optional fallback score_type for source attribution.

    Returns:
        Dict with keys:
            - "generated_answer": str
            - "sources": List[Dict[str, Any]]
            - "generation": Dict[str, Any]
    """
    sources = extract_sources(candidates, default_score_type=default_score_type)
    if not sources:
        return {
            "generated_answer": FALLBACK_NO_INFO_MESSAGE,
            "sources": [],
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "skipped",
                "latency_ms": 0,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "no_context",
                "error": None,
            },
        }

    context_text = format_context_prompt(sources)
    payload = build_chat_payload(
        query=query,
        context_text=context_text,
        conversation_history=conversation_history,
    )

    start_time = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
            response = await client.post(
                settings.OLLAMA_CHAT_ENDPOINT,
                json=payload,
            )

        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        return _handle_ollama_http_response(response, latency_ms, sources)

    except httpx.ConnectError as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.warning(f"Ollama connection error: {exc}")
        return {
            "generated_answer": FALLBACK_UNAVAILABLE_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "unavailable",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "unavailable",
                "error": "Could not connect to local Ollama service.",
            },
        }

    except httpx.TimeoutException as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.warning(f"Ollama generation timed out: {exc}")
        return {
            "generated_answer": FALLBACK_TIMEOUT_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "timeout",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "timeout",
                "error": f"Request to Ollama timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s.",
            },
        }

    except Exception as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.error(f"Unexpected error in LLM generation: {exc}", exc_info=True)
        return {
            "generated_answer": FALLBACK_GENERIC_ERROR_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "failed",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "failed",
                "error": "Unexpected error during LLM answer generation.",
            },
        }


def generate_answer(
    query: str,
    candidates: Sequence[Dict[str, Any]],
    conversation_history: Sequence[Dict[str, Any]] | None = None,
    default_score_type: str | None = None,
) -> Dict[str, Any]:
    """Synchronously generates an answer using local Ollama model.

    Args:
        query: User question.
        candidates: Top retrieved candidate chunks.
        conversation_history: Optional previous conversation messages for reference resolution.
        default_score_type: Optional fallback score_type for source attribution.

    Returns:
        Dict with keys:
            - "generated_answer": str
            - "sources": List[Dict[str, Any]]
            - "generation": Dict[str, Any]
    """
    sources = extract_sources(candidates, default_score_type=default_score_type)
    if not sources:
        return {
            "generated_answer": FALLBACK_NO_INFO_MESSAGE,
            "sources": [],
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "skipped",
                "latency_ms": 0,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "no_context",
                "error": None,
            },
        }

    context_text = format_context_prompt(sources)
    payload = build_chat_payload(
        query=query,
        context_text=context_text,
        conversation_history=conversation_history,
    )

    start_time = time.perf_counter()
    try:
        with httpx.Client(timeout=settings.OLLAMA_TIMEOUT_SECONDS) as client:
            response = client.post(
                settings.OLLAMA_CHAT_ENDPOINT,
                json=payload,
            )

        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        return _handle_ollama_http_response(response, latency_ms, sources)

    except httpx.ConnectError as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.warning(f"Ollama connection error: {exc}")
        return {
            "generated_answer": FALLBACK_UNAVAILABLE_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "unavailable",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "unavailable",
                "error": "Could not connect to local Ollama service.",
            },
        }

    except httpx.TimeoutException as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.warning(f"Ollama generation timed out: {exc}")
        return {
            "generated_answer": FALLBACK_TIMEOUT_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "timeout",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "timeout",
                "error": f"Request to Ollama timed out after {settings.OLLAMA_TIMEOUT_SECONDS}s.",
            },
        }

    except Exception as exc:
        latency_ms = max(0, int(round((time.perf_counter() - start_time) * 1000)))
        logger.error(f"Unexpected error in LLM generation: {exc}", exc_info=True)
        return {
            "generated_answer": FALLBACK_GENERIC_ERROR_MESSAGE,
            "sources": sources,
            "generation": {
                "model": settings.OLLAMA_MODEL,
                "status": "failed",
                "latency_ms": latency_ms,
                "prompt_tokens": None,
                "eval_tokens": None,
                "finish_reason": "failed",
                "error": "Unexpected error during LLM answer generation.",
            },
        }
