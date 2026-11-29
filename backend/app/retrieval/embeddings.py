"""Dedicated embedding module using Sentence Transformers.

Responsible for:
- Loading the SentenceTransformer model (singleton/cached).
- Generating embeddings for arbitrary text and document batches.
- Generating query embeddings.
- Handling empty/whitespace inputs safely by returning zero vectors.
- Computing cosine similarity between embedding vectors.
"""

import logging
import threading
from typing import List, Sequence
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings

logger = logging.getLogger("reasoning_agent.embeddings")

# Global singleton model instance to avoid re-loading on every call
_MODEL_INSTANCE: SentenceTransformer | None = None
_MODEL_LOCK = threading.Lock()
_DEFAULT_EMBEDDING_DIM = 384


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Retrieves or initializes the SentenceTransformer model instance (thread-safe).

    Args:
        model_name: Pretrained model name. Defaults to settings.EMBEDDING_MODEL_NAME.

    Returns:
        Loaded SentenceTransformer instance.
    """
    global _MODEL_INSTANCE
    if model_name is None:
        model_name = settings.EMBEDDING_MODEL_NAME

    if _MODEL_INSTANCE is None:
        with _MODEL_LOCK:
            if _MODEL_INSTANCE is None:
                logger.info(f"Loading SentenceTransformer model: {model_name}")
                _MODEL_INSTANCE = SentenceTransformer(model_name)
                logger.info(f"Model {model_name} loaded successfully.")

    return _MODEL_INSTANCE


def get_embedding_dimension(model_name: str | None = None) -> int:
    """Returns the embedding vector dimension for the active model."""
    try:
        model = get_embedding_model(model_name)
        if hasattr(model, "get_embedding_dimension"):
            dim = model.get_embedding_dimension()
        elif hasattr(model, "get_sentence_embedding_dimension"):
            dim = model.get_sentence_embedding_dimension()
        else:
            dim = _DEFAULT_EMBEDDING_DIM
        return dim if dim is not None else _DEFAULT_EMBEDDING_DIM
    except Exception:
        return _DEFAULT_EMBEDDING_DIM


def generate_embedding(text: str, model_name: str | None = None) -> np.ndarray:
    """Generates a normalized 1D embedding vector for a given text.

    Safely handles empty or whitespace-only inputs by returning a zero vector.

    Args:
        text: Input string to embed.
        model_name: Optional override for the model name.

    Returns:
        1D numpy array of shape (embedding_dim,) and dtype float32.
    """
    dim = get_embedding_dimension(model_name)
    if not text or not text.strip():
        return np.zeros(dim, dtype=np.float32)

    model = get_embedding_model(model_name)
    embedding = model.encode(
        text.strip(),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embedding, dtype=np.float32)


def generate_query_embedding(query: str, model_name: str | None = None) -> np.ndarray:
    """Generates an embedding vector for a user query.

    Args:
        query: User query string.
        model_name: Optional override for the model name.

    Returns:
        1D numpy array of shape (embedding_dim,).
    """
    return generate_embedding(query, model_name=model_name)


def generate_text_embeddings(
    texts: Sequence[str],
    model_name: str | None = None,
) -> np.ndarray:
    """Generates embeddings for a sequence of texts in batch.

    Safely handles empty sequences and empty strings within the batch.

    Args:
        texts: Collection of text strings to embed.
        model_name: Optional override for the model name.

    Returns:
        2D numpy array of shape (len(texts), embedding_dim).
    """
    dim = get_embedding_dimension(model_name)
    if not texts:
        return np.empty((0, dim), dtype=np.float32)

    model = get_embedding_model(model_name)
    cleaned_texts = [t.strip() if t and t.strip() else "" for t in texts]

    # Find non-empty texts to encode
    non_empty_indices = [i for i, t in enumerate(cleaned_texts) if t]

    result = np.zeros((len(texts), dim), dtype=np.float32)
    if non_empty_indices:
        batch_inputs = [cleaned_texts[i] for i in non_empty_indices]
        encoded_batch = model.encode(
            batch_inputs,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        for idx, enc in zip(non_empty_indices, encoded_batch):
            result[idx] = np.asarray(enc, dtype=np.float32)

    return result


def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two 1D embedding vectors.

    Formula: dot(v1, v2) / (norm(v1) * norm(v2))

    Args:
        vec1: First 1D numpy vector.
        vec2: Second 1D numpy vector.

    Returns:
        Float cosine similarity between -1.0 and 1.0 (or 0.0 for zero vectors).
    """
    v1 = np.asarray(vec1, dtype=np.float32).flatten()
    v2 = np.asarray(vec2, dtype=np.float32).flatten()

    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))

    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    dot = float(np.dot(v1, v2))
    sim = dot / (norm1 * norm2)
    return float(np.clip(sim, -1.0, 1.0))
