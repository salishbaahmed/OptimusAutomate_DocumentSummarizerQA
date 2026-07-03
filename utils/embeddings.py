"""
embeddings.py — Embedding generation and FAISS index management.

Supports two embedding backends:
  1. OpenAI  text-embedding-3-small  (requires OPENAI_API_KEY)
  2. Local   sentence-transformers   all-MiniLM-L6-v2  (free fallback)

The active backend is selected automatically: OpenAI if a valid key is
present, otherwise sentence-transformers.
"""

import os
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Configurable model names — change these to swap embedding providers
# ---------------------------------------------------------------------------
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _openai_api_key() -> str | None:
    """Return the OpenAI API key from the environment, or None."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key if key and key != "your_key_here" else None


def _use_openai() -> bool:
    """Decide whether to use the OpenAI embedding backend."""
    return _openai_api_key() is not None


# ---------------------------------------------------------------------------
# Embedding functions
# ---------------------------------------------------------------------------

def get_embeddings_openai(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings via the OpenAI API.

    Args:
        texts: A list of text strings to embed.

    Returns:
        A 2-D numpy array of shape (len(texts), embedding_dim).

    Raises:
        RuntimeError: If the API call fails.
    """
    from openai import OpenAI

    try:
        client = OpenAI(api_key=_openai_api_key())
        response = client.embeddings.create(
            model=OPENAI_EMBEDDING_MODEL,
            input=texts,
        )
        # Sort by index to preserve ordering
        sorted_data = sorted(response.data, key=lambda d: d.index)
        embeddings = [d.embedding for d in sorted_data]
        return np.array(embeddings, dtype="float32")
    except Exception as exc:
        raise RuntimeError(
            f"OpenAI embedding API call failed: {exc}. "
            "Check your OPENAI_API_KEY and network connectivity."
        ) from exc


def get_embeddings_local(texts: List[str]) -> np.ndarray:
    """
    Generate embeddings using a local sentence-transformers model.

    Downloads the model on first use (~80 MB). Subsequent calls use
    the cached model.

    Args:
        texts: A list of text strings to embed.

    Returns:
        A 2-D numpy array of shape (len(texts), embedding_dim).
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings.astype("float32")


def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Unified entry point: pick OpenAI or local backend automatically.

    Args:
        texts: Texts to embed.

    Returns:
        Numpy array of embeddings.
    """
    if _use_openai():
        return get_embeddings_openai(texts)
    return get_embeddings_local(texts)


def get_embedding_backend_name() -> str:
    """Return a human-readable name for the active embedding backend."""
    if _use_openai():
        return f"OpenAI ({OPENAI_EMBEDDING_MODEL})"
    return f"Local ({LOCAL_EMBEDDING_MODEL})"


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(
    chunks: List[str],
) -> Dict:
    """
    Build a FAISS index from document chunks.

    Steps:
        1. Generate embeddings for all chunks.
        2. Create an IndexFlatIP (inner-product / cosine similarity after
           L2-normalisation).
        3. Return a dict containing the index, chunks, and embeddings metadata.

    Args:
        chunks: The text chunks to index.

    Returns:
        A dictionary with keys:
            - "index":  the FAISS index object
            - "chunks": the original chunk texts (aligned by row)
            - "dim":    the embedding dimensionality
    """
    import faiss

    embeddings = get_embeddings(chunks)

    # Normalise so inner product == cosine similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    return {
        "index": index,
        "chunks": chunks,
        "dim": dim,
    }


def search_faiss_index(
    query: str,
    index_data: Dict,
    top_k: int = 4,
) -> List[Tuple[str, float]]:
    """
    Retrieve the top-k most relevant chunks for a query.

    Args:
        query: The user's question or search string.
        index_data: The dict returned by ``build_faiss_index``.
        top_k: Number of results to return.

    Returns:
        A list of (chunk_text, similarity_score) tuples, sorted by
        descending relevance.
    """
    import faiss

    # Embed the query with the same backend used for indexing
    query_vec = get_embeddings([query])
    faiss.normalize_L2(query_vec)

    distances, indices = index_data["index"].search(query_vec, top_k)

    results: List[Tuple[str, float]] = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx == -1:
            continue  # FAISS returns -1 when fewer than top_k vectors exist
        results.append((index_data["chunks"][idx], float(dist)))

    return results
