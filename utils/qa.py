"""
qa.py — Summarization and Retrieval-Augmented Q&A logic.

All LLM calls go through the OpenAI-compatible API.  To swap providers
(e.g. Groq, Gemini, Azure), change ``LLM_BASE_URL`` and ``LLM_MODEL``
below — no other code changes are required.
"""

import os
import math
from typing import Dict, List, Tuple

from utils.embeddings import search_faiss_index

# ---------------------------------------------------------------------------
# ⚙️  LLM configuration — edit these constants to swap providers
# ---------------------------------------------------------------------------
LLM_MODEL: str = "gpt-4o-mini"
LLM_BASE_URL: str | None = None  # None → default OpenAI endpoint
# Examples for other providers:
#   LLM_BASE_URL = "https://api.groq.com/openai/v1"   ; LLM_MODEL = "llama-3.3-70b-versatile"
#   LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"  ; LLM_MODEL = "gemini-2.0-flash"

# Summarization parameters
SUMMARY_TARGET_WORDS = "300-400"
MAX_CHUNKS_PER_MAP_BATCH = 20  # chunks processed per map step


def _get_llm_client():
    """
    Create and return an OpenAI client configured for the chosen provider.

    Raises:
        RuntimeError: If OPENAI_API_KEY is not set.
    """
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise RuntimeError(
            "OPENAI_API_KEY is not set. "
            "Please add a valid API key to your .env file."
        )

    kwargs: dict = {"api_key": api_key}
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL

    return OpenAI(**kwargs)


def _call_llm(messages: List[Dict[str, str]], temperature: float = 0.3) -> str:
    """
    Send a chat-completion request to the configured LLM.

    Args:
        messages: A list of {"role": ..., "content": ...} dicts.
        temperature: Sampling temperature (lower = more deterministic).

    Returns:
        The assistant's reply as a string.

    Raises:
        RuntimeError: On API errors.
    """
    try:
        client = _get_llm_client()
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except RuntimeError:
        raise  # re-raise our own key-missing errors
    except Exception as exc:
        raise RuntimeError(f"LLM API call failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Summarization (map-reduce approach)
# ---------------------------------------------------------------------------

def _summarize_chunk_batch(chunks: List[str]) -> str:
    """
    Produce a brief summary for a batch of chunks (the "map" step).

    Each chunk is labelled with its index so the LLM can reference them.
    """
    numbered = "\n\n".join(
        f"[Chunk {i+1}]\n{c}" for i, c in enumerate(chunks)
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are a document summarizer. Given several text chunks from "
                "the same document, produce a clear and concise summary that "
                "captures all key points. Write in coherent prose, not bullet "
                "points. Keep your summary to 150 words or fewer."
            ),
        },
        {"role": "user", "content": numbered},
    ]
    return _call_llm(messages, temperature=0.2)


def summarize_document(chunks: List[str]) -> str:
    """
    Generate a concise document summary using a map-reduce strategy.

    1. **Map**: split chunks into batches, summarize each batch.
    2. **Reduce**: combine batch summaries into one final summary of
       ``SUMMARY_TARGET_WORDS`` words.

    Args:
        chunks: The document's text chunks.

    Returns:
        A cohesive summary string.
    """
    # --- Map phase ---
    n_batches = math.ceil(len(chunks) / MAX_CHUNKS_PER_MAP_BATCH)
    batch_summaries: List[str] = []

    for i in range(n_batches):
        start = i * MAX_CHUNKS_PER_MAP_BATCH
        end = start + MAX_CHUNKS_PER_MAP_BATCH
        batch = chunks[start:end]
        batch_summaries.append(_summarize_chunk_batch(batch))

    # --- Reduce phase ---
    combined = "\n\n".join(
        f"[Section {i+1} Summary]\n{s}" for i, s in enumerate(batch_summaries)
    )
    messages = [
        {
            "role": "system",
            "content": (
                f"You are a document summarizer. You will receive several "
                f"partial summaries of a document. Combine them into a single, "
                f"coherent summary of {SUMMARY_TARGET_WORDS} words. "
                f"Preserve all key points and maintain a logical flow. "
                f"Write in clear, professional prose."
            ),
        },
        {"role": "user", "content": combined},
    ]
    return _call_llm(messages, temperature=0.25)


# ---------------------------------------------------------------------------
# Retrieval-Augmented Q&A
# ---------------------------------------------------------------------------

def answer_question(
    question: str,
    index_data: Dict,
    top_k: int = 4,
) -> Tuple[str, List[Tuple[str, float]]]:
    """
    Answer a user question using RAG (Retrieval-Augmented Generation).

    Steps:
        1. Retrieve top-k relevant chunks from the FAISS index.
        2. Build a prompt that embeds the chunks as context.
        3. Instruct the LLM to answer *only* from the provided context.
        4. Return the answer and the source chunks.

    Args:
        question: The user's natural-language question.
        index_data: The FAISS index dict from ``build_faiss_index``.
        top_k: How many chunks to retrieve.

    Returns:
        A tuple of (answer_text, sources) where sources is a list of
        (chunk_text, similarity_score) tuples.
    """
    # Step 1 — Retrieve
    sources = search_faiss_index(question, index_data, top_k=top_k)

    if not sources:
        return (
            "I couldn't find any relevant information in the document.",
            [],
        )

    # Step 2 — Build context prompt
    context_block = "\n\n".join(
        f"[Source {i+1} — relevance {score:.2f}]\n{chunk}"
        for i, (chunk, score) in enumerate(sources)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful document Q&A assistant. Answer the user's "
                "question using ONLY the context provided below. "
                "If the answer is not contained in the context, respond with: "
                "\"I couldn't find that information in the document.\"\n"
                "Do not make up or infer information beyond what the context states.\n\n"
                "--- CONTEXT ---\n"
                f"{context_block}\n"
                "--- END CONTEXT ---"
            ),
        },
        {"role": "user", "content": question},
    ]

    # Step 3 — Generate answer
    answer = _call_llm(messages, temperature=0.2)

    return answer, sources
