"""
chunking.py — Text splitting / chunking utilities.

Uses LangChain's RecursiveCharacterTextSplitter to break a document
into overlapping chunks suitable for embedding and retrieval.
"""

from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Default chunk parameters (can be overridden via the Streamlit sidebar)
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def split_text_into_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """
    Split a long text into smaller, overlapping chunks.

    The RecursiveCharacterTextSplitter tries to split on paragraph
    boundaries first, then sentences, then words, so chunks tend to
    be semantically coherent.

    Args:
        text: The full document text.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters that consecutive chunks share,
                       providing context continuity at boundaries.

    Returns:
        A list of text chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],  # prefer natural breakpoints
    )

    chunks = splitter.split_text(text)
    return chunks
