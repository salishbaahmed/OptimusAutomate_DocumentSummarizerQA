"""
extract.py — PDF and text file extraction utilities.

Provides functions to extract raw text from uploaded .pdf and .txt files.
Uses pdfplumber as the primary PDF parser, with PyPDF2 as a fallback.
"""

import io
from typing import Optional

import streamlit as st


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF file's raw bytes.

    Strategy:
        1. Try pdfplumber first (better at handling complex layouts).
        2. If pdfplumber fails or returns empty text, fall back to PyPDF2.

    Args:
        file_bytes: The raw bytes of the uploaded PDF.

    Returns:
        The concatenated text from all pages of the PDF.

    Raises:
        ValueError: If no text could be extracted by either parser.
    """
    text = _extract_with_pdfplumber(file_bytes)

    # Fallback to PyPDF2 if pdfplumber yields nothing useful
    if not text or len(text.strip()) == 0:
        text = _extract_with_pypdf2(file_bytes)

    if not text or len(text.strip()) == 0:
        raise ValueError(
            "Could not extract any text from the PDF. "
            "The file may be image-based (scanned) or corrupted."
        )

    return text


def _extract_with_pdfplumber(file_bytes: bytes) -> Optional[str]:
    """
    Attempt PDF text extraction using pdfplumber.

    Args:
        file_bytes: Raw bytes of the PDF.

    Returns:
        Extracted text or None if extraction fails.
    """
    try:
        import pdfplumber

        pages_text = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    pages_text.append(page_text)
        return "\n\n".join(pages_text)
    except Exception as exc:
        # Log but don't crash — we'll try the fallback
        st.warning(f"pdfplumber extraction failed, trying PyPDF2 fallback… ({exc})")
        return None


def _extract_with_pypdf2(file_bytes: bytes) -> Optional[str]:
    """
    Attempt PDF text extraction using PyPDF2.

    Args:
        file_bytes: Raw bytes of the PDF.

    Returns:
        Extracted text or None if extraction fails.
    """
    try:
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(file_bytes))
        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                pages_text.append(page_text)
        return "\n\n".join(pages_text)
    except Exception as exc:
        st.warning(f"PyPDF2 extraction also failed: {exc}")
        return None


def extract_text_from_txt(file_bytes: bytes) -> str:
    """
    Decode a plain-text file from bytes.

    Tries UTF-8 first, then falls back to latin-1 (which never raises).

    Args:
        file_bytes: The raw bytes of the uploaded text file.

    Returns:
        The decoded text content.

    Raises:
        ValueError: If the resulting text is empty.
    """
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1")

    if not text.strip():
        raise ValueError("The uploaded text file is empty.")

    return text


def extract_text(uploaded_file) -> str:
    """
    Top-level dispatcher: detect file type and extract text accordingly.

    Args:
        uploaded_file: A Streamlit UploadedFile object.

    Returns:
        The extracted text.

    Raises:
        ValueError: For unsupported file types or extraction failures.
    """
    file_name: str = uploaded_file.name.lower()
    file_bytes: bytes = uploaded_file.read()

    if file_name.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif file_name.endswith(".txt"):
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file type: '{file_name}'. Please upload a .pdf or .txt file."
        )
