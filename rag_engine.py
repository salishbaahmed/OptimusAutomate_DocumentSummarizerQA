"""
rag_engine.py

Core engine for the Document Summarizer & Q&A Bot.
Handles:
- PDF/text parsing with PyMuPDF (fitz) and unicode decoders.
- Custom recursive character/word-based chunking with page number tracking.
- Local sentence-transformers embeddings with cached model loading.
- In-memory FAISS vector indexing with progress callback support.
- Groq API integration (llama-3.3-70b-versatile) for direct & map-reduce summarization.
- Groq API integration for strict Retrieval-Augmented Q&A.
"""

import os
import math
import numpy as np
import fitz  # PyMuPDF
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
from groq import Groq

# ---------------------------------------------------------------------------
# Embedding model configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Groq LLM setup
# ---------------------------------------------------------------------------
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

def get_groq_client() -> Groq:
    """
    Initialize and return the Groq client.
    Loads the GROQ_API_KEY from environment variables.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY environment variable is not set. "
            "Please configure your .env file with a valid Groq API key."
        )
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Caching the SentenceTransformer model
# ---------------------------------------------------------------------------
@st.cache_resource
def get_embedding_model() -> SentenceTransformer:
    """
    Load the sentence-transformers model once and cache it.
    """
    try:
        return SentenceTransformer(EMBEDDING_MODEL_NAME)
    except Exception as e:
        raise RuntimeError(f"Failed to load sentence-transformers model: {str(e)}")


# ---------------------------------------------------------------------------
# 1. Document Loading
# ---------------------------------------------------------------------------
def extract_text_from_pdf(file_bytes: bytes) -> list[dict]:
    """
    Parse PDF file bytes page-by-page using PyMuPDF (fitz).
    Returns a list of dicts: [{"text": str, "page": int}]
    """
    pages = []
    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for i, page in enumerate(doc):
            text = page.get_text()
            pages.append({
                "text": text,
                "page": i + 1
            })
        
        # Check if the extracted text is empty
        total_text_len = sum(len(p["text"].strip()) for p in pages)
        if total_text_len == 0:
            raise ValueError(
                "Could not extract any text from the PDF. "
                "The file may be image-only (scanned), empty, or corrupted."
            )
        return pages
    except ValueError as ve:
        raise ve
    except Exception as e:
        raise RuntimeError(f"Error parsing PDF with PyMuPDF: {str(e)}")


def extract_text_from_txt(file_bytes: bytes) -> list[dict]:
    """
    Decode plain text file bytes using UTF-8 (fallback to Latin-1).
    Returns a list containing a single page dictionary: [{"text": str, "page": 1}]
    """
    try:
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")
            
        if not text.strip():
            raise ValueError("The uploaded text file is empty.")
            
        return [{"text": text, "page": 1}]
    except ValueError as ve:
        raise ve
    except Exception as e:
        raise RuntimeError(f"Error parsing text file: {str(e)}")


def extract_document_text(file_name: str, file_bytes: bytes) -> list[dict]:
    """
    Dispatches file extraction based on extension.
    Returns: list of dicts [{"text": str, "page": int}]
    """
    ext = file_name.split(".")[-1].lower()
    if ext == "pdf":
        return extract_text_from_pdf(file_bytes)
    elif ext == "txt":
        return extract_text_from_txt(file_bytes)
    else:
        raise ValueError(f"Unsupported file format: .{ext}. Please upload a .pdf or .txt file.")


# ---------------------------------------------------------------------------
# 2. Chunking
# ---------------------------------------------------------------------------
def recursive_split_text(text: str, separators: list[str], max_words: int, overlap_words: int) -> list[str]:
    """
    Recursively splits a text into chunks based on word count constraints
    and hierarchical separators (paragraphs, lines, sentences, spaces).
    """
    words = text.split()
    if len(words) <= max_words:
        return [text]
    
    # Identify the highest priority separator present in the text
    sep = " "
    remaining_seps = []
    for i, s in enumerate(separators):
        if s in text:
            sep = s
            remaining_seps = separators[i+1:]
            break
            
    parts = text.split(sep)
    chunks = []
    current_chunk_parts = []
    current_word_count = 0
    
    for part in parts:
        part_word_count = len(part.split())
        
        # If a single part exceeds max_words, split it recursively
        if part_word_count > max_words:
            if current_chunk_parts:
                chunks.append(sep.join(current_chunk_parts))
                current_chunk_parts = []
                current_word_count = 0
            
            sub_chunks = recursive_split_text(part, remaining_seps, max_words, overlap_words)
            chunks.extend(sub_chunks)
            
        elif current_word_count + part_word_count <= max_words:
            current_chunk_parts.append(part)
            current_word_count += part_word_count
        else:
            # Flush current chunk
            if current_chunk_parts:
                chunks.append(sep.join(current_chunk_parts))
            
            # Select trailing parts from current group for overlap
            overlap_parts = []
            overlap_word_count = 0
            for p in reversed(current_chunk_parts):
                p_word_count = len(p.split())
                if overlap_word_count + p_word_count <= overlap_words:
                    overlap_parts.insert(0, p)
                    overlap_word_count += p_word_count
                else:
                    break
            
            current_chunk_parts = overlap_parts + [part]
            current_word_count = overlap_word_count + part_word_count
            
    if current_chunk_parts:
        chunks.append(sep.join(current_chunk_parts))
        
    return chunks


def split_text_into_chunks(pages: list[dict], max_words: int = 300, overlap_words: int = 50) -> list[dict]:
    """
    Takes a list of page dicts and splits each page's text into overlapping chunks.
    Maintains the mapping of chunk -> page.
    Returns a list of dicts: [{"text": str, "page": int}]
    """
    chunks = []
    separators = ["\n\n", "\n", ". ", " "]
    
    for page_data in pages:
        text = page_data["text"]
        page_num = page_data["page"]
        
        page_chunks = recursive_split_text(text, separators, max_words, overlap_words)
        for chunk_text in page_chunks:
            cleaned = chunk_text.strip()
            if cleaned:
                chunks.append({
                    "text": cleaned,
                    "page": page_num
                })
    return chunks


# ---------------------------------------------------------------------------
# 3. Embeddings & Vector Store
# ---------------------------------------------------------------------------
def build_faiss_index(chunks: list[dict], progress_callback=None) -> faiss.IndexFlatL2:
    """
    Generates embeddings for all chunks and builds an in-memory FAISS L2 index.
    Supports a progress callback to update progress in the Streamlit UI.
    """
    if not chunks:
        raise ValueError("No chunks found to index.")
        
    try:
        model = get_embedding_model()
        texts = [c["text"] for c in chunks]
        
        batch_size = 32
        embeddings_list = []
        num_chunks = len(texts)
        
        for i in range(0, num_chunks, batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_embeds = model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
            embeddings_list.append(batch_embeds)
            
            if progress_callback:
                progress_callback(min((i + batch_size) / num_chunks, 1.0))
                
        embeddings = np.vstack(embeddings_list).astype("float32")
        dim = embeddings.shape[1]
        
        # Build Flat L2 index
        index = faiss.IndexFlatL2(dim)
        index.add(embeddings)
        
        return index
    except Exception as e:
        raise RuntimeError(f"Error building FAISS index: {str(e)}")


def retrieve_relevant_chunks(query: str, index: faiss.IndexFlatL2, chunks: list[dict], k: int = 4) -> list[dict]:
    """
    Embeds the search query, queries the FAISS index, and returns the top-k relevant chunks.
    Returns: list of dicts [{"text": str, "page": int, "score": float}]
    """
    try:
        model = get_embedding_model()
        query_vector = model.encode([query], convert_to_numpy=True).astype("float32")
        
        distances, indices = index.search(query_vector, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1 or idx >= len(chunks):
                continue
            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(dist)
            })
        return results
    except Exception as e:
        raise RuntimeError(f"Error retrieving context from index: {str(e)}")


# ---------------------------------------------------------------------------
# 4. Summarization
# ---------------------------------------------------------------------------
def call_groq(messages: list, temperature: float = 0.3) -> str:
    """
    Helper to execute a completion call against the Groq API.
    """
    try:
        client = get_groq_client()
        response = client.chat.completions.create(
            messages=messages,
            model=GROQ_MODEL_NAME,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        raise RuntimeError(f"Groq LLM call failed: {str(e)}")


def enforce_summary_length(summary_text: str) -> str:
    """
    Checks if the summary exceeds 300 words. If so, makes a strict follow-up 
    LLM call to condense it to around 200-280 words.
    """
    if len(summary_text.split()) <= 300:
        return summary_text
        
    condense_messages = [
        {
            "role": "system", 
            "content": "You are a strict editor. The following summary is too long. Condense it to be a natural, informative summary of roughly 200-280 words total. Preserve the exact structure (a short overview paragraph and a 'Key Takeaways' bulleted list). Remove excess fluff if necessary."
        },
        {"role": "user", "content": f"Condense this summary to roughly 200-280 words:\n\n{summary_text}"}
    ]
    
    try:
        return call_groq(condense_messages, temperature=0.1)
    except:
        return summary_text


def generate_summary(chunks: list[dict]) -> str:
    """
    Generates a structured document summary.
    If the document has <= 3000 words, it summarizes directly.
    Otherwise, it utilizes a map-reduce strategy to summarize chunk batches first.
    """
    if not chunks:
        return "The document has no text to summarize."
        
    total_words = sum(len(c["text"].split()) for c in chunks)
    
    # Prompt instructing Groq on the required format and strict length caps
    summary_instruction = (
        "You are an expert document summarizer. Create a clear, high-quality summary of the document. "
        "HARD CONSTRAINT: Write a natural, informative summary of roughly 200-280 words total, including both the overview paragraph and bullet points combined. "
        "Your response MUST be structured exactly as follows and strictly adhere to these length limits:\n\n"
        "1. A professional overview paragraph summarizing the core theme. This paragraph MUST be 3-5 sentences (roughly 80-120 words).\n"
        "2. A section titled 'Key Takeaways' followed by a bulleted list of distinct points detailing the main elements. "
        "Include 4-6 bullet points. Each bullet point MUST be a concise but detailed sentence (roughly 20-30 words each).\n\n"
        "Start directly with the summary text. Do NOT include any meta-introductions (like 'Here is the summary') or conversational transitions."
    )

    try:
        # Threshold: 3000 words
        if total_words <= 3000:
            full_text = "\n\n".join(c["text"] for c in chunks)
            messages = [
                {"role": "system", "content": summary_instruction},
                {"role": "user", "content": f"Document content:\n\n{full_text}"}
            ]
            raw_summary = call_groq(messages, temperature=0.3)
            return enforce_summary_length(raw_summary)
        else:
            # Map-Reduce: group chunks into batches of 4 (~2000 words per batch)
            batch_size = 4
            batches = [chunks[i:i+batch_size] for i in range(0, len(chunks), batch_size)]
            
            batch_summaries = []
            for idx, batch in enumerate(batches):
                batch_text = "\n\n".join(c["text"] for c in batch)
                map_messages = [
                    {
                        "role": "system",
                        "content": "Summarize the following section of a document. "
                                   "Be concise, extracting key points. Keep your answer to a very short paragraph (under 75 words)."
                    },
                    {"role": "user", "content": f"Section text:\n\n{batch_text}"}
                ]
                batch_summary = call_groq(map_messages, temperature=0.2)
                batch_summaries.append(batch_summary)
                
            # Reduce step: combine all partial summaries
            combined_summaries = "\n\n".join(
                f"--- Partial Summary {i+1} ---\n{summary}"
                for i, summary in enumerate(batch_summaries)
            )
            
            reduce_messages = [
                {
                    "role": "system",
                    "content": f"{summary_instruction}\n\nCombine these partial section summaries into a single cohesive summary."
                },
                {"role": "user", "content": f"Partial Summaries:\n\n{combined_summaries}"}
            ]
            raw_summary = call_groq(reduce_messages, temperature=0.3)
            return enforce_summary_length(raw_summary)
            
    except Exception as e:
        raise RuntimeError(f"Error generating summary: {str(e)}")


# ---------------------------------------------------------------------------
# 5. Q&A (RAG)
# ---------------------------------------------------------------------------
def answer_question(query: str, retrieved_chunks: list[dict]) -> tuple[str, list[dict]]:
    """
    Answers a question strictly using the provided context blocks.
    Instructs the LLM to return a default refusal if the answer is not in context.
    Returns: (answer_text, sources)
    """
    if not retrieved_chunks:
        return "I don't see this information in the document.", []
        
    try:
        # Format the context block with page citations
        context_items = []
        for i, item in enumerate(retrieved_chunks):
            page_label = f"Page {item['page']}" if item.get("page") else "N/A"
            context_items.append(f"[Source {i+1} - {page_label}]\n{item['text']}")
            
        context_block = "\n\n".join(context_items)
        
        system_prompt = (
            "You are a strict document Q&A assistant. Answer the user's question using ONLY the context provided below.\n\n"
            "Constraints:\n"
            "1. Base your answer strictly on the provided context. Do NOT use any external knowledge or make assumptions.\n"
            "2. If the answer cannot be directly and explicitly found in the context, respond with EXACTLY: 'I don't see this information in the document.'\n"
            "3. Do NOT mention page numbers or source labels in your text directly (e.g. do not write 'According to Source 1...'), "
            "but speak factually based on the content.\n"
            "4. Keep the answer direct and clear."
        )
        
        user_prompt = (
            f"--- CONTEXT ---\n{context_block}\n--- END CONTEXT ---\n\n"
            f"Question: {query}"
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        answer = call_groq(messages, temperature=0.1)
        return answer, retrieved_chunks
    except Exception as e:
        raise RuntimeError(f"Error answering question: {str(e)}")
