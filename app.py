"""
app.py

Document Summarizer & Q&A Bot Streamlit UI.
Orchestrates file upload, parsing, chunking, embedding, vector indexing,
summarization, and RAG Q&A in a clean, professional dark-themed layout.

Run with:
    streamlit run app.py
"""

import streamlit as st
import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Import RAG engine components
from rag_engine import (
    extract_document_text,
    split_text_into_chunks,
    build_faiss_index,
    retrieve_relevant_chunks,
    generate_summary,
    answer_question,
    get_groq_client
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Document Summarizer & Q&A Bot",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Modern custom styling (dark-themed glassmorphism)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---------- Google Font ---------- */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* ---------- Root variables ---------- */
    :root {
        /* Use Streamlit's native theme properties for dynamic adaptation */
        --accent: var(--primary-color, #6C63FF);
        --accent-light: #8B83FF; /* Used for gradients */
        --success: #22C55E;
        --error: #EF4444;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        /* Streamlit handles the sidebar background automatically */
        border-right: 1px solid rgba(128, 128, 128, 0.2);
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        background: linear-gradient(135deg, var(--accent) 0%, var(--accent-light) 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    /* ---------- Main header ---------- */
    .main-header {
        text-align: center;
        padding: 1.5rem 0 1rem;
    }
    .main-header h1 {
        font-size: 2.6rem;
        font-weight: 700;
        background: linear-gradient(135deg, var(--accent) 0%, var(--accent-light) 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.25rem;
    }
    .main-header p {
        color: var(--text-color);
        opacity: 0.8;
        font-size: 1.1rem;
    }

    /* ---------- Summary card ---------- */
    .summary-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 12px;
        padding: 1.8rem;
        margin: 1.2rem 0;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        color: var(--text-color);
    }
    .summary-card h3 {
        color: var(--accent);
        margin-top: 0;
        font-size: 1.3rem;
        font-weight: 600;
    }
    .summary-card div,
    .summary-card p,
    .summary-card li,
    .summary-card span {
        color: var(--text-color);
    }

    /* ---------- Status badge ---------- */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 1rem;
    }
    .status-badge.success {
        background: rgba(34,197,94,0.15);
        color: var(--success);
        border: 1px solid rgba(34,197,94,0.3);
    }
    .status-badge.error {
        background: rgba(239,68,68,0.15);
        color: var(--error);
        border: 1px solid rgba(239,68,68,0.3);
    }

    /* ---------- Transitions & Buttons ---------- */
    .stButton > button {
        transition: all 0.25s ease;
        border-radius: 8px;
        font-weight: 500;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(108,99,255,0.2);
    }

    /* ---------- Divider ---------- */
    .section-divider {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, var(--accent), transparent);
        margin: 1.8rem 0;
    }

    /* ---------- Hide Deploy button only ---------- */
    .stAppDeployButton {
        display: none !important;
    }

    /* ---------- Hide Rerun option from three-dots menu ---------- */
    ul[data-testid="main-menu-list"] li:nth-child(1) {
        display: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
def init_session_state():
    """Ensure all required session-state keys exist."""
    defaults = {
        "pages": None,              # parsed page-by-page text: [{"text": str, "page": int}]
        "chunks": None,             # overlapping text chunks: [{"text": str, "page": int}]
        "faiss_index": None,        # FAISS IndexFlatL2 in-memory
        "summary": None,            # generated structured summary string
        "chat_history": [],         # chat history list: [{"question": str, "answer": str, "sources": list}]
        "file_name": None,          # currently processed file name
        "uploader_key": 0,          # incremented on reset to force a fresh file_uploader widget
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

def reset_state():
    """
    Exhaustively clear all document-related state and force the file_uploader
    widget to re-mount by incrementing uploader_key. This prevents any cached
    embeddings, chunks, or chat history from the previous document leaking into
    a newly uploaded document.
    """
    st.session_state["pages"] = None
    st.session_state["chunks"] = None
    st.session_state["faiss_index"] = None
    st.session_state["summary"] = None
    st.session_state["chat_history"] = []
    st.session_state["file_name"] = None
    # Bump the counter so Streamlit treats the file_uploader as a brand-new
    # widget, clearing the previously selected file reference.
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1


# ---------------------------------------------------------------------------
# Sidebar - Upload & Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 📄 Document Upload")
    # key is tied to uploader_key so reset() forces a fresh widget with no
    # memory of the previously selected file.
    uploaded_file = st.file_uploader(
        "Choose a PDF or text file",
        type=["pdf", "txt"],
        help="Supported formats: .pdf, .txt",
        key=f"doc_uploader_{st.session_state['uploader_key']}",
    )

    st.markdown("---")
    st.markdown("## ⚙️ Configuration")

    top_k = st.slider(
        "Top-K context chunks",
        min_value=1,
        max_value=10,
        value=4,
        step=1,
        help="Number of relevant chunks passed to the LLM to answer your question.",
    )

    st.markdown("---")
    st.markdown("## 🧹 Actions")
    if st.button("🔄 Reset / Upload New Document", use_container_width=True):
        reset_state()
        st.rerun()




# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="main-header">
        <h1>📄 Document Summarizer & Q&A Bot</h1>
        <p>Analyze documents, get instant summaries, and query information using in-memory RAG.</p>
    </div>
    <hr class="section-divider">
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Main Flow Logic
# ---------------------------------------------------------------------------

# Check if GROQ_API_KEY is configured
if not os.getenv("GROQ_API_KEY"):
    st.warning("⚠️ **GROQ_API_KEY** is missing from the environment. Please add it to your `.env` file to enable summarization and Q&A features.")
    st.info("Ensure your `.env` file has: `GROQ_API_KEY=your_api_key_here`")
    st.stop()

# -----------------------------------------------------------------------
# Gate logic — use session_state as the source of truth, NOT the widget.
#
# Streamlit reruns the entire script on every interaction (button clicks,
# chat input, sliders, st.rerun(), etc.).  The file_uploader widget can
# transiently return None on those reruns even though the user already
# uploaded a file, causing the document view to disappear and the
# onboarding screen to flash in.  We therefore check session_state first:
#   - If a FAISS index is already built  →  show the full document view.
#   - Elif the uploader just provided a file  →  run the processing pipeline.
#   - Else  →  show the onboarding / empty-state screen.
# -----------------------------------------------------------------------

if st.session_state["faiss_index"] is not None:
    # ----------------------------------------------------------------
    # Document already processed — render the full document view.
    # The file_uploader value is NOT used here at all.
    # ----------------------------------------------------------------

    # Detect if the user has uploaded a *different* file since the last
    # processing run (widget returned a new, non-None value with a
    # different name).  If so, reset and let the elif handle processing.
    if uploaded_file is not None and uploaded_file.name != st.session_state["file_name"]:
        reset_state()
        st.session_state["file_name"] = uploaded_file.name
        st.rerun()

    # --- Display Document Statistics ---
    pages = st.session_state["pages"]
    chunks = st.session_state["chunks"]
    faiss_index = st.session_state["faiss_index"]
    file_name = st.session_state["file_name"]  # use persisted name, not widget

    st.markdown(
        f'<div class="status-badge success">✓ {len(chunks)} chunks indexed in memory</div>',
        unsafe_allow_html=True,
    )

    # Info grid
    col1, col2, col3 = st.columns(3)
    with col1:
        if file_name and file_name.lower().endswith(".pdf"):
            st.metric("Total Pages", len(pages))
        else:
            st.metric("Document Type", "TXT Plaintext")
    with col2:
        st.metric("Chunks Generated", len(chunks))
    with col3:
        total_words = sum(len(p["text"].split()) for p in pages)
        st.metric("Total Word Count", f"{total_words:,}")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # --- 2. Summary Generation ---
    st.markdown("### ✨ Executive Summary")
    if st.session_state["summary"] is None:
        if st.button("⚡ Generate Summary", type="primary"):
            with st.spinner("🧠 Analyzing and summarizing document (map-reduce/direct)..."):
                try:
                    summary = generate_summary(chunks)
                    st.session_state["summary"] = summary
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not generate summary: {str(e)}")
    else:
        summary_html = f"""
            <div class="summary-card">
                <h3>📋 Summarized Content</h3>
                <div>{st.session_state['summary']}</div>
            </div>
            """
        st.markdown(summary_html.replace("$", "\\$"), unsafe_allow_html=True)
        if st.button("🔄 Regenerate Summary"):
            st.session_state["summary"] = None
            st.rerun()

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # --- 3. Retrieval-Augmented Q&A (Chat Interface) ---
    st.markdown("### 💬 Document Q&A Bot")
    st.caption("Ask questions about this document. The model will answer strictly based on the retrieved context.")

    # Display chat history
    for chat in st.session_state["chat_history"]:
        with st.chat_message("user"):
            st.write(chat["question"])
        with st.chat_message("assistant"):
            st.markdown(chat["answer"].replace("$", "\\$"), unsafe_allow_html=True)
            if chat["sources"]:
                with st.expander("📌 View retrieved sources", expanded=False):
                    for idx, src in enumerate(chat["sources"], 1):
                        page_label = f"Page {src['page']}" if src.get("page") else "N/A"
                        st.markdown(f"**Source {idx}** ({page_label} | Distance: `{src['score']:.4f}`):")
                        source_text = f"_{src['text']}_"
                        st.markdown(source_text.replace("$", "\\$"), unsafe_allow_html=True)
                        st.markdown("---")

    # Chat Input
    query = st.chat_input("Ask a question about the document...")
    if query:
        # Display user input immediately
        with st.chat_message("user"):
            st.write(query)
            
        with st.spinner("🔍 Retrieving context & preparing answer..."):
            try:
                # Retrieve relevant chunks from FAISS
                retrieved = retrieve_relevant_chunks(query, faiss_index, chunks, k=top_k)
                # Answer question
                answer, sources = answer_question(query, retrieved)
                
                # Update chat history
                st.session_state["chat_history"].append({
                    "question": query,
                    "answer": answer,
                    "sources": sources
                })
                st.rerun()
            except Exception as e:
                st.error(f"Error answering question: {str(e)}")

elif uploaded_file is not None:
    # ----------------------------------------------------------------
    # A file has just been provided by the uploader — run the
    # processing pipeline (extract → chunk → embed → index).
    # ----------------------------------------------------------------

    # Guard: if a *different* file was already processed, reset first.
    # When file_name is None (first upload), skip the reset to avoid
    # bumping uploader_key which would destroy the widget before processing.
    if st.session_state["file_name"] is not None and st.session_state["file_name"] != uploaded_file.name:
        reset_state()
    st.session_state["file_name"] = uploaded_file.name

    try:
        # Step A: Parse file
        with st.spinner("📖 Reading document text..."):
            file_bytes = uploaded_file.read()
            pages = extract_document_text(uploaded_file.name, file_bytes)
            st.session_state["pages"] = pages

        # Step B: Chunk text
        with st.spinner("✂️ Segmenting document into overlapping chunks..."):
            chunks = split_text_into_chunks(pages)
            st.session_state["chunks"] = chunks

        # Step C: Generate local embeddings and build FAISS index
        progress_bar = st.progress(0.0, text="Generating embeddings...")
        def update_progress(progress):
            progress_bar.progress(progress, text=f"Generating embeddings ({int(progress * 100)}%)...")

        index = build_faiss_index(chunks, progress_callback=update_progress)
        st.session_state["faiss_index"] = index
        progress_bar.empty()

        st.toast("⚡ Document successfully indexed in vector database!", icon="✅")
        # Rerun so the first branch (faiss_index is not None) takes over
        # and renders the full document view cleanly.
        st.rerun()

    except ValueError as ve:
        st.markdown(
            f'<div class="status-badge error">❌ Processing Error: {str(ve)}</div>',
            unsafe_allow_html=True,
        )
        st.stop()
    except Exception as e:
        st.error(f"An unexpected error occurred during document setup: {str(e)}")
        st.stop()

else:
    # ----------------------------------------------------------------
    # Onboarding View — no document processed yet, uploader is empty.
    # Do NOT call reset_state() here: this branch executes on every
    # render cycle when no file is present, so calling reset_state()
    # would silently wipe state mid-session.
    # ----------------------------------------------------------------
    st.markdown(
        """
        <div style="text-align:center; padding: 4rem 1rem;">
            <h2 style="color: var(--text-color); opacity: 0.8; font-weight: 500;">👈 Upload a document to begin</h2>
            <p style="color: var(--text-color); opacity: 0.8; font-size: 1rem; max-width: 500px; margin: 0.5rem auto 0;">
                Support for <strong>PDF</strong> and <strong>TXT</strong> files. 
                Once uploaded, the document is securely chunked, vectorized, and parsed fully in-memory.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
