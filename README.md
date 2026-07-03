# Document Summarizer & Q&A Bot

A Streamlit application that accepts PDF or text documents, generates AI summaries, and answers questions about the document using **RAG (Retrieval-Augmented Generation)** — grounding every answer in the actual document content instead of relying on the model's general knowledge.

> Built for the **OptimusAutomate AI Automation Internship — Task 3: Document Summarizer & Q&A Bot**

<!-- Add screenshot here -->

---

## Features

- **Document upload** — accepts PDF and TXT files
- **AI-generated summary** — a short overview paragraph plus key takeaway bullet points
- **RAG-based Q&A** — ask natural-language questions about the document and get answers grounded strictly in the retrieved content
- **Hallucination guardrail** — if the answer isn't in the document, the bot explicitly says so instead of guessing
- **Source citations** — every answer shows which chunks (with page numbers) were used to generate it, along with similarity scores
- **Adjustable retrieval settings** — chunk size, chunk overlap, and Top-K (number of retrieved chunks) can be tuned to see how retrieval behavior changes
- **Reset / new document** — clear all state and start over with a different document
- **Light/dark theme support**

---

## How It Works (RAG Pipeline)

1. **Extract** — text is pulled from the uploaded PDF (page by page) or TXT file
2. **Chunk** — the text is split into overlapping chunks so no idea gets cut off at a boundary
3. **Embed** — each chunk is converted into a vector using a local embedding model (no API call needed)
4. **Index** — all chunk vectors are stored in a FAISS index for fast similarity search
5. **Retrieve** — when a question is asked, it's embedded and compared against all chunks; the most relevant ones (Top-K) are retrieved
6. **Generate** — the retrieved chunks + the question are sent to the LLM, which is instructed to answer only from that context

This is what makes it RAG rather than simply pasting the whole document into one prompt — it works even on long documents that wouldn't otherwise fit in a single context window.

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10 or higher |
| Groq API key | Free — get one at [console.groq.com](https://console.groq.com) |

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/OptimusAutomate_DocumentSummarizerQABot.git
cd OptimusAutomate_DocumentSummarizerQABot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> Note: the first install includes `torch` and `sentence-transformers`, which are large packages (500MB+) — this step can take several minutes.

### 4. Set up environment variables

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # macOS / Linux
```

Open `.env` and add your Groq API key:

```env
GROQ_API_KEY=gsk_your_actual_key_here
```

### 5. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. The first run will also download the local embedding model (`all-MiniLM-L6-v2`, ~90MB) — this only happens once.

---

## How to Use the App

**Step 1 — Upload a document**
Use the file uploader to select a `.pdf` or `.txt` file. The app will extract text, split it into chunks, and build a searchable index — this may take a few seconds depending on document length.

**Step 2 — Generate a summary**
Click **Generate Summary** to get an overview paragraph plus key takeaway bullet points.

**Step 3 — Ask questions**
Use the chat box to ask questions about the document. Each answer will show an expandable **Sources used** section listing the retrieved chunks, their page numbers, and similarity scores.

**Step 4 — Tune retrieval settings (optional)**
Adjust **Chunk Size**, **Chunk Overlap**, and **Top-K** in the sidebar to see how retrieval behavior changes — smaller chunks with higher Top-K retrieve more precise, distributed context; larger chunks retrieve broader context per lookup.

**Step 5 — Reset**
Use the reset option to clear the current document and start fresh with a new upload.

---

## Example Questions to Try

**Answerable from the document (tests retrieval accuracy):**
> "When was the company founded?"

**Not in the document (tests the hallucination guardrail):**
> "What is the capital of France?"

The second question should return a clear "I don't see this information in the document" response rather than a guessed answer — this is the core proof that the bot is grounded in RAG retrieval rather than the model's general knowledge.

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| PDF parsing | [PyMuPDF](https://pymupdf.readthedocs.io/) |
| Embeddings | [Sentence-Transformers](https://www.sbert.net/) — `all-MiniLM-L6-v2`, runs locally |
| Vector store | [FAISS](https://github.com/facebookresearch/faiss) (in-memory, per session) |
| LLM | [Groq API](https://groq.com/) — `llama-3.3-70b-versatile` |
| Environment config | [python-dotenv](https://pypi.org/project/python-dotenv/) |

---

## Project Structure

```
OptimusAutomate_DocumentSummarizerQABot/
├── app.py             # Streamlit UI and main app flow
├── rag_engine.py       # PDF/text parsing, chunking, embeddings, FAISS index, Groq calls
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Notes & Limitations

- Scanned/image-only PDFs with no extractable text will return a clear error rather than crashing.
- The Groq free tier has rate limits — if you hit a 429 error, wait a moment and retry.
- Precise output length (e.g. "exactly 150 words") is not something LLMs reliably guarantee through prompting alone — summary length may vary somewhat between runs.
- Very small documents may produce only one or two chunks regardless of chunk size settings, since chunking can't split text shorter than the configured chunk size.

---

## Built For

This project was developed as **Task 3: Document Summarizer & Q&A Bot** for the **OptimusAutomate AI Automation Internship Programme**.
