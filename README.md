# PolicyVault — Enterprise Policy RAG Assistant

PolicyVault is a transparent, citation-verified Retrieval-Augmented Generation (RAG) web application built with **Streamlit**, **PyMuPDF**, **sentence-transformers (`all-MiniLM-L6-v2`)**, **NumPy**, **pandas**, and the official **Google GenAI SDK (`gemini-3.8-flash`)**.

## Key Features

- **Document Library**: Multi-PDF upload with page-by-page extraction via PyMuPDF, 1-based page tracking, progress indicators, and automatic detection of empty or scanned/image-only PDFs (noting that OCR is not implemented).
- **Token-Aware Chunking**: Splits each page independently into ~500-token chunks with 80-token overlap using the `all-MiniLM-L6-v2` tokenizer offset mappings without merging unrelated pages.
- **Local Semantic Retrieval**: Generates L2-normalized local embeddings (`all-MiniLM-L6-v2`) and ranks the top 4 passages using NumPy dot-product cosine similarity with a configurable threshold.
- **Strict Grounding & Exact Citation Validation**: Sends only threshold-passing passages to `gemini-3.8-flash`, requires structured JSON (`answer`, `source_ids`, `quotations`), and verifies that every `source_id` exists and every `quote` is an exact substring of its cited passage. Responses that fail validation are declined (`Not found in document`).
- **Evaluation Workbench**: Includes 15 test questions (10 answerable examples to adapt to your PDFs + 5 unanswerable examples), live evaluation execution, editable verdicts, CSV export, and real unsupported-answer and correct-refusal metrics.

> **Session Storage Note:** Document indexing is kept strictly in memory (`st.session_state`) for a lightweight Skill Lab setup. Uploaded PDFs and indexed chunks reset when the session ends or the browser refreshes.

## Project Structure

- `app.py` — Full Streamlit application and RAG pipeline
- `test_policyvault.py` — Unit tests for PDF ingestion, chunking, cosine similarity, citation validation, and evaluation metrics
- `requirements.txt` — Python dependencies
- `.env.example` — Environment variable template (`GEMINI_API_KEY`)
- `.gitignore` — Excludes `.env`, `.venv/`, caches, and OS files
- `README.md` — Setup and launch guide

## Setup & Installation (Python 3.11 or 3.12)

1. Create and activate a Python 3.11 virtual environment:
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Configure your API key:
   - Copy `.env.example` to `.env` (if `.env` does not already exist) and set your key:
     ```env
     GEMINI_API_KEY=your_actual_gemini_api_key
     ```

## Running Tests

```bash
python -m unittest test_policyvault.py -v
```

## Launching the Application

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit (typically `http://localhost:8501`) in your browser.
