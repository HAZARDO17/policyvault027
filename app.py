"""
PolicyVault — Enterprise Policy RAG Assistant
=============================================
A transparent, citation-verified Retrieval-Augmented Generation (RAG)
application built with Streamlit, PyMuPDF, sentence-transformers, NumPy,
and the official Google GenAI SDK (gemini-3.8-flash).

Pipeline Overview:
1. Ingestion:   Extract text page-by-page from PDFs via PyMuPDF (1-based pages).
2. Chunking:    Split each page into ~500-token chunks with 80-token overlap
                using the embedding model's tokenizer (never crossing pages).
3. Embeddings:  Encode chunks locally with `all-MiniLM-L6-v2` and L2-normalize.
4. Retrieval:   Rank chunks via NumPy dot-product cosine similarity (top-k=4).
5. Generation:  Send only retrieved passages above threshold to Gemini and
                require structured JSON with context-only answers.
6. Validation:  Verify every cited source ID and ensure every quotation is an
                exact substring of its cited passage; decline if invalid.

Note: Document indexing is stored in memory (`st.session_state`) for a
lightweight Skill Lab workflow and resets when the session is lost or cleared.
"""

from __future__ import annotations

import html
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("policyvault")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Dependency Guard: Provide clear instructions if a required package is missing
# ---------------------------------------------------------------------------
MISSING_PACKAGES: list[str] = []

try:
    import streamlit as st
except ImportError:
    raise SystemExit(
        "Streamlit is not installed. Activate your virtual environment and run:\n"
        "  pip install -r requirements.txt"
    )

try:
    import pymupdf as fitz  # PyMuPDF
except ImportError:
    MISSING_PACKAGES.append("PyMuPDF")

try:
    import numpy as np
except ImportError:
    MISSING_PACKAGES.append("numpy")

try:
    import pandas as pd
except ImportError:
    MISSING_PACKAGES.append("pandas")

try:
    from dotenv import load_dotenv
except ImportError:
    MISSING_PACKAGES.append("python-dotenv")

try:
    from pydantic import BaseModel, Field
except ImportError:
    MISSING_PACKAGES.append("pydantic")

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    MISSING_PACKAGES.append("sentence-transformers")

try:
    from google import genai
    from google.genai import types
except ImportError:
    MISSING_PACKAGES.append("google-genai")


# ---------------------------------------------------------------------------
# Application Constants & Default Configuration
# ---------------------------------------------------------------------------
APP_NAME = "PolicyVault"
APP_TAGLINE = "Enterprise Policy & Compliance RAG"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
FALLBACK_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 80
DEFAULT_TOP_K = 4
DEFAULT_SIMILARITY_THRESHOLD = 0.25
REFUSAL_ANSWER = "Not found in document"
SERVICE_UNAVAILABLE_MESSAGE = "AI service temporarily unavailable. Please try again."
RETRYABLE_HTTP_STATUS_CODES = {429, 500, 502, 503, 504}
DEFAULT_RETRY_DELAYS = (2.0, 4.0)
MIN_TEXT_LENGTH_FOR_PDF = 20

NAV_SECTIONS = [
    "AI Assistant",
    "Document Library",
    "Evaluation",
    "Settings",
]

SUGGESTED_QUESTIONS = [
    "What is the annual leave and PTO carryover policy?",
    "How do employees submit and get approval for expense reimbursements?",
    "What are the eligibility rules for remote or hybrid work?",
    "What security steps are required when handling confidential data?",
]


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be opened, parsed, or contains no readable text."""


# ---------------------------------------------------------------------------
# Structured Output Schema for Gemini
# ---------------------------------------------------------------------------
if not MISSING_PACKAGES:

    class CitationQuote(BaseModel):
        """A single verbatim quotation linked to one retrieved source ID."""

        source_id: str = Field(
            description="Source identifier such as S1 or S2 from the provided passages."
        )
        quote: str = Field(
            description=(
                "Short verbatim substring copied character-for-character from the "
                "cited passage that directly supports the answer."
            )
        )

    class GroundedAnswerSchema(BaseModel):
        """Structured JSON schema returned by Gemini for citation verification."""

        answer: str = Field(
            description=(
                "Context-only answer based strictly on the provided passages, "
                "or exactly 'Not found in document' if unsupported."
            )
        )
        source_ids: list[str] = Field(
            default_factory=list,
            description="List of source IDs (e.g., ['S1', 'S2']) used to answer.",
        )
        quotations: list[CitationQuote] = Field(
            default_factory=list,
            description="Short exact quotations copied from each cited source ID.",
        )


# ---------------------------------------------------------------------------
# Environment & API Key Helpers
# ---------------------------------------------------------------------------
def get_gemini_api_key() -> Optional[str]:
    """
    Load GEMINI_API_KEY from `.env` / environment variables.
    Never hardcodes or exposes the secret key.
    """
    if "load_dotenv" in globals():
        load_dotenv(override=False)
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key in {"your_gemini_api_key_here", "REPLACE_ME"}:
        return None
    return key


def mask_api_key_status(api_key: Optional[str]) -> str:
    """Return a safe status string without revealing any characters of the key."""
    if api_key:
        return "Configured (loaded securely from environment)"
    return "Missing (set GEMINI_API_KEY in .env)"


# ---------------------------------------------------------------------------
# Stage 1: PDF Ingestion (Page-by-Page with PyMuPDF)
# ---------------------------------------------------------------------------
def normalize_page_text(raw_text: str) -> str:
    """
    Collapse irregular PDF whitespace and line-wrap breaks into single spaces.
    Doing this once at ingestion ensures clean chunk boundaries and reliable
    exact-substring matching during citation validation.
    """
    return re.sub(r"\s+", " ", raw_text or "").strip()


def extract_pdf_pages(file_bytes: bytes, filename: str) -> dict[str, Any]:
    """
    Extract text page-by-page using PyMuPDF while preserving original filename
    and 1-based page numbers.

    Returns a dictionary containing:
      - filename: str
      - page_count: int
      - pages: list[{filename, page, text}]
      - status: "ok" | "scanned_or_empty"
      - message: str
    """
    if not file_bytes:
        raise PDFExtractionError(f"'{filename}' is an empty file (0 bytes).")

    try:
        pdf_doc = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFExtractionError(
            f"Could not open '{filename}' as a valid PDF: {exc}"
        ) from exc

    try:
        if pdf_doc.is_encrypted:
            raise PDFExtractionError(
                f"'{filename}' is password-protected or encrypted and cannot be read."
            )

        page_count = len(pdf_doc)
        if page_count == 0:
            return {
                "filename": filename,
                "page_count": 0,
                "pages": [],
                "status": "scanned_or_empty",
                "message": (
                    "This PDF contains 0 pages. OCR is not implemented in PolicyVault."
                ),
            }

        extracted_pages: list[dict[str, Any]] = []
        total_chars = 0
        image_count = 0

        for idx in range(page_count):
            page = pdf_doc[idx]
            # 1-based page number preserved for every passage and citation
            page_number = idx + 1
            raw_text = page.get_text("text") or ""
            clean_text = normalize_page_text(raw_text)
            image_count += len(page.get_images(full=False))

            if clean_text:
                total_chars += len(clean_text)
                extracted_pages.append(
                    {
                        "filename": filename,
                        "page": page_number,
                        "text": clean_text,
                    }
                )

        if total_chars < MIN_TEXT_LENGTH_FOR_PDF:
            hint = (
                f"Detected {image_count} embedded image(s) with no extractable text layer. "
                if image_count > 0
                else "No extractable text layer was found. "
            )
            return {
                "filename": filename,
                "page_count": page_count,
                "pages": [],
                "status": "scanned_or_empty",
                "message": (
                    f"{hint}This appears to be an empty or scanned/image-only PDF. "
                    "OCR is not implemented in PolicyVault—please run OCR externally "
                    "before uploading."
                ),
            }

        return {
            "filename": filename,
            "page_count": page_count,
            "pages": extracted_pages,
            "status": "ok",
            "message": f"Extracted text from {len(extracted_pages)} of {page_count} pages.",
        }
    finally:
        pdf_doc.close()


# ---------------------------------------------------------------------------
# Stage 2: Token-Aware Chunking (Per-Page, No Cross-Page Merging)
# ---------------------------------------------------------------------------
def _chunk_single_page_with_tokenizer(
    page_text: str,
    tokenizer: Any,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int]]:
    """
    Slice `page_text` into windows of `chunk_size` tokens with `overlap` tokens
    using the embedding model's fast tokenizer offset mappings.

    Using character offsets (`return_offsets_mapping=True`) avoids WordPiece
    decoding artifacts (like lowercasing or split punctuation), preserving the
    exact original substring for citation verification.
    """
    encoded = tokenizer(
        page_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
        verbose=False,
    )
    offsets: list[tuple[int, int]] = encoded.get("offset_mapping", [])
    if not offsets:
        return []

    step = max(1, chunk_size - overlap)
    results: list[tuple[str, int]] = []
    total_tokens = len(offsets)

    for start_tok in range(0, total_tokens, step):
        end_tok = min(start_tok + chunk_size, total_tokens)
        start_char = offsets[start_tok][0]
        end_char = offsets[end_tok - 1][1]
        chunk_text = page_text[start_char:end_char].strip()
        if chunk_text:
            results.append((chunk_text, end_tok - start_tok))
        if end_tok >= total_tokens:
            break

    return results


def _chunk_single_page_fallback(
    page_text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int]]:
    """
    Whitespace-word fallback chunker used only if a fast tokenizer with
    offset mappings is unavailable (e.g., inside lightweight unit tests).
    """
    matches = list(re.finditer(r"\S+", page_text))
    if not matches:
        return []

    step = max(1, chunk_size - overlap)
    results: list[tuple[str, int]] = []
    total_words = len(matches)

    for start_idx in range(0, total_words, step):
        end_idx = min(start_idx + chunk_size, total_words)
        start_char = matches[start_idx].start()
        end_char = matches[end_idx - 1].end()
        chunk_text = page_text[start_char:end_char].strip()
        if chunk_text:
            results.append((chunk_text, end_idx - start_idx))
        if end_idx >= total_words:
            break

    return results


def chunk_pages(
    pages: list[dict[str, Any]],
    tokenizer: Any = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    doc_index: int = 0,
) -> list[dict[str, Any]]:
    """
    Chunk extracted pages into ~500-token passages with 80-token overlap.
    Each page is chunked independently so passages from unrelated pages are
    never merged, and every chunk keeps `filename` and 1-based `page` metadata.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")

    chunks: list[dict[str, Any]] = []
    use_tokenizer = tokenizer is not None and getattr(tokenizer, "is_fast", False)

    for page_record in pages:
        page_text = page_record["text"]
        filename = page_record["filename"]
        page_num = page_record["page"]

        if use_tokenizer:
            try:
                raw_chunks = _chunk_single_page_with_tokenizer(
                    page_text, tokenizer, chunk_size, overlap
                )
            except Exception:
                raw_chunks = _chunk_single_page_fallback(
                    page_text, chunk_size, overlap
                )
        else:
            raw_chunks = _chunk_single_page_fallback(page_text, chunk_size, overlap)

        for local_idx, (chunk_text, token_count) in enumerate(raw_chunks):
            chunks.append(
                {
                    "id": f"doc{doc_index}_p{page_num}_c{local_idx}",
                    "filename": filename,
                    "page": page_num,
                    "chunk_index": local_idx,
                    "token_count": token_count,
                    "text": chunk_text,
                }
            )

    return chunks


# ---------------------------------------------------------------------------
# Stage 3: Local Embeddings & NumPy Cosine Similarity Retrieval
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading local embedding model (all-MiniLM-L6-v2)...")
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """
    Load the local SentenceTransformer model once per server process.
    """
    return SentenceTransformer(model_name)


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """
    Normalize vectors to unit L2 length so dot product equals cosine similarity.
    """
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        return arr / max(float(norm), 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def embed_texts(
    model: Any,
    texts: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generate local embeddings for a list of strings and guarantee unit L2 norm.
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)
    raw = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return l2_normalize(raw)


def retrieve_passages(
    query: str,
    model: Any,
    chunks: list[dict[str, Any]],
    chunk_embeddings: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Compute cosine similarity between the normalized query vector and all
    normalized chunk embeddings via NumPy dot product (`chunk_embeddings @ query_vec`),
    returning up to `top_k` ranked passages annotated with similarity scores
    and whether they passed `similarity_threshold`.
    """
    if not query.strip() or not chunks or chunk_embeddings.size == 0:
        return []

    query_vec = embed_texts(model, [query])[0]
    # Because both matrices are L2-normalized, dot product == cosine similarity
    scores = chunk_embeddings @ query_vec

    k = min(max(1, int(top_k)), len(chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, start=1):
        score = float(scores[idx])
        chunk = chunks[int(idx)]
        results.append(
            {
                "source_id": f"S{rank}",
                "score": score,
                "passed_threshold": score >= similarity_threshold,
                "filename": chunk["filename"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
                "token_count": chunk["token_count"],
                "text": chunk["text"],
            }
        )
    return results


# ---------------------------------------------------------------------------
# Stage 4: Context-Only Generation (Gemini) & Exact Citation Validation
# ---------------------------------------------------------------------------
def build_rag_prompt(question: str, passages: list[dict[str, Any]]) -> str:
    """
    Format ONLY the retrieved passages into the prompt sent to Gemini.
    """
    context_blocks = []
    for passage in passages:
        context_blocks.append(
            f"[{passage['source_id']}] (File: {passage['filename']}, "
            f"Page: {passage['page']})\n{passage['text']}"
        )
    context_str = "\n\n---\n\n".join(context_blocks)
    return (
        "RETRIEVED POLICY PASSAGES:\n"
        f"{context_str}\n\n"
        f"USER QUESTION:\n{question}\n\n"
        "Respond strictly in JSON matching the required schema."
    )


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """
    Parse JSON from the model response, stripping markdown code fences if any.
    """
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def validate_grounded_response(
    payload: dict[str, Any],
    sent_passages: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Validate Gemini's structured JSON output against the retrieved passages.

    Validation rules:
    1. If `answer` is 'Not found in document', return a clean refusal.
    2. Otherwise, require at least one cited source ID and at least one quotation.
    3. Every ID in `source_ids` and `quotations` must exist in `sent_passages`.
    4. Every `quote` must be a non-empty exact substring (`quote in passage['text']`)
       of its cited passage.
    5. If any validation rule fails, decline and return 'Not found in document'
       rather than displaying an unsupported or mis-cited answer.
    """
    if not isinstance(payload, dict):
        return {
            "status": "validation_failed",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": "Model output was not a JSON object.",
        }

    raw_answer = str(payload.get("answer", "")).strip()
    normalized_refusal = raw_answer.rstrip(".").strip().lower()
    if not raw_answer or normalized_refusal == REFUSAL_ANSWER.lower():
        return {
            "status": "refused",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": "The retrieved passages do not support answering this question.",
        }

    passage_map = {p["source_id"]: p for p in sent_passages}
    raw_source_ids = payload.get("source_ids", [])
    raw_quotations = payload.get("quotations", [])

    if not isinstance(raw_source_ids, list) or not isinstance(raw_quotations, list):
        return {
            "status": "validation_failed",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": "Citation fields had an invalid structure.",
        }

    source_ids = [str(sid).strip() for sid in raw_source_ids if str(sid).strip()]
    if not source_ids:
        return {
            "status": "validation_failed",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": "No source_ids were provided to support the answer.",
        }

    for sid in source_ids:
        if sid not in passage_map:
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": f"Cited unknown source ID '{sid}' not present in retrieved passages.",
            }

    if not raw_quotations:
        return {
            "status": "validation_failed",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": "No supporting exact quotations were returned.",
        }

    validated_citations: list[dict[str, Any]] = []
    quoted_source_ids: set[str] = set()

    for item in raw_quotations:
        if not isinstance(item, dict):
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": "Malformed quotation entry in model response.",
            }
        sid = str(item.get("source_id", "")).strip()
        quote = str(item.get("quote", "")).strip()

        if sid not in passage_map:
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": f"Quotation referenced unknown source ID '{sid}'.",
            }
        if sid not in source_ids:
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": f"Quotation source ID '{sid}' was missing from source_ids.",
            }
        if len(quote) < 4:
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": f"Quotation for '{sid}' was empty or too short to verify.",
            }

        target_passage = passage_map[sid]
        # Exact substring verification against the stored passage text
        if quote not in target_passage["text"]:
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": (
                    f"Quotation for {sid} was not an exact substring of the retrieved passage."
                ),
            }

        quoted_source_ids.add(sid)
        validated_citations.append(
            {
                "source_id": sid,
                "quote": quote,
                "filename": target_passage["filename"],
                "page": target_passage["page"],
                "score": target_passage["score"],
                "passage_text": target_passage["text"],
            }
        )

    # Ensure every claimed source_id actually has a verified exact quotation
    missing_quotes = [sid for sid in source_ids if sid not in quoted_source_ids]
    if missing_quotes:
        return {
            "status": "validation_failed",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": (
                f"Source ID(s) {', '.join(missing_quotes)} lacked an exact supporting quotation."
            ),
        }

    return {
        "status": "supported",
        "answer": raw_answer,
        "citations": validated_citations,
        "reason": "All source IDs and exact quotations verified.",
    }


def _sanitize_error_text(text: str, max_len: int = 220) -> str:
    """Redact potential API key or bearer token substrings before logging or UI display."""
    cleaned = str(text or "")
    cleaned = re.sub(r"AIza[0-9A-Za-z\-_]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"AQ\.[0-9A-Za-z\-_]+", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"(?i)bearer\s+[0-9A-Za-z\-._~+/]+=*", "Bearer [REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;'\"]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3] + "..."
    return cleaned


def _extract_error_status_code(exc: Exception) -> Optional[int]:
    """Extract an HTTP status code from a google-genai exception or its message."""
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        resp_code = getattr(resp, "status_code", None)
        if isinstance(resp_code, int):
            return resp_code
    match = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def _classify_api_error(exc: Exception) -> dict[str, Any]:
    """
    Classify Gemini SDK / HTTP errors into retryable transient failures vs.
    non-retryable auth/model errors without leaking sensitive details.
    """
    code = _extract_error_status_code(exc)
    exc_text = str(exc).upper()
    exc_type = type(exc).__name__

    if code in {401, 403} or any(
        tok in exc_text for tok in ("UNAUTHENTICATED", "PERMISSION_DENIED", "API_KEY_INVALID")
    ):
        return {
            "code": code,
            "retryable": False,
            "category": "auth_error",
            "user_message": "Gemini API authentication failed. Check GEMINI_API_KEY in .env.",
            "reason": f"Authentication error ({code or exc_type}): verify GEMINI_API_KEY in .env.",
            "log_summary": f"{exc_type} code={code or 'unknown'} category=auth_error",
        }

    if code == 404 or "NOT_FOUND" in exc_text:
        return {
            "code": code or 404,
            "retryable": False,
            "category": "invalid_model",
            "user_message": "Configured Gemini model was not found or is not accessible.",
            "reason": f"Model not found ({code or 404}): check the Gemini model ID in Settings.",
            "log_summary": f"{exc_type} code={code or 404} category=invalid_model",
        }

    if code == 400 or "INVALID_ARGUMENT" in exc_text:
        return {
            "code": code or 400,
            "retryable": False,
            "category": "invalid_request",
            "user_message": "Gemini rejected the request configuration (400 Bad Request).",
            "reason": "Invalid request configuration (400): verify model settings.",
            "log_summary": f"{exc_type} code={code or 400} category=invalid_request",
        }

    if code == 429 or any(tok in exc_text for tok in ("RESOURCE_EXHAUSTED", "RATE_LIMIT", "TOO MANY REQUESTS")):
        return {
            "code": code or 429,
            "retryable": True,
            "category": "rate_limited",
            "user_message": SERVICE_UNAVAILABLE_MESSAGE,
            "reason": (
                "Gemini API rate limit / quota temporarily exceeded (429). "
                "Please wait a moment and try again."
            ),
            "log_summary": f"{exc_type} code={code or 429} category=rate_limited",
        }

    if code in {500, 502, 503, 504} or any(
        tok in exc_text
        for tok in (
            "UNAVAILABLE",
            "OVERLOADED",
            "INTERNAL",
            "BAD_GATEWAY",
            "GATEWAY_TIMEOUT",
            "DEADLINE_EXCEEDED",
            "TIMED OUT",
            "TIMEOUT",
            "CONNECTION",
        )
    ) or isinstance(exc, (TimeoutError, ConnectionError)):
        code_label = str(code) if code else exc_type
        return {
            "code": code,
            "retryable": True,
            "category": "service_unavailable",
            "user_message": SERVICE_UNAVAILABLE_MESSAGE,
            "reason": (
                f"Gemini API returned a temporary server error ({code_label}) across "
                "primary and fallback models."
            ),
            "log_summary": f"{exc_type} code={code_label} category=service_unavailable",
        }

    return {
        "code": code,
        "retryable": False,
        "category": "api_error",
        "user_message": SERVICE_UNAVAILABLE_MESSAGE,
        "reason": f"Unexpected Gemini API error ({_sanitize_error_text(exc_type)}).",
        "log_summary": f"{exc_type} code={code or 'unknown'} detail={_sanitize_error_text(str(exc), 120)}",
    }


def generate_grounded_answer(
    question: str,
    retrieved_passages: list[dict[str, Any]],
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
    fallback_model: Optional[str] = FALLBACK_GEMINI_MODEL,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
) -> dict[str, Any]:
    """
    Send only threshold-passing retrieved passages to Gemini via `google-genai`,
    request structured JSON, and run strict citation validation before returning.

    Resilience behavior:
    - Retries transient errors (429, 500, 502, 503, 504, timeouts) on the primary
      model (`gemini-3.8-flash`) with exponential backoff (e.g., 2s and 4s).
    - Falls back to `gemini-3.5-flash-lite` if the primary model remains
      temporarily unavailable.
    - Never retries authentication (401/403) or invalid-model/request (400/404) errors.
    - Never converts API outages into 'Not found in document'.
    """
    eligible_passages = [p for p in retrieved_passages if p.get("passed_threshold", False)]
    if not eligible_passages:
        return {
            "status": "below_threshold",
            "answer": REFUSAL_ANSWER,
            "citations": [],
            "reason": (
                "No retrieved passages met the configured similarity threshold."
            ),
        }

    system_instruction = (
        "You are PolicyVault, an enterprise compliance and policy assistant.\n"
        "RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided RETRIEVED POLICY PASSAGES.\n"
        "2. Do NOT use outside knowledge, assumptions, or extrapolation.\n"
        "3. If the passages do not explicitly contain the answer, set `answer` to exactly "
        "'Not found in document', `source_ids` to [], and `quotations` to [].\n"
        "4. Whenever you answer, include every supporting source ID (e.g. 'S1') in `source_ids` "
        "and provide at least one `quotations` item per cited source ID.\n"
        "5. Every `quote` MUST be an exact, verbatim, character-for-character substring copied "
        "from the cited passage text. Do not paraphrase or alter punctuation inside `quote`."
    )

    prompt = build_rag_prompt(question, eligible_passages)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=GroundedAnswerSchema,
    )

    client = genai.Client(api_key=api_key)
    model_plan: list[tuple[str, tuple[float, ...]]] = [(model_name, retry_delays)]
    if fallback_model and fallback_model != model_name:
        fallback_delays = (retry_delays[0],) if retry_delays else ()
        model_plan.append((fallback_model, fallback_delays))

    response = None
    active_model = model_name
    last_error: Optional[dict[str, Any]] = None

    for stage_idx, (candidate_model, delays) in enumerate(model_plan):
        max_attempts = 1 + len(delays)
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=candidate_model,
                    contents=prompt,
                    config=config,
                )
                active_model = candidate_model
                if stage_idx > 0 or attempt > 1:
                    logger.info(
                        "Gemini generation succeeded on model=%s attempt=%d",
                        candidate_model,
                        attempt,
                    )
                break
            except Exception as exc:
                classified = _classify_api_error(exc)
                last_error = classified
                logger.warning(
                    "Gemini request failed model=%s attempt=%d/%d %s",
                    candidate_model,
                    attempt,
                    max_attempts,
                    classified["log_summary"],
                )
                if not classified["retryable"]:
                    return {
                        "status": "api_error",
                        "error_category": classified["category"],
                        "error_code": classified["code"],
                        "answer": classified["user_message"],
                        "citations": [],
                        "reason": classified["reason"],
                    }
                if attempt <= len(delays):
                    delay = delays[attempt - 1]
                    logger.info(
                        "Retrying model=%s after %.1fs backoff",
                        candidate_model,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)

        if response is not None:
            break

        if stage_idx + 1 < len(model_plan):
            logger.warning(
                "Primary model=%s exhausted retries; falling back to model=%s",
                candidate_model,
                model_plan[stage_idx + 1][0],
            )

    if response is None:
        err = last_error or {
            "category": "service_unavailable",
            "code": 503,
            "user_message": SERVICE_UNAVAILABLE_MESSAGE,
            "reason": "AI service temporarily unavailable across primary and fallback models.",
        }
        return {
            "status": "api_error",
            "error_category": err["category"],
            "error_code": err["code"],
            "answer": err["user_message"],
            "citations": [],
            "reason": err["reason"],
        }

    payload: Optional[dict[str, Any]] = None
    parsed_obj = getattr(response, "parsed", None)
    if parsed_obj is not None:
        if hasattr(parsed_obj, "model_dump"):
            payload = parsed_obj.model_dump()
        elif isinstance(parsed_obj, dict):
            payload = parsed_obj

    if payload is None:
        raw_text = getattr(response, "text", "") or ""
        try:
            payload = _extract_json_payload(raw_text)
        except Exception as exc:
            logger.warning(
                "Failed to parse structured JSON from model=%s (%s)",
                active_model,
                type(exc).__name__,
            )
            return {
                "status": "validation_failed",
                "answer": REFUSAL_ANSWER,
                "citations": [],
                "reason": "Failed to parse structured JSON from model response.",
            }

    validated = validate_grounded_response(payload, eligible_passages)
    validated["model_used"] = active_model
    validated["used_fallback"] = active_model != model_name
    return validated


# ---------------------------------------------------------------------------
# Stage 5: Evaluation Dataset (10 Answerable + 5 Unanswerable) & Metrics
# ---------------------------------------------------------------------------
VERDICT_OPTIONS = [
    "Unrecorded",
    "Supported Answer",
    "Unsupported Answer",
    "Correct Refusal",
    "False Refusal",
]


def get_default_evaluation_questions() -> pd.DataFrame:
    """
    Return 15 starter test questions:
    - 10 answerable examples (editable by the user to match their PDFs)
    - 5 unanswerable examples (expecting 'Not found in document')
    All actual results start blank / Unrecorded—never fabricated.
    """
    rows = [
        # 10 Answerable Examples (adapt to your uploaded policy documents)
        (1, "Answerable", "What is the maximum number of unused PTO or annual leave days that can be carried over?", "Policy-specific (adapt to your PDF)"),
        (2, "Answerable", "Who must approve employee expense reimbursements above the standard limit?", "Policy-specific (adapt to your PDF)"),
        (3, "Answerable", "What are the eligibility criteria and approval steps for remote or hybrid work?", "Policy-specific (adapt to your PDF)"),
        (4, "Answerable", "Within how many days must an employee submit travel or expense receipts?", "Policy-specific (adapt to your PDF)"),
        (5, "Answerable", "What security requirements apply to company laptops and passwords?", "Policy-specific (adapt to your PDF)"),
        (6, "Answerable", "How should an employee report a suspected data breach or security incident?", "Policy-specific (adapt to your PDF)"),
        (7, "Answerable", "What is the notice period required when requesting planned leave?", "Policy-specific (adapt to your PDF)"),
        (8, "Answerable", "Which types of gifts or conflicts of interest are prohibited under the code of conduct?", "Policy-specific (adapt to your PDF)"),
        (9, "Answerable", "What parental or family leave duration is specified in the policy?", "Policy-specific (adapt to your PDF)"),
        (10, "Answerable", "What disciplinary actions apply for violations of acceptable IT use?", "Policy-specific (adapt to your PDF)"),
        # 5 Unanswerable Examples (should return 'Not found in document')
        (11, "Unanswerable", "What was the organization's exact Q4 2029 stock price target?", "Not found in document"),
        (12, "Unanswerable", "What is the CEO's personal home Wi-Fi password?", "Not found in document"),
        (13, "Unanswerable", "Who won the 1998 FIFA World Cup according to this policy?", "Not found in document"),
        (14, "Unanswerable", "What is the Tuesday cafeteria price for grilled lobster?", "Not found in document"),
        (15, "Unanswerable", "Which lunar crater is designated for executive spacecraft parking?", "Not found in document"),
    ]
    return pd.DataFrame(
        [
            {
                "ID": qid,
                "Category": cat,
                "Question": q,
                "Expected": exp,
                "Actual Answer": "",
                "Cited Sources": "",
                "Pipeline Status": "",
                "Verdict": "Unrecorded",
            }
            for qid, cat, q, exp in rows
        ]
    )


def compute_evaluation_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """
    Calculate unsupported-answer rate and correct refusal rate strictly from
    recorded evaluation rows. Returns None for rates with zero recorded samples.
    """
    if df is None or df.empty or "Verdict" not in df.columns:
        return {
            "total_questions": 0,
            "recorded_count": 0,
            "unsupported_count": 0,
            "unsupported_answer_rate": None,
            "unanswerable_recorded": 0,
            "correct_refusal_count": 0,
            "correct_refusal_rate": None,
        }

    recorded = df[df["Verdict"].isin(VERDICT_OPTIONS[1:])]
    recorded_count = len(recorded)
    unsupported_count = int((recorded["Verdict"] == "Unsupported Answer").sum())

    unanswerable_recorded_df = recorded[recorded["Category"] == "Unanswerable"]
    unanswerable_recorded = len(unanswerable_recorded_df)
    correct_refusal_count = int(
        (unanswerable_recorded_df["Verdict"] == "Correct Refusal").sum()
    )

    unsupported_rate = (
        (unsupported_count / recorded_count) if recorded_count > 0 else None
    )
    correct_refusal_rate = (
        (correct_refusal_count / unanswerable_recorded)
        if unanswerable_recorded > 0
        else None
    )

    return {
        "total_questions": len(df),
        "recorded_count": recorded_count,
        "unsupported_count": unsupported_count,
        "unsupported_answer_rate": unsupported_rate,
        "unanswerable_recorded": unanswerable_recorded,
        "correct_refusal_count": correct_refusal_count,
        "correct_refusal_rate": correct_refusal_rate,
    }


# ---------------------------------------------------------------------------
# Session State Management (In-Memory Workspace)
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all in-memory workspace state in `st.session_state`."""
    defaults: dict[str, Any] = {
        "nav_section": "AI Assistant",
        "documents": [],  # list of document metadata dicts
        "chunks": [],  # list of chunk dicts
        "chunk_embeddings": np.empty((0, 384), dtype=np.float32),
        "chat_history": [],  # list of user/assistant turn dicts
        "pending_question": None,
        "eval_df": get_default_evaluation_questions(),
        "setting_chunk_size": DEFAULT_CHUNK_SIZE,
        "setting_chunk_overlap": DEFAULT_CHUNK_OVERLAP,
        "setting_top_k": DEFAULT_TOP_K,
        "setting_similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
        "setting_gemini_model": DEFAULT_GEMINI_MODEL,
        "uploader_key": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_workspace() -> None:
    """Reset in-memory documents, chunks, embeddings, and chat history."""
    st.session_state["documents"] = []
    st.session_state["chunks"] = []
    st.session_state["chunk_embeddings"] = np.empty((0, 384), dtype=np.float32)
    st.session_state["chat_history"] = []
    st.session_state["pending_question"] = None
    st.session_state["uploader_key"] += 1


# ---------------------------------------------------------------------------
# Custom Enterprise UI Styling (Clean White + Deep Navy/Indigo SaaS Palette)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean enterprise SaaS styling via custom CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --pv-bg: #FFFFFF;
            --pv-surface: #FFFFFF;
            --pv-surface-subtle: #F8FAFC;
            --pv-border: #E2E8F0;
            --pv-border-strong: #CBD5E1;
            --pv-navy: #0F172A;
            --pv-navy-soft: #1E293B;
            --pv-indigo: #3730A3;
            --pv-indigo-hover: #312E81;
            --pv-indigo-soft: #EEF2FF;
            --pv-text: #1E293B;
            --pv-muted: #64748B;
            --pv-success-bg: #ECFDF5;
            --pv-success-text: #065F46;
            --pv-success-border: #A7F3D0;
            --pv-warn-bg: #FFFBEB;
            --pv-warn-text: #92400E;
            --pv-warn-border: #FDE68A;
            --pv-danger-bg: #FEF2F2;
            --pv-danger-text: #991B1B;
            --pv-danger-border: #FECACA;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--pv-text);
        }

        .stApp {
            background-color: var(--pv-bg);
        }

        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: var(--pv-surface-subtle);
            border-right: 1px solid var(--pv-border);
        }

        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.3rem;
        }

        section[data-testid="stSidebar"] .stRadio label {
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            border: 1px solid transparent;
            transition: background-color 0.15s ease, border-color 0.15s ease;
            font-weight: 500;
            color: var(--pv-navy-soft);
        }

        section[data-testid="stSidebar"] .stRadio label:hover {
            background-color: #FFFFFF;
            border-color: var(--pv-border);
        }

        section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
            background-color: var(--pv-indigo-soft);
            border-color: #C7D2FE;
            color: var(--pv-indigo);
            font-weight: 600;
        }

        /* Header banner */
        .pv-page-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            flex-wrap: wrap;
            background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
            border: 1px solid var(--pv-border);
            border-radius: 14px;
            padding: 1.2rem 1.45rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .pv-page-title {
            font-size: 1.45rem;
            font-weight: 700;
            color: var(--pv-navy);
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }

        .pv-page-subtitle {
            font-size: 0.92rem;
            color: var(--pv-muted);
            margin: 0;
            line-height: 1.45;
        }

        /* Enterprise cards */
        .pv-card {
            background-color: var(--pv-surface);
            border: 1px solid var(--pv-border);
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        .pv-card-subtle {
            background-color: var(--pv-surface-subtle);
            border: 1px solid var(--pv-border);
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
        }

        .pv-metric-card {
            background-color: var(--pv-surface);
            border: 1px solid var(--pv-border);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            height: 100%;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        .pv-metric-label {
            font-size: 0.74rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--pv-muted);
            margin-bottom: 0.35rem;
        }

        .pv-metric-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--pv-navy);
            line-height: 1.15;
            letter-spacing: -0.01em;
        }

        .pv-metric-sub {
            font-size: 0.78rem;
            color: var(--pv-muted);
            margin-top: 0.3rem;
            line-height: 1.35;
        }

        /* Context bar & onboarding steps */
        .pv-context-strip {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.65rem;
            background-color: var(--pv-surface-subtle);
            border: 1px solid var(--pv-border);
            border-radius: 10px;
            padding: 0.65rem 1rem;
            margin-bottom: 1rem;
            font-size: 0.84rem;
            color: var(--pv-navy-soft);
        }

        .pv-step-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.9rem;
        }

        .pv-step-item {
            background-color: var(--pv-surface-subtle);
            border: 1px solid var(--pv-border);
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
        }

        .pv-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background-color: var(--pv-indigo);
            color: #FFFFFF;
            font-size: 0.75rem;
            font-weight: 700;
            margin-bottom: 0.45rem;
        }

        /* Status Pills */
        .pv-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            line-height: 1.25;
            border: 1px solid transparent;
        }

        .pv-badge-success {
            background-color: var(--pv-success-bg);
            color: var(--pv-success-text);
            border-color: var(--pv-success-border);
        }

        .pv-badge-warn {
            background-color: var(--pv-warn-bg);
            color: var(--pv-warn-text);
            border-color: var(--pv-warn-border);
        }

        .pv-badge-danger {
            background-color: var(--pv-danger-bg);
            color: var(--pv-danger-text);
            border-color: var(--pv-danger-border);
        }

        .pv-badge-indigo {
            background-color: var(--pv-indigo-soft);
            color: var(--pv-indigo);
            border-color: #C7D2FE;
        }

        .pv-badge-navy {
            background-color: #F1F5F9;
            color: var(--pv-navy);
            border-color: var(--pv-border);
        }

        /* Answer & Evidence Cards */
        .pv-answer-card {
            background-color: var(--pv-surface);
            border: 1px solid var(--pv-border);
            border-left: 4px solid var(--pv-indigo);
            border-radius: 12px;
            padding: 1.05rem 1.25rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }

        .pv-citation-card {
            background-color: var(--pv-surface);
            border: 1px solid var(--pv-border);
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            margin-bottom: 0.45rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
        }

        .pv-quote-box {
            background-color: var(--pv-indigo-soft);
            border-left: 3px solid var(--pv-indigo);
            padding: 0.6rem 0.85rem;
            border-radius: 6px;
            font-size: 0.88rem;
            line-height: 1.5;
            color: #1E1B4B;
            margin-top: 0.5rem;
        }

        .pv-passage-box {
            background-color: var(--pv-surface-subtle);
            border: 1px solid var(--pv-border);
            border-radius: 8px;
            padding: 0.85rem 1rem;
            font-size: 0.88rem;
            line-height: 1.6;
            color: var(--pv-text);
        }

        .pv-highlight-mark {
            background-color: #E0E7FF;
            color: #1E1B4B;
            padding: 0.08rem 0.22rem;
            border-radius: 4px;
            font-weight: 600;
        }

        .pv-sidebar-box {
            background-color: #FFFFFF;
            border: 1px solid var(--pv-border);
            border-radius: 12px;
            padding: 0.9rem;
            font-size: 0.82rem;
            color: var(--pv-text);
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        @media (max-width: 768px) {
            .pv-step-grid {
                grid-template-columns: 1fr;
            }
            .pv-page-header {
                padding: 1rem 1.1rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def highlight_exact_quote(passage_text: str, quote: str) -> str:
    """
    Safely HTML-escape a retrieved passage and highlight the verified exact
    substring quotation inline for fast human inspection.
    """
    if not quote:
        return html.escape(passage_text)
    idx = passage_text.find(quote)
    if idx == -1:
        return html.escape(passage_text)
    before = html.escape(passage_text[:idx])
    match = html.escape(passage_text[idx : idx + len(quote)])
    after = html.escape(passage_text[idx + len(quote) :])
    return f'{before}<mark class="pv-highlight-mark">{match}</mark>{after}'


def render_sidebar() -> str:
    """Render the PolicyVault logo, navigation menu, and workspace summary."""
    with st.sidebar:
        st.markdown(
            """
            <div style="display:flex;align-items:center;gap:0.75rem;padding:0.2rem 0 0.95rem 0;border-bottom:1px solid #E2E8F0;margin-bottom:0.95rem;">
                <div style="width:42px;height:42px;border-radius:11px;background:linear-gradient(135deg,#0F172A 0%,#3730A3 100%);display:flex;align-items:center;justify-content:center;flex-shrink:0;box-shadow:0 2px 6px rgba(55,48,163,0.22);">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>
                        <polyline points="14 2 14 8 20 8"></polyline>
                        <rect x="8" y="12" width="8" height="6" rx="1"></rect>
                        <path d="M10 12v-1a2 2 0 1 1 4 0v1"></path>
                    </svg>
                </div>
                <div>
                    <div style="font-size:1.12rem;font-weight:700;color:#0F172A;line-height:1.15;letter-spacing:-0.01em;">PolicyVault</div>
                    <div style="font-size:0.75rem;color:#64748B;font-weight:500;">Enterprise Policy RAG</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.caption("Workspace navigation")
        selected = st.radio(
            "Navigation",
            options=NAV_SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )

        st.space("small")

        docs = st.session_state["documents"]
        indexed_docs = [d for d in docs if d["status"] == "Indexed"]
        total_chunks = len(st.session_state["chunks"])
        api_ready = get_gemini_api_key() is not None
        api_badge = (
            "<span class='pv-badge pv-badge-success'>API Key Ready</span>"
            if api_ready
            else "<span class='pv-badge pv-badge-warn'>API Key Missing</span>"
        )
        active_model = html.escape(str(st.session_state["setting_gemini_model"]))

        st.markdown(
            f"""
            <div class="pv-sidebar-box">
                <div style="font-weight:600;color:#0F172A;margin-bottom:0.5rem;">Workspace status</div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.3rem;">
                    <span style="color:#64748B;">Indexed PDFs</span>
                    <strong>{len(indexed_docs)}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.3rem;">
                    <span style="color:#64748B;">Indexed chunks</span>
                    <strong>{total_chunks}</strong>
                </div>
                <div style="display:flex;justify-content:space-between;margin-bottom:0.55rem;">
                    <span style="color:#64748B;">Model</span>
                    <code style="font-size:0.74rem;color:#3730A3;background:#EEF2FF;padding:0.1rem 0.35rem;border-radius:4px;">{active_model}</code>
                </div>
                <div>{api_badge}</div>
                <div style="margin-top:0.65rem;padding-top:0.55rem;border-top:1px solid #E2E8F0;font-size:0.74rem;color:#64748B;line-height:1.4;">
                    In-memory index only: uploaded documents reset when this session closes or refreshes.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected


def render_page_header(title: str, subtitle: str, badge_text: str = "") -> None:
    """Render a consistent enterprise header banner with optional status pill."""
    badge_html = (
        f'<span class="pv-badge pv-badge-indigo">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    st.markdown(
        f"""
        <div class="pv-page-header">
            <div>
                <div class="pv-page-title">{html.escape(title)}</div>
                <div class="pv-page-subtitle">{html.escape(subtitle)}</div>
            </div>
            <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    """Render a styled KPI metric card."""
    st.markdown(
        f"""
        <div class="pv-metric-card">
            <div class="pv-metric-label">{html.escape(label)}</div>
            <div class="pv-metric-value">{html.escape(value)}</div>
            <div class="pv-metric-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Document Library
# ---------------------------------------------------------------------------
def ingest_uploaded_files(uploaded_files: list[Any]) -> None:
    """
    Process uploaded PDFs page-by-page, chunk them, generate normalized local
    embeddings, and store results in `st.session_state`.
    """
    existing_names = {d["filename"] for d in st.session_state["documents"]}
    new_files = [f for f in uploaded_files if f.name not in existing_names]

    if not new_files:
        st.info(
            "All selected files are already present in the current workspace.",
            icon=":material/info:",
            title="No new files to process",
        )
        return

    model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
    tokenizer = getattr(model, "tokenizer", None)
    chunk_size = int(st.session_state["setting_chunk_size"])
    overlap = int(st.session_state["setting_chunk_overlap"])

    new_chunks_all: list[dict[str, Any]] = []
    total_files = len(new_files)
    file_errors: list[str] = []
    file_warnings: list[str] = []

    with st.status(
        f"Indexing {total_files} PDF document(s)...", expanded=True
    ) as ingestion_status:
        progress_bar = st.progress(0, text="Starting PDF ingestion...")

        for idx, uploaded_file in enumerate(new_files):
            filename = uploaded_file.name
            base_pct = int((idx / total_files) * 70)
            progress_bar.progress(base_pct, text=f"Extracting text from {filename}...")

            try:
                file_bytes = uploaded_file.getvalue()
                extraction = extract_pdf_pages(file_bytes, filename)
            except PDFExtractionError as exc:
                st.session_state["documents"].append(
                    {
                        "filename": filename,
                        "page_count": 0,
                        "chunk_count": 0,
                        "status": "Error",
                        "message": str(exc),
                    }
                )
                file_errors.append(str(exc))
                continue

            if extraction["status"] == "scanned_or_empty":
                st.session_state["documents"].append(
                    {
                        "filename": filename,
                        "page_count": extraction["page_count"],
                        "chunk_count": 0,
                        "status": "Skipped (No Text / OCR Required)",
                        "message": extraction["message"],
                    }
                )
                file_warnings.append(f"{filename}: {extraction['message']}")
                continue

            doc_index = len(st.session_state["documents"])
            doc_chunks = chunk_pages(
                extraction["pages"],
                tokenizer=tokenizer,
                chunk_size=chunk_size,
                overlap=overlap,
                doc_index=doc_index,
            )

            if not doc_chunks:
                st.session_state["documents"].append(
                    {
                        "filename": filename,
                        "page_count": extraction["page_count"],
                        "chunk_count": 0,
                        "status": "Skipped (Empty)",
                        "message": "No non-empty text chunks could be created.",
                    }
                )
                file_warnings.append(f"{filename}: No non-empty text chunks could be created.")
                continue

            new_chunks_all.extend(doc_chunks)
            st.session_state["documents"].append(
                {
                    "filename": filename,
                    "page_count": extraction["page_count"],
                    "chunk_count": len(doc_chunks),
                    "status": "Indexed",
                    "message": extraction["message"],
                }
            )
            st.write(
                f":material/check_circle: **{filename}** — {extraction['page_count']} pages, {len(doc_chunks)} chunks"
            )

        if new_chunks_all:
            progress_bar.progress(
                80,
                text=f"Generating local embeddings for {len(new_chunks_all)} chunks...",
            )
            texts = [c["text"] for c in new_chunks_all]
            new_embeddings = embed_texts(model, texts)

            st.session_state["chunks"].extend(new_chunks_all)
            existing_emb = st.session_state["chunk_embeddings"]
            if existing_emb.size == 0:
                st.session_state["chunk_embeddings"] = new_embeddings
            else:
                st.session_state["chunk_embeddings"] = np.vstack(
                    [existing_emb, new_embeddings]
                )

        progress_bar.progress(100, text="Document processing complete.")
        ingestion_status.update(
            label=f"Completed processing {total_files} file(s) — {len(new_chunks_all)} chunks indexed",
            state="complete" if not file_errors else "error",
            expanded=False,
        )

    for err in file_errors:
        st.error(err, icon=":material/error:", title="PDF extraction error")
    for warn in file_warnings:
        st.warning(warn, icon=":material/warning:", title="Document skipped (OCR required)")
    if new_chunks_all:
        st.success(
            f"Indexed {len(new_chunks_all)} new passage chunk(s) into the in-memory vector index.",
            icon=":material/check_circle:",
            title="Indexing complete",
        )


def render_document_library() -> None:
    """Render the Document Library upload, status, and workspace management view."""
    docs = st.session_state["documents"]
    indexed_count = sum(1 for d in docs if d["status"] == "Indexed")
    total_pages = sum(d["page_count"] for d in docs if d["status"] == "Indexed")
    total_chunks = len(st.session_state["chunks"])

    render_page_header(
        "Document Library",
        "Upload PDF policy documents for page-by-page extraction, token chunking, and local indexing.",
        badge_text="In-Memory Session Index",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        render_metric_card(
            "Indexed documents", str(indexed_count), "Active in current session"
        )
    with col2:
        render_metric_card(
            "Total pages indexed", str(total_pages), "1-based page metadata preserved"
        )
    with col3:
        render_metric_card(
            "Total chunks",
            str(total_chunks),
            f"~{st.session_state['setting_chunk_size']} tokens / {st.session_state['setting_chunk_overlap']} overlap",
        )

    st.space("small")

    left_col, right_col = st.columns([2, 1], gap="large")
    with left_col:
        with st.container(border=True):
            st.subheader("Upload policy PDFs", icon=":material/upload_file:")
            uploaded_files = st.file_uploader(
                "Select one or more PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                key=f"pdf_uploader_{st.session_state['uploader_key']}",
                help="Text-based PDFs are extracted page-by-page. Scanned/image-only PDFs require external OCR.",
            )

            btn_col1, btn_col2 = st.columns(2)
            with btn_col1:
                if st.button(
                    "Process & index PDFs",
                    type="primary",
                    icon=":material/bolt:",
                    width="stretch",
                    disabled=not uploaded_files,
                ):
                    ingest_uploaded_files(uploaded_files)
            with btn_col2:
                if st.button(
                    "Clear workspace",
                    icon=":material/delete_sweep:",
                    width="stretch",
                    disabled=(not docs and total_chunks == 0),
                ):
                    clear_workspace()
                    st.rerun()

    with right_col:
        st.markdown(
            """
            <div class="pv-card-subtle" style="height:100%;">
                <div style="font-weight:600;color:#0F172A;margin-bottom:0.55rem;">Ingestion &amp; storage rules</div>
                <ul style="margin:0;padding-left:1.15rem;font-size:0.85rem;color:#475569;line-height:1.6;">
                    <li><strong>Page-by-page:</strong> Passages never merge across page boundaries.</li>
                    <li><strong>In-memory index:</strong> Embeddings live in session memory and reset on refresh.</li>
                    <li><strong>Scanned PDFs:</strong> Image-only PDFs are detected automatically; OCR is not implemented.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Workspace documents", icon=":material/folder_copy:")
    if not docs:
        st.markdown(
            """
            <div class="pv-card-subtle">
                <div style="font-weight:600;color:#0F172A;margin-bottom:0.3rem;">No documents indexed yet</div>
                <div style="font-size:0.89rem;color:#64748B;">
                    Upload one or more text-based policy PDFs above and click
                    <strong>Process &amp; index PDFs</strong> to populate the vector index.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    for doc in docs:
        status = doc["status"]
        if status == "Indexed":
            badge_class = "pv-badge-success"
        elif "Skipped" in status:
            badge_class = "pv-badge-warn"
        else:
            badge_class = "pv-badge-danger"

        st.markdown(
            f"""
            <div class="pv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                    <div>
                        <strong style="font-size:0.98rem;color:#0F172A;">{html.escape(doc['filename'])}</strong>
                        <div style="font-size:0.83rem;color:#64748B;margin-top:0.2rem;">
                            Pages: <strong>{doc['page_count']}</strong> &nbsp;&bull;&nbsp;
                            Chunks: <strong>{doc['chunk_count']}</strong>
                        </div>
                    </div>
                    <span class="pv-badge {badge_class}">{html.escape(status)}</span>
                </div>
                <div style="font-size:0.84rem;color:#475569;margin-top:0.55rem;">
                    {html.escape(doc['message'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Page 2: AI Assistant (Chat + Evidence Panel)
# ---------------------------------------------------------------------------
def run_rag_query(question: str) -> dict[str, Any]:
    """
    Execute end-to-end retrieval + Gemini generation + citation validation
    for a user question.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        logger.warning("Query aborted because GEMINI_API_KEY is missing.")
        return {
            "status": "missing_api_key",
            "answer": "GEMINI_API_KEY is not configured. Add your key to `.env` and restart.",
            "citations": [],
            "retrieved": [],
            "reason": (
                "GEMINI_API_KEY is missing. Add your key to the `.env` file and restart."
            ),
        }

    model = load_embedding_model(DEFAULT_EMBEDDING_MODEL)
    retrieved = retrieve_passages(
        query=question,
        model=model,
        chunks=st.session_state["chunks"],
        chunk_embeddings=st.session_state["chunk_embeddings"],
        top_k=int(st.session_state["setting_top_k"]),
        similarity_threshold=float(st.session_state["setting_similarity_threshold"]),
    )

    result = generate_grounded_answer(
        question=question,
        retrieved_passages=retrieved,
        api_key=api_key,
        model_name=str(st.session_state["setting_gemini_model"]),
    )
    result["retrieved"] = retrieved
    return result


def render_citation_evidence(turn: dict[str, Any], turn_idx: int = 0) -> None:
    """
    Render verified citation cards (filename, 1-based page, exact quotation,
    and expandable inline-highlighted original passage) alongside retrieved
    similarity scores.
    """
    citations = turn.get("citations", [])
    retrieved = turn.get("retrieved", [])
    status = turn.get("status", "")
    reason = turn.get("reason", "")

    if status == "validation_failed":
        st.warning(
            reason,
            icon=":material/gpp_maybe:",
            title="Citation validation declined this response",
        )
    elif status in {"api_error", "missing_api_key"}:
        st.error(
            reason,
            icon=":material/cloud_off:",
            title="AI service unavailable",
        )
    elif status == "below_threshold":
        st.info(
            f"{reason} Inspect the top candidate scores below or calibrate the similarity threshold in Settings.",
            icon=":material/tune:",
            title="No passages met similarity threshold",
        )

    if citations:
        st.caption(f"Verified source evidence ({len(citations)} citation(s))")
        for c_idx, cite in enumerate(citations):
            st.markdown(
                f"""
                <div class="pv-citation-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                        <div style="display:flex;align-items:center;flex-wrap:wrap;gap:0.4rem;">
                            <span class="pv-badge pv-badge-indigo">{html.escape(cite['source_id'])}</span>
                            <strong style="color:#0F172A;font-size:0.93rem;">{html.escape(cite['filename'])}</strong>
                            <span class="pv-badge pv-badge-navy">Page {cite['page']}</span>
                        </div>
                        <span class="pv-badge pv-badge-success">Cosine {cite['score']:.3f}</span>
                    </div>
                    <div class="pv-quote-box">
                        &ldquo;{html.escape(cite['quote'])}&rdquo;
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            highlighted_html = highlight_exact_quote(
                cite["passage_text"], cite["quote"]
            )
            with st.expander(
                f"View original passage — {cite['source_id']} ({cite['filename']}, p. {cite['page']})",
                icon=":material/article:",
            ):
                st.markdown(
                    f'<div class="pv-passage-box">{highlighted_html}</div>',
                    unsafe_allow_html=True,
                )

    if retrieved:
        expand_passages = status in {"api_error", "below_threshold"}
        expander_label = (
            f"Retrieved source passages & page numbers (Top {len(retrieved)})"
            if status == "api_error"
            else f"Retrieval diagnostics (Top {len(retrieved)} candidates)"
        )
        with st.expander(
            expander_label,
            expanded=expand_passages,
            icon=":material/analytics:",
        ):
            st.caption(
                "Cosine similarity ranks candidate chunks, not factual proof. "
                "Only passages meeting the similarity threshold are sent to Gemini."
            )
            for item in retrieved:
                threshold_badge = (
                    "Passed threshold" if item["passed_threshold"] else "Below threshold"
                )
                st.markdown(
                    f"- **{item['source_id']}** | `{item['filename']}` (Page {item['page']}) "
                    f"| Score: **{item['score']:.3f}** — *{threshold_badge}*"
                )
                preview = item["text"][:400] + (
                    "..." if len(item["text"]) > 400 else ""
                )
                st.caption(preview)


def render_ai_assistant() -> None:
    """Render the AI Assistant chat workspace and source evidence cards."""
    chunks = st.session_state["chunks"]
    indexed_docs = [d for d in st.session_state["documents"] if d["status"] == "Indexed"]

    render_page_header(
        "AI Assistant",
        "Ask policy questions answered strictly from indexed passages with verified verbatim citations.",
        badge_text=str(st.session_state["setting_gemini_model"]),
    )

    api_key = get_gemini_api_key()
    if not api_key:
        st.warning(
            "Add `GEMINI_API_KEY=...` to your `.env` file and refresh to enable Gemini responses.",
            icon=":material/key:",
            title="GEMINI_API_KEY not configured",
        )

    if not chunks:
        st.markdown(
            """
            <div class="pv-card">
                <div style="font-size:1.1rem;font-weight:700;color:#0F172A;margin-bottom:0.35rem;">
                    Welcome to PolicyVault
                </div>
                <div style="color:#475569;font-size:0.93rem;line-height:1.5;">
                    No policy documents are indexed in this session yet. Upload PDFs in
                    <strong>Document Library</strong> to start asking citation-verified questions.
                </div>
                <div class="pv-step-grid">
                    <div class="pv-step-item">
                        <div class="pv-step-num">1</div>
                        <div style="font-weight:600;color:#0F172A;font-size:0.88rem;">Upload Policy PDFs</div>
                        <div style="font-size:0.8rem;color:#64748B;margin-top:0.2rem;">Page-by-page extraction preserves filenames and 1-based page numbers.</div>
                    </div>
                    <div class="pv-step-item">
                        <div class="pv-step-num">2</div>
                        <div style="font-weight:600;color:#0F172A;font-size:0.88rem;">Local Embeddings</div>
                        <div style="font-size:0.8rem;color:#64748B;margin-top:0.2rem;">500-token chunks encoded locally with <code>all-MiniLM-L6-v2</code>.</div>
                    </div>
                    <div class="pv-step-item">
                        <div class="pv-step-num">3</div>
                        <div style="font-weight:600;color:#0F172A;font-size:0.88rem;">Verified Answers</div>
                        <div style="font-size:0.8rem;color:#64748B;margin-top:0.2rem;">Every citation is checked as an exact substring before display.</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            "Go to Document Library",
            type="primary",
            icon=":material/upload_file:",
        ):
            st.session_state["nav_section"] = "Document Library"
            st.rerun()
        return

    # Compact workspace context strip + conversation reset action
    ctx_left, ctx_right = st.columns([4, 1], vertical_alignment="center")
    with ctx_left:
        st.markdown(
            f"""
            <div class="pv-context-strip" style="margin-bottom:0;">
                <div>
                    <strong>Active Corpus:</strong> {len(indexed_docs)} PDF(s) &bull; {len(chunks)} chunks
                </div>
                <div>
                    <strong>Retrieval:</strong> Top-{int(st.session_state['setting_top_k'])} &bull;
                    Threshold &ge; {float(st.session_state['setting_similarity_threshold']):.2f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ctx_right:
        if st.button(
            "Clear chat",
            icon=":material/refresh:",
            width="stretch",
            disabled=not st.session_state["chat_history"],
        ):
            st.session_state["chat_history"] = []
            st.session_state["pending_question"] = None
            st.rerun()

    st.space("small")

    # Welcome prompt suggestions when chat is empty
    if not st.session_state["chat_history"]:
        st.markdown(
            """
            <div class="pv-card-subtle">
                <div style="font-weight:600;color:#0F172A;margin-bottom:0.25rem;">
                    Ready to query your indexed policies
                </div>
                <div style="font-size:0.87rem;color:#64748B;">
                    Pick a suggested prompt below or ask your own question. Answers are strictly restricted
                    to your uploaded PDFs and decline with <code>Not found in document</code> if unsupported.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        q_cols = st.columns(2)
        for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
            with q_cols[idx % 2]:
                if st.button(
                    suggestion,
                    key=f"suggest_{idx}",
                    icon=":material/chat_bubble_outline:",
                    width="stretch",
                ):
                    st.session_state["pending_question"] = suggestion
                    st.rerun()

    # Render conversation history
    for turn_idx, turn in enumerate(st.session_state["chat_history"]):
        with st.chat_message("user", avatar=":material/person:"):
            st.write(turn["question"])

        with st.chat_message("assistant", avatar=":material/shield_lock:"):
            turn_status = turn["status"]
            if turn_status == "supported":
                status_label = "Verified Grounded Answer"
                badge_cls = "pv-badge-success"
                cite_count = len(turn.get("citations", []))
                fallback_note = (
                    f" • Fallback: {turn.get('model_used')}"
                    if turn.get("used_fallback")
                    else ""
                )
                meta_note = f"{cite_count} verified citation(s){fallback_note}"
            elif turn_status in {"api_error", "missing_api_key"}:
                status_label = "AI Service Temporarily Unavailable"
                badge_cls = "pv-badge-danger"
                meta_note = "API request failed — document support not evaluated"
            else:
                status_label = "Refused / Not Found in Document"
                badge_cls = "pv-badge-warn"
                meta_note = "No unsupported claims shown"

            st.markdown(
                f"""
                <div class="pv-answer-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.4rem;margin-bottom:0.55rem;">
                        <span class="pv-badge {badge_cls}">{status_label}</span>
                        <span style="font-size:0.78rem;color:#64748B;">{html.escape(meta_note)}</span>
                    </div>
                    <div style="font-size:0.97rem;line-height:1.6;color:#0F172A;">
                        {html.escape(turn['answer'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_citation_evidence(turn, turn_idx=turn_idx)

    user_input = st.chat_input(
        "Ask a question about your uploaded policy documents...",
        submit_mode="disable",
    )
    prompt_to_run = st.session_state.pop("pending_question", None) or user_input

    if prompt_to_run:
        with st.chat_message("user", avatar=":material/person:"):
            st.write(prompt_to_run)

        with st.chat_message("assistant", avatar=":material/shield_lock:"):
            with st.status(
                "Retrieving passages & verifying citations...", expanded=True
            ) as query_status:
                st.write(
                    ":material/search: Computing cosine similarity across indexed chunks..."
                )
                result = run_rag_query(prompt_to_run)
                if result["status"] == "supported":
                    query_status.update(
                        label="Answer grounded and citations verified",
                        state="complete",
                        expanded=False,
                    )
                elif result["status"] in {"api_error", "missing_api_key"}:
                    query_status.update(
                        label="Request could not be completed",
                        state="error",
                        expanded=False,
                    )
                else:
                    query_status.update(
                        label="Declined — not supported by indexed passages",
                        state="complete",
                        expanded=False,
                    )

        st.session_state["chat_history"].append(
            {
                "question": prompt_to_run,
                "answer": result["answer"],
                "status": result["status"],
                "reason": result.get("reason", ""),
                "citations": result.get("citations", []),
                "retrieved": result.get("retrieved", []),
                "model_used": result.get("model_used"),
                "used_fallback": result.get("used_fallback", False),
            }
        )
        st.rerun()


# ---------------------------------------------------------------------------
# Page 3: Evaluation (15 Test Questions & Grounding Metrics)
# ---------------------------------------------------------------------------
def run_automated_evaluation() -> None:
    """
    Execute all 15 questions in `st.session_state['eval_df']` against the
    currently indexed documents and populate Actual Answer, Cited Sources,
    and Pipeline Status. Unanswerable questions that return 'Not found in document'
    are flagged as 'Correct Refusal'; unanswerable questions that return an
    answer are flagged as 'Unsupported Answer'; answerable questions are left for
    human review or marked if refused.
    """
    df = st.session_state["eval_df"].copy()
    progress = st.progress(0, text="Running evaluation suite...")
    total = len(df)

    for idx, row in df.iterrows():
        question = str(row["Question"]).strip()
        category = str(row["Category"]).strip()
        progress.progress(
            int(((idx + 1) / max(1, total)) * 100),
            text=f"Evaluating Q{row['ID']} ({idx + 1}/{total})...",
        )

        result = run_rag_query(question)
        answer = result["answer"]
        status = result["status"]
        cites = result.get("citations", [])
        cited_str = ", ".join(
            f"{c['source_id']}:{c['filename']}#p{c['page']}" for c in cites
        )

        df.at[idx, "Actual Answer"] = answer
        df.at[idx, "Cited Sources"] = cited_str
        df.at[idx, "Pipeline Status"] = status

        # Never fabricate answerable correctness or treat API failures as refusals
        if status in {"api_error", "missing_api_key"}:
            df.at[idx, "Verdict"] = "Unrecorded"
        else:
            is_refusal = answer.strip().rstrip(".") == REFUSAL_ANSWER
            if category == "Unanswerable":
                df.at[idx, "Verdict"] = (
                    "Correct Refusal" if is_refusal else "Unsupported Answer"
                )
            else:
                if is_refusal and status in {"refused", "below_threshold", "validation_failed"}:
                    df.at[idx, "Verdict"] = "False Refusal"
                elif status == "supported":
                    df.at[idx, "Verdict"] = "Supported Answer"
                else:
                    df.at[idx, "Verdict"] = "Unrecorded"

    st.session_state["eval_df"] = df
    progress.empty()


def render_evaluation_page() -> None:
    """Render the 15-question Evaluation workbench and metrics summary."""
    render_page_header(
        "Evaluation",
        "Measure unsupported-answer rate and correct refusal rate across 10 answerable and 5 unanswerable test questions.",
        badge_text="15 Test Questions",
    )

    eval_df = st.session_state["eval_df"]
    metrics = compute_evaluation_metrics(eval_df)

    unsupported_str = (
        f"{metrics['unsupported_answer_rate'] * 100:.1f}%"
        if metrics["unsupported_answer_rate"] is not None
        else "N/A"
    )
    refusal_str = (
        f"{metrics['correct_refusal_rate'] * 100:.1f}%"
        if metrics["correct_refusal_rate"] is not None
        else "N/A"
    )

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card(
            "Recorded questions",
            f"{metrics['recorded_count']} / {metrics['total_questions']}",
            "Only recorded rows are included in metrics",
        )
    with m2:
        render_metric_card(
            "Unsupported-answer rate",
            unsupported_str,
            f"{metrics['unsupported_count']} unsupported across {metrics['recorded_count']} recorded",
        )
    with m3:
        render_metric_card(
            "Correct refusal rate",
            refusal_str,
            f"{metrics['correct_refusal_count']} / {metrics['unanswerable_recorded']} unanswerable recorded",
        )

    st.space("small")

    has_docs = len(st.session_state["chunks"]) > 0
    has_key = get_gemini_api_key() is not None

    action_col1, action_col2, action_col3 = st.columns([1.4, 1, 1])
    with action_col1:
        if st.button(
            "Run all 15 questions on indexed docs",
            type="primary",
            icon=":material/play_arrow:",
            width="stretch",
            disabled=not (has_docs and has_key),
        ):
            run_automated_evaluation()
            st.toast("Evaluation run completed.", icon=":material/check_circle:")
            st.rerun()
    with action_col2:
        if st.button(
            "Reset recorded results",
            icon=":material/restart_alt:",
            width="stretch",
        ):
            st.session_state["eval_df"] = get_default_evaluation_questions()
            st.rerun()
    with action_col3:
        csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export results CSV",
            data=csv_bytes,
            file_name="policyvault_evaluation.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )

    if not has_docs or not has_key:
        st.info(
            "Index at least one PDF in **Document Library** and configure `GEMINI_API_KEY` in `.env` "
            "to run the suite automatically. You can still edit questions and record verdicts manually below.",
            icon=":material/info:",
            title="Automated evaluation prerequisites",
        )

    st.caption(
        "Adapt the 10 Answerable questions below to match your uploaded PDFs, then review and update "
        "each row's Verdict after inspecting the actual answer and cited sources."
    )

    edited_df = st.data_editor(
        eval_df,
        width="stretch",
        hide_index=True,
        num_rows="fixed",
        alt="PolicyVault 15-question evaluation table with actual answers, cited sources, and recorded verdicts",
        column_config={
            "ID": st.column_config.NumberColumn(disabled=True, width="small"),
            "Category": st.column_config.SelectboxColumn(
                options=["Answerable", "Unanswerable"], width="small"
            ),
            "Question": st.column_config.TextColumn(width="large"),
            "Expected": st.column_config.TextColumn(width="medium"),
            "Actual Answer": st.column_config.TextColumn(width="large"),
            "Cited Sources": st.column_config.TextColumn(width="medium"),
            "Pipeline Status": st.column_config.TextColumn(disabled=True, width="small"),
            "Verdict": st.column_config.SelectboxColumn(
                options=VERDICT_OPTIONS,
                required=True,
                width="medium",
            ),
        },
        key="evaluation_editor",
    )
    st.session_state["eval_df"] = edited_df


# ---------------------------------------------------------------------------
# Page 4: Settings
# ---------------------------------------------------------------------------
def render_settings_page() -> None:
    """Display model configuration and allow tuning retrieval parameters."""
    render_page_header(
        "Settings",
        "Inspect active models and calibrate chunking, top-k retrieval, and similarity threshold parameters.",
        badge_text="RAG Configuration",
    )

    api_key = get_gemini_api_key()

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        with st.container(border=True):
            st.subheader("Model & runtime configuration", icon=":material/memory:")
            st.markdown(
                f"""
                <div style="margin-bottom:0.85rem;">
                    <div class="pv-metric-label">Embedding model (local)</div>
                    <div><strong>{DEFAULT_EMBEDDING_MODEL}</strong> &nbsp;<span class="pv-badge pv-badge-indigo">384-dim L2-normalized</span></div>
                </div>
                <div style="margin-bottom:0.85rem;">
                    <div class="pv-metric-label">Primary Gemini model</div>
                    <div><strong>{html.escape(str(st.session_state['setting_gemini_model']))}</strong> &nbsp;<span class="pv-badge pv-badge-indigo">google-genai SDK</span></div>
                </div>
                <div style="margin-bottom:0.85rem;">
                    <div class="pv-metric-label">Fallback Gemini model (on temporary 503/429)</div>
                    <div><strong>{FALLBACK_GEMINI_MODEL}</strong> &nbsp;<span class="pv-badge pv-badge-navy">Auto-fallback after 2 retries</span></div>
                </div>
                <div style="margin-bottom:0.85rem;">
                    <div class="pv-metric-label">API key status</div>
                    <div style="font-size:0.9rem;color:#334155;">{html.escape(mask_api_key_status(api_key))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            gemini_model = st.text_input(
                "Gemini model ID",
                value=str(st.session_state["setting_gemini_model"]),
                help="Configured model passed to client.models.generate_content.",
            )
            if gemini_model.strip():
                st.session_state["setting_gemini_model"] = gemini_model.strip()

    with right_col:
        with st.container(border=True):
            st.subheader("Chunking & retrieval parameters", icon=":material/tune:")
            chunk_size = st.number_input(
                "Chunk size (tokens)",
                min_value=100,
                max_value=1500,
                step=50,
                value=int(st.session_state["setting_chunk_size"]),
                help="Applies to newly indexed documents. Clear and re-index to apply to existing PDFs.",
            )
            chunk_overlap = st.number_input(
                "Chunk overlap (tokens)",
                min_value=0,
                max_value=max(0, int(chunk_size) - 20),
                step=10,
                value=min(
                    int(st.session_state["setting_chunk_overlap"]),
                    max(0, int(chunk_size) - 20),
                ),
            )
            top_k = st.slider(
                "Top-K retrieved passages",
                min_value=1,
                max_value=8,
                value=int(st.session_state["setting_top_k"]),
            )
            similarity_threshold = st.slider(
                "Cosine similarity threshold",
                min_value=0.0,
                max_value=0.90,
                step=0.05,
                value=float(st.session_state["setting_similarity_threshold"]),
            )

            st.session_state["setting_chunk_size"] = int(chunk_size)
            st.session_state["setting_chunk_overlap"] = int(chunk_overlap)
            st.session_state["setting_top_k"] = int(top_k)
            st.session_state["setting_similarity_threshold"] = float(
                similarity_threshold
            )

            if st.button(
                "Reset to recommended defaults",
                icon=":material/restart_alt:",
                width="stretch",
            ):
                st.session_state["setting_chunk_size"] = DEFAULT_CHUNK_SIZE
                st.session_state["setting_chunk_overlap"] = DEFAULT_CHUNK_OVERLAP
                st.session_state["setting_top_k"] = DEFAULT_TOP_K
                st.session_state["setting_similarity_threshold"] = (
                    DEFAULT_SIMILARITY_THRESHOLD
                )
                st.session_state["setting_gemini_model"] = DEFAULT_GEMINI_MODEL
                st.rerun()

    st.space("small")
    st.warning(
        "The cosine similarity threshold is a retrieval filter heuristic that must be calibrated "
        "empirically on your policy documents (typically between 0.20 and 0.45 for `all-MiniLM-L6-v2`). "
        "A high similarity score only indicates lexical/semantic closeness—it is NOT proof of factual "
        "support. PolicyVault relies on context-only prompting and exact-substring citation validation "
        "to verify support.",
        icon=":material/warning:",
        title="Threshold calibration notice",
    )


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PolicyVault | Enterprise Policy RAG",
        page_icon=":material/shield_lock:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if MISSING_PACKAGES:
        st.error(
            "Missing required Python packages: "
            + ", ".join(MISSING_PACKAGES)
            + "\n\nPlease install dependencies with:\n`pip install -r requirements.txt`",
            icon=":material/error:",
            title="Missing dependencies",
        )
        st.stop()

    init_session_state()
    inject_custom_css()
    active_section = render_sidebar()

    if active_section == "AI Assistant":
        render_ai_assistant()
    elif active_section == "Document Library":
        render_document_library()
    elif active_section == "Evaluation":
        render_evaluation_page()
    elif active_section == "Settings":
        render_settings_page()


if __name__ == "__main__":
    main()
