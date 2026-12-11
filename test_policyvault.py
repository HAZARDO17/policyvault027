"""
Unit tests for PolicyVault core RAG pipeline functions.
Tests PDF ingestion (including scanned/empty detection), per-page chunking,
L2 normalization & NumPy cosine similarity retrieval, exact-substring citation
validation, and evaluation metric calculations without requiring network calls.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
import pymupdf as fitz
import numpy as np
import pandas as pd

import app


def make_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create an in-memory PDF with one page per entry in `pages_text`."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


class TestPolicyVaultPipeline(unittest.TestCase):
    def test_pdf_ingestion_preserves_filename_and_1based_pages(self) -> None:
        pdf_bytes = make_sample_pdf_bytes(
            [
                "Employees receive 20 days of annual paid time off.",
                "Expense reports must be submitted within 30 days of travel.",
            ]
        )
        result = app.extract_pdf_pages(pdf_bytes, "hr_policy.pdf")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(len(result["pages"]), 2)
        self.assertEqual(result["pages"][0]["filename"], "hr_policy.pdf")
        self.assertEqual(result["pages"][0]["page"], 1)
        self.assertEqual(result["pages"][1]["page"], 2)

    def test_empty_or_scanned_pdf_detected(self) -> None:
        blank_pdf = make_sample_pdf_bytes(["", ""])
        result = app.extract_pdf_pages(blank_pdf, "scanned.pdf")
        self.assertEqual(result["status"], "scanned_or_empty")
        self.assertIn("OCR is not implemented", result["message"])

    def test_invalid_pdf_raises_error(self) -> None:
        with self.assertRaises(app.PDFExtractionError):
            app.extract_pdf_pages(b"not a real pdf", "corrupt.pdf")

    def test_chunk_pages_never_merges_across_pages(self) -> None:
        pages = [
            {"filename": "policy.pdf", "page": 1, "text": " ".join(["alpha"] * 60)},
            {"filename": "policy.pdf", "page": 2, "text": " ".join(["beta"] * 60)},
        ]
        chunks = app.chunk_pages(pages, tokenizer=None, chunk_size=40, overlap=10)
        page1_chunks = [c for c in chunks if c["page"] == 1]
        page2_chunks = [c for c in chunks if c["page"] == 2]
        self.assertGreaterEqual(len(page1_chunks), 2)
        self.assertGreaterEqual(len(page2_chunks), 2)
        for c in page1_chunks:
            self.assertNotIn("beta", c["text"])
        for c in page2_chunks:
            self.assertNotIn("alpha", c["text"])

    def test_cosine_similarity_retrieval_and_threshold(self) -> None:
        chunks = [
            {
                "id": "c0",
                "filename": "a.pdf",
                "page": 1,
                "chunk_index": 0,
                "token_count": 10,
                "text": "Annual leave policy details.",
            },
            {
                "id": "c1",
                "filename": "a.pdf",
                "page": 2,
                "chunk_index": 0,
                "token_count": 10,
                "text": "Password rotation policy.",
            },
        ]
        chunk_embs = app.l2_normalize(
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        )
        fake_model = MagicMock()
        fake_model.encode.return_value = np.array([[0.9, 0.1]], dtype=np.float32)

        results = app.retrieve_passages(
            query="annual leave",
            model=fake_model,
            chunks=chunks,
            chunk_embeddings=chunk_embs,
            top_k=2,
            similarity_threshold=0.5,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["source_id"], "S1")
        self.assertEqual(results[0]["page"], 1)
        self.assertTrue(results[0]["passed_threshold"])
        self.assertFalse(results[1]["passed_threshold"])

    def test_citation_validation_accepts_exact_substring(self) -> None:
        passages = [
            {
                "source_id": "S1",
                "filename": "hr.pdf",
                "page": 3,
                "score": 0.72,
                "text": "Employees may carry over up to 5 unused PTO days into the next calendar year.",
            }
        ]
        payload = {
            "answer": "Employees can carry over up to 5 unused PTO days.",
            "source_ids": ["S1"],
            "quotations": [
                {
                    "source_id": "S1",
                    "quote": "carry over up to 5 unused PTO days",
                }
            ],
        }
        validated = app.validate_grounded_response(payload, passages)
        self.assertEqual(validated["status"], "supported")
        self.assertEqual(len(validated["citations"]), 1)

    def test_citation_validation_declines_misquoted_or_unknown_source(self) -> None:
        passages = [
            {
                "source_id": "S1",
                "filename": "hr.pdf",
                "page": 3,
                "score": 0.72,
                "text": "Employees may carry over up to 5 unused PTO days.",
            }
        ]
        bad_quote_payload = {
            "answer": "You can carry over 10 days.",
            "source_ids": ["S1"],
            "quotations": [{"source_id": "S1", "quote": "carry over 10 days"}],
        }
        res1 = app.validate_grounded_response(bad_quote_payload, passages)
        self.assertEqual(res1["status"], "validation_failed")
        self.assertEqual(res1["answer"], app.REFUSAL_ANSWER)

        bad_source_payload = {
            "answer": "Carry over 5 days.",
            "source_ids": ["S9"],
            "quotations": [
                {"source_id": "S9", "quote": "carry over up to 5 unused PTO days"}
            ],
        }
        res2 = app.validate_grounded_response(bad_source_payload, passages)
        self.assertEqual(res2["status"], "validation_failed")
        self.assertEqual(res2["answer"], app.REFUSAL_ANSWER)

    def test_evaluation_metrics_never_fabricated(self) -> None:
        df = app.get_default_evaluation_questions()
        self.assertEqual(len(df), 15)
        self.assertEqual(int((df["Category"] == "Answerable").sum()), 10)
        self.assertEqual(int((df["Category"] == "Unanswerable").sum()), 5)

        empty_metrics = app.compute_evaluation_metrics(df)
        self.assertEqual(empty_metrics["recorded_count"], 0)
        self.assertIsNone(empty_metrics["unsupported_answer_rate"])
        self.assertIsNone(empty_metrics["correct_refusal_rate"])

        df.loc[0, "Verdict"] = "Supported Answer"
        df.loc[10, "Verdict"] = "Correct Refusal"
        df.loc[11, "Verdict"] = "Unsupported Answer"
        metrics = app.compute_evaluation_metrics(df)
        self.assertEqual(metrics["recorded_count"], 3)
        self.assertAlmostEqual(metrics["unsupported_answer_rate"], 1 / 3)
        self.assertAlmostEqual(metrics["correct_refusal_rate"], 0.5)


class TestGeminiResilience(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [
            {
                "source_id": "S1",
                "filename": "hr_policy.pdf",
                "page": 2,
                "score": 0.81,
                "passed_threshold": True,
                "text": "Employees may carry over up to 5 unused PTO days into the next calendar year.",
            }
        ]
        self.valid_response = SimpleNamespace(
            parsed=None,
            text=json.dumps(
                {
                    "answer": "Employees may carry over up to 5 unused PTO days.",
                    "source_ids": ["S1"],
                    "quotations": [
                        {
                            "source_id": "S1",
                            "quote": "carry over up to 5 unused PTO days",
                        }
                    ],
                }
            ),
        )

    @patch("app.genai.Client")
    def test_primary_model_success(self, mock_client_cls: MagicMock) -> None:
        mock_client = mock_client_cls.return_value
        mock_client.models.generate_content.return_value = self.valid_response

        result = app.generate_grounded_answer(
            question="How many PTO days can carry over?",
            retrieved_passages=self.passages,
            api_key="AIza_fake_test_key_12345",
        )
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["model_used"], "gemini-3.8-flash")
        self.assertFalse(result["used_fallback"])
        self.assertEqual(len(result["citations"]), 1)

    @patch("app.time.sleep")
    @patch("app.genai.Client")
    def test_503_retries_with_backoff_then_succeeds_on_primary(
        self, mock_client_cls: MagicMock, mock_sleep: MagicMock
    ) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Service unavailable", "status": "UNAVAILABLE"}}
        )
        mock_client = mock_client_cls.return_value
        mock_client.models.generate_content.side_effect = [
            err_503,
            err_503,
            self.valid_response,
        ]

        result = app.generate_grounded_answer(
            question="How many PTO days can carry over?",
            retrieved_passages=self.passages,
            api_key="AIza_fake_test_key_12345",
            retry_delays=(2.0, 4.0),
        )
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["model_used"], "gemini-3.8-flash")
        self.assertFalse(result["used_fallback"])
        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list], [2.0, 4.0]
        )

    @patch("app.time.sleep")
    @patch("app.genai.Client")
    def test_persistent_503_on_primary_falls_back_to_flash_lite(
        self, mock_client_cls: MagicMock, mock_sleep: MagicMock
    ) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Model overloaded", "status": "UNAVAILABLE"}}
        )
        called_models: list[str] = []

        def fake_generate(model: str, contents: str, config: object) -> SimpleNamespace:
            called_models.append(model)
            if model == "gemini-3.8-flash":
                raise err_503
            return self.valid_response

        mock_client = mock_client_cls.return_value
        mock_client.models.generate_content.side_effect = fake_generate

        result = app.generate_grounded_answer(
            question="How many PTO days can carry over?",
            retrieved_passages=self.passages,
            api_key="AIza_fake_test_key_12345",
            retry_delays=(2.0, 4.0),
        )
        self.assertEqual(result["status"], "supported")
        self.assertEqual(result["model_used"], "gemini-3.5-flash-lite")
        self.assertTrue(result["used_fallback"])
        self.assertEqual(
            called_models,
            [
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
            ],
        )
        self.assertEqual(
            [call.args[0] for call in mock_sleep.call_args_list], [2.0, 4.0]
        )

    @patch("app.time.sleep")
    @patch("app.genai.Client")
    def test_transient_outage_never_returns_not_found_in_document(
        self, mock_client_cls: MagicMock, mock_sleep: MagicMock
    ) -> None:
        for code, exc_cls in [
            (429, genai_errors.ClientError),
            (500, genai_errors.ServerError),
            (502, genai_errors.ServerError),
            (503, genai_errors.ServerError),
            (504, genai_errors.ServerError),
        ]:
            with self.subTest(status_code=code):
                mock_client = mock_client_cls.return_value
                mock_client.models.generate_content.side_effect = exc_cls(
                    code, {"error": {"message": f"Simulated {code}", "status": "UNAVAILABLE"}}
                )
                result = app.generate_grounded_answer(
                    question="How many PTO days can carry over?",
                    retrieved_passages=self.passages,
                    api_key="AIza_fake_test_key_12345",
                    retry_delays=(0.0, 0.0),
                )
                self.assertEqual(result["status"], "api_error")
                self.assertEqual(result["answer"], app.SERVICE_UNAVAILABLE_MESSAGE)
                self.assertNotEqual(result["answer"], app.REFUSAL_ANSWER)
                self.assertEqual(result["citations"], [])

    @patch("app.time.sleep")
    @patch("app.genai.Client")
    def test_auth_and_invalid_model_errors_do_not_retry(
        self, mock_client_cls: MagicMock, mock_sleep: MagicMock
    ) -> None:
        for code, expected_category in [
            (401, "auth_error"),
            (403, "auth_error"),
            (404, "invalid_model"),
        ]:
            with self.subTest(status_code=code):
                mock_sleep.reset_mock()
                mock_client = mock_client_cls.return_value
                mock_client.models.generate_content.reset_mock()
                mock_client.models.generate_content.side_effect = genai_errors.ClientError(
                    code,
                    {"error": {"message": "AIzaSecretKey12345 failed", "status": "PERMISSION_DENIED"}},
                )
                with self.assertLogs("policyvault", level="WARNING") as logs:
                    result = app.generate_grounded_answer(
                        question="How many PTO days can carry over?",
                        retrieved_passages=self.passages,
                        api_key="AIzaSecretKey12345",
                        retry_delays=(2.0, 4.0),
                    )
                self.assertEqual(result["status"], "api_error")
                self.assertEqual(result["error_category"], expected_category)
                self.assertNotEqual(result["answer"], app.REFUSAL_ANSWER)
                self.assertEqual(mock_client.models.generate_content.call_count, 1)
                mock_sleep.assert_not_called()
                joined_logs = "\n".join(logs.output)
                self.assertNotIn("AIzaSecretKey12345", joined_logs)
                self.assertNotIn("carry over up to 5 unused PTO days", joined_logs)


if __name__ == "__main__":
    unittest.main()
