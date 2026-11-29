"""Keep unsupported questions out of retrieval denominators and save failures."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import httpx
from unittest.mock import patch

from rag_assistant.config import (
    EmbeddingSettings,
    GenerationSettings,
    RetrievalSettings,
)
from rag_assistant.evaluation import _load_questions, evaluate_questions


class EvaluationTests(unittest.TestCase):
    def test_network_failure_is_saved_without_losing_the_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            question = dict(
                id="1",
                question="Comment faire ?",
                answerable=True,
                expected_document_ids=["a"],
            )
            (root / "questions.jsonl").write_text(json.dumps(question))
            (root / "chunks").write_text("fixture")
            with patch(
                "rag_assistant.evaluation.translate_retrieval_query",
                side_effect=httpx.ReadTimeout("Offline"),
            ):
                rows = evaluate_questions(
                    root / "questions.jsonl",
                    root / "out",
                    root / "chunks",
                    root,
                    root,
                    root,
                    EmbeddingSettings("test", True, "", ""),
                    RetrievalSettings(5),
                    GenerationSettings("ollama", "test", 0, 500),
                    None,
                    None,
                )
            self.assertEqual(rows[0]["automatic_status"], "REVIEW")
            self.assertEqual(rows[0]["error"], "Offline")
            self.assertTrue((root / "out/summary.json").exists())

    def test_versioned_split_is_fixed_and_unique(self):
        rows = _load_questions(
            Path(__file__).resolve().parents[1] / "data/evaluation/questions.jsonl"
        )
        self.assertEqual(len(rows), 50)
        self.assertEqual(sum(q["split"] == "dev" for q in rows), 30)
        self.assertEqual(sum(q["split"] == "test" for q in rows), 20)
        self.assertEqual(sum(not q["answerable"] for q in rows), 10)

    def test_unsupported_does_not_count_as_retrieval_success(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            questions = [
                dict(
                    id="1",
                    question="What is x?",
                    answerable=True,
                    expected_document_ids=["a"],
                ),
                dict(
                    id="2",
                    question="Weather?",
                    answerable=False,
                    expected_document_ids=[],
                ),
            ]
            (root / "questions.jsonl").write_text(
                "\n".join(json.dumps(q) for q in questions)
            )
            (root / "chunks").write_text("fixture")
            chunk = dict(document_id="a", score=1, source_url="https://example.org")
            with patch("rag_assistant.evaluation.search_chunks", return_value=[chunk]):
                rows = evaluate_questions(
                    root / "questions.jsonl",
                    root / "out",
                    root / "chunks",
                    root,
                    root,
                    root,
                    EmbeddingSettings("test", True, "", ""),
                    RetrievalSettings(5),
                    GenerationSettings("ollama", "test", 0, 500),
                    None,
                    None,
                    retrieval_only=True,
                )
            summary = json.loads((root / "out/summary.json").read_text())
            self.assertEqual(summary["answerable"], 1)
            self.assertEqual(summary["hit_at_k"], 1)
            self.assertIsNone(rows[1]["retrieval_pass"])
            self.assertIsNone(summary["answer_format_passes"])
            self.assertEqual(
                len((root / "out/results.jsonl").read_text().splitlines()), 2
            )
