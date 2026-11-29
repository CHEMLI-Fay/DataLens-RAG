"""Check fusion, filtering and exact index parity on a small controlled corpus."""

import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np

from rag_assistant.config import EmbeddingSettings, RetrievalSettings
from rag_assistant.retrieval import RetrievalData, search_chunks


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
        index = faiss.IndexFlatIP(2)
        index.add(self.vectors)
        chunks = {
            str(i): dict(
                chunk_id=str(i),
                section_id=str(i),
                library=lib,
                section_path=[text],
                text=text,
            )
            for i, (text, lib) in enumerate(
                [
                    ("Pipeline preprocessing", "scikit-learn"),
                    ("StandardScaler scaling", "scikit-learn"),
                    ("DataFrame merge keys", "pandas"),
                ]
            )
        }
        self.data = RetrievalData(index, np.array(list(chunks)), chunks)
        self.embedding = EmbeddingSettings("test", True, "passage: ", "query: ")

    def search(self, query, **options):
        with patch(
            "rag_assistant.retrieval.embed_query",
            return_value=np.array([[1, 0]], dtype=np.float32),
        ):
            return search_chunks(
                query,
                Path(),
                Path(),
                Path(),
                self.embedding,
                RetrievalSettings(top_k=3, **options),
                retrieval_data=self.data,
            )

    def test_faiss_agrees_with_numpy(self):
        scores, positions = self.data.index.search(self.vectors[:1], 3)
        expected = self.vectors @ self.vectors[0]
        np.testing.assert_allclose(scores[0], expected[positions[0]])

    def test_bm25_matches_exact_api(self):
        self.assertEqual(
            self.search("DataFrame merge", strategy="bm25")[0]["chunk_id"], "2"
        )

    def test_filter_is_applied_before_top_k(self):
        results = self.search("merge", strategy="hybrid", library="pandas")
        self.assertEqual([c["chunk_id"] for c in results], ["2"])

    def test_unknown_filter_returns_empty(self):
        self.assertEqual(
            self.search("Pipeline", strategy="hybrid", library="unknown"), []
        )

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            self.search(" ")
