import re
import unittest

from rag_assistant.chunking import chunk_section
from rag_assistant.config import ChunkingSettings


class Tokenizer:
    model_max_length = 512

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.section = dict(
            section_id="a:1",
            document_id="a",
            library="pandas",
            document_title="Test",
            source_url="https://example.org",
            source_sha256="test",
            section_path=["A"],
            text="one two three four\n\nfive six seven eight nine ten eleven twelve",
        )

    def test_structural_windows_preserve_boundaries_and_coverage(self):
        chunks = chunk_section(
            self.section, ChunkingSettings(6, 1, "structure"), Tokenizer()
        )
        self.assertEqual(chunks[0]["text"], "one two three four")
        self.assertTrue(all(c["unit_count"] <= 6 for c in chunks))
        self.assertEqual(
            set(" ".join(c["text"] for c in chunks).split()),
            set(self.section["text"].split()),
        )
        self.assertEqual(chunks[1]["unit_start"], chunks[0]["unit_end"] - 1)

    def test_oversized_token_budget_rejected(self):
        with self.assertRaises(ValueError):
            chunk_section(
                self.section, ChunkingSettings(512, 40, "token_windows"), Tokenizer()
            )

    def test_no_tokenizer_is_an_explicit_error(self):
        with self.assertRaises(ValueError):
            chunk_section(self.section, ChunkingSettings(6, 1, "structure"))
