"""Offline retrieval tests using known directions and a temporary SQLite file."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from financial_research_ai.embeddings import DIMENSIONS, MODEL, VECTOR
from financial_research_ai.search import search
from financial_research_ai.similarity import cosine_similarity


class CosineTests(unittest.TestCase):
    def test_directions(self):
        for vector, score in [([5, 0], 1), ([0, 2], 0), ([-2, 0], -1), ([3, 4], .6)]:
            self.assertAlmostEqual(cosine_similarity([1, 0], vector), score)

    def test_invalid(self):
        for vector in ([1], [0, 0], [float("nan"), 1]):
            with self.assertRaises(ValueError):
                cosine_similarity([1, 0], vector)


class SearchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test database.sqlite3"
        zeros = [0.0] * (DIMENSIONS - 2)
        self.client = Mock()
        result = self.client.embeddings.create.return_value
        result.data = [Mock(embedding=[1, 0] + zeros)]
        result.usage.total_tokens = 7
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE embeddings (chunk_id, source, page, chunk_json, vector, model)")
            for key, x, y in [("z", -1, 0), ("b", 1, 0), ("c", 3, 4), ("a", 1, 0)]:
                db.execute("INSERT INTO embeddings VALUES (?, ?, ?, ?, ?, ?)", (
                    key, "demo.pdf", 6, '{"text":"sales"}', VECTOR.pack(x, y, *zeros), MODEL
                ))

    def test_top_k_and_ties(self):
        hits, tokens = search(self.client, self.path, "profit", 2)
        self.assertEqual([h.chunk_id for h in hits], ["a", "b"])
        self.assertEqual((hits[0].page, hits[0].text, tokens), (6, "sales", 7))
        self.client.embeddings.create.assert_called_once_with(
            model=MODEL, input="profit", encoding_format="float"
        )

    def test_more_than_available(self):
        hits, _ = search(self.client, self.path, "profit", 8)
        self.assertEqual([h.chunk_id for h in hits], ["a", "b", "c", "z"])

    def test_bad_inputs_before_api_call(self):
        for question, k in [("", 1), ("sales", 0)]:
            with self.assertRaises(ValueError):
                search(self.client, self.path, question, k)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE embeddings SET model = 'other'")
        with self.assertRaises(ValueError):
            search(self.client, self.path, "sales", 1)
        self.client.embeddings.create.assert_not_called()

    def test_lexical_without_client(self):
        hits, tokens = search(None, self.path, "sales", 2, "bm25")
        self.assertEqual([h.chunk_id for h in hits], ["a", "b"])
        self.assertEqual(tokens, 0)
        self.assertEqual(search(None, self.path, "missing", 5, "bm25"), ([], 0))

    def test_hybrid_one_call_and_fallback(self):
        hits, tokens = search(self.client, self.path, "missing", 2, "hybrid")
        self.assertEqual([h.chunk_id for h in hits], ["a", "b"])
        self.assertAlmostEqual(hits[0].score, 1/61)
        self.client.embeddings.create.assert_called_once()

    def test_keyword_match_promotes_lower_vector_hit(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE embeddings SET chunk_json=? WHERE chunk_id='c'",
                       ('{"text":"tariffs"}',))
        hits, _ = search(self.client, self.path, "tariffs", 1, "hybrid")
        self.assertEqual(hits[0].chunk_id, "c")
        self.assertAlmostEqual(hits[0].score, 1/63 + 1/61)
