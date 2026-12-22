"""Offline tests for vector ordering, persistence and resuming."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from financial_research_ai.embeddings import DIMENSIONS, VECTOR, embed


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "chunks.json"
        self.db = self.source.with_suffix(".sqlite3")
        self.rows = [dict(chunk_id=str(i), source="demo.pdf", page=i+1, text=str(i))
                     for i in range(33)]
        self.source.write_text(json.dumps({"chunks": self.rows}))
        self.client = Mock()

    def response(self, n):
        return SimpleNamespace(
            data=[SimpleNamespace(index=i, embedding=[float(i)] * DIMENSIONS)
                  for i in reversed(range(n))],
            usage=SimpleNamespace(total_tokens=n),
        )

    def run_embed(self):
        embed(self.client, self.source, self.db)

    def test_resume_and_cache(self):
        create = self.client.embeddings.create
        create.side_effect = [self.response(32), RuntimeError(), self.response(1)]
        with self.assertRaises(RuntimeError):
            self.run_embed()
        self.run_embed()
        self.assertEqual(create.call_args.kwargs["input"], ["32"])
        self.run_embed()
        self.assertEqual(create.call_count, 3)
        with closing(sqlite3.connect(self.db)) as db:
            blob, = db.execute("SELECT vector FROM embeddings WHERE page=4").fetchone()
            self.assertEqual(VECTOR.unpack(blob)[0], 3)
        self.rows[0]["text"] = "changed"
        self.source.write_text(json.dumps({"chunks": self.rows}))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_embed()

    def test_invalid_vector_rolls_back_batch(self):
        response = self.response(32)
        response.data[0].embedding = []
        self.client.embeddings.create.return_value = response
        with self.assertRaisesRegex(ValueError, "Invalid embedding"):
            self.run_embed()
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM embeddings").fetchone()[0], 0)
