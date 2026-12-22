"""Check chunk boundaries, citations and CLI export without company data."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from financial_research_ai.__main__ import main
from financial_research_ai.chunking import chunk_page
from financial_research_ai.reports import Page


class ChunkTests(unittest.TestCase):
    def test_line_boundary_and_overlap(self):
        page = Page(4, "one two three four\nfive six seven eight")
        a, b = chunk_page("a.pdf", page, 5, 1)
        self.assertEqual(a["text"], "one two three four")
        self.assertEqual(b["text"], "four\nfive six seven eight")
        self.assertEqual(b["chunk_id"], "a.pdf:p4:c2")
        self.assertEqual(page.text[b["start_char"]:b["end_char"]], b["text"])

    def test_reconstruction(self):
        page = Page(1, "Revenue  100  120\nProfit 15 21\nOperating margin 15% 17.5%")
        for size in range(1, 12):
            for overlap in range(size):
                words = []
                for c in chunk_page("a.pdf", page, size, overlap):
                    part = c["text"].split()
                    self.assertLessEqual(len(part), size)
                    if words and overlap:
                        self.assertEqual(part[:overlap], words[-overlap:])
                    words.extend(part[overlap if words else 0:])
                self.assertEqual(words, page.text.split())

    def test_blank_and_invalid_settings(self):
        self.assertEqual(chunk_page("a", Page(1, "  "), 5, 0), [])
        for size, overlap in [(0, 0), (2, -1), (3, 3), (3, 4)]:
            with self.assertRaises(ValueError):
                chunk_page("a", Page(1, "example"), size, overlap)

    def test_two_reports(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "out.json"
            argv = ["app", "chunk", "a.pdf", "b.pdf", "--output", str(target)]
            with patch("sys.argv", argv), patch(
                "financial_research_ai.chunking.read_pages", return_value=[Page(2, "profit")]
            ):
                main()
            rows = json.loads(target.read_text(encoding="utf-8"))["chunks"]
            self.assertEqual([r["chunk_id"] for r in rows], ["a.pdf:p2:c1", "b.pdf:p2:c1"])
