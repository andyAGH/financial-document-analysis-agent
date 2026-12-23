"""Tests for lexical relevance and rank fusion."""

import unittest

from financial_research_ai.ranking import bm25, fuse, ranked, terms


class RankingTests(unittest.TestCase):
    def test_financial_terms(self):
        self.assertEqual(terms("FY2026 3,766.2"), ["fy2026", "3766.2"])

    def test_length_normalization(self):
        scores = bm25("profit", {"a": "profit", "b": "profit after taxes", "c": "sales"})
        self.assertGreater(scores["a"], scores["b"])
        self.assertNotIn("c", scores)

    def test_rarity(self):
        scores = bm25("sales tariffs", {"a": "sales", "b": "sales", "c": "tariffs"})
        self.assertGreater(scores["c"], scores["a"])

    def test_empty(self):
        self.assertEqual(bm25("the", {"a": "profit"}), {})
        self.assertEqual(bm25("sales", {"a": ""}), {})

    def test_shared_candidate(self):
        scores = fuse(["a", "b"], ["c", "b"])
        self.assertAlmostEqual(scores["b"], 2/62)
        self.assertEqual(ranked(scores, 3), ["b", "a", "c"])

    def test_single_list_fallback(self):
        self.assertEqual(ranked(fuse(["b", "a"], []), 5), ["b", "a"])
