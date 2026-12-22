"""Offline scoring tests with no external API calls."""

import unittest
from unittest.mock import Mock, patch

from financial_research_ai.evaluation import retrieval_metrics, run_case, summarize


class EvaluationTests(unittest.TestCase):
    def test_partial_recall_and_rank(self):
        m = retrieval_metrics(["x", "b", "c", "d"], ["a", "b", "c"])
        self.assertEqual(m["precision"], .5)
        self.assertAlmostEqual(m["recall"], 2/3)
        self.assertEqual(m["reciprocal_rank"], .5)
        self.assertEqual(m["hit_rate"], 1)

    def test_no_matches(self):
        self.assertFalse(any(retrieval_metrics(["a"], ["b"]).values()))
        self.assertEqual(retrieval_metrics(["a"], []), {})

    def test_summary_exclusions_and_cost(self):
        row = dict(app_seconds=2, retrieval_seconds=.2, app_usd=.01, judge_usd=0)
        summary = summarize([dict(row, metrics={"correct": 1}),
                             dict(row, metrics={"abstention": 0}, judge_usd=None)])
        self.assertEqual(summary["correct"], {"n": 1, "mean": 1})
        self.assertEqual(summary["app_usd"], .02)
        self.assertIsNone(summary["judge_usd"])

    @patch("financial_research_ai.evaluation.generate")
    @patch("financial_research_ai.evaluation.search", return_value=([Mock(chunk_id="x")], 10))
    def test_retrieval_only(self, search, generate):
        row = run_case(Mock(), None, dict(question="Q", relevant=["x"]), 1, True)
        self.assertEqual(row["metrics"]["precision"], 1)
        generate.assert_not_called()

    @patch("financial_research_ai.evaluation.generate")
    @patch("financial_research_ai.evaluation.search", return_value=([Mock(chunk_id="x")], 10))
    def test_abstention(self, search, generate):
        generate.return_value = Mock(usage=None), {"statements": []}, "No evidence."
        for labels, metric, expected in [([], "abstention", 1), (["x"], "correct", 0)]:
            row = run_case(Mock(), None, dict(question="Q", relevant=labels), 1, False)
            self.assertEqual(row["metrics"][metric], expected)
            self.assertNotIn("faithful", row["metrics"])
