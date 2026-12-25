"""Agent acceptance tests require no credentials, network or private reports."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from unittest.mock import patch

if not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the langchain extra")

from financial_research_ai.agentic import evaluate


class AgentEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(evaluate, "chat_model", side_effect=AssertionError("live model")):
            cls.report = evaluate.run()
        cls.rows = cls.report["rows"]

    def test_each_scenario(self):
        self.assertEqual(len(self.rows), 18)
        for row in self.rows:
            with self.subTest(case=row["id"]):
                self.assertTrue(all(row["checks"].values()), row)

    def test_applicable_denominators(self):
        totals = evaluate.summary(self.rows)
        self.assertEqual(totals["citations"], (6, 6))
        self.assertEqual(totals["calculation"], (4, 4))
        self.assertEqual(totals["guardrail"], (3, 3))

    def test_bad_result_and_reversed_order(self):
        case = {"outcome": "answered", "tools": ["search_reports", "calculate_ratio"],
                "pages": [2, 7], "percent": "17.50"}
        state = {"answer": "117.50% [example.pdf, PDF p. 2]", "verification": True}
        checks = evaluate.score(case, "answered", state, case["tools"][::-1], 1, 0)
        self.assertTrue(checks["tools"])
        for key in ("path", "citations", "calculation"):
            self.assertFalse(checks[key])

    def test_equal_overall_score_can_hide_a_regression(self):
        old, new = deepcopy(self.report), deepcopy(self.report)
        old["rows"][0]["checks"]["figure"] = False
        new["rows"][1]["checks"]["figure"] = False
        self.assertEqual(evaluate.summary(old["rows"]), evaluate.summary(new["rows"]))
        self.assertEqual(evaluate.regressions(old, new), ["revenue/figure"])

    def test_incompatible_baselines(self):
        for key in ("dataset", "mode"):
            with self.assertRaises(ValueError):
                evaluate.regressions({**self.report, key: "different"}, self.report)
        with self.assertRaises(ValueError):
            evaluate.regressions({**self.report, "rows": self.rows[:-1]}, self.report)
