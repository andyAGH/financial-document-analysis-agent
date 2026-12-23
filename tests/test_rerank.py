"""Offline checks for listwise reranking and evaluation accounting."""

import json
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from financial_research_ai.evaluation import run_case, summarize
from financial_research_ai.rerank import MODEL, reorder, retrieve
from financial_research_ai.search import Hit


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.hits = [Hit(.01, str(i), "report.pdf", i, f"Passage {i}") for i in range(1, 11)]
        self.client = Mock()
        self.response = self.client.responses.create.return_value
        self.response.model = MODEL
        self.response.status = "completed"
        self.response.output_text = json.dumps({"order": list(range(10, 0, -1))})
        self.response.usage = SimpleNamespace(input_tokens=100, input_tokens_details=None,
                                             output_tokens=10)
        mock = patch("financial_research_ai.rerank.search", return_value=(self.hits, 10))
        self.search = mock.start()
        self.addCleanup(mock.stop)

    def test_promotes_candidate_and_keeps_original_citation(self):
        result = retrieve(self.client, Path("test.db"), "Why?", 5, "rerank")
        self.search.assert_called_once_with(self.client, Path("test.db"), "Why?", 5,
                                            "hybrid", shortlist=True)
        self.assertEqual(result.hits, self.hits[::-1][:5])
        self.assertEqual(result.cost, Decimal("0.0001502"))
        request = self.client.responses.create.call_args.kwargs
        self.assertFalse(request["store"])
        self.assertEqual(len(json.loads(request["input"])["passages"]), 10)

    def test_invalid_permutations(self):
        for ids in ([1, 1], [1], [0, 1], [1, 3], [True, 2], ["1", 2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                reorder(self.hits[:2], {"order": ids})

    def test_incomplete(self):
        self.response.status = "incomplete"
        with self.assertRaisesRegex(ValueError, "incomplete"):
            retrieve(self.client, Path("test.db"), "Why?", 5, "rerank")

    def test_one_candidate(self):
        self.search.return_value = (self.hits[:1], 10)
        result = retrieve(self.client, Path("test.db"), "Why?", 5, "rerank")
        self.assertEqual(result.hits, self.hits[:1])
        self.client.responses.create.assert_not_called()

    def test_invalid_k_before_billing(self):
        with self.assertRaises(ValueError):
            retrieve(self.client, Path("test.db"), "Why?", 0, "rerank")
        self.search.assert_not_called()

    def test_evaluation_cost_and_ranks(self):
        case = dict(question="Why?", relevant=["10"], reference="private label")
        row = run_case(self.client, Path("test.db"), case, 5, True, "rerank")
        self.assertEqual(row["metrics"]["reciprocal_rank"], 1)
        self.assertNotIn("private label", self.client.responses.create.call_args.kwargs["input"])
        self.assertEqual(summarize([row])["app_usd"], .0001502)
        self.assertEqual(row["rerank_usd"], .00015)

    def test_missing_usage(self):
        self.response.usage = None
        self.assertIsNone(retrieve(self.client, Path("test.db"), "Why?", 5, "rerank").cost)

    @patch("financial_research_ai.ask.generate")
    def test_ask_uses_reranked_passages(self, generate):
        import io
        from contextlib import redirect_stdout
        from financial_research_ai.ask import ask

        generate.return_value = self.response, {}, "Answer"
        with redirect_stdout(io.StringIO()) as out:
            ask(self.client, Path("test.db"), "Why?", 5, "rerank")
        self.assertEqual(generate.call_args.args[2], self.hits[::-1][:5])
        self.assertIn("$0.00030020", out.getvalue())
