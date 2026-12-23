"""Offline tests for retrieval, citation mapping and answer handling."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from financial_research_ai.ask import ask, render_answer
from financial_research_ai.search import Hit


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.hits = [
            Hit(.8, "a", "annual.pdf", 6, "Operating income fell."),
            Hit(.7, "b", "annual.pdf", 6, "Expenses increased."),
            Hit(.6, "c", "prior.pdf", 3, "Prior year results."),
        ]

    def test_partial_answer_deduplicates_pages(self):
        data = {"statements": [{"text": "Summary", "ids": [1, 2, 3]}], "incomplete": True}
        rendered = render_answer(data, self.hits)
        self.assertEqual(rendered.count("[annual.pdf, PDF p. 6]"), 1)
        self.assertIn("[prior.pdf, PDF p. 3]", rendered)
        self.assertIn("partially", rendered)

    def test_no_evidence(self):
        result = render_answer({"statements": [], "incomplete": True}, self.hits)
        self.assertIn("not contain enough evidence", result)

    def test_invalid_references(self):
        for ids in ([], [0], [-1], [1, 4], [True]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                render_answer({"statements": [{"text": "Claim", "ids": ids}]}, self.hits)

    @patch("financial_research_ai.rerank.search")
    def test_grounded_request(self, retrieve):
        retrieve.return_value = (self.hits[:1], 12)
        client = Mock()
        response = client.responses.create.return_value
        response.model = "gpt-6.1-terra"
        response.status = "completed"
        response.usage = None
        response.output_text = json.dumps({
            "statements": [{"text": "Income fell.", "ids": [1]}], "incomplete": False
        })
        with redirect_stdout(io.StringIO()) as output:
            ask(client, Path("demo.db"), "What changed?", 1)
        retrieve.assert_called_once_with(client, Path("demo.db"), "What changed?", 1, "vector")
        args = client.responses.create.call_args.kwargs
        self.assertFalse(args["store"])
        self.assertEqual(args["model"], "gpt-6.1-terra")
        self.assertEqual(len(json.loads(args["input"])["passages"]), 1)
        self.assertIn("Income fell. [annual.pdf, PDF p. 6]", output.getvalue())
        response.status = "incomplete"
        with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
            ask(client, Path("demo.db"), "What changed?", 1)
