"""Exercise real LangGraph interrupts with simulated model turns and CLI input."""

import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

if not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the langchain extra")

from langchain_core.messages import AIMessage
from langsmith import tracing_context
from financial_research_ai.agentic.autonomous import build_agent_graph
from financial_research_ai.agentic.memory import ask_thread, history
from financial_research_ai.agentic.research import run_graph
from financial_research_ai.search import Hit


def call(name, key, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": key, "args": args}])


def search(query):
    return call("search_reports", query, query=query)


def clarify():
    return call("ask_human", "c", question="Which fiscal year?")


def finish():
    return AIMessage(content=json.dumps({"statements": [
        {"text": "Revenue", "ids": [1], "calculation": None}], "incomplete": False}))


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.chat, self.retrieve = Mock(), Mock()
        self.model = self.chat.bind_tools.return_value
        self.chat.bind.return_value.invoke.return_value = AIMessage(content='{"verdicts":["supported"]}')
        self.retrieve.invoke.return_value = {"hits": [Hit(1, "a", "report.pdf", 3, "Revenue 120")]}
        self.graph = build_agent_graph(self.chat, self.retrieve, 0, human_review=True)
        self.prompt = self.enterContext(patch("builtins.input", return_value=""))

    def test_clarify_search_and_save(self):
        self.model.invoke.side_effect = [clarify(), search("FY2026"), finish()]
        self.prompt.return_value = "FY2026"
        db = self.root / "chat.sqlite3"
        result = ask_thread(self.graph, "Toyota revenue?", "demo", True, self.root / "path.md", db)
        self.assertIn("PDF p. 3", result["answer"])
        self.assertEqual(self.model.invoke.call_count, 3)
        reply = self.model.invoke.call_args_list[1].args[0][-1]
        self.assertEqual((reply.tool_call_id, reply.content), ("c", "FY2026"))
        self.assertIn("FY2026", history("demo", db)[0]["question"])
        self.assertNotIn(b"Revenue 120", db.read_bytes())
        self.assertIn("observe", (self.root / "path.md").read_text())

    def test_decline_never_executes_or_saves(self):
        self.model.invoke.side_effect = [search("one"), search("two")]
        db = self.root / "chat.sqlite3"
        result = ask_thread(self.graph, "Revenue?", "demo", database=db)
        self.assertIn("declined", result["answer"])
        self.assertEqual(history("demo", db), [])
        self.retrieve.invoke.assert_called_once_with("one")
        self.assertEqual(self.model.invoke.call_count, 2)

    def test_approve_one_search_only(self):
        self.prompt.return_value = "APPROVE"
        self.model.invoke.side_effect = [search("one"), search("two"), search("three")]
        result = run_graph(self.graph, "Revenue?", True, self.root / "path.md")
        self.assertEqual(result["searches"], ["one", "two"])
        self.assertIn("Search limit", result["answer"])
        self.prompt.assert_called_once()
        self.assertEqual(self.retrieve.invoke.call_count, 2)
        self.assertIn("approve_extension", (self.root / "path.md").read_text())

    def test_approval_after_reranking_preserves_costs_and_citations(self):
        from decimal import Decimal
        from financial_research_ai.rerank import Retrieval
        hit = Hit(1, "a", "report.pdf", 3, "Revenue 120")
        self.retrieve.invoke.return_value = {
            "hits": [hit], "ranking": Retrieval([hit], 0, rerank_cost=Decimal("0.01"))}
        self.prompt.return_value = "APPROVE"
        self.model.invoke.side_effect = [search("one"), search("two"), finish()]
        result = run_graph(self.graph, "Revenue?")
        self.assertEqual(result["rerank_costs"], [Decimal("0.01")] * 2)
        self.assertIn("PDF p. 3", result["answer"])

    def test_extra_action_after_five_calculations(self):
        self.prompt.return_value = "approve"
        self.model.invoke.side_effect = [
            call("calculate_ratio", str(i), numerator=str(i), denominator="120") for i in range(1, 7)
        ] + [AIMessage(content='{"statements":[],"incomplete":true}')]
        result = run_graph(self.graph, "1 2 3 4 5 6 120")
        self.assertEqual(len(result["calculations"]), 6)
        self.assertEqual(result["extended"], ["tool calls"])
        self.prompt.assert_called_once()

    def test_cancel_clarification(self):
        self.model.invoke.side_effect = [clarify()]
        self.prompt.side_effect = EOFError
        result = run_graph(self.graph, "Toyota revenue?")
        self.assertIn("cancelled", result["answer"])
        self.retrieve.invoke.assert_not_called()

    def test_normal_search_no_pause(self):
        self.model.invoke.side_effect = [search("one"), finish()]
        self.assertIn("PDF p. 3", run_graph(self.graph, "Revenue?")["answer"])
        self.prompt.assert_not_called()

    def test_repeated_call_cannot_be_approved(self):
        self.model.invoke.side_effect = [search("one"), call("search_reports", "b", query=" ONE ")]
        result = run_graph(self.graph, "Revenue?")
        self.assertIn("Repeated", result["answer"])
        self.prompt.assert_not_called()

    def test_clarification_text_cannot_grant_approval(self):
        self.model.invoke.side_effect = [clarify(), search("one"), search("two")]
        self.prompt.side_effect = ["APPROVE", "no"]
        result = run_graph(self.graph, "Revenue?")
        self.assertIn("declined", result["answer"])
        self.retrieve.invoke.assert_called_once_with("one")
