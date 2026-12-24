"""Exercise ToolNode and conversation history without a live provider."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from importlib.util import find_spec
from unittest.mock import Mock

if not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the langchain extra")

from langchain_core.messages import AIMessage, ToolMessage
from langsmith import tracing_context

from financial_research_ai.agentic.autonomous import build_agent_graph
from financial_research_ai.agentic.research import run_graph
from financial_research_ai.search import Hit


def search(query, key="s"):
    return AIMessage(content="", tool_calls=[
        {"name": "search_reports", "id": key, "args": {"query": query}}])


def ratio(top="21", bottom="120", key="c"):
    return AIMessage(content="", tool_calls=[
        {"name": "calculate_ratio", "id": key, "args": {"numerator": top, "denominator": bottom}}])


def finish(ids=None, calculation=None):
    statements = [] if ids is None else [{"text": "Margin", "ids": ids, "calculation": calculation}]
    return AIMessage(content=json.dumps({"statements": statements, "incomplete": not statements}))


class AutonomousTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.chat, self.retrieve = Mock(), Mock()
        income = Hit(1, "a", "report.pdf", 2, "Operating income 21")
        revenue = Hit(1, "b", "report.pdf", 7, "Sales revenue 120")
        self.retrieve.invoke.side_effect = [{"hits": [income]}, {"hits": [revenue, income]}]
        self.model = self.chat.bind_tools.return_value
        self.chat.bind.return_value.invoke.return_value = AIMessage(content='{"verdicts":["supported"]}')

    def execute(self, *turns, question="Calculate the margin", retries=1):
        self.model.invoke.side_effect = turns
        graph = build_agent_graph(self.chat, self.retrieve, retries)
        with redirect_stdout(StringIO()) as output:
            state = run_graph(graph, question, trace=True)
        self.trace = output.getvalue()
        return state

    def test_search_again_then_calculate_then_finish(self):
        state = self.execute(search("income"), search("sales", "s2"), ratio(), finish([1, 2], 1))
        self.assertIn("17.50%) [report.pdf, PDF p. 2] [report.pdf, PDF p. 7]", state["answer"])
        self.assertEqual(self.trace.count("Search 2 |"), 1)
        self.assertEqual(len(state["hits"]), 2)
        for binding in self.chat.bind_tools.call_args_list:
            self.assertEqual(binding.kwargs["tool_choice"], "auto")
            self.assertEqual([t.name for t in binding.args[0]], ["search_reports", "calculate_ratio"])
        history = self.model.invoke.call_args.args[0][2:]
        results = [m for m in history if isinstance(m, ToolMessage)]
        self.assertEqual([m.tool_call_id for m in results], ["s", "s2", "c"])
        self.assertEqual([p["id"] for p in json.loads(results[1].content)], [2, 1])
        self.assertIn("17.50%", results[2].content)

    def test_compact_history_keeps_low_ranked_inputs_and_original_state(self):
        from financial_research_ai.agentic.context import model_history
        filler = "Other disclosures. " * 80
        hits = [Hit(1, str(i), "annual.pdf", i, filler) for i in range(1, 6)]
        hits[3] = Hit(1, "4", "annual.pdf", 4, filler + "Income 21" + " " + filler)
        hits[4] = Hit(1, "5", "annual.pdf", 5, filler + "Revenue 120")
        self.retrieve.invoke.side_effect = [{"hits": hits}]
        state = self.execute(search("margin"), ratio(), finish([4, 5], 1))
        first = self.model.invoke.call_args_list[1].args[0][-1]
        later = self.model.invoke.call_args_list[2].args[0][3]
        self.assertEqual(len(json.loads(first.content)), 5)
        self.assertEqual(first.content, state["messages"][1].content)
        self.assertEqual(first.tool_call_id, later.tool_call_id)
        self.assertEqual([p["id"] for p in json.loads(later.content)], [1, 2, 4, 5])
        self.assertIn("Income 21", later.content)
        self.assertIn("Revenue 120", later.content)
        self.assertLess(state["context_stats"][-1]["sent"], state["context_stats"][-1]["original"])
        self.assertIn("17.50%", state["answer"])
        history, stats = model_history(state, full_context=True)
        self.assertEqual(history[1].content, first.content)
        self.assertEqual(stats["sent"], stats["original"])

    def test_amount_matching_preserves_signs_and_grouped_decimals(self):
        from decimal import Decimal
        from financial_research_ai.agentic.context import excerpt
        text = "12,345.67 " + ("other " * 100) + "loss -2,345.67"
        snippet, matched = excerpt(text, {Decimal("-2345.67")}, set())
        self.assertTrue(matched)
        self.assertIn("-2,345.67", snippet)
        self.assertEqual(snippet, text)
        _, matched = excerpt(text, {Decimal("2345.67")}, set())
        self.assertFalse(matched)

    def test_calculator_first_without_index(self):
        state = self.execute(ratio(), finish([], 1), question="21 / 120")
        self.assertIn("17.50%", state["answer"])
        self.retrieve.invoke.assert_not_called()

    def test_no_tool(self):
        self.assertIn("Insufficient evidence", self.execute(finish())["answer"])
        self.retrieve.invoke.assert_not_called()

    def test_search_only(self):
        state = self.execute(search("income"), finish([1]))
        self.assertIn("PDF p. 2", state["answer"])

    def test_repeated_query(self):
        state = self.execute(search("income"), search(" INCOME ", "s2"))
        self.assertIn("Repeated", state["answer"])
        self.assertEqual(self.retrieve.invoke.call_count, 1)

    def test_search_limit(self):
        state = self.execute(search("income"), search("sales", "s2"), retries=0)
        self.assertIn("Search limit", state["answer"])
        self.assertEqual(self.retrieve.invoke.call_count, 1)

    def test_action_limit(self):
        turns = [ratio(str(i), "120", str(i)) for i in range(1, 7)]
        state = self.execute(*turns, question="1 2 3 4 5 6 120")
        self.assertIn("Tool call limit", state["answer"])
        self.assertEqual(len(state["calculations"]), 5)

    def test_unknown_operands(self):
        with self.assertRaises(ValueError):
            self.execute(search("income"), ratio())

    def test_bad_citation_or_nonexistent_calculation(self):
        for msg in (finish([3]), finish([1], 1)):
            self.setUpMocksForSearch()
            with self.assertRaisesRegex(ValueError, "withheld"):
                self.execute(search("income"), msg)

    def setUpMocksForSearch(self):
        self.retrieve.invoke.side_effect = [{"hits": [Hit(1, "a", "report.pdf", 2, "Income 21")]}]

    def test_both_inputs_must_be_cited(self):
        with self.assertRaisesRegex(ValueError, "withheld"):
            self.execute(search("income"), search("sales", "s2"), ratio(), finish([1], 1))
