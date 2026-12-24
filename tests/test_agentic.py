"""Offline tests for the introductory LangGraph workflow."""

import unittest
from decimal import Decimal
from importlib.util import find_spec


@unittest.skipUnless(find_spec("langgraph"), "Requires the langchain extra")
class MarginGraphTests(unittest.TestCase):
    def setUp(self):
        from financial_research_ai.agentic.graph import build_graph
        from langsmith import tracing_context

        self.enterContext(tracing_context(enabled=False))
        self.graph = build_graph()

    def test_state_transition(self):
        inputs = {"revenue": Decimal("120"), "operating_income": Decimal("21")}
        states = list(self.graph.stream(inputs, stream_mode="values"))
        self.assertEqual(states, [inputs, {**inputs, "margin_pct": Decimal("17.5")}])
        self.assertNotIn("margin_pct", inputs)

    def test_loss(self):
        result = self.graph.invoke({"revenue": Decimal("100"), "operating_income": Decimal("-5")})
        self.assertEqual(result["margin_pct"], Decimal("-5"))

    def test_invalid_amounts(self):
        for revenue, income in [("0", "10"), ("-1", "5"), ("NaN", "1"), ("5", "Infinity")]:
            with self.subTest(revenue=revenue, income=income), self.assertRaises(ValueError):
                self.graph.invoke({"revenue": Decimal(revenue), "operating_income": Decimal(income)})


@unittest.skipUnless(find_spec("langgraph"), "Requires the langchain extra")
class ResearchGraphTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import Mock
        from langchain_core.documents import Document
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        from langsmith import tracing_context
        from financial_research_ai.agentic.research import build_research_graph

        self.enterContext(tracing_context(enabled=False))
        self.store, self.embeddings = Mock(), Mock()
        doc = Document(id="abc", page_content="Income fell", metadata={"source": "a.pdf", "page": 6})
        self.store.similarity_search_by_vector_with_relevance_scores.return_value = [(doc, .2)]
        self.calls = 0
        self.checks = 0
        self.queries = []
        self.next_query = "earlier year"
        self.second_verdict = None
        self.verdict = '{"decision":"sufficient","ids":[1]}'

        self.reply = '{"statements":[{"text":"Income fell","ids":[1]}],"incomplete":false}'

        def respond(prompt, **kwargs):
            if kwargs["text"]["format"]["name"] == "query_rewrite":
                import json
                self.queries.append(json.loads(prompt.to_messages()[-1].content))
                return AIMessage(content=json.dumps({"query": self.next_query}))
            if kwargs["text"]["format"]["name"] == "evidence_check":
                self.checks += 1
                self.assertIn("Income fell", prompt.to_messages()[-1].content)
                if self.checks > 1 and self.second_verdict:
                    return AIMessage(content=self.second_verdict)
                return AIMessage(content=self.verdict)
            self.calls += 1
            self.assertIn("Income fell", prompt.to_messages()[-1].content)
            return AIMessage(content=self.reply)

        self.make_graph = lambda retries, tools=False: build_research_graph(
            self.store, self.embeddings, RunnableLambda(respond), 1, max_retries=retries, use_tools=tools)
        self.graph = self.make_graph(0)

    def run_with_tools(self, *queries, retries=1):
        from unittest.mock import patch
        from langchain_core.messages import AIMessage

        plans = []
        for i, query in enumerate(queries):
            calls = [] if query is None else [
                {"name": "search_reports", "args": {"query": query}, "id": f"call_{i}"}
            ]
            plans.append(AIMessage(content="", tool_calls=calls))
        with patch("financial_research_ai.agentic.research.bind_report_tool") as bind:
            bind.return_value.invoke.side_effect = plans
            return self.make_graph(retries, True).invoke({"question": "Change?"})

    def ratio_request(self, question, numerator, denominator):
        from unittest.mock import patch
        from langchain_core.messages import AIMessage
        call = {"name": "calculate_ratio", "id": "ratio_1",
                "args": {"numerator": numerator, "denominator": denominator}}
        with patch("financial_research_ai.agentic.research.bind_report_tool") as bind:
            bind.return_value.invoke.return_value = AIMessage(content="", tool_calls=[call])
            result = self.make_graph(1, True).invoke({"question": question})
            self.assertTrue(bind.call_args.kwargs["allow_ratio"])
            return result

    def margin_loop(self, *, income="21", revenue="120", reverse=False, split=False):
        import json
        from unittest.mock import Mock
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        from financial_research_ai.agentic.research import build_research_graph
        from financial_research_ai.search import Hit

        def request(name, **args):
            return AIMessage(content="", tool_calls=[{"name": name, "id": name, "args": args}])

        def check(prompt, **kwargs):
            self.assertEqual(kwargs["text"]["format"]["name"], "evidence_check")
            return AIMessage(content=json.dumps({
                "decision": "calculate_margin", "ids": [1, 2] if split else [1],
                "income": income, "revenue": revenue,
            }))

        chat = RunnableLambda(check)
        chat.bind_tools = Mock()
        chat.bind_tools.return_value.invoke.side_effect = [
            request("search_reports", query="operating income and revenues"),
            request("calculate_ratio", numerator=revenue if reverse else income,
                    denominator=income if reverse else revenue),
        ]
        hits = [Hit(1, "a", "annual.pdf", 2, "Operating income 21")]
        if split:
            hits.append(Hit(1, "b", "annual.pdf", 4, "Revenue 120"))
        else:
            hits[0] = Hit(1, "a", "annual.pdf", 2, "Operating income 21 Revenue 120")
        graph = build_research_graph(None, None, chat, use_tools=True, max_retries=0,
                                     retrieve=RunnableLambda(lambda q: {"hits": hits}))
        return graph.invoke({"question": "Calculate operating margin"})

    def test_margin_loop_keeps_search_and_calculation(self):
        state = self.margin_loop()
        self.assertEqual([m.name for m in state["messages"][1::2]], ["search_reports", "calculate_ratio"])
        self.assertEqual(len(state["searches"]), 1)
        self.assertIn("17.50%) [annual.pdf, PDF p. 2]", state["answer"])
        self.assertNotIn("response", state)

    def test_margin_cites_both_pages(self):
        state = self.margin_loop(split=True)
        self.assertIn("17.50%) [annual.pdf, PDF p. 2] [annual.pdf, PDF p. 4]", state["answer"])

    def test_margin_rejects_reversed_calculator_inputs(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.margin_loop(reverse=True)

    def test_margin_stops_on_unsupported_numbers(self):
        for revenue in ("12", "0", "NaN"):
            with self.subTest(revenue=revenue):
                state = self.margin_loop(revenue=revenue)
                self.assertIn("Insufficient evidence", state["answer"])
                self.assertEqual(len(state["messages"]), 2)

    def test_ratio_without_search_or_generation(self):
        state = self.ratio_request("Margin on income 21 and revenue 120?", "21", "120")
        self.assertEqual(state["answer"], "21 / 120 = 0.175x (17.50%)")
        self.assertEqual(state["messages"][-1].tool_call_id, "ratio_1")
        self.assertEqual(state["searches"], [])
        self.embeddings.embed_query.assert_not_called()
        self.assertEqual((self.checks, self.calls), (0, 0))

    def test_ratio_loss(self):
        state = self.ratio_request("Divide -21.5 by 1,000.", "-21.5", "1000")
        self.assertIn("-2.15%", state["answer"])

    def test_ratio_rejects_missing_operands_and_zero(self):
        for question, denominator in [("21 / 0", "0"), ("21 / 120", "12"), ("21 / 120", "NaN")]:
            with self.subTest(question=question), self.assertRaises(ValueError):
                self.ratio_request(question, "21", denominator)

    def test_planner_has_two_tools_and_auto_choice(self):
        from unittest.mock import Mock
        from financial_research_ai.agentic.tools import bind_report_tool
        chat = Mock()
        bind_report_tool(chat, allow_ratio=True)
        args, options = chat.bind_tools.call_args
        self.assertEqual([tool.name for tool in args[0]], ["search_reports", "calculate_ratio"])
        self.assertEqual(options, {"tool_choice": "auto", "parallel_tool_calls": False})

    def test_toolnode_pairs_results_and_retries_once(self):
        self.second_verdict = self.verdict
        self.verdict = '{"decision":"missing_period","ids":[1]}'
        state = self.run_with_tools("income", "prior income")
        self.assertEqual(state["searches"], ["income", "prior income"])
        self.assertEqual([m.tool_call_id for m in state["messages"][1::2]], ["call_0", "call_1"])
        self.assertEqual(self.embeddings.embed_query.call_count, 2)
        self.assertEqual(len(state["hits"]), 1)
        self.assertIn("Income fell [a.pdf, PDF p. 6]", state["answer"])
        self.assertEqual(self.calls, 1)

    def test_toolnode_no_request(self):
        state = self.run_with_tools(None)
        self.assertEqual(state["searches"], [])
        self.assertIn("No search", state["answer"])
        self.embeddings.embed_query.assert_not_called()
        self.assertEqual(self.calls, 0)

    def test_toolnode_repeat_stops_before_second_search(self):
        self.verdict = '{"decision":"partial","ids":[1]}'
        state = self.run_with_tools("sales volume", "SALES   volume")
        self.assertIn("repeated", state["answer"])
        self.assertEqual(self.embeddings.embed_query.call_count, 1)
        self.assertEqual(self.calls, 0)

    def test_toolnode_retry_limit(self):
        self.verdict = '{"decision":"partial","ids":[1]}'
        state = self.run_with_tools("income", retries=0)
        self.assertEqual(state["searches"], ["income"])
        self.assertIn("Insufficient", state["answer"])

    def test_toolnode_invalid_request(self):
        with self.assertRaisesRegex(ValueError, "Invalid search arguments"):
            self.run_with_tools(" ")
        self.embeddings.embed_query.assert_not_called()

    def test_trace_runs_once_in_order(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from financial_research_ai.agentic.research import run_graph

        with redirect_stdout(StringIO()) as out:
            state = run_graph(self.graph, "Change?", True)
        events = [line.split(" |")[0] for line in out.getvalue().splitlines() if not line.startswith(" ")]
        self.assertEqual(events, ["START", "retrieve_documents", "check_evidence", "generate_answer", "validate_citations", "END"])
        self.assertEqual(state["question"], "Change?")
        self.assertIn("Income fell [a.pdf, PDF p. 6]", state["answer"])
        self.assertNotIn("Income fell", out.getvalue())
        self.embeddings.embed_query.assert_called_once_with("Change?")
        self.assertEqual(self.checks, 1)
        self.assertEqual(self.calls, 1)

    def test_reject_bad_id(self):
        self.reply = self.reply.replace("[1]", "[2]")
        with self.assertRaisesRegex(ValueError, "invalid citation"):
            self.graph.invoke({"question": "Change?"})

    def test_no_hits_skips_generation(self):
        self.store.similarity_search_by_vector_with_relevance_scores.return_value = []
        state = self.graph.invoke({"question": "Change?"})
        self.assertEqual(state["decision"], "empty")
        self.assertIn("No matching passages", state["answer"])
        self.assertEqual(self.checks, 0)
        self.assertEqual(self.calls, 0)

    def test_generator_can_still_abstain(self):
        self.reply = '{"statements":[],"incomplete":true}'
        state = self.graph.invoke({"question": "Change?"})
        self.assertIn("not contain enough evidence", state["answer"])

    def test_partial_evidence_skips_generation_and_citations(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from financial_research_ai.agentic.research import run_graph

        self.verdict = '{"decision":"missing_period","ids":[1]}'
        with redirect_stdout(StringIO()) as out:
            state = run_graph(self.graph, "Compare both years", trace=True)
        self.assertIn("missing_period", out.getvalue())
        self.assertIn("insufficient_evidence", out.getvalue())
        self.assertNotIn("validate_citations", out.getvalue())
        self.assertNotIn("response", state)
        self.assertEqual((self.checks, self.calls), (1, 0))
        self.assertIn("period", state["answer"])

    def test_invalid_evidence_is_never_passed_to_generation(self):
        for reply in ('bad json', '{"decision":"sufficient","ids":[]}',
                      '{"decision":"sufficient","ids":[2]}',
                      '{"decision":"sufficient","ids":[true]}',
                      '{"decision":"sufficient","ids":[1,1]}',
                      '{"decision":"unknown","ids":[1]}'):
            with self.subTest(reply=reply), self.assertRaisesRegex(ValueError, "evidence check"):
                self.verdict = reply
                self.graph.invoke({"question": "Change?"})
        self.assertEqual(self.calls, 0)

    def test_retry_merges_hits_and_preserves_question(self):
        from langchain_core.documents import Document
        from financial_research_ai.agentic.research import build_research_graph
        self.verdict = '{"decision":"missing_period","ids":[1]}'
        self.second_verdict = '{"decision":"sufficient","ids":[1,2]}'
        self.reply = '{"statements":[{"text":"Income fell","ids":[1,2]}],"incomplete":false}'
        search = self.store.similarity_search_by_vector_with_relevance_scores
        first = search.return_value
        extra = Document(id="older", page_content="Prior income", metadata={"source":"b.pdf", "page":9})
        search.side_effect = [first, first + [(extra, .1)]]
        result = self.make_graph(1).invoke({"question": "Compare years"})
        self.assertEqual(result["question"], "Compare years")
        self.assertEqual(result["searches"], ["Compare years", "earlier year"])
        self.assertEqual(self.queries[0]["gap"], "missing_period")
        self.assertEqual([h.chunk_id for h in result["hits"]], ["abc", "older"])
        self.assertIn("[a.pdf, PDF p. 6] [b.pdf, PDF p. 9]", result["answer"])
        self.assertEqual((self.checks, self.calls), (2, 1))

    def test_retry_exhaustion(self):
        self.verdict = '{"decision":"partial","ids":[1]}'
        result = self.make_graph(1).invoke({"question": "Compare years"})
        self.assertEqual(len(result["searches"]), 2)
        self.assertEqual(len(result["hits"]), 1)
        self.assertEqual(len(result["checks"]), 2)
        self.assertEqual(len(result["rewrites"]), 1)
        self.assertEqual(self.calls, 0)
        self.assertIn("Insufficient evidence", result["answer"])

    def test_repeated_query_stops_before_search(self):
        self.next_query = "  COMPARE    years "
        self.verdict = '{"decision":"partial","ids":[1]}'
        state = self.make_graph(3).invoke({"question": "Compare years"})
        self.assertTrue(state["repeated"])
        self.assertEqual(self.embeddings.embed_query.call_count, 1)
        self.assertEqual(self.calls, 0)

    def test_empty_search_can_recover(self):
        search = self.store.similarity_search_by_vector_with_relevance_scores
        search.side_effect = [[], search.return_value]
        state = self.make_graph(1).invoke({"question": "Change?"})
        self.assertEqual(self.queries[0]["gap"], "empty")
        self.assertEqual((self.checks, self.calls), (1, 1))
        self.assertIn("Income fell", state["answer"])

    def test_sufficient_evidence_needs_no_rewrite(self):
        self.make_graph(3).invoke({"question": "Change?"})
        self.assertEqual(self.queries, [])
        self.assertEqual(self.embeddings.embed_query.call_count, 1)

    def test_invalid_rewrite_and_budget(self):
        with self.assertRaises(ValueError):
            self.make_graph(4)
        self.verdict = '{"decision":"partial","ids":[]}'
        self.next_query = " "
        with self.assertRaisesRegex(ValueError, "Invalid query"):
            self.make_graph(1).invoke({"question": "Change?"})
        self.assertEqual(self.embeddings.embed_query.call_count, 1)

    def test_controlled_graph_keeps_retry_and_calculation_distinct(self):
        graph = self.make_graph(1, True).get_graph()
        routes = {e.data: e.target for e in graph.edges if e.source == "check_evidence"}
        self.assertEqual(routes["retry"], "request_tool")
        self.assertEqual(routes["calculate"], "request_margin")

    def test_offline_diagram_matches_compiled_workflow(self):
        from financial_research_ai.agentic.visualize import workflow_mermaid

        diagram = workflow_mermaid()
        self.assertEqual(diagram, self.make_graph(1).get_graph().draw_mermaid())
        for branch in ("sufficient", "retry", "stop", "repeat", "fresh"):
            self.assertIn(branch, diagram)
        self.assertEqual(self.calls, 0)

    def test_retry_path_is_ordered_and_private(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from financial_research_ai.agentic.research import run_graph

        self.verdict = '{"decision":"partial","ids":[1]}'
        self.second_verdict = '{"decision":"sufficient","ids":[1]}'
        with TemporaryDirectory() as folder:
            output = Path(folder) / "result.md"
            state = run_graph(self.make_graph(1), "Private question", path_output=output)
            text = output.read_text()
            self.assertIn("```mermaid", text)
            self.assertEqual(text.count("retrieve_documents"), 2)
            self.assertLess(text.index("retry"), text.index("fresh"))
            self.assertLess(text.index("fresh"), text.index("sufficient"))
            self.assertIn("Income fell", state["answer"])
            for value in ("Private question", "earlier year", "Income fell", "a.pdf"):
                self.assertNotIn(value, text)
            with self.assertRaises(ValueError):
                run_graph(self.graph, "Another question", path_output=output)
            self.assertEqual(output.read_text(), text)
            self.assertEqual((self.checks, self.calls), (2, 1))

    def test_stop_paths(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from financial_research_ai.agentic.research import run_graph

        self.verdict = '{"decision":"partial","ids":[1]}'
        with TemporaryDirectory() as folder:
            for label, query in [("repeat", "Change?"), ("stop", "earlier year")]:
                self.next_query = query
                path = Path(folder) / (label + ".mmd")
                run_graph(self.make_graph(1), "Change?", path_output=path)
                text = path.read_text()
                self.assertTrue(text.startswith("flowchart TD"))
                self.assertIn(f"-. {label} .->", text)
                self.assertIn("insufficient_evidence", text)
                self.assertNotIn("generate_answer", text)
        self.assertEqual(self.calls, 0)
