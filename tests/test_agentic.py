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

        self.make_graph = lambda retries: build_research_graph(
            self.store, self.embeddings, RunnableLambda(respond), 1, max_retries=retries)
        self.graph = self.make_graph(0)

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
