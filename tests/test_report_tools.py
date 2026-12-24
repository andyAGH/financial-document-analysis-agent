"""Offline checks for the report-search tool contract."""

import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock


@unittest.skipUnless(find_spec("langgraph"), "Requires the langchain extra")
class ReportToolTests(unittest.TestCase):
    def setUp(self):
        from langsmith import tracing_context
        from financial_research_ai.agentic.tools import build_search_tool
        from financial_research_ai.search import Hit

        self.enterContext(tracing_context(enabled=False))
        self.retrieve = Mock()
        self.retrieve.invoke.return_value = {"hits": [Hit(.5, "private-id", "sample.pdf", 6, "Revenue")]}
        self.tool = build_search_tool(self.retrieve)

    def test_schema(self):
        from langchain_core.utils.function_calling import convert_to_openai_tool

        definition = convert_to_openai_tool(self.tool)["function"]
        self.assertEqual(definition["name"], "search_reports")
        self.assertEqual(list(definition["parameters"]["properties"]), ["query"])
        self.assertEqual(definition["parameters"]["required"], ["query"])
        self.retrieve.invoke.assert_not_called()

    def test_search_and_citations(self):
        result = self.tool.invoke({"query": " revenue "})
        self.retrieve.invoke.assert_called_once_with("revenue")
        self.assertEqual(json.loads(result), [
            {"id": 1, "source": "sample.pdf", "page": 6, "text": "Revenue"}])

    def test_artifact_preserves_original_hit(self):
        message = self.tool.invoke({"name": "search_reports", "args": {"query": "revenue"},
                                    "type": "tool_call", "id": "call_1"})
        self.assertEqual(message.tool_call_id, "call_1")
        self.assertEqual(message.artifact["hits"][0].chunk_id, "private-id")
        self.assertNotIn("private-id", message.content)

    def test_invalid_arguments(self):
        from pydantic import ValidationError

        for args in [{}, {"query": "   "}, {"query": 12}, {"query": "x" * 501},
                     {"query": "valid", "directory": "another-index"}]:
            with self.subTest(args=args), self.assertRaises(ValidationError):
                self.tool.invoke(args)
        self.retrieve.invoke.assert_not_called()

    def test_empty_search(self):
        self.retrieve.invoke.return_value = {"hits": []}
        self.assertEqual(json.loads(self.tool.invoke({"query": "absent"})), [])

    def test_schema_sent_on_each_bound_request(self):
        import httpx
        from langchain_openai import ChatOpenAI
        from financial_research_ai.agentic.tools import bind_report_tool, request_plan, proposed_call

        bodies = []

        def endpoint(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "resp_test", "object": "response", "status": "completed",
                "model": "gpt-6.1-terra", "created_at": 1,
                "output": [{"type": "function_call", "id": "fc_test", "status": "completed",
                            "call_id": "call_test", "name": "search_reports",
                            "arguments": json.dumps({"query": "Toyota FY2026"})}],
            })

        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            chat = ChatOpenAI(model="gpt-6.1-terra", use_responses_api=True, store=False,
                              api_key="offline", base_url="https://example.invalid/v1",
                              http_client=client, max_retries=0)
            bound = bind_report_tool(chat)
            self.assertEqual(bodies, [])
            for question in ["Toyota FY2026 revenue?", "Toyota FY2026 income?"]:
                call = proposed_call(request_plan(bound, question))
                self.assertEqual(call["id"], "call_test")
                self.assertEqual(call["args"], {"query": "Toyota FY2026"})
                body = bodies[-1]
                self.assertIn(question, json.dumps(body["input"]))
                self.assertEqual(body["tool_choice"], "auto")
                self.assertFalse(body["parallel_tool_calls"])
                self.assertEqual(len(body["tools"]), 1)
                definition = body["tools"][0]
                self.assertEqual(definition["name"], "search_reports")
                self.assertEqual(definition["parameters"]["required"], ["query"])
            self.assertEqual(len(bodies), 2)
            self.assertEqual(bodies[0]["tools"], bodies[1]["tools"])

    def test_plan_can_decline_or_reject_unexpected_calls(self):
        from langchain_core.messages import AIMessage
        from financial_research_ai.agentic.tools import proposed_call, request_plan

        self.assertIsNone(proposed_call(AIMessage(content="Please specify the company.")))
        call = {"name": "search_reports", "args": {"query": "Toyota"}, "id": "call_test"}
        for calls in [[dict(call, name="other")], [dict(call, id=None)], [call, call],
                      [dict(call, args={"query": "Toyota", "directory": "other"})]]:
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                proposed_call(AIMessage(content="", tool_calls=calls))
        with self.assertRaises(ValueError):
            proposed_call(AIMessage(content="", response_metadata={"status": "incomplete"}))
        model = Mock()
        with self.assertRaises(ValueError):
            request_plan(model, "  ")
        model.invoke.assert_not_called()

    def test_automatic_search_round_trip(self):
        from unittest.mock import patch
        import httpx
        from langchain_openai import ChatOpenAI
        from financial_research_ai.agentic.tools import execute_turn

        requests = []

        def endpoint(request):
            requests.append(json.loads(request.content))
            if len(requests) == 1:
                output = {"type": "function_call", "id": "fc_1", "status": "completed",
                          "call_id": "call_1", "name": "search_reports",
                          "arguments": json.dumps({"query": "revenue"})}
            else:
                answer = {"statements": [{"text": "Revenue", "ids": [1]}], "incomplete": False}
                output = {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                          "content": [{"type": "output_text", "annotations": [], "text": json.dumps(answer)}]}
            return httpx.Response(200, json={"id": "resp_test", "object": "response",
                                            "status": "completed", "model": "gpt-6.1-terra",
                                            "created_at": 1, "output": [output]})

        with httpx.Client(transport=httpx.MockTransport(endpoint)) as client:
            chat = ChatOpenAI(model="gpt-6.1-terra", use_responses_api=True, store=False,
                              api_key="offline", base_url="https://example.invalid/v1",
                              http_client=client, max_retries=0)
            with patch("financial_research_ai.agentic.tools.local_search_tool", return_value=self.tool):
                answer, messages = execute_turn(chat, "What was revenue?")
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(messages), 2)
        self.retrieve.invoke.assert_called_once_with("revenue")
        self.assertIn("[sample.pdf, PDF p. 6]", answer)
        self.assertFalse(requests[1].get("tools"))
        call, result = requests[1]["input"][-2:]
        self.assertEqual(call["type"], "function_call")
        self.assertEqual(result["type"], "function_call_output")
        self.assertEqual(call["call_id"], result["call_id"])
        self.assertEqual(result["call_id"], "call_1")
        self.assertIn("sample.pdf", result["output"])
        self.assertNotIn("private-id", json.dumps(requests))

    def test_no_call_or_unexpected_tool_never_opens_index(self):
        from unittest.mock import patch
        from langchain_core.messages import AIMessage
        from financial_research_ai.agentic.tools import execute_turn

        chat = Mock()
        planner = chat.bind_tools.return_value
        with patch("financial_research_ai.agentic.tools.local_search_tool") as factory:
            planner.invoke.return_value = AIMessage(content="Clarify")
            answer, messages = execute_turn(chat, "Hello")
            self.assertIn("No search requested", answer)
            self.assertEqual(len(messages), 1)
            planner.invoke.return_value = AIMessage(content="", tool_calls=[
                {"id": "call_1", "name": "other", "args": {"query": "revenue"}}])
            with self.assertRaises(ValueError):
                execute_turn(chat, "revenue?")
            factory.assert_not_called()
        chat.bind.assert_not_called()

    def test_no_results_and_mismatched_call_id(self):
        from unittest.mock import patch
        from langchain_core.messages import AIMessage, ToolMessage
        from financial_research_ai.agentic.tools import execute_turn

        chat = Mock()
        chat.bind_tools.return_value.invoke.return_value = AIMessage(content="", tool_calls=[
            {"id": "call_1", "name": "search_reports", "args": {"query": "sales"}}])
        self.retrieve.invoke.return_value = {"hits": []}
        with patch("financial_research_ai.agentic.tools.local_search_tool") as factory:
            factory.return_value = self.tool
            answer, messages = execute_turn(chat, "Sales?")
            self.assertIn("No matching passages", answer)
            self.assertEqual(len(messages), 1)
            factory.return_value = Mock()
            factory.return_value.invoke.return_value = ToolMessage(content="[]", tool_call_id="wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected search response"):
                execute_turn(chat, "Sales?")
        chat.bind.assert_not_called()
