"""Exercise the real LangSmith run tree with network writes mocked."""

import os
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
from unittest.mock import Mock, patch

if not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the langchain extra")

from langchain_core.messages import AIMessage
from langsmith import Client

from financial_research_ai.agentic.observability import trace_run
from financial_research_ai.agentic.research import ask


@patch.dict(os.environ, LANGSMITH_API_KEY="offline", LANGSMITH_TRACING="false")
class TraceTests(unittest.TestCase):
    def setUp(self):
        self.log = self.enterContext(redirect_stderr(StringIO()))
        self.send = self.enterContext(patch.object(Client, "create_run"))

    def test_default_and_missing_key(self):
        with trace_run(False, "vector") as monitor:
            self.assertIsNone(monitor)
        os.environ.pop("LANGSMITH_API_KEY")
        with self.assertRaisesRegex(ValueError, "LANGSMITH_API_KEY"):
            ask("test", 5, "vector", None, False, langsmith=True)
        self.send.assert_not_called()

    @patch("financial_research_ai.agentic.research.openai_models")
    def test_one_execution_private_steps(self, models):
        chat = Mock()
        models.return_value = Mock(), chat
        model = chat.bind_tools.return_value
        model.invoke.side_effect = [
            AIMessage(content="", tool_calls=[{"name": "calculate_ratio", "id": "private-id",
                      "args": {"numerator": "21", "denominator": "120"}}]),
            AIMessage(content='{"statements": [{"text":"Margin","ids":[],"calculation":1}], "incomplete": false}')]
        from contextlib import redirect_stdout
        with redirect_stdout(StringIO()) as console:
            ask("21 / 120", 5, "vector", None, False, autonomous=True, langsmith=True)
        self.assertIn("17.50%", console.getvalue())
        self.assertEqual(model.invoke.call_count, 2)
        rows = [call.kwargs for call in self.send.call_args_list]
        root, *steps = rows
        self.assertEqual(root["name"], "financial.ask")
        self.assertEqual(root["outputs"]["steps"], len(steps))
        self.assertTrue(all(row["parent_run_id"] == root["id"] for row in steps))
        self.assertIn("calculate_ratio", str(rows))
        for text in ("21 / 120", "private-id", "17.50%", "numerator"):
            self.assertNotIn(text, str(rows))

    def test_failure_omits_private_data(self):
        with self.assertRaises(RuntimeError):
            with trace_run(True, "hybrid") as monitor:
                monitor.step("observe", {"hits": ["private-passage"], "query": "private-query"})
                raise RuntimeError("private-error")
        root, child = self.send.call_args_list
        self.assertEqual(root.kwargs["error"], "Agent execution failed")
        self.assertEqual(child.kwargs["outputs"], {"hits": 1})
        self.assertNotIn("private-", str(self.send.call_args_list))

    def test_export_failure_is_nonfatal(self):
        self.send.side_effect = RuntimeError("private-error")
        with trace_run(True, "vector"):
            pass
        self.assertIn("export failed", self.log.getvalue())
        self.assertNotIn("private-error", self.log.getvalue())

    def test_wrapped_http_error_is_safe(self):
        from langsmith.utils import LangSmithError
        from requests import HTTPError, Response

        response = Response()
        response.status_code = 403
        error = LangSmithError("private-sdk-message")
        error.__context__ = HTTPError("private-http-message", response=response)
        self.send.side_effect = error
        with trace_run(True, "vector"):
            pass
        self.assertIn("HTTP 403", self.log.getvalue())
        self.assertIn("LANGSMITH_ENDPOINT", self.log.getvalue())
        self.assertNotIn("private-", self.log.getvalue())

    def test_saved_windows_endpoint_and_explicit_override(self):
        import sys
        from financial_research_ai.agentic.observability import trace_endpoint

        if sys.platform != "win32":
            self.skipTest("Windows user environment")
        apac = "https://apac.api.smith.langchain.com"
        with patch.dict(os.environ, {}, clear=True), patch("winreg.QueryValueEx") as read:
            read.return_value = (apac, 1)
            self.assertEqual(trace_endpoint(), apac)
            read.return_value = ("https://unexpected.invalid", 1)
            self.assertIsNone(trace_endpoint())
            os.environ["LANGSMITH_ENDPOINT"] = "https://eu.api.smith.langchain.com"
            self.assertEqual(trace_endpoint(), os.environ["LANGSMITH_ENDPOINT"])
