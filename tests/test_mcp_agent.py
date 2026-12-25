"""Exercise the CLI, graph, actual STDIO server and local approval with scripted GPT replies."""

import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout, redirect_stderr
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

if not find_spec("mcp") or not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the LangChain extra")

from langchain_core.messages import AIMessage
from financial_research_ai.agentic.__main__ import main
from financial_research_ai.agentic.mcp_adapter import financial_tools
from financial_research_ai.agentic.mcp_client import FinancialClient, stdio_client
if __package__:
    from .test_mcp_server import FIXTURE
else:
    from test_mcp_server import FIXTURE


def call(name, key, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": key, "args": args}])


class AgentMCPTests(unittest.TestCase):
    def test_cited_margin_with_approval(self):
        folder = self.enterContext(TemporaryDirectory())
        index = Path(folder) / "index"
        subprocess.run([sys.executable, "-c", FIXTURE, str(index)], check=True, timeout=60)
        chat = Mock()
        chat.bind_tools.return_value.invoke.side_effect = [
            call("ask_human", "h", question="Which fiscal year?"),
            call("search_reports", "s1", query="operating income"),
            call("search_reports", "s2", query="sales revenue"),
            call("calculate_ratio", "c", numerator="21", denominator="120"),
            AIMessage(content=json.dumps({"statements": [
                {"text": "Margin", "ids": [1, 2], "calculation": 1}], "incomplete": False})),
        ]
        chat.bind.return_value.invoke.return_value = AIMessage(content='{"verdicts":["supported"]}')
        calls = []
        original = FinancialClient.call

        async def record(client, name, args):
            calls.append((id(client), name))
            return await original(client, name, args)

        self.enterContext(patch.object(FinancialClient, "call", record))
        self.enterContext(patch("financial_research_ai.langchain_rag.models.chat_model", return_value=chat))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline", MCP_EMBEDDING_API_KEY=""))
        prompt = self.enterContext(patch("builtins.input", side_effect=["FY2026", "APPROVE"]))
        argv = ["agentic", "ask", "Calculate the operating margin", "--autonomous", "--mcp",
                "--directory", str(index), "--human-review", "--trace", "--top-k", "1", "--max-retries", "0"]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
            main()
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual(len({key for key, _ in calls}), 1)
        self.assertEqual([name for _, name in calls], ["search_reports", "search_reports", "calculate_ratio"])
        self.assertIn("17.50%) [example.pdf, PDF p. 2] [example.pdf, PDF p. 7]", out.getvalue())
        self.assertIn("using bm25", out.getvalue())
        self.assertIn("approve_extension", out.getvalue())

    def test_reject_wrong_backend_options(self):
        for args in (["--mcp"], ["--mcp", "--autonomous", "--mode", "vector"]):
            with patch.object(sys, "argv", ["agentic", "ask", "Margin?", *args]), redirect_stderr(StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_missing_contract(self):
        with self.assertRaisesRegex(ValueError, "incompatible"):
            financial_tools(Mock(tools={}), Mock())

    def test_local_default_is_unchanged(self):
        with patch("financial_research_ai.agentic.research.ask") as run, patch.dict(os.environ, OPENAI_API_KEY="offline", MCP_EMBEDDING_API_KEY=""):
            with patch.object(sys, "argv", ["agentic", "ask", "Margin?", "--autonomous"]):
                main()
        self.assertEqual(run.call_args.args[2], "vector")
        self.assertFalse(run.call_args.kwargs["mcp"])

    def test_hybrid_agent_through_stdio(self):
        folder = self.enterContext(TemporaryDirectory())
        index = Path(folder) / "index"
        subprocess.run([sys.executable, "-c", FIXTURE, str(index)], check=True, timeout=60)
        # Only the external embedding request is replaced in the server process.
        stub = """
from unittest.mock import patch
from financial_research_ai.agentic.mcp_server import main
with patch("financial_research_ai.agentic.tools.embedding_model") as model:
    model.return_value.embed_query.return_value = [1., 0.]
    main()
"""
        def launch(params):
            self.assertEqual(params.env, {"OPENAI_API_KEY": "offline"})
            self.assertNotIn("offline", params.args)
            self.assertEqual(params.args[-2:], ["--mode", "hybrid"])
            params.args[1:3] = ["-c", stub]
            return stdio_client(params)

        chat = Mock()
        chat.bind_tools.return_value.invoke.side_effect = [
            call("search_reports", "s", query="operating income"),
            AIMessage(content=json.dumps({"statements": [
                {"text": "Income 21", "ids": [1], "calculation": None}], "incomplete": False}))]
        chat.bind.return_value.invoke.return_value = AIMessage(content='{"verdicts":["supported"]}')
        self.enterContext(patch("financial_research_ai.agentic.mcp_client.stdio_client", launch))
        self.enterContext(patch("financial_research_ai.langchain_rag.models.chat_model", return_value=chat))
        self.enterContext(patch.dict(os.environ, OPENAI_API_KEY="offline", MCP_EMBEDDING_API_KEY=""))
        argv = ["agentic", "ask", "Operating income?", "--autonomous", "--mcp",
                "--directory", str(index), "--mode", "hybrid", "--trace"]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as out:
            main()
        self.assertIn("using hybrid", out.getvalue())
        self.assertIn("PDF p. 2", out.getvalue())
        self.assertRegex(out.getvalue(), r"[1-9]\d* embedding tokens")
