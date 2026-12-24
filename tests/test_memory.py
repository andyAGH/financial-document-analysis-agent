"""Thread isolation, persistence and the boundary between chat and tool state."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

if not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the langchain extra")

from langchain_core.messages import AIMessage
from langsmith import tracing_context

from financial_research_ai.agentic.autonomous import build_agent_graph
from financial_research_ai.agentic.memory import ask_thread, history
from financial_research_ai.search import Hit


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(tracing_context(enabled=False))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.db = self.root / ".checkpoints" / "conversations.sqlite3"
        self.chat, self.retrieve = Mock(), Mock()
        self.model = self.chat.bind_tools.return_value
        self.chat.bind.return_value.invoke.return_value = AIMessage(content='{"verdicts":["supported"]}')
        self.graph = build_agent_graph(self.chat, self.retrieve)

    def turn(self, question, thread="toyota", trace=False):
        return ask_thread(self.graph, question, thread, trace, database=self.db)

    def test_follow_up_resets_tools_and_citations(self):
        def replies(year):
            search = AIMessage(content="", tool_calls=[{
                "name": "search_reports", "args": {"query": "Toyota results"}, "id": "same-id"}])
            answer = AIMessage(content=json.dumps({"statements": [
                {"text": year, "ids": [1], "calculation": None}], "incomplete": False}))
            return [search, answer]

        self.model.invoke.side_effect = replies("FY2026") + replies("FY2025")
        self.retrieve.invoke.side_effect = [
            {"hits": [Hit(1, "a", "new.pdf", 7, "private chunk text")]},
            {"hits": [Hit(1, "b", "old.pdf", 2, "different year")]}]
        first = self.turn("Toyota revenue FY2026?")
        with redirect_stdout(StringIO()) as trace:
            second = self.turn("Previous year?", trace=True)
        self.assertIn("1 previous exchanges", trace.getvalue())
        prompt = self.model.invoke.call_args_list[2].args[0]
        self.assertEqual(prompt[1:], [("human", "Toyota revenue FY2026?"),
                                      ("ai", first["answer"]), ("human", "Previous year?")])
        self.assertEqual(len(second["actions"]), 1)
        self.assertNotIn("new.pdf", second["answer"])
        self.assertIn("old.pdf", second["answer"])
        self.assertNotIn(b"private chunk text", self.db.read_bytes())
        self.assertEqual(len(history("toyota", self.db)), 2)

    def test_window_and_thread_isolation(self):
        self.model.invoke.return_value = AIMessage(content='{"statements":[],"incomplete":true}')
        for n in range(5):
            self.turn(str(n))
        last = self.model.invoke.call_args.args[0]
        self.assertEqual([text for role, text in last if role == "human"], ["1","2","3","4"])
        self.turn("Different topic", "another")
        self.assertEqual(len(self.model.invoke.call_args.args[0]), 2)
        self.assertEqual(len(history("toyota", self.db)), 5)
        self.assertEqual(len(history("another", self.db)), 1)
        self.assertEqual(history("missing", self.db), [])

    def test_new_process_loads_previous_question(self):
        script = """
from unittest.mock import Mock
from langchain_core.messages import AIMessage
from financial_research_ai.agentic.autonomous import build_agent_graph
from financial_research_ai.agentic.memory import ask_thread
import sys
chat = Mock()
model = chat.bind_tools.return_value
model.invoke.return_value = AIMessage(content='{"statements":[],"incomplete":true}')
ask_thread(build_agent_graph(chat, Mock()), sys.argv[1], "demo")
print(model.invoke.call_args.args[0][1:])
"""
        def run(question):
            return subprocess.check_output([sys.executable, "-c", script, question], cwd=self.root, text=True)
        run("Toyota FY2026")
        self.assertIn("Toyota FY2026", run("Prior year?"))

    def test_invalid_thread_and_failed_turn(self):
        with self.assertRaises(ValueError):
            self.turn("Question", "../invalid")
        self.assertFalse(self.db.exists())
        self.model.invoke.side_effect = RuntimeError("simulated failure")
        with self.assertRaises(RuntimeError):
            self.turn("Failed question")
        self.assertEqual(history("toyota", self.db), [])
