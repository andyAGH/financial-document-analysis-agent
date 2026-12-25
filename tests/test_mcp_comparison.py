"""Run the same financial workflows locally and over a real MCP session."""

import unittest
from importlib.util import find_spec

if not find_spec("mcp") or not find_spec("langgraph"):
    raise unittest.SkipTest("Requires the LangChain extra")

from financial_research_ai.agentic.compare_mcp import compare, failed


class ComparisonTests(unittest.TestCase):
    def test_backend_parity(self):
        report = compare()
        self.assertEqual(report["differences"], [])
        for name in ("local", "mcp"):
            self.assertEqual(len(report[name]), 18)
            for row in report[name]:
                with self.subTest(backend=name, case=row["id"]):
                    self.assertTrue(all(row["checks"].values()), row)
        self.assertFalse(failed(report))
        # Identical behaviour is insufficient if both backends violate the rubric.
        for name in ("local", "mcp"):
            report[name][0]["checks"]["citations"] = False
        self.assertTrue(failed(report))
