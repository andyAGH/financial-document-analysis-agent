"""Smoke tests for the installed application."""

import subprocess
import sys
import unittest
from importlib.metadata import version


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> str:
        result = subprocess.run(
            [sys.executable, "-m", "financial_research_ai", *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()

    def test_default_command_shows_help(self):
        self.assertIn("--version", self.run_cli())

    def test_version_matches_package_metadata(self):
        expected = version("financial-research-ai")
        self.assertEqual(self.run_cli("--version"), f"financial-research-ai {expected}")
