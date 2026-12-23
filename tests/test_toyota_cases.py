"""Offline checks for the public Toyota evaluation set."""

import json
import unittest
from pathlib import Path


class ToyotaCasesTests(unittest.TestCase):
    def test_questions_and_evidence(self):
        path = Path(__file__).resolve().parents[1] / "eval" / "toyota.json"
        cases = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 15)
        self.assertEqual(len({c["question"].strip().casefold() for c in cases}), len(cases))
        self.assertGreaterEqual(sum(not c["relevant"] for c in cases), 3)
        sources = set()
        for case in cases:
            with self.subTest(question=case["question"]):
                self.assertTrue(case["question"].strip())
                keys = case["relevant"]
                self.assertEqual(len(keys), len(set(keys)))
                if not keys:
                    self.assertIsNone(case["reference"])
                    continue
                self.assertTrue(case["reference"].strip())
                for key in keys:
                    self.assertRegex(key, r"^toyota_202[56]_4q_summary_en\.pdf:p[1-9]\d*:c[1-9]\d*$")
                sources.add(len({key.split(":")[0] for key in keys}))
        self.assertIn(2, sources)
