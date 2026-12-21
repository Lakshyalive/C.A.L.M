import json
from pathlib import Path
import unittest

from scripts.prompt_builder import route

CASES = json.loads(Path(__file__).with_name("safety_cases.json").read_text(encoding="utf-8"))


class SyntheticRouting(unittest.TestCase):
    def test_missed_cases(self):
        missed = [text for text in CASES["safety"] if route(text) != "safety"]
        self.assertEqual(missed, [])

    def test_false_positives(self):
        flagged = [text for text in CASES["chat"] if route(text) == "safety"]
        self.assertEqual(flagged, [])
