"""Keep published decisions and runnable plans synchronized with the protocol."""

import json
import unittest
from pathlib import Path

from videoedit.contracts import check_plan, check_review, expand

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Examples(unittest.TestCase):
    def test_plans(self):
        examples = ROOT / "examples"
        for path in (examples / "rounds").glob("*.json"):
            with self.subTest(path=path.name):
                task = read(examples / (path.stem[:-1] + ".json"))
                plan = check_plan(read(path), task)
                for br in plan["branches"]:
                    self.assertGreaterEqual(expand(br)["start"], 1)

    def test_blind_reviews(self):
        for path in (ROOT / "docs" / "reviews").glob("*.json"):
            with self.subTest(path=path.name):
                record = read(path)
                check_review(record["response"], record["candidates"])

    def test_matched_replays(self):
        folder = ROOT / "examples" / "rounds"
        two = read(folder / "turn2.json")["branches"][0]
        three = read(folder / "turn3.json")["branches"][0]
        for edit in two["edits"]:
            self.assertEqual(edit["step"], 2)
            edit["step"] = 3
        self.assertEqual(two, three)
        for name in ("rally2", "rally3"):
            control, treatment = sorted(
                read(folder / (name + ".json"))["branches"][:2],
                key=lambda b: len(b.get("edits", [])),
            )
            self.assertTrue(treatment["edits"])
            self.assertFalse(control.get("edits"))
            for key in ("start", "seed", "directives"):
                self.assertEqual(control.get(key), treatment.get(key))
