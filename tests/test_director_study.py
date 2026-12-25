"""Counterfactual protocol checks using identifiers, never actual video scores."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from benchmarks.director.study import TASKS, design, evaluate, expected, main, prepare


def fixture(task):
    plan = design(task, 13)
    a, b = plan["reveal"]
    records, verdicts = {}, {}
    for key, (x, y) in plan["leaves"].items():
        labels = (
            ["shared"] * (a - 1)
            + [f"x{x}"] * (b - a)
            + [f"x{x}y{y}"] * (plan["blocks"] - b + 1)
        )
        hashes = [hashlib.sha256(s.encode()).hexdigest() for s in labels]
        records[key] = {
            "rgb_hashes": hashes,
            "locked_onset": [hashes[a - 1], hashes[b - 1]],
            "observed_cues": [x, y],
        }
        verdicts[key] = {
            "actions": list(expected(task, (x, y))),
            "pass": True,
            "preserved": True,
            "severe": False,
            "evidence": "fixture",
        }
    return plan, records, verdicts


class DirectorStudyTests(unittest.TestCase):
    def test_cli_separates_public_prompts_from_host_records(self):
        with redirect_stdout(io.StringIO()) as out:
            main(["list"])
        self.assertEqual(
            out.getvalue().splitlines(),
            [f"{key}\t{task['prompt']}" for key, task in TASKS.items()],
        )
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "run"
            with redirect_stdout(io.StringIO()):
                main(["prepare", "dispatch", str(dest), "--seed", "13"])
            with redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                main(["audit", str(dest)])
            self.assertIn("records.json", err.getvalue())
            self.assertIn("reviews.json", err.getvalue())
            plan, records, reviews = fixture(TASKS["dispatch"])
            for name, data in [("records", records), ("reviews", reviews)]:
                (dest / f"{name}.json").write_text(json.dumps(data), encoding="utf8")
            with redirect_stdout(io.StringIO()) as audit:
                main(["audit", str(dest)])
            self.assertEqual(
                json.loads(audit.getvalue()), evaluate(plan, records, reviews)
            )

    def test_schedules_are_counterbalanced_and_sample_continuous_conditions(self):
        for task in TASKS.values():
            schedules = [design(task, seed) for seed in range(100)]
            self.assertGreater(len({tuple(s["reveal"]) for s in schedules}), 1)
            for s in schedules:
                self.assertEqual(len(set(s["leaves"].values())), 4)
                first, second = s["reveal"]
                self.assertTrue(1 < first < second < 32)
                self.assertGreater(second - first, 6)
            for name, (lo, hi) in task["ranges"].items():
                values = [s["incident"][name] for s in schedules]
                self.assertTrue(lo <= min(values) < max(values) <= hi)

    def test_fixed_actions_cannot_pass_siblings(self):
        for task in TASKS.values():
            plan, records, verdicts = fixture(task)
            result = evaluate(plan, records, verdicts)
            self.assertTrue(result["all_four"])
            self.assertEqual(result["success_pairs_by_event"], [2, 2])
            for r in verdicts.values():
                r["actions"] = list(expected(task, (0, 0)))
            fixed = evaluate(plan, records, verdicts)
            self.assertEqual(fixed["accepted"], 2 if task["id"] == "dispatch" else 1)
            self.assertEqual(fixed["accepted"], fixed["fixed_action_max"])
            self.assertEqual(fixed["success_pairs_by_event"], [0, 0])

    def test_matching_recent_signal_alone_cannot_solve_dispatch(self):
        task = TASKS["dispatch"]
        plan, records, verdicts = fixture(task)
        for key, (_, y) in plan["leaves"].items():
            verdicts[key]["actions"] = [task["actions"][0][y]]
        result = evaluate(plan, records, verdicts)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["success_pairs_by_event"][0], 0)

    def test_changed_prefix_or_rewritten_cue_invalidates_the_fork(self):
        plan, records, verdicts = fixture(TASKS["channel"])
        row = next(iter(records.values()))
        row["rgb_hashes"][0] = "b" * 64
        with self.assertRaises(ValueError):
            evaluate(plan, records, verdicts)
        row["rgb_hashes"][0] = row["rgb_hashes"][1]
        row["locked_onset"][1] = "b" * 64
        with self.assertRaisesRegex(ValueError, "locked"):
            evaluate(plan, records, verdicts)

    def test_unknowns_and_visible_damage_do_not_disappear(self):
        plan, records, verdicts = fixture(TASKS["fabric"])
        a, b, c, d = records
        verdicts[a]["actions"][1] = "unknown"
        verdicts[b]["severe"] = True
        verdicts[c]["preserved"] = False
        scores = evaluate(plan, records, verdicts)
        self.assertEqual(scores["right_actions"], 3)
        self.assertEqual(scores["accepted"], 1)
        self.assertEqual(scores["severe"], 1)
        records[d]["observed_cues"][0] = "unknown"
        self.assertFalse(evaluate(plan, records, verdicts)["valid"])
        del records[d]
        with self.assertRaises(ValueError):
            evaluate(plan, records, verdicts)

    def test_prompt_has_no_runtime_assignment(self):
        task = TASKS["intercept"]
        with tempfile.TemporaryDirectory() as root:
            dest = Path(root) / "trial"
            prepare(dest, task, 12, 32)
            self.assertEqual((dest / "prompt.txt").read_text().strip(), task["prompt"])
            self.assertIn(
                "Stay blind", (dest / "review.txt").read_text(encoding="utf8")
            )
            self.assertEqual(
                json.loads((dest / "host.json").read_bytes()),
                json.loads(json.dumps(design(task, 12))),
            )
            with self.assertRaises(FileExistsError):
                prepare(dest, task, 13, 32)
