import csv
import unittest
from collections import Counter

from benchmarks.motion20 import run, score, summarize_official
from videoedit.generation_protocol import read


class MotionTest(unittest.TestCase):
    def test_predeclared_tasks(self):
        spec = read(score.HERE / "cases.json")
        cases = spec["cases"]
        self.assertEqual(len({c["id"] for c in cases}), 20)
        self.assertEqual(len({(c["prompt"], c["seed"]) for c in cases}), 20)
        self.assertEqual(set(Counter(c["scene"] for c in cases).values()), {4})
        for c in cases:
            task = run.make_task(spec, c, score.HERE.parents[1] / spec["config"])
            self.assertEqual((task["prompt"], task["goal"]), (c["prompt"], c["prompt"]))
            self.assertEqual((task["blocks"], task["fps"]), (32, 16))

    def test_missing_frames_count_against_framing(self):
        safe, near = {"edge": 0.02}, {"edge": 0.019}
        frames = [safe, near, None, near, safe, near, near, near, None, None, None]
        result = score.framing(frames)
        self.assertEqual(result["clear"], 2)
        self.assertEqual(result["first_near"], 6)
        self.assertEqual(result["first_missing"], 9)
        self.assertEqual(result["usable_s"], 1 / 16)
        clean = score.framing([safe] * 381)
        self.assertEqual(clean["usable_s"], 381 / 16)
        self.assertIsNone(clean["first_unsafe"])

    def test_opposite_sides_and_weak_flow(self):
        motion = {"relative_xy": [-0.51, 0.0]}
        self.assertEqual(score.signed(motion, "left"), 1)
        self.assertEqual(score.signed(motion, "right"), -1)
        self.assertIsNone(score.signed(motion, "away"))
        self.assertIsNone(score.signed({}, "left"))
        self.assertEqual(score.signed({"relative_xy": [0.5, 1]}, "left"), 0)

    def test_orientation_does_not_imply_motion(self):
        def make(dx):
            return {"motion": {"relative_xy": [dx, 0], "seam_mae": 3, "within_mae": 3}}

        labels = {("test", arm, n): "left" for arm in score.ARMS for n in score.SAMPLING}
        group = score.compare_blocks(
            {"id": "test", "direction": "left"}, [make(-1)] * 32, [make(1)] * 32, labels
        )
        self.assertEqual(group["agent_facing"], 8)
        self.assertEqual(group["agent_joint"], 0)
        self.assertEqual(group["original_joint"], 8)
        self.assertEqual(group["agent_reversed"], 32)

    def test_released_results_match(self):
        def rows(name):
            with (score.HERE / "results" / f"{name}.csv").open(encoding="utf8") as f:
                return list(csv.DictReader(f))

        pairs = rows("pairs")
        self.assertEqual(
            [r["id"] for r in pairs], [r["id"] for r in read(score.HERE / "cases.json")["cases"]]
        )
        ok = {r["id"] for r in pairs if r["released"] == "1"}
        self.assertEqual(len(ok), 19)
        self.assertEqual(len(rows("orientation")), 16 * len(ok))
        self.assertEqual(len(rows("smoothness")), 12 * len(ok))
        calls = rows("actions")
        self.assertEqual(len(calls), 32 * len(ok))
        edits = read(score.HERE / "results" / "edits.json")
        for row in calls:
            actual = edits[row["id"]][int(row["block"]) - 1]
            self.assertEqual(
                [e["program"] for e in actual], [row["program"]] if row["edit"] else []
            )
        data = []
        for suite in ("standard", "long"):
            result = rows(f"vbench_{suite}")
            self.assertEqual({r["id"] for r in result}, ok)
            for r in result:
                data.append(
                    {
                        k: (v if k in ("suite", "id", "arm", "sha256") else float(v))
                        for k, v in r.items()
                    }
                )
        self.assertEqual(
            {(r["id"], r["arm"], r["sha256"]) for r in data if r["suite"] == "standard"},
            {(r["id"], r["arm"], r["sha256"]) for r in data if r["suite"] == "long"},
        )
        for actual, record in zip(
            summarize_official.summarize(data), rows("vbench_summary"), strict=True
        ):
            for k, v in actual.items():
                if isinstance(v, float):
                    self.assertAlmostEqual(v, float(record[k]))
                else:
                    self.assertEqual(str(v), record[k])

    def test_official_differences_pair_by_id(self):
        data = [
            {"suite": suite, "id": key, "arm": arm, "subject_consistency": value}
            for suite in ("standard", "long")
            for key, arm, value in [
                ("m03", "original", 0.8),
                ("m01", "agent", 0.6),
                ("m01", "original", 0.6),
                ("m03", "agent", 0.9),
            ]
        ]
        summary = summarize_official.summarize(data)
        self.assertEqual(len(summary), 2)
        for row in summary:
            self.assertAlmostEqual(row["delta_pp"], 5.0)
            self.assertEqual((row["wins"], row["ties"], row["losses"]), (1, 1, 0))
        with self.assertRaises(ValueError):
            summarize_official.summarize(data[:-1])
        with self.assertRaises(ValueError):
            summarize_official.summarize(data + [data[0]])

    def test_color_uses_paired_regions_only(self):
        a = {"core": [55, 3, 1, 1, 1, 0, 0]}
        b = {"core": [55, 0, 5, 2, 2, 0, 0]}
        pairs = [(a, a)] * 57 + [(a, b)] * 60
        result = score.appearance(pairs, "core")
        self.assertEqual(result["agent_core_drift"], 5.0)
        self.assertEqual(result["agent_core_fine_ratio"], 2.0)
        self.assertEqual(result["original_core_drift"], 0.0)
        self.assertEqual(score.appearance(pairs, "lower"), {})
        self.assertEqual(score.appearance(pairs[:-41] + [(a, None)] * 41, "core"), {})
