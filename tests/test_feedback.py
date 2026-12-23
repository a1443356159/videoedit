import unittest

from benchmarks.motion20 import feedback as fb


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.good = {
            "frames": 381,
            "consecutive_frames": 381,
            "draft": False,
            "uncertain": [],
            "events": [],
            "standard": {"subject": 0.9},
            "long": {"subject": 0.93},
        }

    def test_no_reward_for_withholding_or_averaging_away_failures(self):
        prior = {
            "a": self.good,
            "b": dict(self.good, events=[["physics", 2, 20, "slip"]]),
        }
        for candidate, reason in [
            (dict(self.good, draft=True), "lost_delivery"),
            (
                dict(self.good, events=[["view", 1, 3, "frontal"]]),
                "core_or_severe_event",
            ),
            (dict(self.good, uncertain=["contact unclear"]), "needs_review"),
            (dict(self.good, consecutive_frames=240), "needs_review"),
            (dict(self.good, long=None), "missing_scores"),
        ]:
            with self.subTest(reason):
                result = fb.gate(prior, {"a": self.good, "b": candidate}, ["a", "b"])
                self.assertFalse(result["eligible_for_review"])
                self.assertIn(reason, result["blockers"]["b"])
        result = fb.gate(prior, {"a": self.good}, ["a", "b"])
        self.assertEqual(result["blockers"], {"b": ["missing"]})
        self.assertTrue(
            fb.gate(prior, {"a": self.good, "b": self.good}, ["a", "b"])[
                "eligible_for_review"
            ]
        )

    def test_no_synthetic_pair_and_native_match(self):
        records = {
            ("x", arm): dict(self.good, arm=arm, sha256="f" * 64)
            for arm in ("original", "agent")
        }
        new = {**records, ("x", "agent"): dict(self.good, arm="agent", draft=True)}
        rows, summary = fb.incremental(records, new, ["x"])
        self.assertEqual(summary, {})
        self.assertEqual(rows[0]["paired"], 0)
        new["x", "original"] = {"sha256": "b" * 64}
        with self.assertRaises(ValueError):
            fb.incremental(records, new, ["x"])

    def test_frame_boundaries(self):
        records = {
            ("x", "agent"): dict(
                self.good,
                draft=True,
                events=[["view", f, f, "crop"] for f in (1, 9, 10, 21, 22, 381)],
            )
        }
        self.assertEqual(
            [r["block"] for r in fb.align(records, [])], [1, 1, 2, 2, 3, 32]
        )

    def test_blind_evidence(self):
        ids = [c["id"] for c in fb.read(fb.HERE / "cases.json")["cases"]]
        data = fb.read(fb.HERE / "results/blind_reviews.json")
        by_key = {(r["id"], r["arm"]): r for r in data}
        self.assertEqual(len(by_key), 40)
        rows, dist = fb.compare(by_key, ids)
        self.assertEqual([x["id"] for x in rows if not x["paired"]], ["m02"])
        self.assertEqual(dist["standard_subject_consistency_pp"]["wins"], 13)
        self.assertEqual(dist["long_motion_smoothness_pp"]["losses"], 14)
        self.assertEqual(dist["prefix_delta_s"]["n"], 19)
        self.assertEqual(dist["prefix_delta_s"]["median"], 3.8125)
        self.assertEqual(
            dist["long_subject_consistency_clip2clip_score_pp"]["wins"], 16
        )

    def test_invalid_evidence(self):
        key = {
            "v": {
                "id": "x",
                "arm": "agent",
                "draft": False,
                "frames": 381,
                "sha256": "0" * 64,
            }
        }
        clip = {"events": [], "note": "observed", "sheets": [1], "uncertain": []}
        with self.assertRaises(ValueError):
            fb.collect(key, {"a": {"v": clip}, "b": {"v": clip}})
        with self.assertRaises(ValueError):
            fb.collect(key, {"a": {"v": dict(clip, events=[["view", 1, 382, "crop"]])}})
        with self.assertRaises(ValueError):
            fb.collect(key, {"a": {"v": dict(clip, sheets=[1, 1])}})
        extra = {"b": {"v": dict(clip, sheets=[49], events=[["view", 49, 58, "crop"]])}}
        records = fb.collect(key, {"a": {"v": clip}}, extra)
        self.assertEqual(records["x", "agent"]["consecutive_frames"], 96)
        with self.assertRaises(ValueError):
            fb.collect(key, {"a": {"v": clip}}, {"b": {"v": clip}})
        extra["b"]["v"]["events"][0][1] = 45
        with self.assertRaises(ValueError):
            fb.collect(key, {"a": {"v": clip}}, extra)
