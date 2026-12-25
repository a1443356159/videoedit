import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

STUDY = Path(__file__).resolve().parents[1] / "benchmarks" / "motion20"
sys.path.insert(0, str(STUDY))
import method_suite as suite
from method_bench import schedule as schedule_benchmark
from method_calibration import calibrate, reference, rolloff, tail_pressure
from method_choice import audit, candidates
from method_judge import DIMENSIONS, PROTOCOL, judge, protocol, unblind, verdict
from method_metrics import decisions
from method_recurrence import correlation, occupancy_gain
from method_report import aggregate, clean_frames, coverage, pairs, scores, timeline
from method_review import complete, save_sheet
from method_run import cases, checked, put, run
from method_stride import ground_model, pose_controls, schedule
from method_stride_metrics import landmarks, measure

from videoedit.free.motion import trajectory


def ratings():
    return {
        a: {
            "rank": r,
            "pass": r < 3,
            "severe": r > 2,
            "first_block": None if r < 3 else 5,
            "evidence": "visible",
        }
        for a, r in zip("ABCD", (1, 3, 2, 2), strict=True)
    }


class StudyTests(unittest.TestCase):
    def test_choice_preserves_arms_and_only_credits_own_alternatives(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "base"
            out = Path(d) / "more"
            for arm in "ABDE":
                folder = (out if arm == "E" else base) / ("m03" + arm)
                folder.mkdir(parents=True)
                final = folder / "final.mp4"
                final.write_bytes(arm.encode())
                record = {
                    "case": "m03",
                    "arm": arm,
                    "task": {"blocks": 1, "prompt": "action"},
                    "selection": {"name": "take"},
                    "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                    "branches": {
                        name: {"start": 1, "end": 1, "source": None}
                        for name in ("take", "second")
                    },
                }
                put(folder / "receipt.json", record)
                put(folder / "evidence.json", record)
                if arm == "D":
                    exported = out / "exports" / "m03D"
                    exported.mkdir(parents=True)
                    (exported / "second.mp4").write_bytes(b"other")
                    put(
                        exported / "hashes.json",
                        {
                            "take": record["sha256"],
                            "second": hashlib.sha256(b"other").hexdigest(),
                        },
                    )
                    (folder / "events.jsonl").write_text(
                        "".join(
                            json.dumps(
                                {"kind": "compute", "block": 1, "branch": k, "ok": True}
                            )
                            + "\n"
                            for k in record["branches"]
                        )
                    )

            def review(root, key, trusted, n):
                packet = root / "review" / key / "private.json"
                order = json.loads(packet.read_bytes())["order"]
                return {
                    slot: {"pass": name in ("A", "B")}
                    for slot, name in zip("WXYZ", order, strict=True)
                }

            with (
                patch("method_choice.write_packet"),
                patch("method_choice.judge", side_effect=review),
            ):
                with self.assertRaisesRegex(ValueError, "Seal"):
                    audit(base, out, "m03E", assess=True, against="ABD", review=2)
                extra = audit(base, out, "m03E", assess=True, against="ABD")
                self.assertEqual(set(extra["verdict"]), set("ABDE"))
                self.assertNotIn("missed_pass", extra)
                first = (out / "review/m03/analysis.json").read_bytes()
                audit(base, out, "m03E", assess=True, against="ABD", review=2)
                self.assertTrue((out / "review/m03/analysis2.json").exists())
                self.assertEqual((out / "review/m03/analysis.json").read_bytes(), first)
                choice = audit(base, out, "m03D", assess=True)
                self.assertFalse(choice["missed_pass"])
                self.assertTrue(choice["verdict"]["A"]["pass"])
                (exported / "second.mp4").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Unverified"):
                    audit(base, out, "m03D")
                with self.assertRaisesRegex(ValueError, "different controls"):
                    audit(base, out, "m03E", against="AAB")

    def test_revisions_are_distinct_from_continuation_and_submission(self):
        archive = {
            "task": {"blocks": 3, "limit": 8},
            "selection": {"name": "first"},
            "branches": {
                "prefix": {"source": None, "start": 1, "end": 2},
                "first": {"source": "prefix", "start": 3, "end": 3},
                "later": {"source": "first", "start": 2, "end": 3},
                "fail": {"source": "later", "start": 3, "end": 2},
            },
        }
        events = [
            {"kind": "compute", "block": b, "ok": name != "fail", "branch": name}
            for name, b in [
                ("prefix", 1),
                ("prefix", 2),
                ("first", 3),
                ("later", 2),
                ("later", 3),
                ("fail", 3),
            ]
        ]
        stats = decisions(archive, events)
        self.assertEqual(stats["complete_candidates"], 2)
        self.assertEqual(stats["prefix_revisions"], 1)
        self.assertEqual(stats["max_revised_blocks"], 2)
        self.assertEqual(stats["computed_after_first_full"], 3)
        self.assertEqual(stats["selected_completion_index"], 1)
        self.assertRaises(ValueError, decisions, archive, events[:3])
        self.assertEqual(candidates(archive, events), ["first", "later"])
        archive["selection"]["name"] = "later"
        self.assertEqual(candidates(archive, events), ["later", "first"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            candidates(archive, events + [events[2]])
        branches = archive["branches"]
        branches["first"]["owners"] = ["prefix", "prefix", "first"]
        branches["later"]["owners"] = ["prefix", "later", "later"]
        rows = list(coverage(archive, events))
        self.assertEqual([r["computed_sources"] for r in rows], [1, 2, 2])
        self.assertEqual([r["full_clip_sources"] for r in rows], [1, 2, 2])
        self.assertEqual([r["computed_after_first_clip"] for r in rows], [0, 1, 1])
        self.assertEqual(rows[0]["budget_left_at_first_clip"], 5)
        with self.assertRaisesRegex(ValueError, "Missing computation"):
            list(coverage(archive, events[1:]))
        archive["outputs"] = {
            "prefix": {"1": ["a", "A"], "2": ["b", "B"]},
            "first": {"3": ["c", "C"]},
            "later": {"2": ["b", "B2"], "3": ["d", "D"]},
        }
        archive["trace"] = [
            {"rgb": rgb, "latent": latent, "edits": []}
            for rgb, latent in [("a", "A"), ("b", "B2"), ("d", "D")]
        ]
        archive["trace"][1]["edits"] = [
            {"kind": "latent", "target": "B", "step": 1},
            {"kind": "latent", "target": "B2", "step": 2},
        ]
        rows = list(coverage(archive, events))
        self.assertEqual(rows[1]["matches_earlier_output"], "latent@1")
        self.assertEqual([r["distinct_rgb"] for r in rows], [1, 1, 2])
        self.assertEqual([r["full_clip_distinct_latent"] for r in rows], [1, 2, 2])
        archive["trace"][1]["latent"] = "bad"
        with self.assertRaisesRegex(ValueError, "different output hashes"):
            list(coverage(archive, events))
        del archive["outputs"]
        archive["selection"]["name"] = "first"
        branches["later"].update(end=2, owners=["prefix", "later"])
        partial = events[:4]
        self.assertEqual(list(coverage(archive, partial))[1]["full_clip_sources"], 1)
        with self.assertRaisesRegex(ValueError, "two to four"):
            candidates(archive, partial)

    def test_blind_skill_and_seal(self):
        rows = {
            k: {**v, **dict.fromkeys(DIMENSIONS, "ok")}
            for k, v in zip("WXYZ", ratings().values(), strict=True)
        }
        rows["X"]["motion"] = "major"
        rows["W"]["appearance"] = "unknown"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "review/test"
            (target / "blind").mkdir(parents=True)

            def respond(folder, prompt, log, trusted):
                self.assertEqual(folder.name, "sample")
                self.assertFalse((folder / "private.json").exists())
                out = {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": json.dumps(rows)},
                }
                log.write_text(
                    json.dumps(out) + '\n{"type":"turn.completed"}\n', encoding="utf8"
                )
                return {"start": 1, "end": 2}

            with (
                patch("method_judge.complete", return_value=True),
                patch("method_judge.command_agent", side_effect=respond) as agent,
            ):
                self.assertEqual(judge(root, "test"), rows)
                self.assertEqual(judge(root, "test"), rows)
                self.assertEqual(agent.call_count, 1)
                self.assertEqual(protocol(target / "independent1"), PROTOCOL)
                recorded = json.loads(
                    (target / "independent1/protocol.json").read_bytes()
                )
                self.assertEqual(recorded["instructions"], agent.call_args.args[1])
            rows["W"]["pass"] = True
            rows["W"]["physics"] = "major"
            self.assertRaises(ValueError, verdict, json.dumps(rows), graded=True)
            del rows["W"]["physics"]
            self.assertRaises(ValueError, verdict, json.dumps(rows), graded=True)

    def test_do_not_pool_different_verifier_protocols(self):
        row = {"scene": "clip", "split": "trial", **pairs(ratings())[0]}
        result = list(aggregate([row, {**row, "protocol": PROTOCOL}]))
        self.assertEqual(len(result), 4)
        self.assertTrue(all(t["n"] == 1 for t in result))

    def test_silhouette_proxy_tracks_a_known_motion_and_skips_missing_frames(self):
        self.assertTrue(np.isnan(landmarks(np.zeros((40, 50)))).all())
        features = np.full((381, 6), np.nan)
        self.assertEqual(measure(features), {"observed": 0})
        model = ground_model(schedule(16, 381), trajectory)
        features[:, 0] = features[:, 1] = 55 - 330 * model[:, 2]
        features[:, 2:4] = 390 - 330 * model[:, :2]
        features[:, 4:] = [330, 50]
        features[216] = np.nan
        info = measure(features)
        self.assertEqual(info["observed"], 359)
        self.assertGreater(min(info["phase_corr"]), 0.9)
        self.assertEqual(info["edge_frames"], 0)

    def test_motion_trial_uses_separate_scoring_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m03E").mkdir()
            put(
                root / "m03E/receipt.json",
                {
                    "selection": {"name": "test"},
                    "sha256": "a",
                    "path": "agentlab/method1/work/gabc123abc123",
                },
            )
            folder = root / "benchmarks" / "extra"
            folder.mkdir(parents=True)
            put(
                folder / "manifest.json",
                {
                    "m03E": {
                        "sha256": "a",
                        "path": "../../work/gabc123abc123/data/final.mp4",
                    }
                },
            )
            (folder / "scores.csv").touch()
            args = root, ["m03"], "host", "agentlab/method1", "extra"
            schedule_benchmark(*args, arms="E")
            self.assertRaises(ValueError, schedule_benchmark, *args, arms="EE")
            put(folder / "manifest.json", {})
            self.assertRaises(ValueError, schedule_benchmark, *args, arms="E")

    def test_stride_controls_are_relative_and_cover_each_phase(self):
        p = schedule(16, 381)
        target = ground_model(p, trajectory)
        self.assertTrue(np.allclose(target[(p > 0.10) & (p < 0.25), 0], 0))
        self.assertTrue(np.allclose(target[(p > 0.36) & (p < 0.66), 1], 0))
        self.assertTrue((target[(p > 0.8) & (p < 0.9), :2] > 0).all())
        mask = np.zeros((100, 160))
        mask[15:90, 20:140] = 1
        src, dst = pose_controls(mask, [20, 15, 139, 89], target[2])
        self.assertEqual(src.shape, dst.shape)
        np.testing.assert_allclose(dst[-4:-2, 1], 89)
        self.assertRaises(
            ValueError, pose_controls, mask * 0, [20, 15, 139, 89], target[2]
        )

    def test_visible_timeline_separates_alternative_from_primary_history(self):
        content = {
            "branches": {"v": {"owners": ["base"] * 7 + ["v"] * 25}},
            "selection": {"name": "v"},
            "trace": [{"block": i, "edits": []} for i in range(1, 33)],
        }
        content["trace"][7].update(
            intervention={
                "read": [1, 2, 3, 4, 5, 7],
                "reread": {"ids": [5, 6, 7], "steps": [1, 2]},
            },
            edits=[{"step": 4, "kind": "rgb"}],
        )
        rows = list(timeline(content))
        self.assertEqual(rows[0]["first_frame"], 1)
        self.assertEqual(rows[1]["first_frame"], 10)
        self.assertEqual(rows[-1]["last_frame"], 381)
        self.assertTrue(rows[7]["branch_change"])
        self.assertFalse(rows[8]["branch_change"])
        self.assertEqual(rows[7]["contiguous_recent"], 1)
        self.assertEqual(rows[8]["contiguous_recent"], 5)
        self.assertEqual(rows[7]["alternative_steps"], "1 2")
        self.assertEqual(rows[7]["edits"], "rgb@4")

    def test_late_failure_is_distinct_from_a_bad_opening_and_a_short_glitch(self):
        rows = []
        for b, ref in [(1, None), (3, 5), (None, 6), (None, None)]:
            r = ratings()
            r["B"]["first_block"], r["A"]["first_block"] = b, ref
            rows.append({"scene": "s", "split": "all", **pairs(r)[0]})
        g = next(aggregate(rows))
        self.assertEqual(g["post_opening_n"], 3)
        self.assertEqual(g["post_opening_delayed"], 1)
        self.assertEqual(g["post_opening_earlier"], 1)
        self.assertEqual(g["post_opening_median_frames"], 0)
        self.assertEqual(g["both_censored"], 1)
        self.assertEqual(g["new_severe"], 4)
        self.assertEqual(g["lost_pass"], 4)
        self.assertIsNone(next(aggregate(rows[:1]))["post_opening_mean_frames"])

    def test_disconnected_fetch_does_not_restart_the_agent(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("method_run.command_agent") as agent,
            patch("method_run.retrieve") as copy,
        ):
            out = Path(tmp)
            folder = out / "m01D"
            folder.mkdir()
            state = {"arm": "D", "case": "m01", "version": "v1", "agent": {"exit": 0}}
            put(folder / "state.json", state)
            (folder / "turn.jsonl").write_text("complete")
            args = SimpleNamespace(out=out, recover=True, version="v1", host="host")
            run("m01", "D", args)
            copy.assert_called_once_with(folder, state, "host")
            agent.assert_not_called()
            args.version = "v2"
            self.assertRaises(ValueError, run, "m01", "D", args)

    def test_retry_timed_out_connection(self):
        with (
            patch(
                "method_run.subprocess.run",
                side_effect=[
                    subprocess.TimeoutExpired("ssh", 75),
                    subprocess.CompletedProcess("ssh", 0, "ok", ""),
                ],
            ) as remote,
            patch("method_run.time.sleep"),
        ):
            self.assertEqual(checked("ssh", "host", "pwd"), "ok")
            self.assertEqual(remote.call_count, 2)
            self.assertIn("-oServerAliveInterval=8", remote.call_args.args[0])
            self.assertGreater(remote.call_args.kwargs["timeout"], 0)

    def test_intermittent_support_and_recurrence(self):
        p = np.zeros((12, 96, 160), np.float32)
        p[:, :, :50] = 1
        p[::2, :, 60:110] = 1
        gain = occupancy_gain(p, (12, 20))
        self.assertEqual(gain.shape, (12, 20))
        self.assertGreater(gain[6, 2], 0.95)
        self.assertGreater(gain[6, -1], 0.95)
        self.assertLess(gain[6, 10], 0.3)
        signal = np.tile(np.eye(24, dtype=np.float32), (5, 1))
        signal[9] = np.nan
        c = correlation(signal)
        self.assertAlmostEqual(c[24], 1.0, places=5)
        self.assertLess(c[23], 0)
        self.assertRaises(ValueError, correlation, np.ones_like(signal))

    def test_unicode_packet_is_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "长视频"
            dest.mkdir()
            (dest / "prompt.txt").write_text("a video")
            (dest / "comparison.mp4").write_bytes(b"fixture")
            self.assertFalse(complete(dest))
            for b in range(1, 33, 4):
                path = dest / f"blocks-{b:02}-{b + 3:02}.jpg"
                save_sheet(path, np.full((13, 19, 3), 127, np.uint8))
                self.assertTrue(path.read_bytes().startswith(b"\xff\xd8"))
            self.assertTrue(complete(dest))
            path.write_bytes(b"")
            self.assertFalse(complete(dest))

    def test_counts(self):
        self.assertEqual(len(cases()), 24)
        self.assertEqual(
            [clean_frames(b) for b in (1, 2, 3, 32, None)], [0, 9, 21, 369, 381]
        )
        rows = pairs(ratings())
        self.assertEqual(
            [p["preference"] for p in rows], ["loss", "loss", "tie", "loss"]
        )
        self.assertTrue(rows[0]["new_severe"])
        self.assertEqual(rows[0]["delta_frames_observed"], -336)
        self.assertEqual(rows[0]["pass_delta"], -1)
        tab = list(aggregate([{"scene": "action", "split": "set", **x} for x in rows]))
        self.assertEqual(len(tab), 8)
        self.assertEqual(sum(x["new_severe"] for x in tab), 2)

    def test_blind_immutable(self):
        rows = ratings()
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "review" / "m01"
            reviewer = folder / "independent1"
            reviewer.mkdir(parents=True)
            for arm in rows:
                case = root / ("m01" + arm)
                case.mkdir()
                put(case / "receipt.json", {"sha256": arm})
            order = list("DACB")
            put(
                folder / "private.json",
                {"order": order, "hashes": {a: a for a in rows}},
            )
            anon = {x: rows[a] for x, a in zip("WXYZ", order, strict=True)}
            put(reviewer / "sealed.json", verdict(json.dumps(anon)))
            self.assertEqual(unblind(root, "m01"), rows)
            put(root / "m01A" / "receipt.json", {"sha256": "changed"})
            self.assertRaises(ValueError, unblind, root, "m01")
            for bad in (0, True, 33):
                anon["W"]["first_block"] = bad
                self.assertRaises(ValueError, verdict, json.dumps(anon))

    def test_score_sha(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "benchmarks" / "scorem01"
            folder.mkdir(parents=True)
            participants = {
                "B": {"submitted": True, "sha256": "abc"},
                "A": {"submitted": False},
            }
            path = folder / "scores.csv"
            path.write_text("id,suite,sha256\nm01B,long,abc\nm01B,standard,abc\n")
            self.assertEqual(len(scores(root, "m01", participants)), 2)
            participants["B"]["sha256"] = "def"
            self.assertRaises(ValueError, scores, root, "m01", participants)

    def test_withhold_review_until_complete(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(
                suite,
                "collect",
                side_effect=lambda a, k, r: {
                    "submitted": k == "m02" or r != "D",
                    "arm": r,
                },
            ) as task,
            patch("method_bench.schedule") as scoring,
            patch.object(suite, "evaluate", return_value=ratings()) as judge,
            patch.object(suite.time, "sleep", wraps=lambda _: None),
            patch("builtins.print"),
        ):
            args = SimpleNamespace(
                out=Path(d),
                base="group/first",
                version="v1",
                eval="ev",
                host="host",
                workers=2,
                keys=["m01", "m02"],
            )
            suite.pipeline(args)
            self.assertEqual(task.call_count, 8)
            scoring.assert_not_called()
            judge.assert_called_once_with(args, "m02")

    def test_independent_check_on_new_severe(self):
        with (
            patch.object(suite, "judge") as judge,
            patch.object(suite, "unblind", return_value=ratings()),
        ):
            args = SimpleNamespace(out=Path("x"), trusted=False)
            suite.evaluate(args, "m01")
            self.assertEqual(judge.call_count, 2)
            judge.assert_called_with(args.out, "m01", False, n=2)

    def test_sustained_camera_failure_is_checked_separately(self):
        rows = ratings()
        rows["B"].update(severe=False, first_block=1, **{"pass": True})
        row = pairs(rows)[0]
        self.assertFalse(row["new_severe"])
        self.assertTrue(row["new_sustained"])
        self.assertTrue(row["opening_error"])
        with (
            patch.object(suite, "judge") as judge,
            patch.object(suite, "unblind", return_value=rows),
        ):
            args = SimpleNamespace(out=Path("test"), trusted=False)
            suite.evaluate(args, "m01")
            self.assertEqual(judge.call_count, 2)

    def test_range_control(self):
        neutral = np.full((4, 48, 72, 3), 130, np.uint8)
        mask = np.zeros(neutral.shape[:-1], dtype="float32")
        mask[:, :, 12:58] = 1.0
        target = tail_pressure(neutral, mask)
        image = neutral.copy()
        image[..., 0] = 3
        image[..., 2] = 255
        self.assertTrue(
            np.array_equal(rolloff(image, mask, tail_pressure(image, mask)), image)
        )
        corrected = rolloff(image, mask, target)
        self.assertTrue(np.array_equal(image[mask == 0], corrected[mask == 0]))
        self.assertTrue(np.array_equal(image[..., 1], corrected[..., 1]))
        self.assertGreater(corrected[..., 0].mean(), 3)
        self.assertLess(corrected[..., 2].mean(), 255)
        self.assertTrue(np.array_equal(rolloff(neutral, mask, target), neutral))

    def test_material_bounds(self):
        rng = np.random.default_rng(147)
        frames = rng.integers(20, 180, size=(5, 120, 152, 3), dtype=np.uint8)
        m = np.zeros(frames.shape[:-1], dtype=np.float32)
        m[:, 8:105, 15:115] = 1
        ref = reference(frames, m)
        base = frames.copy()
        self.assertTrue(np.array_equal(calibrate(frames, m, ref, True), base))
        self.assertTrue(np.array_equal(calibrate(frames, m * 0, ref), base))
        new = base.copy()
        new[..., 1] += 28
        corrected = calibrate(new, m, ref, True)
        self.assertTrue(np.array_equal(corrected[m == 0], new[m == 0]))
        self.assertFalse(np.array_equal(corrected, new))

        # Calibration targets Lab quantiles while retaining part of any illumination
        # change. A green offset also raises L*, so a channel-wise L1 may increase.
        def errors(frame):
            diff = (reference(frame, m) - ref)[:, :9].reshape(-1, 3)
            return np.abs(diff).mean(axis=0)

        self.assertTrue(np.all(errors(corrected) < errors(new)))
        self.assertLess(
            np.linalg.norm(corrected.astype(float) - base),
            np.linalg.norm(new.astype(float) - base),
        )
