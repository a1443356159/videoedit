"""Protocol fixtures. No checkpoint, agent service, or GPU is used."""

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from videoedit import RenderProfile, TextToVideo, verify_generation
from videoedit.generate import agent_from_env, mailbox, submit_reply
from videoedit.generation_protocol import STATE, check, check_events, read
from videoedit.render import save
from videoedit.server import handler


def predict(action, program=""):
    return {
        "action": action,
        "evidence": "F2",
        "preserve": "camera",
        "prediction": "measure",
        "program": program,
    }


def reply(info):
    b = info["block"]
    if info["phase"] == "plan":
        return {"action": "render", "plan": "test", "prompt": "move", "category": "none"}
    if info["phase"] == "predict":
        if info["revision"]:
            if info["step"] == 2:
                return predict("inspect")
            return predict("edit", "tone: r+0.10*t,g,b,1")
        return predict("keep")
    return {
        "action": "finish" if b == info["blocks"] else "continue",
        "assessment": "test result",
        "state": {k: f"{k} after {b}" for k in STATE},
        "history": "full",
    }


def fake_renderer(task, out, controller):
    out.mkdir()
    save(out / "task.json", task)
    lengths, edits = [], []
    while controller.committed < task["blocks"]:
        b = controller.committed + 1
        controller.before_history(b)
        d = out / f"b{b:04}"
        n = controller.profile.frames(b)

        def images(name, d=d, n=n, b=b):
            (d / name).mkdir(parents=True)
            for j in range(n):
                Image.new("RGB", (24, 16), (b, j, 100)).save(d / name / f"{j + 1:02}.jpg")

        events = []
        for s in (2, 3):
            images(f"step{s}")
            if controller.wants(b, s):
                program = controller.decide(out, b, s)
                if program:
                    images(f"draft{s}")
                    events.append({"step": s, "program": program, "rgb_mae": 1, "latent_rms": 0.02})
        images("frames")
        save(
            d / "events.json",
            {
                "block": b,
                "seed": task["seed"],
                "history": controller.history,
                "edits": events,
                "frames": n,
            },
        )
        if controller.review(d, b):
            lengths.append(n)
            if events:
                m = controller.memory[-1]
                edits.append({k: m[k] for k in ("block", "step", "program")})
    save(
        out / "receipt.json",
        {"task": task, "lengths": lengths, "adapter": "fixture", "branch": {"edits": edits}},
    )


class GenerationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.seen = []

    def agent(self, packet):
        self.assertTrue((packet / "READY").is_file())
        info = read(packet / "input.json")
        self.seen.append(info)
        self.assertEqual(info["images"], sorted(p.name for p in packet.glob("*.jpg")))
        r = reply(info)
        if info["block"] == 2 and info["phase"] == "review" and info["can_revise"]:
            r.update(action="revise", state={k: "rejected" for k in STATE})
        return r

    def model(self, agent=None, **kwargs):
        return TextToVideo(agent or self.agent, root=self.root, renderer=fake_renderer, **kwargs)

    def test_revision_inspection_and_release(self):
        profile = RenderProfile(
            fps=8, first_frames=2, next_frames=3, after_s2=6, after_s3=2, subject_tools=False
        )
        video = self.model(blocks=3, profile=profile).generate("追踪")
        run = video.parent
        report = verify_generation(run)
        self.assertEqual(video.name, "video.mp4")
        self.assertEqual((report["frames"], report["fps"]), (8, 8))
        self.assertEqual(report["revised_blocks"], [2])
        self.assertEqual(report["edited_blocks"], [2])
        self.assertTrue((run / "render/discarded/b0002/review.json").exists())
        self.assertFalse((run / "render/discarded/b0002/latent.pt").exists())
        s3 = next(v for v in self.seen if v.get("step") == 3)
        self.assertEqual(s3["remaining_steps"], 2)
        self.assertIn("rejected.jpg", s3["images"])
        self.assertIn("earlier.jpg", s3["images"])
        self.assertIn("overview.jpg", self.seen[-1]["images"])
        self.assertEqual(s3["state"]["motion"], "motion after 1")
        self.assertEqual(s3["revision"]["next"], "rejected")
        self.assertIn("effect.jpg", self.seen[-3]["images"])
        self.assertIn("feedback.jpg", self.seen[-2]["images"])
        self.assertEqual(self.seen[-2]["state"]["motion"], "motion after 2")
        self.assertIsNone(self.seen[-2]["revision"])
        video.write_bytes(video.read_bytes() + b"changed")
        with self.assertRaises(ValueError):
            verify_generation(run)

    def test_isolated_runs_and_changed_evidence(self):
        model = self.model(blocks=1)
        a, b = model.generate("one"), model.generate("two")
        self.assertNotEqual(a.parent, b.parent)
        self.assertEqual(self.seen[3]["state"], {})
        self.assertEqual(self.seen[4]["memory"], [])
        next(a.parent.glob("requests/*/result.jpg")).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed packet"):
            verify_generation(a.parent)
        verify_generation(b.parent)

    def test_dynamic_history(self):
        def route(path):
            info = read(path / "input.json")
            r = reply(info)
            if info["phase"] == "plan":
                r["category"] = "dog"
            if info["phase"] == "review":
                r["history"] = {5: "clean", 6: "refresh"}.get(info["block"], "full")
            return r

        report = verify_generation(self.model(route, blocks=7).generate("dog").parent)
        self.assertEqual(
            report["history_calls"],
            [
                {"block": 6, "history": "clean", "applied": False},
                {"block": 7, "history": "refresh", "applied": False},
            ],
        )
        self.assertEqual(report["edited_blocks"], [])

    def test_retry_and_abort(self):
        def bad(path):
            info = read(path / "input.json")
            if info["phase"] == "review":
                if "retry_error" not in info:
                    return {"action": "finish"}
                return dict(reply(info), action="abort")
            return reply(info)

        with self.assertRaisesRegex(RuntimeError, "declined release"):
            self.model(bad, blocks=1).generate("car")
        self.assertFalse(list(self.root.glob("*/video.mp4")))
        self.assertTrue(list(self.root.glob("*/failed.json")))
        self.assertTrue(list(self.root.glob("*/requests/*_retry/READY")))

    def test_no_fallback(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            TextToVideo(root=self.root)
        model = TextToVideo(self.agent, root=self.root, renderer=lambda *a, **kw: None)
        with self.assertRaisesRegex(RuntimeError, "not released"):
            model.generate("one")
        with self.assertRaises(ValueError):
            model.generate("  ")
        self.assertFalse(list(self.root.glob("*/video.mp4")))

    def test_invalid_actions_and_programs(self):
        for bad in ("memory:dog:1,2,3,4", "surface:horse:1,2,3,4", "open('secret')", "x,y,1,2"):
            with self.assertRaises(ValueError):
                check(predict("edit", bad), "predict", 1, 2, "dog", 2, RenderProfile())
        with self.assertRaises(ValueError):
            check(predict("inspect"), "predict", 1, 2, "none", 3, RenderProfile())
        with self.assertRaises(ValueError):
            check(
                predict("keep"),
                "predict",
                1,
                2,
                "none",
                2,
                RenderProfile(),
                {"decision": predict("keep")},
            )
        with self.assertRaises(ValueError):
            check(
                dict(reply({"phase": "review", "block": 1, "blocks": 2}), history="clean"),
                "review",
                1,
                2,
                "dog",
                0,
                RenderProfile(),
            )

    def test_missing_or_different_writeback(self):
        decision = {"step": 2, **predict("edit", "tone: r,g,b+0.1,1")}
        event = {"block": 1, "seed": 1, "history": "full", "frames": 9}
        edit = {"step": 2, "program": decision["program"], "rgb_mae": 2, "latent_rms": 0.1}
        for edits in (
            [],
            [{**edit, "program": "tone: r,g,b,1"}],
            [{**edit, "step": 3}],
            [{**edit, "latent_rms": 0}],
            [{**edit, "rgb_mae": float("nan")}],
        ):
            with self.assertRaises(ValueError):
                check_events({**event, "edits": edits}, 1, {"seed": 1}, decision, "full", 9)

    def test_no_second_revision(self):
        def repeat(path):
            info = read(path / "input.json")
            r = reply(info)
            if info["phase"] == "review":
                r["action"] = "revise"
            return r

        with self.assertRaisesRegex(ValueError, "Choose one action"):
            self.model(repeat, blocks=1).generate("one")
        self.assertFalse(list(self.root.glob("*/video.mp4")))
        self.assertEqual(len(list(self.root.glob("*/render/discarded/*"))), 1)

    def test_transport(self):
        with self.assertRaises(TimeoutError):
            mailbox(self.root / "job", timeout=-1)
        save(self.root / "job.json", {"ok": True})
        self.assertTrue(mailbox(self.root / "job")["ok"])
        env = {"VIDEOEDIT_DIRECTOR": json.dumps([sys.executable, "-c", "print('{}')"])}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(agent_from_env()(self.root), {})
        save(self.root / "input.json", {"images": ["b.jpg", "a.jpg"]})
        (self.root / "system.md").write_text("test")
        with (
            patch.dict(
                os.environ, {"VIDEOEDIT_URL": "example", "VIDEOEDIT_MODEL": "test"}, clear=True
            ),
            patch("videoedit.generate.request", return_value="{}") as req,
        ):
            agent_from_env()(self.root)
            self.assertEqual(req.call_args.args[1]["images"], ["b.jpg", "a.jpg"])

    def test_complete_http_protocol(self):
        calls = []

        def respond(messages, limit):
            parts = messages[1]["content"]
            info = json.loads(parts[0]["text"])
            calls.append((info["phase"], len(parts) - 1))
            return json.dumps(reply(info)), 10, 10

        server = HTTPServer(("127.0.0.1", 0), handler(respond, "local-test", "fixture-model"))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        env = {
            "VIDEOEDIT_URL": f"http://127.0.0.1:{server.server_port}/v1",
            "VIDEOEDIT_MODEL": "fixture-model",
            "VIDEOEDIT_API_KEY": "local-test",
            "NO_PROXY": "127.0.0.1",
            "VIDEOEDIT_DIRECTOR": "",
        }
        with patch.dict(os.environ, env):
            file = TextToVideo(root=self.root, blocks=2, renderer=fake_renderer).generate("two")
        self.assertEqual(
            calls, [("plan", 0), ("predict", 1), ("review", 1), ("predict", 2), ("review", 2)]
        )
        self.assertEqual(verify_generation(file.parent)["director"]["model"], "fixture-model")
        self.assertNotIn("local-test", (file.parent / "render/task.json").read_text())

    def test_mailbox_submission(self):
        def agent(packet):
            info = read(packet / "input.json")
            with self.assertRaises(ValueError):
                submit_reply(packet, {})
            submit_reply(packet, reply(info))
            with self.assertRaises(FileExistsError):
                submit_reply(packet, reply(info))
            return mailbox(packet)

        movie = self.model(agent, blocks=1).generate("mailbox")
        self.assertEqual(verify_generation(movie.parent)["decisions"], 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch optional")
    def test_native_dispatch_same_noise_and_cache_rollback(self):
        from types import SimpleNamespace

        import torch

        calls, cache, commits = [], [], []

        class VAE:
            def __init__(self):
                self.model = self

            def clear_cache(self):
                self._feat_map = []

            def decode_to_pixel(self, z, use_cache):
                cache.append(len(self._feat_map))
                self._feat_map.append(z)
                n = 9 if len(self._feat_map) == 1 else 12
                return z[:, :1].expand(1, n, 3, 16, 24) * 2 - 1

        class Rollout:
            def __init__(self, net, condition, seed):
                self.kv, self.condition, self.ts = [], condition, [4, 3, 2, 1]

            def sample(self, i, hook, noise_index, refine):
                calls.append((i, noise_index))
                z = torch.full((1, 3, 3, 16, 24), 0.5)
                for j in range(1, 5):
                    z = hook(j, z)
                return z

            def commit(self, i, z):
                commits.append((i, float(z.mean())))

        mock = SimpleNamespace(
            DT=torch.float32,
            F=3,
            Rollout=Rollout,
            encode_prompts=lambda p: p,
            load_net=lambda: None,
            load_vae=VAE,
            encode=lambda vae, x: x[-3:].permute(0, 3, 1, 2)[None],
        )
        with patch.dict(sys.modules, {"videoedit.adapters.sf_model": mock}):
            sys.modules.pop("videoedit.adapters.self_forcing", None)
            video = TextToVideo(self.agent, root=self.root, blocks=3).generate("native")
        self.assertEqual(calls, [(0, 0), (1, 1), (1, 1), (2, 2)])
        self.assertEqual(cache, [0] * 3 + [1] * 6 + [2] * 3)
        self.assertEqual([i for i, _ in commits], [0, 0, 0, 1])
        self.assertGreater(commits[-1][1], 0.5)
        report = verify_generation(video.parent)
        self.assertEqual(report["frames"], 33)
        self.assertEqual(report["edited_blocks"], [2])
        self.assertTrue((video.parent / "render/b0002/latent.pt").exists())

        from videoedit.compare_generation import compare
        from videoedit.render import dispatch
        from videoedit.review_page import item, write_page

        with patch.dict(sys.modules, {"videoedit.adapters.sf_model": mock}):
            sys.modules.pop("videoedit.adapters.self_forcing", None)
            task = read(video.parent / "render/task.json")
            baseline = self.root / "raw"
            dispatch(task, baseline)
            config = {"recent_blocks": 1, "pixel_gain": 0.5}
            other = TextToVideo(self.agent, root=self.root, blocks=4, config=config).generate(
                "native"
            )
            self.assertEqual(read(other.parent / "render/b0004/events.json")["kept"], [1, 3])
            before = read(video.parent / "render/b0002/events.json")["edits"][0]["latent_rms"]
            after = read(other.parent / "render/b0002/events.json")["edits"][0]["latent_rms"]
            self.assertAlmostEqual(after / before, 0.5, places=4)
        pair = video.parent / "pair"
        compare(video.parent, baseline, pair)
        self.assertTrue((pair / "revisions.mp4").exists())
        self.assertTrue(read(pair / "pair.json")["prefix_matches"])
        (pair / "agent.mp4").write_bytes(video.read_bytes())
        entry = item(
            "test",
            video.parent / "timeline.json",
            pair / "pair.json",
            pair,
            "comparison.mp4",
            "original.mp4",
            "agent.mp4",
        )
        self.assertEqual(entry["blocks"][1]["start"], 9)
        self.assertTrue(entry["blocks"][1]["revision"])
        self.assertEqual(entry["revisions"], "revisions.mp4")
        write_page(pair / "index.html", [entry])
        self.assertTrue((pair / "index.html").exists())
