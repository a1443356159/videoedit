import tempfile
import unittest
from pathlib import Path

import numpy as np

from videoedit.director import Session
from videoedit.director.session import change


class Dummy:
    steps = (1, 2, 3, 4)

    def restore(self, paths, seed):
        self.seq = [int(np.load(p / "rgb.npy")[0, 0, 0, 0]) for p in paths]
        self.seed = seed

    def block(self, path, b, hook, steps):
        rgb = np.full(
            (1, 2, 2, 3), self.seq[-1] + 1 if self.seq else self.seed, dtype=np.uint8
        )
        for step in steps:
            if hook:
                result = hook(b, step, rgb.copy(), None)
                if result is not None:
                    rgb = result
        self.seq.append(int(rgb.flat[0]))
        np.save(path / "rgb.npy", rgb)


class SessionTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.d = Path(root.name)
        self.task = {"prompt": "seed", "seed": 1, "blocks": 5, "limit": 11, "fps": 16}
        self.v = Session(self.d, self.task, Dummy())

    def test_original_workspace_reuses_director_code(self):
        from videoedit.adapters import wan_history
        from videoedit.director import methods, motion
        from videoedit.free import history as old_history
        from videoedit.free import methods as old_methods
        from videoedit.free import motion as old_motion
        from videoedit.free.session import Session as Original

        self.assertIs(Session, Original)
        self.assertIs(old_methods.edit, methods.edit)
        self.assertIs(old_methods.selection, wan_history.selection)
        self.assertIs(old_motion.trajectory, motion.trajectory)
        self.assertIs(old_history.prepare, wan_history.prepare)

    def test_renderer_owns_steps_and_history(self):
        from unittest.mock import Mock

        backend = self.v.backend
        backend.steps = (2, 7)
        backend.history_ids = lambda b: (b - 1,) if b > 1 else ()
        backend.plan = Mock()
        seen, history = [], []
        self.v.render(
            "short",
            3,
            hook=lambda b, s, rgb, z: seen.append((b, s)),
            history=lambda b, ids: history.append(ids),
        )
        self.assertEqual(seen, [(b, s) for b in (1, 2, 3) for s in (2, 7)])
        self.assertEqual(history, [(), (1,), (2,)])
        self.assertEqual(backend.plan.call_count, 3)

    def test_legacy_history_window(self):
        from videoedit.director.session import anchored_history

        for block in range(1, 50):
            original = (
                tuple(sorted({1, *range(max(1, block - 5), block)}))
                if block > 1
                else ()
            )
            self.assertEqual(anchored_history(block), original)

    def test_branch_state_and_rewind(self):
        self.v.render("a", 3)
        self.v.render(
            "b", 4, "a", 3, lambda b, s, x, z: x + 5 if b == 3 else None, (1,)
        )
        self.v.render("c", 5, "b")
        self.assertEqual(int(self.v.rgb("c", 5).flat[0]), 10)
        self.assertEqual(int(self.v.rgb("a", 3).flat[0]), 3)
        self.assertEqual(self.v.info("c")["owners"], ["a", "a", "b", "b", "c"])
        self.v.render("r", 5, "c", 3)
        self.assertEqual(int(self.v.rgb("r", 5).flat[0]), 5)
        self.assertEqual(self.v.remaining, 2)
        self.assertEqual(Session(self.d, self.task, Dummy()).remaining, 2)
        self.assertRaises(ValueError, self.v.render, "bad", 3)
        self.assertFalse((self.d / "bad").exists())
        self.assertRaises(
            ValueError, Session, self.d, {**self.task, "seed": 2}, Dummy()
        )

    def test_invalid_branch_and_partial_output(self):
        self.assertRaises(ValueError, self.v.render, "../a", 3)
        self.assertRaises(ValueError, self.v.render, "unsafe", 3, start=2)
        self.assertRaises(ValueError, self.v.render, "badstep", 3, steps=(5,))

        def fail(b, s, x, z):
            if b == 2:
                raise ValueError("fail")

        self.assertRaises(ValueError, self.v.render, "a", 3, hook=fail)
        self.assertEqual(self.v.info("a")["end"], 1)
        self.assertEqual(self.v.remaining, 9)
        self.assertRaises(ValueError, self.v.finish, "a")
        self.assertRaises(ValueError, self.v.rgb, "a", 2)
        self.assertRaises(FileExistsError, self.v.render, "a", 1)
        self.v.render("b", 2, "a")
        self.assertEqual(int(self.v.rgb("b", 2).flat[0]), 2)

    def test_array_validation(self):
        rgb = np.zeros((1, 2, 2, 3), dtype=np.uint8)
        z = np.ones((3, 16, 3, 4), dtype=np.float32)
        for noop in [None, rgb.copy(), z.copy()]:
            self.assertEqual(change(rgb, z, noop), (None, None))
        for invalid in [z * float("nan"), rgb.astype(float), z.astype(int), rgb[0]]:
            self.assertRaises(ValueError, change, rgb, z, invalid)
        self.assertEqual(change(rgb, z, z * 2)[0], "latent")
        self.assertEqual(change(rgb, z, rgb + 1)[0], "rgb")

    def test_seal_survives_reopen(self):
        from unittest.mock import patch

        self.v.render("ok", 5)
        with patch.object(self.v, "export") as writer:
            self.v.finish("ok")
            writer.assert_called_once_with("ok", self.d / "final.mp4")
        reopened = Session(self.d, self.task, Dummy())
        self.assertRaises(FileExistsError, reopened.finish, "ok")
        self.assertRaises(RuntimeError, reopened.render, "other", 2)
        self.assertEqual(reopened.remaining, 6)

    def test_public_workspace_does_not_contain_private_controls(self):
        from unittest.mock import patch

        from videoedit.free.prepare import prepare

        target = self.d / "public"
        task = dict(self.task, audit=7, prompt="a white boat in a harbor")
        with patch("videoedit.free.prepare.subprocess.run") as ssh:
            self.assertRaises(ValueError, prepare, target, "gpu", "a/../b", task)
            ssh.assert_not_called()
            prepare(target, "gpu", "work/sample1", task)
            self.assertIn(task["prompt"].encode(), ssh.call_args.kwargs["input"])
        self.assertEqual(
            {p.name for p in target.iterdir()},
            {"client.py", "api.md", "connection.json"},
        )
        api = (target / "api.md").read_text(encoding="utf8")
        self.assertIn("5-block", api)
        self.assertIn("11 computed", api)
        self.assertNotIn(task["prompt"], api)
        self.assertNotIn("guide_from_history", api)

    def test_workspace_can_expose_tool_interfaces_without_a_policy(self):
        from unittest.mock import patch

        from videoedit.free.prepare import prepare

        task = dict(self.task, audit=0)
        target = self.d / "tools"
        with patch("videoedit.free.prepare.subprocess.run") as ssh:
            with self.assertRaises(ValueError):
                prepare(target, "gpu", "work/test", task, describe_tools=["unknown"])
            ssh.assert_not_called()
            prepare(
                target,
                "gpu",
                "work/test",
                task,
                describe_tools=["motion", "background", "motion"],
            )
        api = (target / "api.md").read_text(encoding="utf8")
        self.assertEqual(api.count("video.trajectory("), 1)
        self.assertIn("guide_from_history", api)
        self.assertIn("background_view", api)
        self.assertFalse((target / "methods.json").exists())
