import tempfile
import unittest
from pathlib import Path

from videoedit import verify_generation
from videoedit.generation_protocol import read
from videoedit.guard import AXES, advance, check_review, generate, verify_lineage
from videoedit.pose import parameters
from videoedit.replay import Prefix, confirm_blocks

if __package__:
    from .test_generation import fake_renderer, predict, reply
else:
    from test_generation import fake_renderer, predict, reply


def review(action="continue", **kwargs):
    return dict(action=action, checks=dict.fromkeys(AXES, "pass"), **kwargs)


class GuardTests(unittest.TestCase):
    def test_watch_resolution(self):
        guard = {"pending": {}, "hold": 2, "remaining": 1}
        r = review()
        r["checks"]["physics"] = "watch"
        check_review(r, guard, 1, 4)
        guard["pending"] = advance({}, r, 1)
        r["checks"]["view"] = "unknown"
        check_review(r, guard, 2, 4)
        guard["pending"] = advance(guard["pending"], r, 2)
        self.assertEqual(guard["pending"], {"physics": 1, "view": 2})
        with self.assertRaises(ValueError):
            check_review(r, guard, 3, 4)
        r["checks"]["physics"] = "pass"
        with self.assertRaises(ValueError):
            check_review(r, guard, 3, 4)
        r["resolved"] = {"physics": "contact visible on both sides of the shadow"}
        check_review(r, guard, 3, 4)
        with self.assertRaises(ValueError):
            check_review(dict(r, action="finish"), guard, 4, 4)

    def test_failure_and_budget(self):
        guard = {"pending": {}, "hold": 0, "remaining": 1}
        r = review()
        for v in ["fail", "unknown", "watch", "ignored"]:
            r["checks"]["action"] = v
            with self.assertRaises(ValueError):
                check_review(r, guard, 2, 3)
        for k in (0, True, 3, 1.5):
            with self.assertRaises(ValueError):
                check_review(review("rollback", restart=k), guard, 2, 3)
        guard["remaining"] = 0
        with self.assertRaises(ValueError):
            check_review(review("rollback", restart=1), guard, 2, 3)

    def test_prefix_forks(self):
        for restart in (1, 2, 3):
            with self.subTest(k=restart), tempfile.TemporaryDirectory() as tmp:
                branches = []

                def factory(branches=branches, restart=restart):
                    requests = []
                    branches.append(requests)

                    def agent(packet):
                        info = read(packet / "input.json")
                        requests.append(info)
                        r = reply(info)
                        if info["phase"] == "review":
                            r["checks"] = dict.fromkeys(AXES, "pass")
                            if info["block"] == 3 and len(branches) == 1:
                                r.update(
                                    action="rollback", restart=restart, assessment="yaw"
                                )
                                r["checks"]["view"] = "fail"
                        elif info["phase"] == "predict" and info["guard"]["repair"]:
                            r = predict("edit", "tone:r+0.02*t,g,b,1")
                        return r

                    return agent

                path = generate(
                    "move", factory, blocks=3, root=tmp, renderer=fake_renderer
                )
                self.assertEqual(len(branches), 2)
                self.assertEqual(branches[1][0]["block"], restart)
                self.assertEqual(branches[1][0]["phase"], "predict")
                self.assertEqual(branches[1][0]["guard"]["repair"]["reason"], "yaw")
                self.assertEqual(branches[1][0]["guard"]["remaining"], 1)
                self.assertEqual(
                    read(path.parent / "restored.json")["verified"],
                    list(range(1, restart)),
                )
                self.assertEqual(verify_generation(path.parent)["blocks"], 3)
                self.assertEqual(len(verify_lineage(path.parent)), 1)
                (path.parent / "restored.json").unlink()
                with self.assertRaises(ValueError):
                    verify_lineage(path.parent)
                (old,) = Path(tmp).glob("*/rollback.json")
                self.assertFalse((old.parent / "video.mp4").exists())
                if restart > 1:
                    jpg = next(old.parent.glob("render/b0001/frames/*.jpg"))
                    jpg.write_bytes(b"damaged")
                    with self.assertRaises(RuntimeError):
                        confirm_blocks(old.parent, path.parent, restart)
                with self.assertRaises(ValueError):
                    Prefix(old.parent, 4)

    def test_pose(self):
        self.assertEqual(parameters("pose:car:2,0.5,-3,4", 3), (2, 0.5, -3, 4))
        for args in ["3,1,1,1", "1,0,2,3", "1,1,25,0", "1,nan,0,2", "1,1,inf,2"]:
            with self.assertRaises(ValueError):
                parameters("pose:car:" + args, 3)

    def test_cabin_protects_lower_body(self):
        import importlib.util

        if not importlib.util.find_spec("cv2"):
            self.skipTest("Requires OpenCV")
        import numpy as np

        from videoedit.pose import guide

        rgb = np.full((3, 80, 120, 3), 85, np.uint8)
        alpha = np.zeros(rgb.shape[:3], np.float32)
        alpha[:, 10:70, 10:105] = 1
        ref = np.full_like(rgb, 155)
        out = guide(rgb, alpha, ref, alpha, 0.8, 0, 0, cabin=True)
        self.assertTrue((out[-1, 22, 55] > 85).all())
        self.assertTrue(np.array_equal(out[:, 54:], rgb[:, 54:]))
        self.assertTrue(np.array_equal(out[:, :, :4], rgb[:, :, :4]))
        self.assertTrue(
            (guide(rgb, alpha, ref, alpha, 0.8, 2, 3, cabin=True)[0] == out[0]).all()
        )


if __name__ == "__main__":
    unittest.main()
