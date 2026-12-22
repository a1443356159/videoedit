import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from videoedit.contracts import check_plan, check_review, validate
from videoedit.control import cycle, decide, read
from videoedit.media import export, ingest
from videoedit.packets import packet
from videoedit.pixels import apply, parse
from videoedit.render import dispatch, save

TASK = {
    "prompt": "red dot",
    "goal": "dot moves right",
    "fps": 16,
    "blocks": 3,
    "seed": 13,
    "capabilities": {"steps": [1]},
}
PLAN = {
    "action": "repair",
    "state": "dot",
    "diagnosis": "drift",
    "branches": [
        {
            "id": "drift",
            "start": 2,
            "edits": [{"block": 2, "step": 1, "program": "x - .03*t,y,1,0"}],
        }
    ],
}


def rating(key):
    return {
        "alias": key,
        "visual": 4,
        "identity": 4,
        "physics": 4,
        "motion": 4,
        "task": 5,
        "major": [],
        "evidence": "dot moving right in B1-B3" if key == "A" else "dot on the right at B3",
    }


def judgment(best="A"):
    return {
        "ratings": [rating(k) for k in "AB"],
        "best": best,
        "decision": "accept",
        "reason": "good",
    }


def fixture(folder):
    for b in range(1, 4):
        frames = folder / f"b{b:04}" / "frames"
        frames.mkdir(parents=True)
        for i in range(1, 7):
            img = Image.new("RGB", (160, 96), "#234455")
            x = (b - 1) * 36 + i * 6
            ImageDraw.Draw(img).ellipse((x, 24, x + 20, 44), fill="red")
            img.save(frames / f"{i:02}.jpg")
    save(
        folder / "receipt.json",
        {"task": TASK, "lengths": [6] * 3, "adapter": "videoedit.adapters.rgb"},
    )


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.parent = self.d / "original"
        fixture(self.parent)

    def test_operators(self):
        for bad in (
            "__import__('os'),y,1,0",
            "x.shape,y,1,0",
            "x,y,t,3",
            "[x],y,1,0",
            "x**2,y,1,0",
            "x,y,1,True",
            "x,y,1,-1",
        ):
            with self.assertRaises(ValueError):
                parse(bad, 0)
        frames = np.zeros((3, 21, 21, 3), dtype=np.uint8)
        frames[:, 10, 10, :] = 255
        result = apply("x-0.2*ramp(t),y,1,0", frames, [])
        self.assertEqual(result[-1, 10, 14, 0], 255)
        self.assertTrue(np.array_equal(result[0], frames[0]))
        self.assertTrue(np.array_equal(apply("x,y,1,-1", frames, [result])[0], result[-1]))

    def test_forbidden_plans(self):
        for ops in [
            {"seed": 3},
            {"directives": [{"first": 2, "last": 4, "prompt": "foo"}]},
            {"edits": [{"block": 1, "step": 1, "program": "x,y,1,0"}]},
            {"edits": [{"block": 2, "step": 2, "program": "x,y,1,0"}]},
        ]:
            with self.assertRaises(ValueError):
                check_plan(dict(PLAN, branches=[dict(id="fork", start=2, **ops)]), TASK)
        with self.assertRaises(ValueError):
            check_plan(dict(PLAN, branches=[dict(PLAN["branches"][0], id="../out")]), TASK)

    def test_focus(self):
        pack = self.d / "agent"
        packet([self.parent], pack)
        request = {
            "action": "inspect",
            "reason": "uncertain",
            "focus": [2],
            "crop": [0, 0.1, 0.5, 0.6],
        }
        doc = read(pack / "packet.json")
        validate(request, doc)
        with self.assertRaises(ValueError):
            validate(dict(request, crop=[0, 0, 2, 1]), doc)
        packet([self.parent], self.d / "detail", focus=[2], crop=request["crop"])
        detail = read(self.d / "detail/packet.json")
        self.assertEqual(len(detail["images"]), 3)
        with self.assertRaises(ValueError):
            validate(request, detail)

    def test_blind_gate(self):
        alt = self.d / "new"
        dispatch(TASK, alt, "videoedit.adapters.rgb", self.parent, PLAN, "drift")
        self.assertEqual(
            (alt / "b0001/frames/01.jpg").read_bytes(),
            (self.parent / "b0001/frames/01.jpg").read_bytes(),
        )
        self.assertGreater(read(alt / "b0002/events.json")["rgb_mae"], 0)
        blind = self.d / "review"
        packet([self.parent, alt], blind, role="review")
        self.assertNotIn(str(self.parent), str(read(blind / "packet.json")))
        self.assertNotIn("seed", read(blind / "packet.json")["input"])
        one, two = self.d / "one.json", self.d / "two.json"
        save(one, judgment())
        save(two, judgment("B"))
        self.assertTrue(decide(blind, [one])["accepted"])
        self.assertFalse(decide(blind, [one, two])["accepted"])
        repeat = judgment()
        repeat["ratings"][1]["evidence"] = repeat["ratings"][0]["evidence"]
        save(two, repeat)
        self.assertFalse(decide(blind, [two])["accepted"])
        same = judgment()
        for r in same["ratings"]:
            r["evidence"] = r["alias"] + " moves right"
        save(two, same)
        self.assertFalse(decide(blind, [two])["accepted"])
        same["ratings"][0]["evidence"] = "B3 F37 missing foot"
        save(two, same)
        self.assertFalse(decide(blind, [two])["accepted"])
        broken = judgment()
        broken["ratings"][0]["major"] = ["wrong direction"]
        with self.assertRaises(ValueError):
            check_review(broken, ["A", "B"])

    def test_wrapper_inspection_loop(self):
        wrapper = self.d / "other_agent.py"
        wrapper.write_text(
            f"""import sys,json,pathlib
data=json.loads((pathlib.Path(sys.argv[1])/'packet.json').read_text())
assert sys.stdin.read().strip()
if data['role']=='review':
    result={judgment()!r}
elif data['input']['focus']:
    result={PLAN!r}
else:
    result=dict(action='inspect',focus=[2],reason='missed step')
print(json.dumps(result))
""",
            encoding="utf8",
        )
        config = {"command": [sys.executable, str(wrapper)]}
        result = cycle(self.d / "rounds", self.parent, {"planner": config, "reviewers": [config]})
        self.assertTrue(result["accepted"])
        self.assertEqual(read(self.d / "rounds/round01/detail.json"), PLAN)

    def test_compact_and_paired(self):
        from videoedit.contracts import expand

        trial = {
            "role": "plan",
            "input": dict(
                TASK,
                capabilities={"directives": True, "steps": [3]},
                compact_trial=True,
                require_step=3,
            ),
        }
        reply = {
            "diagnosis": "edge",
            "state": "run",
            "start": 2,
            "last": 3,
            "prompt": "clear track",
            "program": "x+0.02*t,y,1,0",
        }
        full = validate(reply, trial)
        validate(full, trial)
        self.assertEqual(expand(full["branches"][0])["edits"][1]["block"], 3)
        with self.assertRaises(ValueError):
            validate(dict(reply, program="u,v,1,0"), trial)
        with self.assertRaises(ValueError):
            validate(dict(reply, program="0.1+0.8*t,0.5,ramp(t),0"), trial)
        with self.assertRaises(ValueError):
            validate(dict(reply, last=4), trial)
        blind = self.d / "paired"
        alt = self.d / "other"
        fixture(alt)
        packet([self.parent, alt], blind, role="review", paired=True, per=2, focus=[1])
        pages = read(blind / "packet.json")["images"]
        self.assertEqual(len(pages), 2)
        with Image.open(blind / pages[0]) as pic:
            self.assertEqual(pic.width, (224 + 4) * 4)

    def test_confirmation_can_veto(self):
        wrapper = self.d / "confirm_agent.py"
        wrapper.write_text(
            f"""import sys,json,pathlib
packet=pathlib.Path(sys.argv[1])
if packet.name=='plan':
    result={{"action":"keep","diagnosis":"ok","state":"on track","branches":[]}}
else:
    result={judgment()!r}
    result["ratings"]=result["ratings"][:1]
    if packet.name=='confirm':
        result["decision"]="retry"
        result["ratings"][0]["major"]=["missing contact"]
print(json.dumps(result))
""",
            encoding="utf8",
        )
        config = {"command": [sys.executable, str(wrapper)]}
        settings = {
            "planner": config,
            "reviewers": [config],
            "rounds": 1,
            "confirmation": {"reviewer": config, "layout": {"focus": [2]}},
        }
        result = cycle(self.d / "confirm", self.parent, settings)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["memory"]["observations"][-1]["major"], ["missing contact"])

    def test_repeated_edits_and_time(self):
        from videoedit.audit import audit
        from videoedit.contracts import expand

        e = {"block": 1, "step": 1, "through": 3, "every": 2, "program": "x+0.01*t,y,1,0"}
        branch = {"id": "arc", "start": 1, "edits": [e]}
        check_plan(dict(PLAN, branches=[branch]), TASK)
        self.assertEqual([k["block"] for k in expand(branch)["edits"]], [1, 3])
        with self.assertRaises(ValueError):
            check_plan(dict(PLAN, branches=[dict(branch, edits=[e, e])]), TASK)
        result = audit(self.parent)
        self.assertEqual(result["frames"], 18)
        self.assertEqual(result["unchanged_transitions"], 0)

    def test_nested_schedule(self):
        from videoedit.timeline import resolve

        prompts = [{"first": 2, "last": 2, "prompt": "new"}]
        one = resolve(TASK, {"start": 2, "seed": 42, "directives": prompts})
        two = resolve(TASK, {"start": 2}, one)
        self.assertEqual(one, two)
        self.assertEqual([p["seed"] for p in two], [13, 42, 42])
        self.assertEqual(two[1]["prompt"], "new")
        self.assertEqual(two[2]["prompt"], "red dot")

    def test_roundtrip(self):
        path = self.d / "test.mp4"
        export([self.parent], path)
        ingest(path, self.d / "readback", "dot", span=6)
        self.assertEqual(read(self.d / "readback/receipt.json")["lengths"], [6, 6, 6])


if __name__ == "__main__":
    unittest.main()
