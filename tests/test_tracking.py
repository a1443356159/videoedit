"""Physical failure, rollback and recurrence tests without checkpoints."""

import json
import tempfile
import unittest

from videoedit.generate import mailbox, submit_reply
from videoedit.generation_protocol import read, verify_generation
from videoedit.guard import AXES, generate, verify_lineage
from videoedit.render import save
from videoedit.replay import Prefix
from videoedit.tracking import effect, transition
from videoedit.trajectory import audit

if __package__:
    from .test_generation import fake_renderer, predict, reply
else:
    from test_generation import fake_renderer, predict, reply


def issue(status, frame=2):
    return {
        "axis": "material",
        "status": status,
        "frames": [frame],
        "evidence": "lower fur visible in the same light",
        "next": "check at extension",
    }


class TrackingTest(unittest.TestCase):
    def test_history(self):
        self.assertEqual(effect({"history": "full"})["status"], "unaltered")
        self.assertEqual(effect({"history": "clean", "action": 2})["status"], "unknown")
        self.assertEqual(effect({"history": "clean", "read_rms": 0})["status"], "zero")
        self.assertEqual(
            effect({"history": "refresh", "refresh_skipped": True})["status"], "skipped"
        )
        scene = {"history": "scene", "delta1": 0, "delta2": 0, "delta3": 0.04}
        self.assertEqual(effect(scene, 2)["status"], "zero")
        self.assertNotIn("delta3", effect(scene, 2))
        self.assertEqual(effect(scene, 3)["status"], "applied")

    def test_intervention_and_recurrence(self):
        tracking = {
            "frames": 12,
            "risks": {},
            "actual": {"history": effect({"history": "full"}), "edits": []},
        }

        def advance(b, status=None, mode="full", accept="continue"):
            changes = {"legs": issue(status)} if status else {}
            r = {
                "action": accept,
                "checks": dict.fromkeys(AXES, "pass"),
                "history": mode,
                "tracking": changes,
            }
            tracking["risks"] = transition(tracking, r, b)

        for status in ("monitor", "prevent", "clear"):
            with self.assertRaises(ValueError):
                advance(1, status)
        advance(1, "prevent", "clean")
        for s in ("monitor", "clear", None):
            with self.assertRaises(ValueError):
                advance(2, s)
        tracking["actual"]["history"] = effect({"history": "clean", "read_rms": 0.04})
        advance(2, "monitor")
        tracking["actual"] = {"history": effect({"history": "full"}), "edits": []}
        for n in range(3, 14):
            advance(n)
        self.assertEqual(tracking["risks"]["legs"]["treated"]["block"], 2)
        advance(14, "clear")
        advance(15, "watch")
        advance(16, None, accept="finish")
        self.assertEqual(tracking["risks"]["legs"]["recurrences"], 1)
        self.assertIsNone(tracking["risks"]["legs"]["treated"])

    def test_rollback_and_nested_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            calls = []

            def factory():
                branch = len(calls)
                packets = []
                calls.append(packets)

                def director(path):
                    info = read(path / "input.json")
                    packets.append(info)
                    b = info["block"]
                    r = reply(info)
                    if info["phase"] == "predict" and info["guard"]["repair"]:
                        return predict("edit", f"tone:r+0.0{branch}*t,g,b,1")
                    if info["phase"] == "review":
                        r["checks"] = dict.fromkeys(AXES, "pass")
                        if (branch, b) in ((0, 6), (1, 8)):
                            r.update(action="rollback", restart=4 if not branch else 2)
                            return r
                        r["tracking"] = {}
                        if b == 2 and not branch:
                            r["tracking"]["legs"] = issue("watch")
                        if b == 5 and not branch:
                            r["tracking"]["legs"] = issue("clear")
                            r["tracking"]["suffix_only"] = issue("watch")
                            r["state"]["camera"] = "DO_NOT_INHERIT_1"
                        if b == 5 and branch == 1:
                            r["state"]["motion"] = "DO_NOT_INHERIT_2"
                        if branch == 2 and b == 2:
                            r["tracking"]["new"] = issue("monitor")
                    return r

                return director

            path = generate(
                "move", factory, blocks=8, root=td, renderer=fake_renderer, track=True
            )
            self.assertEqual(
                [len(link["verified"]) for link in verify_lineage(path.parent)], [1, 3]
            )
            self.assertEqual([c[0]["guard"]["remaining"] for c in calls], [2, 1, 0])
            self.assertEqual([c[0]["block"] for c in calls], [0, 4, 2])
            self.assertEqual(
                calls[1][0]["guard"]["tracking"]["risks"]["legs"]["status"], "watch"
            )
            self.assertNotIn("suffix_only", calls[1][0]["guard"]["tracking"]["risks"])
            self.assertEqual(calls[2][0]["guard"]["tracking"]["risks"], {})
            for items in calls[1:]:
                self.assertIn("diagnosis.jpg", items[0]["images"])
                self.assertNotIn("DO_NOT_INHERIT_1", json.dumps(items))
                if items is calls[2]:
                    self.assertNotIn("DO_NOT_INHERIT_2", json.dumps(items))
                self.assertEqual(
                    len(items[0]["guard"]["tracking"]["diagnosis_only"]),
                    len(items[-1]["guard"]["tracking"]["diagnosis_only"]),
                )
            self.assertEqual(len(calls[2][0]["guard"]["tracking"]["diagnosis_only"]), 2)
            self.assertEqual(
                verify_generation(path.parent)["risks"]["new"]["status"], "monitor"
            )
            restored = (
                Prefix(path.parent, 9)
                .model(td, renderer=fake_renderer)
                .generate("move")
            )
            self.assertEqual(
                verify_generation(restored.parent)["risks"],
                verify_generation(path.parent)["risks"],
            )

    def test_restart_at_first_block(self):
        with tempfile.TemporaryDirectory() as td:

            def director(path):
                info = read(path / "input.json")
                g = info["guard"]
                phase = info["phase"]
                if phase == "replan":
                    self.assertEqual(info["block"], 1)
                    self.assertEqual(info["state"], {})
                    self.assertEqual(info["restart_choices"], ["full"])
                    self.assertEqual(info["images"], ["diagnosis.jpg"])
                    self.assertEqual(g["tracking"]["risks"], {})
                    self.assertEqual(
                        g["tracking"]["diagnosis_only"][0]["failed_block"], 4
                    )
                    return {
                        "action": "resume",
                        "reason": "avoid failed framing",
                        "history": "full",
                    }
                if phase == "predict" and g["repair"]:
                    self.assertEqual(info["memory"], [])
                    self.assertNotIn("diagnosis.jpg", info["images"])
                    return predict("edit", "tone:r+0.03*t,g,b,1")
                r = reply(info)
                if phase == "review":
                    r["checks"] = dict.fromkeys(AXES, "pass")
                    if info["block"] == 4 and g["remaining"] == 2:
                        return {**r, "action": "rollback", "restart": 1}
                    r["tracking"] = (
                        {"legs": issue("watch")} if g["remaining"] == 2 else {}
                    )
                return r

            movie = generate(
                "move",
                lambda: director,
                root=td,
                track=True,
                replan=True,
                blocks=4,
                renderer=fake_renderer,
            )
            report = audit(movie.parent)
            self.assertEqual(report["branches"][1]["replayed_packets"], 1)
            self.assertEqual(report["branches"][1]["risks"], {})
            self.assertEqual(report["reviews"], 8)

    def test_replan_before_read(self):
        with tempfile.TemporaryDirectory() as td:
            seen = []

            def director(path):
                info = read(path / "input.json")
                phase = info["phase"]
                b = info["block"]
                guard = info["guard"]
                if phase == "plan":
                    return {**reply(info), "category": "dog"}
                if phase == "replan":
                    self.assertIn("prefix.jpg", info["images"])
                    self.assertIn("diagnosis.jpg", info["images"])
                    self.assertIn("clean", info["restart_choices"])
                    self.assertNotIn("history_effect", info)
                    seen.append((phase, b, info["current_history"]))
                    return {
                        "action": "resume",
                        "history": "full",
                        "reason": "suspect overcorrection",
                    }
                if phase == "predict":
                    if guard["repair"]:
                        seen.append((phase, b, info["current_history"]))
                    return predict("keep")
                self.assertIn("contact_detail.jpg", info["images"])
                self.assertIn("contact_detail.jpg", (path / "system.md").read_text())
                r = reply(info)
                r["checks"] = dict.fromkeys(AXES, "pass")
                if b == 6 and guard["remaining"] == 2:
                    return {**r, "action": "rollback", "restart": 6}
                if b == 5:
                    r["history"] = "clean"
                return {**r, "tracking": {}}

            path = generate(
                "move",
                lambda: director,
                blocks=6,
                root=td,
                renderer=fake_renderer,
                track=True,
                replan=True,
            )
            self.assertEqual(seen, [("replan", 6, "clean"), ("predict", 6, "full")])
            report = audit(path.parent)
            self.assertEqual(report["reviews"], 7)
            self.assertEqual(report["delivered_frames"], 69)
            self.assertEqual(report["branches"][1]["new_packets"], 3)
            Prefix(path.parent, 7).model(td, renderer=fake_renderer).generate("move")

    def test_tracked_mailbox(self):
        with tempfile.TemporaryDirectory() as td:

            def factory():
                def caller(packet):
                    info = read(packet / "input.json")
                    answer = reply(info)
                    session = info["guard"]["tracking"]["branch"]
                    if info["phase"] == "review":
                        answer.update(checks=dict.fromkeys(AXES, "pass"), tracking={})
                    for old in (None, "previous"):
                        with self.assertRaises(ValueError):
                            submit_reply(packet, answer, session=old)
                    submit_reply(packet, answer, session=session)
                    envelope = read(packet.with_suffix(".json"))
                    save(
                        packet.with_suffix(".json"), dict(envelope, session="previous")
                    )
                    with self.assertRaises(ValueError):
                        mailbox(packet)
                    save(packet.with_suffix(".json"), envelope)
                    return mailbox(packet)

                caller.transport = {"kind": "mailbox"}
                return caller

            path = generate(
                "move", factory, blocks=1, root=td, renderer=fake_renderer, track=True
            )
            self.assertEqual(verify_generation(path.parent)["risks"], {})
            self.assertEqual(verify_lineage(path.parent), [])
            self.assertEqual(audit(path.parent)["session_check"], "packet_and_envelope")
            path.parent.joinpath("requests/0000_plan_0000_0.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Wrong mailbox"):
                audit(path.parent)


if __name__ == "__main__":
    unittest.main()
