"""Guarded generation, with provisional history and same-noise prefix replay."""

import argparse
import contextlib
import gc
import sys
from pathlib import Path

from .forecast import CHECKS as AXES
from .forecast import check_outlook, ledger_entry
from .forecast import packet as outlook_packet
from .generate import TextToVideo, agent_from_env, mailbox
from .generation_protocol import digest, evidence, read
from .render import save
from .replay import Prefix, confirm_blocks
from .tracking import attach_panel, diagnosis, intervention, transition


def advance(pending, reply, block):
    return {
        key: pending.get(key, block)
        for key in AXES
        if reply["checks"][key] in ("watch", "unknown")
    }


def check_review(reply, guard, block, total):
    if "outlook" in guard:
        check_outlook(reply, guard["outlook"], block)
    checks = reply.get("checks")
    if (
        not isinstance(checks, dict)
        or set(checks) != set(AXES)
        or any(v not in ("pass", "watch", "unknown", "fail") for v in checks.values())
    ):
        raise ValueError(f"Expected per-requirement checks for {AXES}")
    if "tracking" in guard:
        transition(guard["tracking"], reply, block)
    act = reply.get("action")
    if act == "rollback":
        k = reply.get("restart")
        if type(k) is not int or not 1 <= k <= block or guard["remaining"] < 1:
            raise ValueError("Invalid restart or exhausted rollback budget")
    elif "restart" in reply:
        raise ValueError("Only rollback may specify restart")
    if act not in ("continue", "finish"):
        return
    pending = guard["pending"]
    status = reply.get("state", {}).get("status")
    if "fail" in checks.values() or status == "failure":
        raise ValueError("Failed checks require revise, rollback or abort")
    new = advance(pending, reply, block)
    resolved = reply.get("resolved", {})
    if (
        not isinstance(resolved, dict)
        or set(resolved) != set(pending) - set(new)
        or any(
            not isinstance(x, str) or not x.strip() or len(x) > 1200
            for x in resolved.values()
        )
    ):
        raise ValueError("Account for all newly cleared checks with evidence")
    if status == "unknown" and not new:
        raise ValueError("Record the specific unknown checks")
    if new and (block == total or block - min(new.values()) >= guard["hold"]):
        raise ValueError("Unresolved interval: revise, rollback or abort")


class Rewind(RuntimeError):
    pass


class Guard:
    def __init__(
        self,
        agent,
        hold,
        remaining,
        previous=None,
        repair=None,
        *,
        forecast=0,
        rolling=False,
        total=40,
        track=False,
        replan=False,
        lessons=(),
    ):
        self.agent = agent
        self.transport = dict(
            getattr(
                agent,
                "transport",
                {"kind": "mailbox" if agent is mailbox else "callback"},
            ),
            guarded=True,
        )
        self.track = track
        self.lessons = list(lessons)
        self.risks = {}
        if track:
            self.transport["tracking"] = 1
            self.transport["contact_detail"] = True
            self.transport["history_measurements"] = True
            if replan:
                self.transport["replan"] = True
        self.pending = {}
        self.horizon, self.total = forecast, total
        if type(rolling) is not bool:
            raise ValueError("Expected a boolean for rolling")
        if rolling:
            if not forecast or not track:
                raise ValueError(
                    "Rolling plans require tracking and a forecast horizon"
                )
            self.transport["rolling"] = True
        self.ledger = []
        if forecast:
            self.transport["forecast"] = forecast
            self.transport["forecast_observations"] = True
        self.hold, self.remaining = hold, remaining
        self.repair = repair
        self.source = Prefix(previous, repair["restart"]) if previous else None
        self.run = None
        self.request = None

    @property
    def replaying(self):
        return self.source is not None and self.source.replaying

    def retry_error(self):
        return self.source.retry_error()

    def guard_for(self, b, packet, info=None):
        self.run = packet.parent.parent
        if self.replaying:
            g = read(self.source.prior / "requests" / packet.name / "input.json")[
                "guard"
            ]
            if self.pending != g["pending"]:
                raise RuntimeError("Changed prefix pending evidence")
            if self.track and g["tracking"]["risks"] != self.risks:
                raise RuntimeError("Changed prefix risk evidence")
            return g
        if self.source is not None and not (self.run / "restored.json").exists():
            if b != self.source.start:
                raise RuntimeError("Restart boundary differs")
            blocks = confirm_blocks(self.source.prior, self.run, b) if b > 1 else []
            save(
                self.run / "restored.json",
                {
                    "verified": blocks,
                    "packets": self.source.index,
                    "repair": self.repair,
                },
            )
        result = {
            "pending": self.pending,
            "hold": self.hold,
            "remaining": self.remaining,
            "repair": self.repair
            if self.repair and b == self.repair["restart"]
            else None,
        }
        if self.track:
            from .generation_protocol import RenderProfile

            profile = RenderProfile(**info["profile"])
            tracking = {
                "branch": self.run.name,
                "risks": self.risks,
                "frames": profile.frames(b) if b else 0,
                "diagnosis_only": self.lessons,
            }
            if "events" in info:
                tracking["actual"] = intervention(info["events"])
            if result["repair"] and (
                info["phase"] == "replan"
                or (
                    info["phase"] == "predict"
                    and info["step"] == 2
                    and not self.transport.get("replan")
                )
            ):
                attach_panel(packet, self.source.prior, self.lessons[-1])
            result["tracking"] = tracking
        if self.horizon:
            result["outlook"] = outlook_packet(
                self.ledger,
                b,
                self.horizon,
                self.total,
                self.repair is not None,
                self.transport.get("rolling", False),
                (info or {}).get("experiment"),
            )
        return result

    def __call__(self, path):
        return self.source(path) if self.replaying else self.agent(path)

    def reviewed(self, path, block, reply):
        if reply["action"] == "rollback":
            self.request = {
                "restart": reply["restart"],
                "observed": block,
                "reason": reply["assessment"],
                "remedy": reply["state"]["next"],
                "source": self.run.name,
                "timeline": digest(self.run / "timeline.json"),
            }
            if self.track:
                self.lessons.append(diagnosis(self.run, reply["restart"]))
                save(self.run / "lessons.json", self.lessons)
            save(self.run / "rollback.json", self.request)
            raise Rewind("Superseded by a corrective branch")
        if reply["action"] in ("continue", "finish"):
            if self.repair and block == self.repair["observed"]:
                verify_change(self.run, self.source.prior, self.repair)
            self.pending = advance(self.pending, reply, block)
            if self.track:
                key = read(self.run / "timeline.json")[-1]["key"]
                tracking = read(self.run / "requests" / key / "input.json")["guard"][
                    "tracking"
                ]
                self.risks = transition(tracking, reply, block)
            if self.horizon and reply["action"] == "continue":
                key = read(self.run / "timeline.json")[-1]["key"]
                notice = read(self.run / "requests" / key / "input.json")["guard"][
                    "outlook"
                ]
                self.ledger.append(
                    ledger_entry(
                        block,
                        self.horizon,
                        self.total,
                        reply["forecast"],
                        notice["post_rollback"],
                        read(path / "events.json"),
                        reply.get("checks"),
                    )
                )


def verify_change(run, previous, repair):
    """Verify an effective decision changed at or before the previously failed block."""
    start, end = repair["restart"], repair["observed"]
    if (
        digest(previous / "timeline.json") != repair["timeline"]
        or read(previous / "rollback.json") != repair
    ):
        raise RuntimeError("Changed rollback record")

    def decisions(root):
        result = []
        for b in range(start, end + 1):
            event = read(root / "render" / f"b{b:04}" / "events.json")
            edits = [(e["step"], e["program"].strip()) for e in event["edits"]]
            result.append((event["history"], edits))
        return result

    if decisions(run) == decisions(previous):
        raise RuntimeError(
            "A rollback must change the intervention or history selection"
        )


def verify_lineage(run):
    """Check every journal link, including discarded drafts, with the full run root present."""
    run = Path(run)
    visited = set()
    links = []
    while True:
        if not (run / "restored.json").exists():
            for row in read(run / "timeline.json"):
                packet = read(run / "requests" / row["key"] / "input.json")
                if packet.get("guard", {}).get("repair"):
                    raise ValueError("Missing prefix restoration record")
            break
        record = read(run / "restored.json")
        repair = record["repair"]
        name = repair["source"]
        if (
            not isinstance(name, str)
            or len(name) != 32
            or any(x not in "0123456789abcdef" for x in name)
            or name in visited
        ):
            raise ValueError("Invalid rollback source")
        visited.add(name)
        parent = run.parent / name
        if read(parent / "render/task.json") != read(run / "render/task.json"):
            raise ValueError("Changed generation task")
        k = repair["restart"]
        replay = Prefix(parent, k)
        log = read(run / "timeline.json")
        if log[: len(replay.log)] != replay.log or record["packets"] != len(replay.log):
            raise ValueError("Prefix decisions differ")
        for row in replay.log:
            packet = parent / "requests" / row["key"]
            if row["evidence_files"] != evidence(packet):
                raise ValueError("Changed source evidence")
            reply = read(packet / "reply.json")
            metadata = {"key", "phase", "block", "step", "evidence_files"}
            if {
                key: value for key, value in row.items() if key not in metadata
            } != reply:
                raise ValueError("Changed source reply")
        if confirm_blocks(parent, run, k) != record["verified"]:
            raise ValueError("Prefix evidence differs")
        boundary = read(run / "requests" / log[len(replay.log)]["key"] / "input.json")
        if read(run / "render/task.json")["director"].get("replan") and (
            boundary["phase"] != "replan" or boundary["block"] != k
        ):
            raise ValueError("Missing pre-denoising restart decision")
        last = read(parent / "timeline.json")[-1]
        if (
            last["action"] != "rollback"
            or last["restart"] != k
            or last["block"] != repair["observed"]
            or last["assessment"] != repair["reason"]
            or last["state"]["next"] != repair["remedy"]
            or boundary["guard"]["repair"] != repair
            or read(parent / "rollback.json") != repair
            or digest(parent / "timeline.json") != repair["timeline"]
        ):
            raise ValueError("Invalid repair notice")
        if log[-1]["block"] >= repair["observed"] and log[-1]["action"] not in (
            "abort",
            "rollback",
        ):
            verify_change(run, parent, repair)
        links.append(record)
        run = parent
    return links


def generate(
    prompt,
    factory,
    *,
    hold=3,
    retries=2,
    forecast=0,
    rolling=False,
    track=False,
    replan=False,
    **model_args,
):
    """Use a new stateless director transport per fork. Depth and retry count are independent."""
    if type(hold) is not int or type(retries) is not int or min(hold, retries) < 0:
        raise ValueError("Expected nonnegative integer limits")
    if type(forecast) is not int or not 0 <= forecast <= 8:
        raise ValueError("Expected forecast horizon 0..8")
    if replan and not track:
        raise ValueError("Replanning needs trajectory tracking")
    previous = repair = None
    lessons = []
    for remaining in range(retries, -1, -1):
        guard = Guard(
            factory(),
            hold,
            remaining,
            previous,
            repair,
            forecast=forecast,
            rolling=rolling,
            total=model_args.get("blocks", 40),
            track=track,
            replan=replan,
            lessons=lessons,
        )
        try:
            return TextToVideo(guard, **model_args).generate(prompt)
        except Rewind:
            if not guard.request or not remaining:
                raise
            previous, repair = guard.run, guard.request
            lessons = guard.lessons
        del guard
        gc.collect()


def main():
    from .generate import add_arguments

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    parser.add_argument("--hold", type=int, default=3)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--forecast", type=int, default=0)
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--replan", action="store_true")
    run_guarded(parser.parse_args())


def run_guarded(a):
    with contextlib.redirect_stdout(sys.stderr):
        video = generate(
            a.prompt,
            (lambda: mailbox) if a.mailbox else agent_from_env,
            hold=3 if a.hold is None else a.hold,
            retries=2 if a.retries is None else a.retries,
            forecast=a.forecast,
            rolling=a.rolling,
            track=a.track or a.replan,
            replan=a.replan,
            root=a.root,
            seed=a.seed,
            blocks=a.blocks,
            config=a.config,
        )
    print(video, flush=True)


if __name__ == "__main__":
    main()
