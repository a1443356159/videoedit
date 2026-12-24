"""Read-only, model-free audit of complete and declined guarded runs."""

import argparse
import json
from pathlib import Path

from .forecast import ForecastAudit
from .generation_protocol import (
    RenderProfile,
    digest,
    evidence,
    read,
    verify_generation,
)
from .guard import advance, check_review, verify_lineage
from .tracking import diagnosis, effect, intervention, transition


def branches(last):
    """The lineage validator also verifies the latent and frame prefix on disk."""
    links = verify_lineage(last)
    paths = [last] + [last.parent / link["repair"]["source"] for link in links]
    return list(reversed(paths))


def audit(last):
    last = Path(last).resolve()
    task = read(last / "render/task.json")
    profile = RenderProfile(**task["profile"])
    director = task["director"]
    tracked = bool(director.get("tracking"))
    runs = branches(last)
    summary = []
    lessons = []
    budget = None
    exposed = 0
    for i, run in enumerate(runs):
        forecasts = ForecastAudit(task)
        log = read(run / "timeline.json")
        offset = read(run / "restored.json")["packets"] if i else 0
        pending, risks = {}, {}
        committed = 0
        records = []
        edits = 0
        predictions = []
        messages = 0
        restart_decision = None
        for idx, row in enumerate(log):
            p = run / "requests" / row["key"]
            info = read(p / "input.json")
            reply = read(p / "reply.json")
            phase, b = info["phase"], info["block"]
            guard = info.get("guard", {})
            state = guard.get("tracking")
            forecasts.observe(info, reply)
            if row != dict(
                key=p.name,
                phase=phase,
                block=b,
                step=info.get("step", 0),
                evidence_files=evidence(p),
                **reply,
            ):
                raise ValueError(f"Changed packet {p}")
            if guard and pending != guard["pending"]:
                raise ValueError("Inconsistent provisional history")
            if tracked and (state is None or state["risks"] != risks):
                raise ValueError("Risk state diverged")
            if idx >= offset:
                messages += 1
                if guard:
                    if budget is None:
                        budget = guard["remaining"]
                    if guard["remaining"] != budget - i:
                        raise ValueError("Rollback budget reset")
                if tracked:
                    if (
                        state["branch"] != run.name
                        or state["diagnosis_only"] != lessons
                    ):
                        raise ValueError("Wrong session or diagnostic experience")
                    panel = p / "diagnosis.jpg"
                    needed = bool(
                        i
                        and guard.get("repair")
                        and (
                            phase == "replan"
                            if director.get("replan")
                            else phase == "predict" and row["step"] == 2
                        )
                    )
                    if needed != panel.exists() or (
                        needed and digest(panel) != lessons[-1]["panel_sha256"]
                    ):
                        raise ValueError("Invalid diagnostic panel")
                    if director["kind"] == "mailbox" and read(
                        p.with_suffix(".json")
                    ) != {
                        "session": run.name,
                        "packet": p.name,
                        "answer": reply,
                    }:
                        raise ValueError("Wrong mailbox envelope")
            if phase == "replan":
                if (
                    not director.get("replan")
                    or not guard["repair"]
                    or b != committed + 1
                ):
                    raise ValueError("Unexpected restart decision")
                if idx >= offset:
                    restart_decision = {
                        "block": b,
                        "previous": info["current_history"],
                        "choice": reply["history"],
                        "reason": reply["reason"],
                    }
                continue
            if phase == "plan":
                continue
            if b != committed + 1:
                raise ValueError("Non-consecutive review")
            if phase == "predict":
                info["_s2_alarm"] = reply.get("alarm")
                predictions.append(info)
                continue
            if not predictions or predictions[0]["step"] != 2:
                raise ValueError("Missing S2 preview")
            event = info["events"]
            if guard:
                check_review(reply, guard, b, task["blocks"])
            if tracked:
                if state["actual"] != intervention(event) or state[
                    "frames"
                ] != profile.frames(b):
                    raise ValueError("Wrong reported treatment")
                for item in predictions:
                    measured = item.get("history_effect")
                    if measured is not None and measured != effect(event, item["step"]):
                        raise ValueError("Preview mismatch")
                    if "kept" in event and measured is None:
                        raise ValueError("Missing history measurement")
                risks = transition(state, reply, b)
            if reply["action"] in ("continue", "finish"):
                pending = advance(pending, reply, b) if guard else {}
                committed = b
            if idx >= offset:
                preview = predictions[0].get("preview")
                exposed = max(exposed, b, (preview or {}).get("through", 0))
                edits += len(event["edits"])
                records.append(
                    {
                        "block": b,
                        "action": reply["action"],
                        "restart": reply.get("restart"),
                        "checks": reply.get("checks"),
                        "assessment": reply["assessment"],
                        "s2_effect": predictions[0].get("history_effect"),
                        **(
                            {
                                "seen_through": exposed,
                                "preview": preview,
                                "signal": predictions[0].get("survey"),
                                "s2_alarm": predictions[0]["_s2_alarm"],
                                **(
                                    {"sampled_frames": predictions[0]["sampled_frames"]}
                                    if "sampled_frames" in predictions[0]
                                    else {}
                                ),
                                "untouched_horizon": max(
                                    0, guard["outlook"]["through"] - exposed
                                ),
                            }
                            if task.get("experiment", {}).get("continuity")
                            else {}
                        ),
                        **(
                            {
                                "view": {
                                    "s2": predictions[0]["view_trace"]["end"],
                                    "final": event["view_trace"]["end"],
                                    "camera": reply["state"]["camera"],
                                }
                            }
                            if "view_trace" in event
                            else {}
                        ),
                        "actual": intervention(event),
                        "tracking": reply.get("tracking"),
                        "forecast": reply.get("forecast"),
                        "followup": reply.get("followup"),
                    }
                )
            predictions = []
        if predictions or not records:
            raise ValueError("No terminal review")
        if i < len(runs) - 1 and tracked:
            lessons.append(diagnosis(run, log[-1]["restart"]))
            if read(run / "lessons.json") != lessons:
                raise ValueError("Wrong rollback diagnosis")
        summary.append(
            {
                "session": run.name,
                "replayed_packets": offset,
                **({"replan": restart_decision} if restart_decision else {}),
                "new_packets": messages,
                "reviews": records,
                "edits": edits,
                "remaining": budget - i if budget is not None else None,
                "effective_blocks": committed,
                "risks": risks if tracked else None,
            }
        )
    terminal = records[-1]["action"]
    if terminal not in ("finish", "abort"):
        raise ValueError("Still awaiting a terminal decision")
    frames = sum(profile.frames(i) for i in range(1, committed + 1))
    if terminal == "finish":
        release = verify_generation(last)
        if release["frames"] != frames:
            raise ValueError("Incomplete release")
    elif (last / "video.mp4").exists():
        raise ValueError("Aborted run published a movie")
    return {
        "prompt": task["goal"],
        "seed": task["seed"],
        "tracking": tracked,
        "transport": director["kind"],
        "session_check": "packet_and_envelope"
        if tracked and director["kind"] == "mailbox"
        else "unverified",
        "reviews": sum(len(s["reviews"]) for s in summary),
        "revised": sum(r["action"] == "revise" for s in summary for r in s["reviews"]),
        "rollbacks": len(runs) - 1,
        "terminal": terminal,
        "effective_frames": frames,
        "delivered_frames": frames if terminal == "finish" else 0,
        "branches": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last", type=Path)
    print(json.dumps(audit(parser.parse_args().last), ensure_ascii=False, indent=2))
