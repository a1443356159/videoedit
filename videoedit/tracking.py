"""Trajectory state. Only accepted reviews advance it, including during prefix replay."""

import math
import re
import shutil
from pathlib import Path

from .generation_protocol import digest, read


def effect(events, step=4):
    """Report changes measured *through* the requested step, never later refinements."""
    mode = events["history"]
    values = {
        k: events[k] for k in ("kept", "aux", "rewritten", "action") if k in events
    }
    deltas = {
        f"delta{i}": events[f"delta{i}"]
        for i in range(1, step + 1)
        if f"delta{i}" in events
    }
    values.update(deltas)
    if mode == "full":
        status = "unaltered"
    elif mode == "clean":
        rms = events.get("read_rms")
        if rms is not None:
            values["read_rms"] = rms
        status = "unknown" if rms is None else "applied" if rms > 0 else "zero"
    elif mode in ("refresh", "scene"):
        if mode == "refresh" and events.get("refresh_skipped"):
            status = "skipped"
        else:
            status = (
                "unknown"
                if not deltas
                else "applied"
                if max(deltas.values()) > 0
                else "zero"
            )
    else:
        status = "unknown"
    if any(
        not math.isfinite(v) or v < 0
        for v in (*deltas.values(), values.get("read_rms", 0))
    ):
        raise ValueError("Invalid history measurement")
    return {"mode": mode, "status": status, **values}


def intervention(events):
    return {"history": effect(events), "edits": events["edits"]}


def applied(actual):
    return bool(actual["edits"]) or actual["history"]["status"] == "applied"


def transition(tracking, reply, b):
    """Pure reduction, shared by live validation, prefix restoration and offline audit."""
    records = tracking["risks"].copy()
    if reply["action"] not in ("continue", "finish"):
        if "tracking" in reply:
            raise ValueError("Only accepted blocks may update tracking")
        return records
    updates = reply.get("tracking")
    if not isinstance(updates, dict) or len(updates) > 24:
        raise ValueError("Review requires tracking object, {} when no updates")
    actual = tracking["actual"]
    for key, change in updates.items():
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", key):
            raise ValueError("Use a stable lowercase risk id")
        old = records.get(key)
        if not isinstance(change, dict) or set(change) != {
            "axis",
            "status",
            "frames",
            "evidence",
            "next",
        }:
            raise ValueError("Expected axis, status, frames, evidence, next per risk")
        axis, status, frames = (change[x] for x in ("axis", "status", "frames"))
        if axis not in reply["checks"] or (old and old["axis"] != axis):
            raise ValueError("Risk axis must match an existing check and remain stable")
        if status not in ("watch", "prevent", "monitor", "clear"):
            raise ValueError("Expected watch, prevent, monitor or clear")
        if (
            not isinstance(frames, list)
            or not frames
            or any(
                type(i) is not int or not 1 <= i <= tracking["frames"] for i in frames
            )
        ):
            raise ValueError("Cite local final frame numbers for the current block")
        for k in ("evidence", "next"):
            if not isinstance(change[k], str) or not 0 < len(change[k].strip()) <= 900:
                raise ValueError("Give evidence and a next check or closure rationale")
        reopened = bool(old and old["status"] == "clear")
        previous = None if reopened else old
        treated = previous.get("treated") if previous else None
        if status == "clear":
            if (
                not previous
                or reply["checks"][axis] != "pass"
                or (previous["status"] == "prevent" and not applied(actual))
            ):
                raise ValueError(
                    "Clear only a prior risk with comparable passing evidence"
                )
            if previous["status"] == "prevent":
                raise ValueError(
                    "Confirm execution with monitor before later comparable evidence"
                )
        if status == "prevent" and (
            reply["history"] == "full" or reply["action"] != "continue"
        ):
            raise ValueError(
                "Prevent requires immediate next-block history intervention"
            )
        if status == "monitor":
            if applied(actual):
                treated = {"block": b, **actual}
            elif not treated or (previous and previous["status"] == "prevent"):
                raise ValueError("No measured intervention to monitor")
        if (
            previous
            and previous["status"] == "prevent"
            and status not in ("monitor", "prevent")
        ):
            raise ValueError(
                "Confirm the actual change or take a different preventive action"
            )
        if previous and previous["status"] == "monitor" and status == "watch":
            raise ValueError("Preserve monitoring until comparable evidence clears it")
        records[key] = {
            **change,
            "origin": old["origin"] if old else b,
            "updated": b,
            "recurrences": (old["recurrences"] if old else 0) + int(reopened),
            "treated": treated,
        }
    for key, entry in tracking["risks"].items():
        if entry["status"] == "prevent" and key not in updates:
            raise ValueError(f"Account for scheduled intervention {key}")
    return records


def diagnosis(run, restart):
    """Whitelisted old-branch evidence only. Do not ship state, forecasts or transcripts."""
    log = read(run / "timeline.json")
    attempts = []
    seen = 0
    for row in log:
        if row["phase"] != "review" or row["block"] < restart:
            continue
        packet = run / "requests" / row["key"]
        info = read(packet / "input.json")
        events = info["events"]
        if "survey" in events:
            seen = max(seen, info["guard"]["outlook"]["seen_through"])
        if (
            events["edits"]
            or events["history"] != "full"
            or row["action"] in ("rollback", "revise")
        ):
            attempts.append(
                {
                    "block": row["block"],
                    "action": row["action"],
                    "checks": row["checks"],
                    **intervention(events),
                }
            )
    last = log[-1]
    panel = run / "requests" / last["key"] / "result.jpg"
    return {
        "source": run.name,
        "failed_block": last["block"],
        **({"seen_through": seen} if seen else {}),
        "restart": restart,
        "panel_sha256": digest(panel),
        "assessment": last["assessment"],
        "suggestion": last["state"]["next"],
        "attempts": attempts,
    }


def attach_panel(packet, source, lesson):
    source = Path(source)
    log = read(source / "timeline.json")
    panel = source / "requests" / log[-1]["key"] / "result.jpg"
    if digest(panel) != lesson["panel_sha256"]:
        raise ValueError("Changed diagnostic evidence")
    shutil.copyfile(panel, packet / "diagnosis.jpg")
