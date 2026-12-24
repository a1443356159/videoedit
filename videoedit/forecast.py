"""Prospective motion forecasts. A prediction is always relative to withholding future edits."""

AXES = ("view", "motion", "framing")
KEYS = {
    "risk",
    "present",
    "target",
    "onset",
    "act",
    "last",
    "fallback",
    "evidence",
    "trigger",
}


def valid_block(b, first, stop):
    return type(b) is int and first <= b <= stop


def check_forecast(f, block, through):
    if not isinstance(f, dict) or set(f) != KEYS or through <= block:
        raise ValueError(
            "Forecast requires risk, present, target, onset, act, last, fallback, evidence, trigger"
        )
    risks = f["risk"]
    if (
        not isinstance(risks, dict)
        or set(risks) != set(AXES)
        or not all(valid_block(x, 0, 100) for x in risks.values())
    ):
        raise ValueError(
            "Provide separate integer percentages for view, motion and framing"
        )
    present = f["present"]
    if (
        not isinstance(present, list)
        or not all(x in AXES for x in present)
        or len(present) != len(set(present))
    ):
        raise ValueError("List only the already failing axes")
    if f["target"] not in AXES or not valid_block(f["fallback"], 1, block):
        raise ValueError("Choose one target and an observed fallback block")
    for key in ("act", "last", "onset"):
        if f[key] is not None and not valid_block(f[key], block + 1, through):
            raise ValueError(f"Expected {key} within the future window or null")
    if f["act"] is not None and (
        (f["last"] is None and f["target"] not in present)
        or (f["last"] is not None and f["last"] < f["act"])
    ):
        raise ValueError(
            "An intervention must be inside its proposed opportunity window"
        )
    for key in ("trigger", "evidence"):
        if not isinstance(f[key], str) or not f[key].strip() or len(f[key]) > 1200:
            raise ValueError("Ground forecast and observable trigger in the prefix")


def check_programs(actions, category, start, stop):
    from .pixels import parse
    from .pose import parameters

    if not isinstance(actions, list):
        raise TypeError("Expected a sequence of actions")
    first = start
    for row in actions:
        if not isinstance(row, dict) or set(row) != {"block", "program", "scene"}:
            raise ValueError("Action requires block, program and scene")
        b, code, scene = row["block"], row["program"], row["scene"]
        if (
            not valid_block(b, first, stop)
            or type(scene) is not bool
            or (scene and b < 5)
            or not isinstance(code, str)
            or not (code.strip() or scene)
        ):
            raise ValueError("Invalid, duplicate or out-of-order action")
        first = b + 1
        code = code.strip()
        if not code:
            continue
        if ":" in code:
            tool, subject, _ = code.split(":", 2)
            if (
                tool not in ("pose", "cabin", "field", "layers", "scenery")
                or subject != category
                or category == "none"
            ):
                raise ValueError("Unexpected program or category")
            if tool in ("pose", "cabin"):
                parameters(code, b)
                continue
        parse(code, min(b - 1, 2))


def check_plan(plan, category, cut, horizon):
    if not isinstance(plan, dict) or set(plan) != KEYS | {"actions"}:
        raise ValueError("Missing forecast or actions")
    check_forecast({k: plan[k] for k in KEYS}, cut, cut + horizon)
    actions = plan["actions"]
    check_programs(actions, category, cut + 1, cut + horizon)
    if (actions[0]["block"] if actions else None) != plan["act"]:
        raise ValueError("First program must match the prospective decision")


def observation(events):
    """Accepted history only. Preserve measurement support and missing values."""
    result = {
        "history": events["history"],
        "edits": [
            {"step": e["step"], "program": e["program"]} for e in events["edits"]
        ],
    }
    motion = events.get("motion") or {}
    if motion:
        result["motion"] = {
            key: motion[key]
            for key in (
                "mask_frames",
                "tracked_pairs",
                "clearance_ltrb_first_last",
                "subject_xy",
                "background_xy",
                "relative_xy",
                "relative_mad",
            )
            if key in motion
        }
    flow = (events.get("local_flow") or {}).get("current")
    if flow:
        result["flow"] = flow
    return result


def ledger_entry(block, horizon, total, f, retrospective, events=None):
    entry = {
        "issued": block,
        "through": min(total, block + horizon),
        "post_rollback": retrospective,
        "forecast": f,
    }
    if events is not None:
        entry["observed"] = observation(events)
    return entry


def packet(ledger, b, horizon, total, retrospective):
    active = [row for row in ledger if row["issued"] < b <= row["through"]]
    due = [
        row["issued"]
        for row in active
        if b
        in (row["forecast"]["act"], row["forecast"]["last"], row["forecast"]["onset"])
    ]
    return {
        "through": min(total, b + horizon),
        "post_rollback": retrospective,
        "active": active,
        "due": due,
    }


def check_outlook(reply, info, block):
    if reply.get("action") == "continue":
        check_forecast(reply.get("forecast"), block, info["through"])
    elif "forecast" in reply:
        raise ValueError("Only a continuing branch issues a new forecast")
    if reply.get("action") in ("continue", "finish") and info["due"]:
        text = reply.get("followup")
        if not isinstance(text, str) or not text.strip() or len(text) > 1200:
            raise ValueError(
                "Explain response or deferral for forecasts due now in followup"
            )
    elif "followup" in reply:
        raise ValueError("Followup only belongs on a due continue/finish review")
