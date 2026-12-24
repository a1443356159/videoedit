"""Prospective motion forecasts. A prediction is always relative to withholding future edits."""

CHECKS = ("view", "identity", "action", "physics", "scene", "material", "artifact")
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


def check_forecast(f, block, through, axes=AXES):
    if not isinstance(f, dict) or set(f) != KEYS or through <= block:
        raise ValueError(
            "Forecast requires risk, present, target, onset, act, last, fallback, evidence, trigger"
        )
    risks = f["risk"]
    if (
        not isinstance(risks, dict)
        or set(risks) != set(axes)
        or not all(valid_block(x, 0, 100) for x in risks.values())
    ):
        raise ValueError(f"Provide separate integer percentages for {axes}")
    present = f["present"]
    if (
        not isinstance(present, list)
        or not all(x in axes for x in present)
        or len(present) != len(set(present))
    ):
        raise ValueError("List only the already failing axes")
    if f["target"] not in axes or not valid_block(f["fallback"], 1, block):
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


def ledger_entry(block, horizon, total, f, retrospective, events=None, checks=None):
    entry = {
        "issued": block,
        "through": min(total, block + horizon),
        "post_rollback": retrospective,
        "forecast": f,
    }
    if events is not None:
        entry["observed"] = observation(events)
        if "survey" in events and checks is not None:
            entry["passed"] = [a for a in CHECKS if checks[a] == "pass"]
            entry["survey"] = events["survey"]
    return entry


def packet(ledger, b, horizon, total, retrospective, rolling=False, experiment=None):
    active = [row for row in ledger if row["issued"] < b <= row["through"]]
    due = [
        row["issued"]
        for row in active
        if b
        in (row["forecast"]["act"], row["forecast"]["last"], row["forecast"]["onset"])
    ]
    if rolling:
        # Only the newest plan can steer. Earlier risk deadlines remain in force.
        active = [
            dict(
                row, forecast={k: v for k, v in row["forecast"].items() if k != "path"}
            )
            for row in active[:-1]
        ] + active[-1:]
        if active and active[-1]["issued"] not in due:
            due.append(active[-1]["issued"])
    extra = {}
    if (experiment or {}).get("continuity"):
        extra = {
            "axes": list(CHECKS),
            "lookahead": min(experiment.get("lookahead", 0), total - b, horizon),
        }
        seen = max(
            (row["issued"] + row["forecast"]["preview"] for row in ledger), default=0
        )
        extra["seen_through"] = max(b, seen)
        if experiment.get("scan_stride"):
            extra["scan_stride"] = experiment["scan_stride"]
        if ledger and "passed" in ledger[-1]:
            refs = {}
            for axis in CHECKS:
                bs = [r["issued"] for r in ledger if axis in r.get("passed", ())]
                if bs:
                    refs[axis] = [bs[0], bs[-1]]
            extra["references"] = refs
            # Do not repeat a full set of measurements for every active forecast.
            extra["appearance"] = {
                str(r["issued"]): {
                    stage: v["appearance"] for stage, v in r["survey"].items()
                }
                for r in ledger
                if r["issued"] in refs.get("material", [])
            }
            active = [
                {k: v for k, v in r.items() if k not in ("passed", "survey")}
                for r in active
            ]
    return {
        **extra,
        **({"rolling": True} if rolling else {}),
        "through": min(total, b + horizon),
        "post_rollback": retrospective,
        "active": active,
        "due": due,
    }


def check_outlook(reply, info, block):
    if reply.get("action") == "continue":
        forecast = reply.get("forecast")
        if info.get("rolling"):
            if not isinstance(forecast, dict):
                raise ValueError("Expected rolling forecast")
            forecast = forecast.copy()
            path = forecast.pop("path", None)
            if not isinstance(path, list) or len(path) != info["through"] - block:
                raise ValueError("Plan all remaining steps in the forecast horizon")
            for step in path:
                if (
                    not isinstance(step, list)
                    or len(step) != 3
                    or not all(
                        isinstance(s, str) and s.strip() and len(s) <= 200 for s in step
                    )
                ):
                    raise ValueError(
                        "Each step needs three short goals for scene, subject, camera"
                    )
        axes = AXES
        if "axes" in info:
            if info["axes"] != list(CHECKS) or not isinstance(forecast, dict):
                raise ValueError("Expected continuity forecast")
            axes = CHECKS
            forecast = forecast.copy()
            if info.get("scan_stride"):
                # The generation protocol validates intervals against the backend profile.
                forecast.pop("scan", None)
            plan = forecast.pop("relation", None)
            if not isinstance(plan, str) or not plan.strip() or len(plan) > 1000:
                raise ValueError(
                    "Describe the projected subject, camera and scene relationship"
                )
            if forecast.pop("basis", None) not in ("direct", "inferred", "unknown"):
                raise ValueError("State evidence basis")
            event = forecast.pop("event", None)
            if event is not None and (
                not isinstance(event, str) or event not in reply.get("tracking", {})
            ):
                raise ValueError("Link forecast only to a tracked event")
            preview = forecast.pop("preview", None)
            if not valid_block(preview, 0, info["lookahead"]) or preview == 1:
                raise ValueError("Choose 0 or 2..lookahead preview blocks")
        check_forecast(forecast, block, info["through"], axes)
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


class ForecastAudit:
    """Reconstruct exactly the information available before each decision."""

    def __init__(self, task):
        director = task["director"]
        self.experiment = task.get("experiment") or {}
        self.seed = task.get("seed")
        self.view_anchor = (task.get("experiment") or {}).get("view_anchor", 0)
        self.subject = task.get("director_category", "none") != "none"
        self.views = []
        self.origin = None
        self.total = task["blocks"]
        self.horizon = director.get("forecast", 0)
        self.rolling = director.get("rolling", False)
        if (
            (
                self.experiment.get("continuity")
                and (director.get("tracking") != 1 or self.horizon not in (2, 3, 4))
            )
            or type(self.rolling) is not bool
            or (self.rolling and not (director.get("tracking") == 1 and self.horizon))
            or type(self.horizon) is not int
            or not 0 <= self.horizon <= 8
            or (self.horizon and not director.get("guarded"))
        ):
            raise ValueError("Invalid guarded forecast configuration")
        self.measured = director.get("forecast_observations")
        self.retrospective = False
        self.ledger = []
        self.profile = task.get("profile", {})
        self.previous = {}

    def observe(self, info, reply):
        stride = self.experiment.get("scan_stride", 0)
        if stride and info["phase"] == "predict":
            from .temporal import observation

            count = self.profile[
                "first_frames" if info["block"] == 1 else "next_frames"
            ]
            if info.get("sampled_frames") != observation(
                self.previous, info["step"], count, stride
            ):
                raise ValueError("Frame selection diverged from the prior forecast")
        self.previous = reply
        if self.view_anchor and self.subject and info["phase"] in ("predict", "review"):
            review = info["phase"] == "review"
            b = info["block"]
            view = (info["events"] if review else info).get("view_trace")
            if (
                not isinstance(view, dict)
                or view.get("anchor") != self.view_anchor
                or view.get("recent") != self.views
                or (b <= self.view_anchor and view.get("origin") != {})
                or (self.origin is not None and view.get("origin") != self.origin)
            ):
                raise ValueError("View reference or committed measurements changed")
            if b > self.view_anchor:
                self.origin = view["origin"]
            if review and reply["action"] == "continue":
                if b == self.view_anchor and "last_valid" in view:
                    self.origin = view["end"] if view["last_valid"] else {}
                self.views = (self.views + [[b, view["current"]]])[-4:]
        guard = info.get("guard", {})
        if not self.horizon:
            if "outlook" in guard:
                raise ValueError("Unexpected forecast")
            return
        b = info["block"]
        self.retrospective |= bool(guard.get("repair"))
        if guard.get("outlook") != packet(
            self.ledger,
            b,
            self.horizon,
            self.total,
            self.retrospective,
            self.rolling,
            self.experiment,
        ):
            raise ValueError("Forecast origin or active ledger changed")
        if self.experiment.get("continuity") and info["phase"] == "predict":
            n = self.ledger[-1]["forecast"]["preview"] if self.ledger else 0
            meta = info.get("preview") or {}
            if (
                bool(meta) != bool(n)
                or ("future.jpg" in info["images"]) != bool(n)
                or n
                and (
                    meta.get("source") != b - 1
                    or meta.get("history") != "full"
                    or meta.get("seed") != self.seed
                    or any(
                        not isinstance(v, str) or len(v) != 64
                        for v in meta.get("rgb_sha256", [])
                    )
                    or meta.get("through") != b + n - 1
                    or len(meta.get("rgb_sha256", [])) != n
                )
            ):
                raise ValueError("Preview inconsistent with frozen forecast")
        if info["phase"] == "review" and reply.get("action") == "continue":
            if "forecast" not in reply:
                raise ValueError("Continuing review lacks forecast")
            self.ledger.append(
                ledger_entry(
                    b,
                    self.horizon,
                    self.total,
                    reply["forecast"],
                    self.retrospective,
                    info["events"] if self.measured else None,
                    reply.get("checks"),
                )
            )
