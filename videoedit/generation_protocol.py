"""Shared rules for live direction and independent release checks."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from .active import validate
from .experiment import Experiment
from .forecast import ForecastAudit
from .render import load

STATE = {"identity", "motion", "camera", "material", "risks", "next"}


@dataclass(frozen=True)
class RenderProfile:
    """Two preview checkpoints are named S2/S3 in the packet protocol."""

    fps: int = 16
    first_frames: int = 9
    next_frames: int = 12
    after_s2: int = 2
    after_s3: int = 1
    subject_tools: bool = True
    revision: bool = True

    def __post_init__(self):
        for k, v in asdict(self).items():
            if k in ("subject_tools", "revision"):
                if type(v) is not bool:
                    raise ValueError(k)
            elif type(v) is not int or v < 1:
                raise ValueError(k)
        if self.after_s2 <= self.after_s3:
            raise ValueError("The early preview must precede the late preview")

    def frames(self, b):
        return self.first_frames if b == 1 else self.next_frames


def text_fields(value, keys):
    if (
        not isinstance(value, dict)
        or set(value) != keys
        or any(
            not isinstance(v, str) or not v.strip() or len(v) > 4000
            for v in value.values()
        )
    ):
        raise ValueError(f"Expected nonempty text fields {sorted(keys)}")


def check_status(status):
    if status not in ("stable", "warning", "failure", "unknown"):
        raise ValueError("Expected stable, warning, failure or unknown")


def check(
    value,
    phase,
    block,
    total,
    category,
    step,
    profile,
    revision=None,
    experiment=None,
    request=None,
    guard=None,
    *,
    missing_masks=None,
):
    experiment = Experiment.parse(experiment)
    if not isinstance(value, dict):
        raise TypeError("Expected one JSON object")
    if phase == "plan":
        text_fields(value, {"action", "prompt", "plan", "category"})
        if experiment.literal_prompt and value["prompt"] != request:
            raise ValueError("Copy request verbatim into prompt")
        choices = ["none", "dog", "horse", "car"] if profile.subject_tools else ["none"]
        if value["action"] != "render" or value["category"] not in choices:
            raise ValueError(f"Expected render and one category from {choices}")
    elif phase == "replan":
        text_fields(value, {"action", "history", "reason"})
        if (
            not guard
            or "tracking" not in guard
            or not guard.get("repair")
            or guard["repair"]["restart"] != block
            or revision
            or value["action"] != "resume"
            or value["history"] not in experiment.history(block - 1, total, category)
        ):
            raise ValueError(
                "A restart needs a valid history choice on the current boundary"
            )
    elif phase == "predict":
        from .temporal import schedule

        raw = value.get("program")
        if not isinstance(raw, str):
            raise ValueError("Expected a pixel program string")
        code = raw.strip()
        bodies = [raw]
        if code.startswith("@"):
            bodies = [
                body
                for _, _, body in schedule(
                    code, profile.frames(block), experiment.segment_frames
                )
            ]
        if experiment.physics:
            check_status(value.get("alarm"))
        for body in bodies:
            reply = dict(value, program=body)
            if experiment.physics:
                reply.pop("alarm")
            validate(reply, block, step)
            if value["action"] != "edit":
                continue
            tool = body.strip()
            kind = tool.split(":", 1)[0] if ":" in tool else "geometry"
            if kind == "scenery" and missing_masks:
                raise ValueError(
                    "Incomplete subject masks. Choose another available tool"
                )
            if (
                kind not in experiment.available(category, block, missing_masks)
                or step not in experiment.edit_steps
            ):
                raise ValueError("Tool or edit step disabled by experiment")
            if tool.startswith(
                (
                    "surface:",
                    "memory:",
                    "field:",
                    "layers:",
                    "pose:",
                    "cabin:",
                    "scenery:",
                )
            ):
                if category == "none" or tool.split(":")[1] != category:
                    raise ValueError("Use only the planned subject class")
                if tool.startswith("memory:") and category not in ("dog", "horse"):
                    raise ValueError("Coat memory is for dog or horse only")
        if (
            revision
            and value["action"] not in ("inspect", "unresolved")
            and (
                not code
                or "".join(code.split())
                == "".join(revision["decision"]["program"].split())
            )
        ):
            raise ValueError("Revision requires a new corrective program")
    elif phase == "review":
        if guard is not None:
            from .guard import check_review

            check_review(value, guard, block, total)
            if experiment.scan_stride and value.get("forecast"):
                from .temporal import sample

                sample(
                    value["forecast"].get("scan", [1]),
                    profile.next_frames,
                    experiment.scan_stride,
                )
            extras = {"checks", "restart", "resolved"}
            if "tracking" in guard:
                extras.add("tracking")
            if "outlook" in guard:
                extras.update(("forecast", "followup"))
            value = {k: v for k, v in value.items() if k not in extras}
        text_fields(
            {k: v for k, v in value.items() if k != "state"},
            {"action", "assessment", "history"},
        )
        fields = STATE | {"contact", "wake", "status"} if experiment.physics else STATE
        text_fields(value.get("state"), fields)
        if experiment.physics:
            check_status(value["state"]["status"])
        actions = ["abort", "finish" if block == total else "continue"]
        if guard is not None:
            actions.append("rollback")
        if profile.revision and not revision and experiment.can_revise(category, block):
            actions.append("revise")
        if value["action"] not in actions:
            raise ValueError(f"Choose one action from {actions}")
        choices = (
            experiment.history(block, total, category)
            if value["action"] == "continue"
            else ["full"]
        )
        if value["history"] not in choices:
            raise ValueError(f"History choices: {choices}")
    else:
        raise ValueError("Invalid director phase")


def check_events(events, b, task, decision, history, count):
    if (events["block"], events["seed"], events["history"], events["frames"]) != (
        b,
        task["seed"],
        history,
        count,
    ):
        raise ValueError(
            "Renderer did not follow the requested block, seed, history or duration"
        )
    config = Experiment.parse(task.get("experiment"))
    if "kept" in events:
        window = config.recent_blocks
        expected = sorted(({1} if b > 1 else set()) | set(range(max(1, b - window), b)))
        if events["kept"] != expected:
            raise ValueError("Renderer did not use the configured history window")
    if history == "scene" and (
        events.get("aux") != [1, 2, config.scene_anchor or b - 1]
        or events.get("scene_gain") != config.scene_gain
        or "delta4" in events
        or not all(
            math.isfinite(events.get(f"delta{s}", 0)) and events.get(f"delta{s}", 0) > 0
            for s in (1, 2, 3)
        )
    ):
        raise ValueError("Missing scene guidance or wrong auxiliary history")
    edits = events["edits"]
    if not isinstance(edits, list) or len(edits) != int(decision["action"] == "edit"):
        raise ValueError("Missing or unsolicited pixel edit")
    for edit in edits:
        if edit.get("program") != decision["program"]:
            raise ValueError("Renderer used a different pixel program")
        if decision["program"].strip().startswith("@"):
            from .temporal import schedule

            actions = schedule(edit["program"], count, config.segment_frames)
            phases = edit.get("phases", [])
            errors = edit.get("frame_mae", [])
            allowed = set()
            for (lo, hi, _), effect in zip(actions, phases, strict=True):
                if (
                    (effect["first"], effect["last"]) != (lo, hi)
                    or len(effect["mae"]) != hi - lo + 1
                    or any(not 0 <= v <= 255 for v in effect["mae"])
                ):
                    raise ValueError("Invalid temporal edit record")
                allowed.update(range(lo, hi + 1))
            if (
                len(errors) != count
                or any(
                    not 0 <= x <= 255 or (i not in allowed and x != 0)
                    for i, x in enumerate(errors, 1)
                )
                or not any(errors)
            ):
                raise ValueError(
                    "Missing change or edit outside the specified RGB windows"
                )
        if edit["step"] != decision["step"] or not all(
            math.isfinite(edit[k]) and edit[k] > 0 for k in ("rgb_mae", "latent_rms")
        ):
            raise ValueError("Missing writeback or wrong denoise step")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence(packet):
    return {
        p.name: digest(p)
        for p in sorted(packet.iterdir())
        if p.name in ("input.json", "system.md", "stats.json") or p.suffix == ".jpg"
    }


def read(path):
    return json.loads(load(path))


def inspect_run(run, video):
    """Replay the protocol from disk, including discarded attempts. No model or network."""
    run = Path(run)
    render = run / "render"
    receipt = read(render / "receipt.json")
    task = read(render / "task.json")
    profile = RenderProfile(**task["profile"])
    experiment = Experiment.parse(task.get("experiment"))
    total = task["blocks"]
    lengths = [profile.frames(b) for b in range(1, total + 1)]
    if (
        receipt["task"] != task
        or receipt["lengths"] != lengths
        or task["fps"] != profile.fps
    ):
        raise ValueError("Inconsistent render receipt")
    log = read(run / "timeline.json")
    cursor = 0
    state, mode, category, revision = {}, "full", "none", None
    edits, revised, calls = [], [], []
    frame_hash = hashlib.sha256()

    pending = {}
    risks = {}
    tracked = task["director"].get("tracking") == 1
    forecasts = ForecastAudit(task)

    def consume(phase, b, step=0):
        nonlocal cursor
        if cursor >= len(log):
            raise ValueError("Incomplete director timeline")
        row = log[cursor]
        key = f"{cursor:04}_{phase}_{b:04}_{step}"
        if row["key"] not in (key, key + "_retry"):
            raise ValueError("Out-of-order director request")
        packet = run / "requests" / row["key"]
        reply = read(packet / "reply.json")
        info = read(packet / "input.json")
        expected = {
            "key": row["key"],
            "phase": phase,
            "block": b,
            "step": step,
            "evidence_files": evidence(packet),
            **reply,
        }
        if row != expected or not (packet / "READY").is_file():
            raise ValueError(f"Missing or changed packet {key}")
        if (info["phase"], info["block"], info.get("step", 0)) != (phase, b, step):
            raise ValueError("Wrong observation checkpoint")
        if info["images"] != sorted(p.name for p in packet.glob("*.jpg")):
            raise ValueError("Wrong observation panels")
        if (
            info["request"],
            info["state"],
            info["current_history"],
            info["revision"],
        ) != (
            task["goal"],
            state,
            mode,
            revision,
        ):
            raise ValueError("Incorrect state or revision carried forward")
        if info.get("experiment") != task.get("experiment"):
            raise ValueError("Experiment changed mid-run")
        if ("guard" in info) != bool(task["director"].get("guarded")):
            raise ValueError("Missing or unexpected guard")
        if "guard" in info and info["guard"]["pending"] != pending:
            raise ValueError("Continuity of pending checks lost")
        tracking = info.get("guard", {}).get("tracking")
        if tracked != (tracking is not None):
            raise ValueError("Missing or unexpected tracking")
        if tracked:
            from .tracking import intervention

            if tracking["risks"] != risks or tracking["frames"] != (
                profile.frames(b) if b else 0
            ):
                raise ValueError("Invalid risk state or frame count")
            if phase == "review" and tracking["actual"] != intervention(info["events"]):
                raise ValueError("Incorrect intervention record")
        forecasts.observe(info, reply)
        check(
            reply,
            phase,
            b,
            total,
            category,
            step,
            profile,
            revision,
            experiment,
            task["goal"],
            info.get("guard"),
            missing_masks=info.get("scenery_missing_frames"),
        )
        cursor += 1
        return reply, info, packet

    plan, _, _ = consume("plan", 0)
    category = plan["category"]
    if task["prompt"] != plan["prompt"] or category != task["director_category"]:
        raise ValueError("Rendered prompt or category differs from the plan")
    b = 1
    while b <= total:
        if cursor < len(log) and log[cursor]["phase"] == "replan":
            if not task["director"].get("replan"):
                raise ValueError("Unrequested replan")
            decision, _, _ = consume("replan", b)
            mode = decision["history"]
        start = cursor
        pred, info, _ = consume("predict", b, 2)
        if pred["action"] == "inspect":
            pred, info, _ = consume("predict", b, 3)
        if revision and pred["action"] != "edit":
            raise ValueError("Revision was not corrected")
        review, details, packet = consume("review", b)
        again = review["action"] == "revise"
        p = (render / "discarded" if again else render) / f"b{b:04}"
        for row in log[start : cursor - 1]:
            s = row["step"]
            source = run / "requests" / row["key"]
            expected = {
                "step": s,
                "block": b,
                **read(source / "reply.json"),
                "contact_sha256": digest(source / "contact.jpg"),
            }
            preview = read(source / "input.json")
            if (
                tracked
                and "kept" in details["events"]
                and "history_effect" not in preview
            ):
                raise ValueError("Missing history measurement")
            if tracked and "history_effect" in preview:
                from .tracking import effect

                if preview["history_effect"] != effect(read(p / "events.json"), s):
                    raise ValueError(
                        "History preview contains late or inconsistent evidence"
                    )
            if read(p / f"decision{s}.json") != expected:
                raise ValueError("Decision disagrees with the prediction packet")
        decision = read(p / f"decision{info['step']}.json")
        events = read(p / "events.json")
        check_events(events, b, task, decision, mode, profile.frames(b))
        if (
            details["events"] != events
            or details["decision"] != decision
            or read(p / "review.json") != review
        ):
            raise ValueError("Review disagrees with render")
        if (
            not (packet / "result.jpg").is_file()
            or (events["edits"] and not (packet / "effect.jpg").is_file())
            or (
                task["director"].get("contact_detail")
                and category != "none"
                and not (packet / "contact_detail.jpg").is_file()
            )
        ):
            raise ValueError("Missing review evidence")
        frames = sorted((p / "frames").glob("*.jpg"))
        if len(frames) != profile.frames(b):
            raise ValueError("Missing frames")
        for frame in frames:
            frame_hash.update(bytes.fromhex(digest(frame)))
        if again:
            revision = {
                "decision": decision,
                "assessment": review["assessment"],
                "next": review["state"]["next"],
            }
            revised.append(b)
            continue
        if review["action"] in ("abort", "rollback"):
            raise ValueError("Director aborted")
        if "guard" in details:
            from .guard import advance

            pending = advance(pending, review, b)
            if tracked:
                from .tracking import transition

                risks = transition(details["guard"]["tracking"], review, b)
        if events["edits"]:
            edits.append(
                {"block": b, "step": decision["step"], "program": pred["program"]}
            )
        if mode != "full":
            if tracked and task["director"].get("history_measurements"):
                from .tracking import effect

                status = effect(events)["status"]
                calls.append(
                    {
                        "block": b,
                        "history": mode,
                        "applied": status == "applied",
                        "measurement": status,
                    }
                )
            else:
                applied = bool(events.get("action", 0))
                if mode in ("refresh", "scene"):
                    applied = any(events.get(f"delta{s}", 0) > 0 for s in (2, 3))
                calls.append({"block": b, "history": mode, "applied": applied})
        state, mode, revision = review["state"], review["history"], None
        b += 1
    if cursor != len(log) or not total or receipt["branch"]["edits"] != edits:
        raise ValueError("Unexpected decisions or receipt mismatch")
    import imageio_ffmpeg as ff

    stream = ff.read_frames(str(video))
    try:
        meta = next(stream)
        if meta["fps"] != profile.fps or sum(1 for _ in stream) != sum(lengths):
            raise ValueError("Exported frame count or playback rate mismatch")
    finally:
        stream.close()
    return {
        "schema": 1,
        "director": task["director"],
        "adapter": receipt["adapter"],
        "blocks": total,
        "frames": sum(lengths),
        "fps": profile.fps,
        "decisions": cursor,
        "revised_blocks": revised,
        "edited_blocks": [e["block"] for e in edits],
        "history_calls": calls,
        **({"risks": risks} if tracked else {}),
        "timeline_sha256": digest(run / "timeline.json"),
        "receipt_sha256": digest(render / "receipt.json"),
        "frames_sha256": frame_hash.hexdigest(),
        "video_sha256": digest(video),
    }


def verify_generation(run):
    run = Path(run)
    actual = inspect_run(run, run / "video.mp4")
    if (run / "failed.json").exists() or actual != read(run / "manifest.json"):
        raise ValueError("Release manifest mismatch")
    return actual
