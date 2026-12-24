"""Matched continuation of an accepted director prefix. Research only, never a release."""

import argparse
import math
from pathlib import Path

from videoedit.generation_protocol import read
from videoedit.media import ordered, write_streams
from videoedit.render import save
from videoedit.replay import confirm_blocks


def clip(x, bound):
    return round(max(-bound, min(bound, x)), 2)


def forecast_shift(view):
    """Extrapolate only supported matches, never flip on one weak observation."""

    def reliable(row):
        return (
            row.get("points", 0) >= 12
            and row.get("spread", 1) < 0.03
            and "shift" in row
        )

    last = [r for _, r in view["recent"][-2:]]
    now = view["end"]
    if len(last) < 2 or not all(map(reliable, last)):
        return now["shift"] if reliable(now) else 0.0
    a, b = (r["shift"] for r in last)
    speed = max(-0.02, min(0.02, b - a))
    if not reliable(now):
        return b + speed if a * b > 0 else 0.0
    x = now["shift"]
    return x + 2 * speed if (x - b) * speed > 0 else x


class Feedback:
    def __init__(self, args):
        self.args = args
        self.history = "full"
        self.observation = {}

    def wants(self, b, step):
        return step == 2

    def clearance(self, view):
        """Nearest gap across a support interval in units of subject height."""
        end = view["end"]
        for weight, gap, slope in view["ridges"]:
            if weight >= 140 and abs(slope) < 0.15 and -0.04 <= gap <= 0.46:
                off = self.args.span * end["aspect"]
                return gap - off * abs(slope - end.get("tilt", slope))

    def decide(self, out, b, step, *, diagnostics):
        view = diagnostics["view_trace"]
        self.observation = {"prediction": view}
        ref, end = view["origin"], view["end"]
        if self.args.no_pixels:
            return None
        if not ref and b == self.args.cut + 1:
            raise ValueError("No reliable reference. Choose a complete accepted view")
        if not ref or not end or view["valid"] < 9:
            return None
        dx = clip((0.5 - end["cx"]) * 300, 15)
        zoom = clip((ref["width"] - end["width"]) * 210, 15)
        shift = end.get("shift")
        if shift is None or end["spread"] > 0.045:
            shift = 0
        drift = shift + clip(view["slope"].get("shift", 0), 0.02)
        if self.args.predict:
            drift = shift = forecast_shift(view)
        steer = clip(-drift * 416 * end["width"] * self.args.strength, 15)
        if self.args.tangent:
            axis = 0
            if "tilt" in ref and "tilt" in end:
                axis = clip(
                    330 * (ref["tilt"] - end["tilt"])
                    - 75 * view["slope"].get("tilt", 0),
                    32,
                )
            rel = diagnostics["motion"].get("relative_xy")
            sign = self.args.direction
            gain = max(0, clip((3 - rel[0] * sign) * 7, 19)) if rel and sign else 0
            dx = clip(dx - 0.45 * gain * sign, 17)
            by = f"{axis}*(x-0.5)*ramp(y/0.48)"
            bx = f"{dx}-{sign * gain}*ramp((y-0.17)/0.60)"
            if self.args.pace:
                # Project a partial block ahead. Reposition the surroundings when
                # supported local flow indicates loss of relative progress.
                rate = view["slope"]
                lead = clip(rate.get("cx", 0), 0.025)
                speed = rel[0] * sign if rel else None
                gain = (
                    max(0, clip((self.args.pace - speed) * 6, 22))
                    if rel and sign
                    else 0
                )
                dx = clip(
                    (ref["cx"] - end["cx"] - 0.45 * lead) * 350 - 0.17 * gain * sign, 20
                )
                elev = clip((ref["cy"] - end["cy"]) * 150, 8)
                axis = clip(axis + sign * max(-8, min(12, 145 * sign * shift)), 34)
                by = f"({elev}+{axis}*(x-0.5))*ramp(y/0.48)"
                bx = f"{dx}-{sign * gain}*ramp((y-0.16)/0.42)"
            sy = by
            sx = f"{dx}+{zoom}*(u-0.5)+{steer}*sin(3.14159*clip(u))"
            dy = 0.0
            if self.args.perspective:
                # The same infinitesimal perspective transform on both layers.
                # Recenter at the subject instead of stretching the near edge.
                k = clip(0.65 * axis + 220 * shift, 44)
                off = f"(x-{end['cx']})"
                persp = f"{k}*{off}"
                by = f"({axis}*{off}+{persp}*(y-{end['cy']})*0.58)*ramp(y/0.48)"
                sy = by
                bx += f"+{persp}*{off}"
                sx += f"+{persp}*{off}"
            if self.args.corridor is not None:
                gap = self.clearance(view)
                if gap is not None:
                    height = end["width"] * 416 / end["aspect"]
                    dy = clip((gap - self.args.corridor) * height * 0.55, 9)
                    sy = f"{by}+{dy * 0.55}"
                    by = f"{by}-{dy * 0.45}*ramp((y-0.3)/0.29)"
            if abs(dx) + abs(zoom) + abs(steer) + abs(axis) + gain + abs(dy) < 0.5:
                return None
            return (
                f"layers:{self.args.category}:{sx},"
                f"{sy}+{zoom}*(v-0.9)/{ref['aspect']},{bx},{by}"
            )
        if abs(dx) + abs(zoom) + abs(steer) < 0.5:
            return None
        return (
            f"field:{self.args.category}:{dx}+{zoom}*(u-0.5)+{steer}*sin(3.14159*clip(u)),"
            f"{zoom}*(v-0.9)/{ref['aspect']},{dx},0"
        )

    def review(self, path, b):
        event = read(path / "events.json")
        view = event["view_trace"]
        projected = view["end"].get("shift", 0) + clip(
            view["slope"].get("shift", 0), 0.02
        )
        assist = abs(projected) > 0.03 and view["end"].get("spread", 1) < 0.03
        self.history = (
            "scene" if self.args.guide or (self.args.adaptive and assist) else "full"
        )
        save(
            path / "feedback.json",
            dict(
                **self.observation,
                next_history=self.history,
                final=view,
                edits=event["edits"],
            ),
        )
        print("view", b, view["end"], self.history, flush=True)
        return True


def main():
    from videoedit.adapters.self_forcing import render

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cut", type=int, required=True)
    p.add_argument("--stop", type=int, default=32)
    p.add_argument("--anchor", type=int, required=True)
    p.add_argument("--strength", type=float, default=1.15)
    p.add_argument("--no-pixels", action="store_true")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--guide", action="store_true")
    modes.add_argument("--adaptive", action="store_true")
    p.add_argument("--tangent", action="store_true")
    p.add_argument("--perspective", action="store_true")
    p.add_argument(
        "--corridor", type=float, help="Target gap below contact in subject heights"
    )
    p.add_argument("--pace", type=float, default=0)
    p.add_argument(
        "--span", type=float, default=0, help="Half support width in subject widths"
    )
    p.add_argument(
        "--predict",
        action="store_true",
        help="Lead consistent internal motion by two blocks",
    )
    p.add_argument("--direction", type=int, choices=(-1, 0, 1), default=0)
    a = p.parse_args()
    if (
        a.corridor is not None or a.pace or a.direction or a.perspective
    ) and not a.tangent:
        p.error("Ground constraints require --tangent")
    if not 0 <= a.pace <= 24 or (a.pace and not a.direction):
        p.error("Use a direction and a speed in [0,24] at width 416")
    if a.corridor is not None and not 0 < a.corridor < 0.46:
        p.error("Choose a visible near boundary gap")
    if not 0 <= a.span <= 0.5 or (a.span and a.corridor is None):
        p.error("Use --span in [0,0.5] with --corridor")
    if not math.isfinite(a.strength) or a.strength < 0:
        p.error("Invalid steering strength")
    src = a.parent.resolve()
    if (src / "probe.json").is_file():
        prior = read(src / "probe.json")
        if (
            prior.get("kind") != "view_diagnostic"
            or not (src / "common.json").is_file()
        ):
            p.error("Use a verified view diagnostic or a director session")
        task = prior["task"]
    else:
        src = src / "render"
        task = read(src / "task.json")
    if not (1 <= a.anchor <= a.cut < a.stop <= task["blocks"]):
        p.error("Choose a valid accepted reference, prefix and endpoint")
    a.category = task["director_category"]
    if a.category == "none" or ((a.guide or a.adaptive) and a.cut < 4):
        p.error("A tracked subject is required. Auxiliary guidance needs B1–B4")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for b in range(1, a.cut + 1):
        name = f"b{b:04}"
        if not (src / name / "latent.pt").is_file():
            raise ValueError("Uncommitted prefix")
        event = read(src / name / "events.json")
        if event["seed"] != task["seed"] or event["prompt_key"] != "base":
            raise ValueError("Mixed source seed or prompt")
        (out / name).symlink_to(src / name, target_is_directory=True)
    task.update(
        blocks=a.stop,
        previews=[2],
        experiment={
            "view_anchor": a.anchor,
            "physics": True,
            "diagnostics": True,
            "history_tools": ["scene"] if a.guide or a.adaptive else [],
            "scene_gain": 0.82,
            "pixel_tools": [] if a.no_pixels else ["layers" if a.tangent else "field"],
        },
    )
    plan = {
        "start": a.cut + 1,
        "timeline": [
            {"first": 1, "last": a.stop, "seed": task["seed"], "prompt": task["prompt"]}
        ],
    }
    save(
        out / "probe.json",
        {
            "kind": "view_diagnostic",
            "task": task,
            "plan": plan,
            "args": {k: str(v) for k, v in vars(a).items()},
        },
    )
    render(task, plan, out, prefix=src, controller=Feedback(a))
    verified = confirm_blocks(src, out, a.cut + 1, render_dirs=True)
    save(out / "common.json", {"verified": verified})
    write_streams(
        [ordered(out, [9] + [12] * (a.stop - 1))], out / "probe.mp4", task["fps"], None
    )


if __name__ == "__main__":
    main()
