"""Prompt in, video out. The director owns planning, live control and release."""

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict
from pathlib import Path

from .client import parse_text, request
from .experiment import Experiment
from .generation_protocol import (
    RenderProfile,
    check,
    check_events,
    digest,
    evidence,
    inspect_run,
    read,
)
from .media import export
from .observe import observe, review_panels
from .render import dispatch, load, save


def _tracking(path):
    file = path / "input.json"
    return read(file).get("guard", {}).get("tracking") if file.exists() else None


def mailbox(path, timeout=600):
    target = path.with_suffix(".json")
    deadline = time.monotonic() + timeout
    while not target.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(f"No director reply for {path.name}")
        time.sleep(0.25)
    data = parse_text(load(target))
    tracking = _tracking(path)
    if tracking:
        if data.get("session") != path.parent.parent.name or data.get("packet") != path.name:
            raise ValueError("Stale mailbox envelope")
        return data["answer"]
    return data


def submit_reply(packet, answer, *, session=None):
    """Validate a mailbox reply, then publish it atomically without overwriting."""
    packet = Path(packet)
    if not (packet / "READY").is_file() or (packet / "reply.json").exists():
        raise ValueError("Not a pending packet")
    info = read(packet / "input.json")
    tracking = info.get("guard", {}).get("tracking")
    if tracking:
        run = packet.resolve().parent.parent
        if (session != tracking["branch"] or session != run.name
                or (run / "rollback.json").exists() or (run / "failed.json").exists()):
            raise ValueError("Missing or stale branch session")
    check(
        answer,
        info["phase"],
        info["block"],
        info["blocks"],
        info["plan"].get("category", "none"),
        info.get("step", 0),
        RenderProfile(**info["profile"]),
        info["revision"],
        info.get("experiment"),
        info["request"],
        info.get("guard"),
        missing_masks=info.get("scenery_missing_frames"),
    )
    tmp = packet.parent / f".{uuid.uuid4().hex}.tmp"
    try:
        save(tmp, {"session": session, "packet": packet.name, "answer": answer}
             if tracking else answer)
        os.link(tmp, packet.with_suffix(".json"))
    finally:
        tmp.unlink(missing_ok=True)


def agent_from_env():
    command = os.getenv("VIDEOEDIT_DIRECTOR")
    if command:
        args = json.loads(command)
        if not isinstance(args, list) or not args or not all(isinstance(x, str) for x in args):
            raise ValueError("VIDEOEDIT_DIRECTOR must be a JSON argv array")

        def call(path):
            tracking = _tracking(path)
            if tracking:
                # An external wrapper may still have persistent storage. Do not attest isolation.
                with tempfile.TemporaryDirectory() as tmp:
                    dest = Path(tmp) / "packet"
                    dest.mkdir()
                    for filename in evidence(path):
                        shutil.copyfile(path / filename, dest / filename)
                    (dest / "READY").touch()
                    return parse_text(subprocess.run(
                        [*args, str(dest)], env=dict(os.environ, VIDEOEDIT_SESSION=tracking["branch"]),
                        check=True, timeout=600, stdout=subprocess.PIPE, encoding="utf8",
                    ).stdout)
            return parse_text(
                subprocess.run(
                    [*args, str(path)],
                    check=True,
                    timeout=600,
                    stdout=subprocess.PIPE,
                    encoding="utf8",
                ).stdout
            )

        call.transport = {"kind": "command"}
        return call
    model, url = os.getenv("VIDEOEDIT_MODEL"), os.getenv("VIDEOEDIT_URL")
    if not model or not url:
        raise ValueError(
            "Configure a director via VIDEOEDIT_DIRECTOR or VIDEOEDIT_MODEL and VIDEOEDIT_URL, or attach a live mailbox"
        )

    def call_endpoint(path):
        info = read(path / "input.json")
        packet = {"input": info, "images": info["images"]}
        raw = request(
            path,
            packet,
            load(path / "system.md"),
            model,
            url,
            "VIDEOEDIT_API_KEY" if os.getenv("VIDEOEDIT_API_KEY") else None,
            2800,
            600,
        )
        return parse_text(raw)

    call_endpoint.transport = {"kind": "chat_completions", "model": model}
    return call_endpoint


class Director:
    def __init__(self, prompt, folder, agent, blocks, seed, profile, experiment):
        self.folder = Path(folder)
        self.agent = agent
        self.blocks = range(1, blocks + 1)
        self.total = blocks
        self.seed = seed
        self.prompt = prompt
        self.plan = {}
        self.category = "none"
        self.profile = profile
        self.experiment = experiment
        self.state = {}
        self.revision = None
        self.history = "full"
        self.memory = []
        self.pending = None
        self.committed = 0
        self.log = []
        self.track = bool(getattr(agent, "transport", {}).get("tracking"))
        if experiment.continuity and not (self.track and getattr(agent, "transport",{}).get("forecast") in (2,3,4)):
            raise ValueError(
                "Continuity requires tracking and a forecast horizon of 2..4"
            )
        self.system = load(Path(__file__).parent / "prompts/director.md")

    def ask(self, phase, b, step=0, extra=None, prepare=None):
        error = ""
        if getattr(self.agent, "replaying", False):
            error=self.agent.retry_error()
        for attempt in range(int(bool(error)),2):
            key = f"{len(self.log):04}_{phase}_{b:04}_{step}" + ("_retry" if attempt else "")
            path = self.folder / key
            if prepare:
                prepare(path)
                if self.experiment.view_anchor and phase in ("predict", "review"):
                    from .observe import view_panel

                    trace = extra.get("events", extra).get("view_trace")
                    kind = "frames" if phase == "review" else f"step{step}"
                    view_panel(path.parent.parent / "render", b, kind, trace, path)
            else:
                path.mkdir()
            if self.revision and phase == "predict":
                shutil.copyfile(self.rejected / "result.jpg", path / "rejected.jpg")
                if (self.rejected / "contact_detail.jpg").is_file():
                    shutil.copyfile(self.rejected / "contact_detail.jpg", path / "rejected_contact.jpg")
            old = json.loads(load(path / "input.json")) if (path / "input.json").exists() else {}
            if self.experiment.lookahead and phase == "predict" and b>1:
                prior = path.parent.parent / "render" / f"b{b-1:04}"
                if (prior / "future.json").is_file():
                    old["preview"] = read(prior / "future.json")
                    shutil.copyfile(prior / "future.jpg", path / "future.jpg")
            info = {
                **old,
                "phase": phase,
                "request": self.prompt,
                "block": b,
                "blocks": self.total,
                "fps": self.profile.fps,
                "profile": asdict(self.profile),
                "duration_seconds": (
                    self.profile.frames(1) + (self.total - 1) * self.profile.frames(2)
                )
                / self.profile.fps,
                "plan": self.plan,
                "state": self.state,
                "current_history": self.history,
                "next_history_choices": self.experiment.history(b, self.total, self.category),
                "experiment": self.experiment.data(),
                "available_pixel_tools": self.experiment.available(self.category, b),
                "revision": self.revision,
                "can_revise": self.profile.revision
                and not self.revision
                and phase == "review"
                and self.experiment.can_revise(self.category, b),
                "images": sorted(x.name for x in path.glob("*.jpg")),
                **(extra or {}),
            }
            if phase == "predict":
                if info.get("scenery_missing_frames"):
                    info["available_pixel_tools"] = self.experiment.available(self.category, b, info["scenery_missing_frames"])
                info["remaining_steps"] = (
                    self.profile.after_s2 if step == 2 else self.profile.after_s3
                )
            if (path / "stats.json").exists():
                info["stats"] = json.loads(load(path / "stats.json"))
            if error:
                info["retry_error"] = error
            if hasattr(self.agent, "guard_for"):
                if self.track and not getattr(self.agent, "replaying", False):
                    info["guard"] = self.agent.guard_for(b, path, info)
                else:
                    info["guard"] = self.agent.guard_for(b, path)
                    if self.track:
                        source = getattr(self.agent, "source", self.agent)
                        diagnostic = source.prior / "requests" / key / "diagnosis.jpg"
                        if diagnostic.is_file():
                            shutil.copyfile(diagnostic, path / diagnostic.name)
                if self.track:
                    info["images"] = sorted(x.name for x in path.glob("*.jpg"))
            save(path / "input.json", info)
            system = self.system
            if "guard" in info:
                system += "\n" + load(Path(__file__).parent / "prompts/guard.md")
                if "outlook" in info["guard"]:
                    protocol = "continuity" if self.experiment.continuity else "forecast"
                    system += "\n" + load(Path(__file__).parent / f"prompts/{protocol}.md")
                    if info["guard"]["outlook"].get("rolling"):
                        system += "\n" + load(Path(__file__).parent / "prompts/rolling.md")
            if self.track:
                system += "\n" + load(Path(__file__).parent / "prompts/tracking.md")
            if phase == "review" and "contact_detail.jpg" in info["images"]:
                system += (
                    "\nInspect contact_detail.jpg alongside the full frames. Track each foot "
                    "or wheel through adjacent frames, including ground contact and release. "
                    "Distinguish blur and rim light from a second moving endpoint. Cite local "
                    "frames in assessment. Mark uncertain current anatomy or slip in checks "
                    "as watch/unknown. For confirmed damage revise, roll back or abort."
                )
            if phase == "replan":
                system += "\n" + load(Path(__file__).parent / "prompts/replan.md")
            if phase == "predict":
                system += "\n\nPrediction tool instructions\n" + load(path / "system.md")
            (path / "system.md").write_text(
                system + "\n" + self.experiment.instruction(), encoding="utf8"
            )
            files = evidence(path)
            if not getattr(self.agent, "replaying", False):
                (path / "READY").touch()
                print("DIRECTOR", path.resolve(), file=sys.stderr, flush=True)
            try:
                answer = self.agent(path)
                save(path / "reply.json", answer)
                (path / "READY").touch(exist_ok=True)
                check(
                    answer,
                    phase,
                    b,
                    self.total,
                    self.category,
                    step,
                    self.profile,
                    self.revision,
                    self.experiment,
                    self.prompt,
                    info.get("guard"),
                    missing_masks=info.get("scenery_missing_frames"),
                )
            except (ValueError, SyntaxError, TypeError) as exc:
                if attempt:
                    raise
                error = str(exc)[:500]
                continue
            self.log.append(
                {
                    "key": key,
                    "phase": phase,
                    "block": b,
                    "step": step,
                    "evidence_files": files,
                    **answer,
                }
            )
            tmp = self.folder.parent / "timeline.tmp"
            save(tmp, self.log)
            tmp.replace(tmp.with_name("timeline.json"))
            return answer
        raise RuntimeError("Director did not return a valid decision")

    def start(self):
        self.plan = self.ask("plan", 0)
        self.category = self.plan["category"]
        self.task = {
            "id": "directed",
            "experiment": self.experiment.data(),
            "director": getattr(
                self.agent,
                "transport",
                {"kind": "mailbox" if self.agent is mailbox else "callback"},
            ),
            "goal": self.prompt,
            "prompt": self.plan["prompt"],
            "seed": self.seed,
            "blocks": self.total,
            "profile": asdict(self.profile),
            "fps": self.profile.fps,
            "previews": [2, 3],
            "director_category": self.category,
        }
        return self.task

    def before_history(self, b):
        """At a rewind, reopen the read decision but never mutate the accepted prefix."""
        if not self.task["director"].get("replan") or self.revision:
            return
        if getattr(self.agent, "replaying", False):
            source = getattr(self.agent, "source", self.agent)
            if source.log[source.index]["phase"] != "replan":
                return
        elif (getattr(self.agent, "repair", None) or {}).get("restart") != b:
            return

        def prepare(path):
            path.mkdir()
            if b > 1:
                key = self.log[-1]["key"]
                shutil.copyfile(self.folder / key / "result.jpg", path / "prefix.jpg")

        msg = self.ask(
            "replan",
            b,
            extra={
                "restart_choices": self.experiment.history(
                    b - 1, self.total, self.category
                ),
            },
            prepare=prepare,
        )
        self.history = msg["history"]

    def wants(self, b, s):
        return s == 2 or (s == 3 and self.pending == b)

    def decide(self, run, b, s, *, diagnostics=None):
        if (
            b not in self.blocks
            or b != self.committed + 1
            or not self.wants(b, s)
            or (self.memory and self.memory[-1]["block"] == b and s == 2)
        ):
            raise RuntimeError("Out-of-order prediction request")
        metrics = Path(run) / f"b{b - 1:04}" / "metrics.json"
        indices = None
        if self.experiment.scan_stride:
            from .temporal import observation

            indices = observation(
                self.log[-1], s, self.profile.frames(b), self.experiment.scan_stride
            )
        reply = self.ask(
            "predict",
            b,
            s,
            extra={
                "previous_metrics": read(metrics) if metrics.exists() else {},
                **(diagnostics or {}),
            },
            prepare=lambda path: observe(
                run, b, s, path, self.memory[-6:], ready=False, indices=indices
            ),
        )
        self.pending = b if reply["action"] == "inspect" else None
        image = self.folder / self.log[-1]["key"] / "contact.jpg"
        entry = {
            "block": b,
            "step": s,
            **reply,
            "contact_sha256": digest(image),
        }
        self.memory.append(entry)
        save(Path(run) / f"b{b:04}" / f"decision{s}.json", entry)
        if self.revision and reply["action"] == "unresolved":
            raise RuntimeError("Director could not correct the rejected block")
        return reply["program"] or None

    def review(self, p, b):
        if (
            self.pending
            or b != self.committed + 1
            or not self.memory
            or self.memory[-1]["block"] != b
        ):
            raise RuntimeError("Missing decision before review")
        events = read(p / "events.json")
        count = self.profile.frames(b)
        check_events(events, b, self.task, self.memory[-1], self.history, count)

        answer = self.ask(
            "review",
            b,
            extra={"decision": self.memory[-1], "events": events},
            prepare=lambda path: review_panels(
                p, b, self.total, count, self.memory[-1], path,
                contacts=self.category != "none" and self.task["director"].get("contact_detail", False),
            ),
        )
        save(p / "review.json", answer)
        if hasattr(self.agent, "reviewed"):
            self.agent.reviewed(p, b, answer)
        if answer["action"] == "abort":
            raise RuntimeError("Director declined release. See review.json")
        if answer["action"] == "revise":
            self.revision = {
                "decision": self.memory[-1],
                "assessment": answer["assessment"],
                "next": answer["state"]["next"],
            }
            self.rejected = self.folder / self.log[-1]["key"]
            self.memory = [m for m in self.memory if m["block"] < b]
            discarded = p.parent / "discarded"
            discarded.mkdir(exist_ok=True)
            p.rename(discarded / p.name)
            return False
        self.state, self.history = answer["state"], answer["history"]
        self.revision = None
        self.committed = b
        return True


class TextToVideo:
    """Bind the agent and renderer once. Each call gets independent private state."""

    def __init__(
        self,
        agent=None,
        *,
        root="runs",
        blocks=40,
        seed=91403,
        renderer=dispatch,
        profile=None,
        config=None,
    ):
        if profile is None:
            profile = RenderProfile()
        if type(blocks) is not int or blocks < 1:
            raise ValueError("Need at least one video block")
        if type(seed) is not int or seed < 0:
            raise ValueError("Expected a nonnegative integer seed")
        if renderer is dispatch and profile != RenderProfile():
            raise ValueError("The built-in renderer has fixed timing and capabilities")
        self.profile = profile
        self.experiment = Experiment.parse(config)
        if self.experiment.view_anchor >= blocks:
            raise ValueError("The view reference must precede the final block")
        self.root = Path(root).resolve()
        self.agent = agent if agent is not None else agent_from_env()
        self.blocks, self.seed, self.renderer = blocks, seed, renderer

    def generate(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Expected a video prompt")
        run = self.root / uuid.uuid4().hex
        folder = run / "requests"
        folder.mkdir(parents=True)
        director = Director(
            prompt, folder, self.agent, self.blocks, self.seed, self.profile, self.experiment
        )
        try:
            task = director.start()
            self.renderer(task, run / "render", controller=director)
            if director.committed != self.blocks or director.log[-1]["action"] != "finish":
                raise RuntimeError("Video was not released by the director")
            tmp = run / "pending.mp4"
            export([run / "render"], tmp)
            manifest = inspect_run(run, tmp)
            save(run / "manifest.json", manifest)
            out = run / "video.mp4"
            tmp.replace(out)
            return out
        except Exception as exc:
            save(run / "failed.json", {"stage": len(director.log), "error": type(exc).__name__})
            raise


def add_arguments(parser):
    parser.add_argument("prompt")
    parser.add_argument("--root", default="runs")
    parser.add_argument("--blocks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=91403)
    parser.add_argument("--config", type=Path, help="JSON experiment settings")
    parser.add_argument(
        "--mailbox", action="store_true", help="Attach a running independent director"
    )


def run_cli(q):
    model = TextToVideo(
        mailbox if q.mailbox else None, root=q.root, blocks=q.blocks, seed=q.seed, config=q.config
    )
    with contextlib.redirect_stdout(sys.stderr):
        out = model.generate(q.prompt)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    run_cli(parser.parse_args())
