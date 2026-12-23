"""Rebuild a director prefix from source decisions, checking observations before reuse."""

import argparse
from pathlib import Path

from .generate import TextToVideo
from .generation_protocol import (
    RenderProfile,
    digest,
    evidence,
    read,
    verify_generation,
)
from .render import save


class Prefix:
    """Recompute model and tool state. Never read a suffix reply to direct the new branch."""

    def __init__(self, prior, start, agent=None):
        self.prior = Path(prior).resolve()
        self.task = read(self.prior / "render/task.json")
        if type(start) is not int or not 1 <= start <= self.task["blocks"] + 1:
            raise ValueError("Invalid restart block")
        self.start = start
        self.transport = self.task["director"]
        if self.transport.get("guarded"):
            self.guard_for = self.original_guard
        self.agent = agent
        self.index = 0
        self.log = []
        for row in read(self.prior / "timeline.json"):
            if row["block"] >= start:
                break
            self.log.append(row)
        if not self.log or self.log[0]["phase"] != "plan":
            raise ValueError("No plan to restore")
        last = self.log[-1]
        if start > 1 and (
            last["block"] != start - 1
            or last["phase"] != "review"
            or last["action"] not in ("continue", "finish")
        ):
            raise ValueError("Restart needs a complete prefix")

    @property
    def replaying(self):
        return self.index < len(self.log)

    def retry_error(self):
        # The invalid transport answer is never executed. Rebuild the accepted request.
        key = self.log[self.index]["key"]
        if key.endswith("_retry"):
            return read(self.prior / "requests" / key / "input.json")["retry_error"]
        return None

    def original_guard(self, block, packet):
        if not self.replaying:
            raise RuntimeError("Unexpected request after guarded replay")
        return read(self.prior / "requests" / packet.name / "input.json")["guard"]

    def __call__(self, packet):
        if self.index == len(self.log):
            if self.agent is None or read(packet / "input.json")["block"] < self.start:
                raise ValueError("Unexpected request after replay")
            return self.agent(packet)
        row = self.log[self.index]
        # Retry packets reflect a failed model/transport call, not a new observation.
        if packet.name != row["key"]:
            raise RuntimeError(f"Noncanonical packet at {packet.name}")
        original = self.prior / "requests" / packet.name
        for p in [original, packet]:
            seen = evidence(p)
            if seen != row["evidence_files"]:
                keys = set(seen) | set(row["evidence_files"])
                changed = sorted(
                    k for k in keys if seen.get(k) != row["evidence_files"].get(k)
                )
                raise RuntimeError(f"Replay differs at {p.name}: {changed}")
        reply = read(original / "reply.json")
        if row != dict(
            key=packet.name,
            phase=row["phase"],
            block=row["block"],
            step=row["step"],
            evidence_files=evidence(original),
            **reply,
        ):
            raise RuntimeError("Changed source decision")
        self.index += 1
        return reply

    def model(self, root, **kwargs):
        t = self.task
        return TextToVideo(
            self,
            root=root,
            seed=t["seed"],
            blocks=t["blocks"],
            profile=RenderProfile(**t["profile"]),
            config=t.get("experiment"),
            **kwargs,
        )


def confirm_blocks(source, branch, stop, *, render_dirs=False):
    """Check source and regenerated JPEGs and tensor contents before altering history."""
    verified = []
    roots = [Path(d) if render_dirs else Path(d) / "render" for d in (source, branch)]
    require_latent = (roots[0] / "b0001/latent.pt").is_file()
    for b in range(1, stop):
        left, right = [d / f"b{b:04}" for d in roots]
        if require_latent or any((p / "latent.pt").exists() for p in (left, right)):
            import torch

            old, new = [
                torch.load(p / "latent.pt", weights_only=True, map_location="cpu")
                for p in (left, right)
            ]
            if not torch.equal(old, new):
                raise RuntimeError(f"Latent mismatch at block {b}")
        photos = [
            [digest(f) for f in sorted((p / "frames").glob("*.jpg"))]
            for p in (left, right)
        ]
        if not photos[0] or photos[0] != photos[1]:
            raise RuntimeError(f"Frame mismatch at block {b}")
        verified.append(b)
    return verified


def audit(source, root):
    original = verify_generation(source)
    replay = Prefix(source, original["blocks"] + 1)
    video = replay.model(root).generate(replay.task["goal"])
    run = video.parent
    report = verify_generation(run)
    if (
        replay.index != len(replay.log)
        or report["frames_sha256"] != original["frames_sha256"]
    ):
        raise RuntimeError("Replay did not reproduce the source")
    checks = confirm_blocks(source, run, replay.start)
    result = {
        "packets": replay.index,
        "blocks": checks,
        "frames": report["frames"],
        "frames_sha256": report["frames_sha256"],
        "video_identical": (report["video_sha256"] == original["video_sha256"]),
    }
    save(run / "replay.json", result)
    print(run, result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    audit(args.source, args.root)
