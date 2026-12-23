"""Recover a timed-out director without carrying decisions over to different evidence."""

import argparse
from pathlib import Path

from .generate import TextToVideo, mailbox, submit_reply
from .generation_protocol import evidence, read
from .render import save


class Recovery:
    def __init__(self, prior):
        self.transport = {"kind": "mailbox"}
        self.prior = Path(prior).resolve()
        if read(self.prior / "failed.json")["error"] != "TimeoutError":
            raise ValueError("Only timed-out runs can be recovered")
        self.task = read(self.prior / "render/task.json")
        if self.task["director"]["kind"] != "mailbox":
            raise ValueError("Recovery requires an attached director")
        self.log = read(self.prior / "timeline.json")
        self.count = 0

    def __call__(self, path):
        if self.count < len(self.log):
            row = self.log[self.count]
            original = self.prior / "requests" / row["key"]
            if (
                path.name != row["key"]
                or evidence(path) != row["evidence_files"]
                or evidence(original) != row["evidence_files"]
            ):
                raise ValueError(f"Replay differs at {path.name}. Refusing to reuse a decision")
            reply = read(original / "reply.json")
            if any(row[k] != v for k, v in reply.items()):
                raise ValueError("Source timeline mismatch")
            submit_reply(path, reply)
            self.count += 1
            if self.count == len(self.log):
                save(
                    path.parent.parent / "recovery.json",
                    {"source": self.prior.name, "verified_packets": self.count},
                )
            return reply
        return mailbox(path, timeout=1800)

    def resume(self, root):
        task = self.task
        model = TextToVideo(
            self, root=root, seed=task["seed"], blocks=task["blocks"], config=task.get("experiment")
        )
        return model.generate(task["goal"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    import contextlib
    import sys

    with contextlib.redirect_stdout(sys.stderr):
        output = Recovery(args.prior).resume(args.root)
    print(output, flush=True)


if __name__ == "__main__":
    main()
