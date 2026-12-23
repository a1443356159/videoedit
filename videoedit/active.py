"""Single-trajectory correction. Agent replies arrive via files or a trusted wrapper."""

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from .observe import observe
from .pixels import parse
from .render import dispatch, load, save


def validate(reply, block, step):
    if not isinstance(reply, dict) or set(reply) != {
        "action",
        "evidence",
        "preserve",
        "prediction",
        "program",
    }:
        raise ValueError("Expected exactly the fields in system.md")
    if any(
        type(v) != str or len(v) > 6000 or (k != "program" and not v.strip())
        for k, v in reply.items()
    ):
        raise ValueError("Missing evidence, constraints or expected outcome")
    act = reply["action"]
    if act not in ("edit", "keep", "inspect", "unresolved") or (act == "inspect" and step != 2):
        raise ValueError("Invalid action at this step")
    if act == "edit":
        if reply["program"].strip().startswith(("pose:", "cabin:")):
            from .pose import parameters

            parameters(reply["program"], block)
        else:
            parse(reply["program"], min(block - 1, 2))
        if reply["program"].strip().startswith("memory:") and block < 4:
            raise ValueError("Commit the first three blocks before a material recall")
    elif reply["program"]:
        raise ValueError("Only edit may change pixels")
    return reply


class Control:
    def __init__(self, folder, blocks, first_step=2, timeout=180, command=None):
        self.folder = Path(folder).resolve()
        self.blocks = set(blocks)
        self.first = first_step
        self.timeout = timeout
        self.command = command
        self.memory = []
        self.pending = None
        self.folder.mkdir(parents=True, exist_ok=False)

    def wants(self, b, s):
        return b in self.blocks and (s == self.first or (s == 3 and self.pending == b))

    def decide(self, run, b, s):
        if not self.wants(b, s):
            raise ValueError("Decision outside the control schedule")
        self.pending = None
        key = f"b{b:04}s{s}"
        request = self.folder / key
        observe(run, b, s, request, self.memory[-6:])
        for attempt in range(2):
            try:
                reply = self.read_reply(request, b, s)
                break
            except ValueError as exc:
                if attempt:
                    raise
                # No new generation or future observation between syntax attempts.
                retry = self.folder / (key + "_retry")
                shutil.copytree(request, retry, ignore=shutil.ignore_patterns("READY"))
                old = load(request.with_suffix(".json"))
                save(retry / "error.json", {"error": str(exc), "previous": old[:12000]})
                with (retry / "system.md").open("a", encoding="utf8") as f:
                    f.write(
                        "\nFix the invalid reply described in error.json. Same evidence, one retry.\n"
                    )
                (retry / "READY").touch()
                request = retry
        entry = dict(block=b, step=s, **reply)
        entry["contact_sha256"] = hashlib.sha256((request / "contact.jpg").read_bytes()).hexdigest()
        self.memory.append(entry)
        save(Path(run) / f"b{b:04}" / f"decision{s}.json", entry)
        if reply["action"] == "inspect":
            self.pending = b
        return reply["program"] or None

    def read_reply(self, request, b, s):
        key = request.name
        print("REQUEST", key, flush=True)
        response = self.folder / (key + ".json")
        if self.command:
            result = subprocess.run(
                [*self.command, str(request)],
                timeout=self.timeout,
                check=True,
                stdout=subprocess.PIPE,
                encoding="utf-8",
            )
            response.write_text(result.stdout, encoding="utf8")
        deadline = time.monotonic() + self.timeout
        while not response.is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(f"Missing response {key}")
            time.sleep(0.25)
        return validate(json.loads(load(response)), b, s)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("task")
    a.add_argument("out")
    a.add_argument("mailbox")
    a.add_argument("--parent")
    a.add_argument("--blocks", nargs="+", required=True, type=int)
    a.add_argument("--step", type=int, choices=[2, 3], default=2)
    a.add_argument("--timeout", type=int, default=180)
    a.add_argument("--command", nargs=argparse.REMAINDER)
    q = a.parse_args()
    task = json.loads(load(q.task))
    if not set(q.blocks) <= set(range(1, task["blocks"] + 1)) or not {2, 3} <= set(
        task.get("previews", [2, 3])
    ):
        a.error("Need valid block numbers and step 2,3 previews")
    controller = Control(q.mailbox, q.blocks, q.step, q.timeout, q.command)
    dispatch(task, q.out, parent=q.parent, controller=controller)


if __name__ == "__main__":
    main()
