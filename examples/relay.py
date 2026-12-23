"""Host relay for a single assigned session. stdout contains the current packet only.
Run within the renderer environment. Never auto-follow a rollback.
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path

from videoedit.generate import submit_reply
from videoedit.generation_protocol import read


def receive(root, branch, key, answer, timeout=60):
    run = root / branch
    if run.parent.resolve() != root.resolve() or not run.name.isalnum():
        raise ValueError("Invalid session")
    if key:
        if Path(key).name != key or not key.startswith(tuple("0123456789")):
            raise ValueError("Invalid request")
        submit_reply(run / "requests" / key, answer, session=branch)
        if answer["action"] in ("abort", "finish", "rollback"):
            return {"submitted": answer["action"]}
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if any(
            (run / f).exists()
            for f in ("failed.json", "rollback.json", "manifest.json")
        ):
            return {"closed": True}
        for marker in sorted((run / "requests").glob("*/READY"), reverse=True):
            p = marker.parent
            if (p / "reply.json").exists() or p.with_suffix(".json").exists():
                continue
            info = read(p / "input.json")
            if info["guard"]["tracking"]["branch"] != branch:
                raise ValueError("Session mismatch")
            return {
                "key": p.name,
                "info": info,
                "system": (p / "system.md").read_text(),
                "panels": {
                    name: base64.b64encode((p / name).read_bytes()).decode("ascii")
                    for name in info["images"]
                },
            }
        time.sleep(0.25)
    return {"wait": True}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("root", type=Path)
    a.add_argument("branch")
    a.add_argument("key", nargs="?")
    args = a.parse_args()
    answer = json.load(sys.stdin) if args.key else None
    print(json.dumps(receive(args.root, args.branch, args.key, answer)))
