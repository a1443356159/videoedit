"""Host-side preparation for a local, trusted agent with an SSH workspace."""

import argparse
import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path, PurePosixPath

from ..director.session import put

TOOLS = ("motion", "background")


def prepare(dest, host, path, task, *, describe_tools=()):
    here = Path(__file__).parent
    selected = dict.fromkeys(describe_tools)
    if any(name not in TOOLS for name in selected):
        raise ValueError("Unknown tool description")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host) or not re.fullmatch(
        r"/?[A-Za-z0-9_][A-Za-z0-9_-]*(?:/[A-Za-z0-9_-]+)*", path
    ):
        raise ValueError("Expected SSH alias and plain directory path")
    if (
        not isinstance(task["prompt"], str)
        or not task["prompt"].strip()
        or any(
            type(task[k]) is not int
            for k in ("blocks", "limit", "seed", "audit", "fps")
        )
        or not 1 <= task["blocks"] <= task["limit"]
        or task["audit"] < 0
        or task["fps"] < 1
    ):
        raise ValueError("Check prompt, horizon, frame rate and block allowance")
    if dest.exists():
        raise FileExistsError(dest)
    api = (here / "api.md").read_text(encoding="utf8")
    api = (
        api.replace("32-block", f"{task['blocks']}-block")
        .replace("16 fps", f"{task['fps']} fps")
        .replace("96 computed", f"{task['limit']} computed")
    )
    for name in selected:
        api += "\n" + (here / f"{name}.md").read_text(encoding="utf8")
    # A different entry or a typo must never join an existing session.
    subprocess.run(
        [
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=35",
            "-oServerAliveInterval=8",
            "-oServerAliveCountMax=3",
            host,
            f"umask 077 && mkdir -p -- {shlex.quote(str(PurePosixPath(path).parent))} && mkdir -- {path} && cat >{path}/task.json",
        ],
        input=json.dumps(task, ensure_ascii=False, allow_nan=False).encode("utf8"),
        check=True,
    )
    dest.mkdir(parents=True)
    put(dest / "connection.json", {"host": host, "path": path})
    shutil.copyfile(here / "client.py", dest / "client.py")
    (dest / "api.md").write_text(api, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("host")
    p.add_argument("path")
    p.add_argument("task", type=Path)
    p.add_argument(
        "--describe-tools",
        choices=TOOLS,
        nargs="+",
        default=(),
        help="append optional API descriptions without changing the renderer",
    )
    args = p.parse_args()
    prepare(
        args.dest,
        args.host,
        args.path,
        json.loads(args.task.read_text(encoding="utf-8-sig")),
        describe_tools=args.describe_tools,
    )
