"""Run a trusted script in one already allocated private Python workspace."""

import json
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

HOME = Path(__file__).resolve().parent
RUN = HOME / "recent.txt"


def call(args):
    for n in range(5):
        p = subprocess.run(
            [
                args[0],
                "-oBatchMode=yes",
                "-oServerAliveInterval=8",
                "-oServerAliveCountMax=3",
                "-oConnectTimeout=10",
                *args[1:],
            ],
            capture_output=True,
            check=False,
        )
        if p.returncode == 0:
            return p.stdout.decode("utf8", errors="replace")
        time.sleep(1 + n)
    raise RuntimeError(p.stderr.decode("utf8", errors="replace")[-500:])


def main():
    cfg = json.loads((HOME / "connection.json").read_text(encoding="utf-8-sig"))
    host, path = cfg["host"], cfg["path"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", host) or not re.fullmatch(
        r"[A-Za-z0-9_/.-]+", path
    ):
        raise ValueError("Invalid connection")

    def remote(cmd):
        return call(
            [
                "ssh",
                host,
                f"cd {path} && " + cmd,
            ]
        )

    if len(sys.argv) < 2:
        raise SystemExit("Usage: python client.py FILE.py [--async] | --wait")
    if sys.argv[1] == "--wait":
        key = RUN.read_text().strip()
    else:
        key = "j" + uuid.uuid4().hex[:16]
        work = HOME / key
        work.mkdir()
        RUN.write_text(key)
        remote(f"mkdir -m700 -p {key}")
        call(
            [
                "scp",
                "-q",
                str(Path(sys.argv[1]).resolve()),
                f"{host}:{path}/{key}/job.py",
            ]
        )
        remote(f"if [ ! -e {key}.busy ]; then touch {key}.ready; fi")
        print("submitted", key, flush=True)
        if "--async" in sys.argv:
            return
    if not re.fullmatch("j[a-f0-9]{16}", key):
        raise ValueError("Invalid job id")
    work = HOME / key
    for _ in range(28):
        if (
            remote(
                f"for i in $(seq 1 50); do if test -f {key}/done.json; then echo done; break; fi; sleep 1; done"
            ).strip()
            == "done"
        ):
            break
    else:
        raise TimeoutError("Use --wait to check again")
    call(
        [
            "scp",
            "-qr",
            f"{host}:{path}/{key}/out",
            f"{host}:{path}/{key}/log",
            f"{host}:{path}/{key}/done.json",
            str(work),
        ]
    )
    print((work / "log").read_text(encoding="utf8", errors="replace")[-3200:])
    print("files", work / "out")
    if not json.loads((work / "done.json").read_text())["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
