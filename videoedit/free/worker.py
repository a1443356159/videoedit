"""Private, local, trusted Python jobs only. Never expose this process to a network."""

import contextlib
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

from ..adapters.wan import Wan
from ..director.session import Session, name_of, put, read


def main(path):
    os.umask(0o077)
    root = path.resolve()
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise ValueError("Use an owner-only directory")
    task = read(root / "task.json")
    w = Wan(task["prompt"])
    api = Session(root / "data", task, w)
    ws = root / "workspace"
    ws.mkdir(exist_ok=True)
    sys.path.insert(0, str(ws))
    os.chdir(ws)
    activity = time.monotonic()
    print("ready", flush=True)
    while not (root / "stop").exists() and not (root / "data" / "final.json").exists():
        todo = sorted(root.glob("*.ready"))
        if not todo:
            if time.monotonic() - activity > 720:
                print("idle timeout", flush=True)
                return
            time.sleep(0.25)
            continue
        request = todo[0]
        key = name_of(request.stem)
        request.replace(root / (key + ".busy"))
        folder = root / key
        out = folder / "out"
        out.mkdir()
        ok = False
        with (
            (folder / "log").open("w", buffering=1) as stream,
            contextlib.redirect_stdout(stream),
            contextlib.redirect_stderr(stream),
        ):
            try:
                runpy.run_path(
                    str(folder / "job.py"),
                    init_globals={"video": api, "out": out},
                    run_name="__main__",
                )
                ok = True
            except (Exception, SystemExit):  # noqa: BLE001 - report script errors to the caller
                traceback.print_exc()
            finally:
                os.chdir(ws)
                print("remaining", api.remaining)
        put(folder / "done.json", {"ok": ok, "remaining": api.remaining})
        print(key, ok, api.remaining, flush=True)
        activity = time.monotonic()
    if task.get("audit", 0) and (root / "data" / "final.json").is_file():
        name = read(root / "data" / "final.json")["name"]
        # Never expose audit frames through the generation API.
        target = root / "audit"
        target.mkdir()
        w.restore([api._path(name, i) for i in range(1, api.blocks + 1)], api.seed)
        for i in range(api.blocks + 1, api.blocks + 1 + task.get("audit", 0)):
            p = target / f"b{i:04}"
            p.mkdir()
            w.block(p, i, None, ())
        put(target / "done.json", {"name": name})
        print("sealed", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
