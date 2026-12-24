"""Isolated VBench workers for equal-length diagnostic probes. Never update release scores."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from evaluate_official import DIMS, sha
from summarize_official import SUITES, extract, write


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--clips", type=int, required=True)
    p.add_argument("--dimensions", nargs="+", choices=DIMS, default=DIMS)
    q = p.parse_args()
    work = q.work.resolve()
    files = {}
    for path in q.inputs:
        key = path.parent.name if path.name == "probe.mp4" else path.stem
        path = path.resolve(strict=True)
        # VBench-Long splits clip ids at "_". Avoid merging different inputs.
        name = f"{key.replace('_', '-')}-0.mp4"
        if name in files:
            p.error("Clip names must remain distinct after replacing '_' with '-'")
        files[name] = sha(path)
        for folder in ("whole", "filtered_clips"):
            link = work / folder / name
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(path)
            if link.resolve() != path:
                raise ValueError("Use an empty or matching destination")
    meta = work / "diagnostics.json"
    if meta.exists() and json.loads(meta.read_text()) != files:
        raise ValueError("Diagnostic inputs changed")
    for sub in ("whole", "filtered_clips"):
        if {f.name for f in (work / sub).glob("*.mp4")} != set(files):
            raise ValueError("Unexpected diagnostic files")
    meta.write_text(json.dumps(files, indent=2))
    failed = []
    for suite in SUITES:
        data = {n: {"name": n, "sha256": files[n]} for n in files}
        for dim in q.dimensions:
            logfile = work / f"{suite}-{dim}.log"
            if not (work / "scores" / suite / (dim + "_eval_results.json")).exists():
                print(suite, dim, flush=True)
                with logfile.open("w") as log:
                    r = subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).with_name("evaluate_official.py")),
                            str(q.src),
                            ".",
                            str(work),
                            "diagnostics",
                            "--worker",
                            suite,
                            dim,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if r.returncode:
                    failed.append((suite, dim))
                    print(
                        "FAILED", logfile.read_text(errors="replace")[-450:], flush=True
                    )
                    continue
            for n, values in extract(work, suite, dim, files, clips=q.clips).items():
                data[n].update(values)
        if not any(s == suite for s, _ in failed):
            write(work / (suite + ".csv"), list(data.values()))
    if failed:
        raise SystemExit(failed)


if __name__ == "__main__":
    main()
