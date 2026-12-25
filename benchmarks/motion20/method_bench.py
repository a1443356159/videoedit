"""VBench and VBench-Long on submitted videos, grouped by unambiguous original file IDs."""

import argparse
import re
import time
from pathlib import Path, PurePosixPath

from method_metrics import write_csv
from method_run import checked, put, read
from summarize_official import DIMS, SUITES, extract


def summarize(folder):
    items = read(folder / "videos.json")
    rows = []
    for suite in SUITES:
        by_file = {
            name: {"id": Path(name).stem, "suite": suite, "sha256": sha}
            for name, sha in items.items()
        }
        for dim in DIMS:
            values = extract(folder, suite, dim, items)
            for name, parts in values.items():
                by_file[name].update(parts)
        rows.extend(by_file.values())
    write_csv(folder / "scores.csv", rows)
    return rows


def schedule(root, keys, host, base, group, code="eval", arms="ABCD"):
    if not re.fullmatch("[ABCDE]+", arms) or len(arms) != len(set(arms)):
        raise ValueError("Supply distinct study arms")
    for segment in (base, group, code):
        if ".." in segment or not re.fullmatch(
            r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", segment
        ):
            raise ValueError("Bad scoring path")
    folder = root / "benchmarks" / group
    folder.mkdir(exist_ok=True, parents=True)
    server = base + "/benchmarks/" + group

    def remote(cmd):
        return checked(
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=35",
            host,
            "cd longvideo_repair && " + cmd,
        )

    manifest = {}
    for key in keys:
        for a in arms:
            r = read(root / (key + a) / "receipt.json")
            if not r.get("selection"):
                continue
            if not re.fullmatch(re.escape(base) + "/work/g[a-f0-9]{12}", r["path"]):
                raise ValueError("Check task source")
            manifest[key + a] = {
                "path": "../../work/"
                + PurePosixPath(r["path"]).name
                + "/data/final.mp4",
                "sha256": r["sha256"],
            }
    if not manifest:
        return
    if (folder / "manifest.json").exists() and read(
        folder / "manifest.json"
    ) != manifest:
        raise ValueError("Changed scoring inputs")
    if (folder / "scores.csv").exists():
        if not (folder / "manifest.json").exists():
            raise ValueError("Missing scoring manifest")
        return
    put(folder / "manifest.json", manifest)
    if not (folder / "job.json").exists():
        remote(f"mkdir -p {server}")
        checked(
            "scp",
            "-q",
            str(folder / "manifest.json"),
            f"{host}:longvideo_repair/{server}/",
        )
        script = base + "/" + code
        job = remote(
            f"if mkdir {server}/lock 2>/dev/null; then "
            f"sbatch --parsable --output={base}/logs/{group}-%j.log "
            f"{script}/benchmarks/motion20/method_vbench.sh {script} "
            f'"$PWD/agentlab/active/director/eval" {server} '
            + " ".join(manifest)
            + f" > {server}/job; fi; cat {server}/job"
        )
        if not job.isdigit():
            raise ValueError(job)
        put(folder / "job.json", {"job": job})
    job = read(folder / "job.json")["job"]
    if not job.isdigit():
        raise ValueError("Missing Slurm id")
    print(group, "score", job, flush=True)
    while remote(f"squeue -h -u $USER -o %i | grep -x {job} || true"):
        time.sleep(38)
    for name in ("videos.json", "scores"):
        checked("scp", "-qr", f"{host}:longvideo_repair/{server}/{name}", str(folder))
    if read(folder / "videos.json") != {
        k + ".mp4": v["sha256"] for k, v in manifest.items()
    }:
        raise ValueError("Scoring batch mismatch")
    summarize(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("group")
    p.add_argument("keys", nargs="+")
    p.add_argument("--host", required=True)
    p.add_argument("--base", default="agentlab/method1")
    p.add_argument("--code", default="eval")
    p.add_argument("--arms", default="ABCD")
    a = p.parse_args()
    if any(not k.isalnum() for k in a.keys):
        raise SystemExit("Invalid ID")
    schedule(a.root, a.keys, a.host, a.base, a.group, a.code, a.arms)
