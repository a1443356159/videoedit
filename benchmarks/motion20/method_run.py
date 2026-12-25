"""Run an isolated, trusted Codex generator against one Slurm renderer. No results in its prompt."""

import argparse
import hashlib
import json
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agent_usage import counts

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from videoedit.free.experience import provision
from videoedit.free.prepare import prepare
from videoedit.free.session import put, read

NEW = {
    "n01": "One continuous photorealistic fixed camera shot of a baker arranging loaves at a counter. The baker picks up one small cardboard box by its sides, carries it across the counter, places it on a wooden shelf, releases both hands and steps away. Keep the shelf, hands and the same single box visible. Realistic weight and contact. Natural indoor lighting.",
    "n02": "One continuous realistic elevated tracking shot of a single small white motorboat moving steadily through a gentle bend in a wide river. Follow from its rear quarter. Show the entire boat, bow and continuous wake, steady forward progress, ripples, tree reflections and the river banks. Clear afternoon light.",
}


def cases():
    rows = read(Path(__file__).with_name("cases.json"))["cases"]
    result = {item["id"]: item for item in rows}
    for i, prompt in NEW.items():
        for j, seed in enumerate([49327, 49328]):
            result[i + str(j)] = {"prompt": prompt, "seed": seed}
    return result


def checked(*args):
    if args[0] in ("ssh", "scp"):
        args = (
            args[0],
            "-oServerAliveInterval=8",
            "-oServerAliveCountMax=3",
            "-oBatchMode=yes",
            "-oConnectTimeout=35",
            *args[1:],
        )
    for attempt in range(6):
        try:
            r = subprocess.run(
                args,
                text=True,
                capture_output=True,
                encoding="utf8",
                errors="replace",
                check=False,
                timeout=240 if args[0] == "scp" else 75,
            )
        except subprocess.TimeoutExpired:
            if attempt == 5:
                raise
            time.sleep(2 * (attempt + 1))
            continue
        if not r.returncode:
            return r.stdout.strip()
        if r.returncode not in (255, 1) or attempt == 5:
            raise RuntimeError(r.stderr[-500:] + r.stdout[-300:])
        time.sleep(2 * (attempt + 1))


def command_agent(cwd, prompt, log, trusted=False):
    cli = shutil.which("codex.cmd" if os.name == "nt" else "codex")
    if not cli:
        raise RuntimeError("Install a local Codex CLI for this driver")
    # Host permission profile is supplied explicitly by the trusted operator.
    cmd = [cli, "exec", "--skip-git-repo-check", "--json"]
    if trusted:
        cmd += ["-s", "danger-full-access", "-c", "approval_policy=never"]
    cmd.append("-")
    meta = {"start": time.time()}
    with log.with_suffix(".err").open("wb") as err, log.open("wb") as out:  # noqa: SIM117
        with subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            env=dict(os.environ, PYTHONUTF8="1"),
        ) as proc:
            proc.stdin.write(prompt.encode("utf8"))
            proc.stdin.close()
            for line in proc.stdout:
                out.write(line)
                out.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") == "thread.started":
                    meta["session"] = event["thread_id"]
                if event.get("type") == "turn.completed":
                    meta["tokens"] = counts(event["usage"])
                if event.get("type") == "turn.failed":
                    meta["failure"] = str(event.get("error"))[:260]
            meta["exit"] = proc.wait()
    meta["end"] = time.time()
    return meta


def run(key, arm, args):
    dest = args.out / (key + arm)
    if (dest / "receipt.json").is_file():
        return
    previous = read(dest / "state.json") if (dest / "state.json").is_file() else {}
    if args.recover and previous.get("agent", {}).get("exit") == 0:
        if (previous["case"], previous["arm"], previous["version"]) != (
            key,
            arm,
            args.version,
        ):
            raise ValueError("Changed task identity")
        # A completed turn is immutable. Resume retrieval after a broken connection.
        retrieve(dest, previous, args.host)
        return
    if dest.exists() and (
        not args.recover or not previous or (dest / "turn.jsonl").exists()
    ):
        raise RuntimeError(f"Existing task {dest} needs inspection")
    dest.mkdir(parents=True, exist_ok=True)
    case = cases()[key]
    task = {
        "prompt": case["prompt"],
        "seed": case["seed"],
        "blocks": 32,
        "fps": 16,
        "limit": args.limit,
        "audit": 0,
    }
    opaque = previous["path"].split("/")[-1] if previous else "g" + secrets.token_hex(6)
    work = args.out / "work" / opaque
    work.parent.mkdir(exist_ok=True)
    path = f"{args.base}/work/{opaque}"
    record = previous or {
        "case": key,
        "arm": arm,
        "task": task,
        "version": args.version,
        "path": path,
        "requested": time.time(),
    }
    if (record["task"], record["path"], record["arm"], record["version"]) != (
        task,
        path,
        arm,
        args.version,
    ):
        raise ValueError("Changed task identity")

    def save():
        put(dest / "state.json", record)

    def remote(s):
        return checked(
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=35",
            args.host,
            "cd longvideo_repair && " + s,
        )

    save()
    if not work.exists():
        for attempt in range(4):
            try:
                prepare(work, args.host, "longvideo_repair/" + path, task)
                break
            except subprocess.CalledProcessError as err:
                if err.returncode != 255 or attempt == 3:
                    raise
                time.sleep(4 * (attempt + 1))
    extra = provision(work, arm, ROOT) if not (work / "methods.json").exists() else ""
    instruction = (
        "Generate and submit the requested video in this workspace. "
        "Use only this working directory, api.md and its local client. "
        "The local shell is PowerShell. Do not read parent directories or other tasks, "
        "use other services, or start another agent. Return the submitted name.\n"
        + (extra + "\n" if extra else "")
        + "\n"
        + task["prompt"]
    )
    record["instruction_hash"] = hashlib.sha256(instruction.encode()).hexdigest()
    record["materials"] = {
        file.name: hashlib.sha256(file.read_bytes()).hexdigest()
        for file in (work / "api.md", work / "methods.json", work / "client.py")
        if file.is_file()
    }
    ver = args.base + "/" + args.version
    log = args.base + "/logs/" + opaque
    job = record.get("job") or remote(
        f"if mkdir {path}/dispatch 2>/dev/null; then "
        f"sbatch --parsable --output={log}.log {ver}/benchmarks/motion20/method_job.sh "
        f"{ver} -m videoedit.free.worker {path} > {path}/dispatch/job; fi; "
        f"cat {path}/dispatch/job"
    )
    if not job.isdigit():
        raise ValueError(job)
    record.update(job=job)
    record.setdefault("queued", time.time())
    save()
    print(key, arm, job, "queued", flush=True)
    while True:
        status = remote(
            f"if squeue -h -j {job} -o %T | grep -q .; then "
            f"if grep -qs '^ready' {log}.log; then echo ready; else echo waiting; fi; fi"
        )
        if status == "ready":
            break
        if not status:
            raise RuntimeError(f"Worker {job} exited before ready")
        time.sleep(6)
    record["ready"] = time.time()
    save()
    print(key, arm, job, "started", flush=True)
    record["agent"] = command_agent(
        work, instruction, dest / "turn.jsonl", args.trusted
    )
    save()
    retrieve(dest, record, args.host)


def retrieve(dest, record, host):
    path = record["path"]
    if (
        not re.fullmatch(
            r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*/work/g[a-f0-9]{12}", path
        )
        or ".." in path
    ):
        raise ValueError("Unsafe remote path")
    work = dest.parent / "work" / path.split("/")[-1]
    key, arm, job = record["case"], record["arm"], record["job"]

    def remote(cmd):
        return checked(
            "ssh",
            "-oBatchMode=yes",
            "-oConnectTimeout=35",
            host,
            "cd longvideo_repair && " + cmd,
        )

    final = remote(
        f"cd {path} && if [ -f data/final.json ]; then cat data/final.json; "
        "else touch stop; echo null; fi"
    )
    record["selection"] = json.loads(final)
    if record["selection"]:
        for name in ("final.mp4", "events.jsonl", "final.json"):
            checked(
                "scp",
                "-q",
                f"{host}:longvideo_repair/{path}/data/{name}",
                str(dest),
            )
        record.setdefault("available", time.time())
        record["sha256"] = hashlib.sha256((dest / "final.mp4").read_bytes()).hexdigest()
    if (work / "access.jsonl").exists():
        shutil.copy(work / "access.jsonl", dest)
    record["end"] = time.time()
    put(dest / "receipt.json", record)
    print(key, arm, job, record["selection"], record["agent"].get("tokens"), flush=True)
    if not record["selection"] and record["agent"]["exit"]:
        raise RuntimeError("Runner failed without submission, inspect turn.jsonl")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+", choices=cases())
    p.add_argument("--host", required=True)
    p.add_argument("--base", default="agentlab/method1")
    p.add_argument("--version", default="v1")
    p.add_argument("--arms", default="ABCD")
    p.add_argument("--limit", type=int, default=96)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--recover",
        action="store_true",
        help="Resume inspected jobs before any agent was launched",
    )
    p.add_argument(
        "--trusted",
        action="store_true",
        help="Use unrestricted execution on a dedicated trusted workstation with SSH access",
    )
    a = p.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", a.base)
        or ".." in a.base
    ):
        p.error("Invalid remote base")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.version) or not set(a.arms) <= set("ABCDE"):
        p.error("Check version and arm selection")
    if "E" in a.arms and a.version == "v1":
        p.error("Motion tools require a worker built with videoedit.free.motion")
    a.out = a.out.resolve()
    tasks = []
    for key in a.keys:
        arms = list(a.arms)
        random.Random("methods1-" + key).shuffle(arms)
        tasks.extend((key, arm) for arm in arms)
    with ThreadPoolExecutor(a.workers) as pool:
        futures = [pool.submit(run, *pair, a) for pair in tasks]
        for f in futures:
            try:
                f.result()
            except (
                OSError,
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
            ) as exc:
                print("Failure:", exc, flush=True)
    if any(f.exception() for f in futures):
        sys.exit(1)


if __name__ == "__main__":
    main()
