"""Host-side design and audit for paired, externally varied video continuations."""

import argparse
import hashlib
import json
import random
import secrets
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

TASKS = {
    t["id"]: t for t in json.loads(Path(__file__).with_name("tasks.json").read_bytes())
}
WORLDS = tuple(product(range(2), repeat=2))
GUIDE = Path(__file__).resolve().parents[2] / "skills/video-verifier/SKILL.md"


def expected(task, bits):
    a, b = bits
    choices = {"first": a, "second": b, "xor": a ^ b}
    return tuple(
        labels[choices[dep]]
        for labels, dep in zip(task["actions"], task["dependencies"], strict=True)
    )


def design(task, seed, *, blocks=32):
    """Two hidden changes, with event times matched across counterfactuals."""
    if blocks < 16:
        raise ValueError("Leave time for both events and their consequences")
    rng = random.Random(seed)
    reveal = [
        rng.randint(round(blocks * lo), round(blocks * hi))
        for lo, hi in task["release_windows"]
    ]
    incident = {
        k: round(rng.uniform(lo, hi), 4) for k, (lo, hi) in task["ranges"].items()
    }
    leaves = {rng.getrandbits(96).to_bytes(12, "big").hex(): bits for bits in WORLDS}
    return {
        "task": task["id"],
        "seed": seed,
        "blocks": blocks,
        "reveal": reveal,
        "incident": incident,
        "leaves": dict(sorted(leaves.items())),
    }


def prefix_proof(plan, rgb_hashes):
    """Hash ordered raw RGB block digests, before MP4 encoding. Use one-based blocks."""
    if len(rgb_hashes) != plan["blocks"]:
        raise ValueError("Incomplete submitted clip")
    data = [bytes.fromhex(h) for h in rgb_hashes]
    if any(len(x) != 32 for x in data):
        raise ValueError("Expected SHA256 of each block")
    return {
        "before": [
            hashlib.sha256(b"".join(data[: b - 1])).hexdigest() for b in plan["reveal"]
        ],
        "onset": [rgb_hashes[b - 1].lower() for b in plan["reveal"]],
    }


def check_forks(plan, records):
    """Check common prefixes and changed frames. Visual confirmation remains necessary."""
    leaves = plan["leaves"]
    if len(leaves) != 4 or {tuple(b) for b in leaves.values()} != set(WORLDS):
        raise ValueError("Expected a complete balanced fork")
    if set(leaves) != set(records):
        raise ValueError("Require all four host records")
    groups = defaultdict(dict)
    for key, bits in leaves.items():
        proof = prefix_proof(plan, records[key]["rgb_hashes"])
        if proof["onset"] != records[key]["locked_onset"]:
            raise ValueError("The final clip changed a locked external cue")
        for i in range(2):
            parent = groups[tuple(bits[:i])]
            item = proof["before"][i], proof["onset"][i]
            if parent.setdefault(bits[i], item) != item:
                raise ValueError("Reused event has inconsistent footage")
    for pair in groups.values():
        left, right = pair[0], pair[1]
        if left[0] != right[0] or left[1] == right[1]:
            raise ValueError("Branches must match before the event and diverge at it")


def evaluate(plan, records, reviews):
    """Decode sealed, independent observations only after all four clips are judged."""
    task = TASKS[plan["task"]]
    check_forks(plan, records)
    if set(reviews) != set(records):
        raise ValueError("No missing or additional decisions allowed")
    hits, passed, severe, invalid = {}, {}, 0, []
    for key, bits in plan["leaves"].items():
        r = reviews[key]
        observed = records[key]["observed_cues"]
        if observed != list(bits) or not all(type(x) is int for x in observed):
            invalid.append(key)
        for field in ("preserved", "pass", "severe"):
            if type(r[field]) is not bool:
                raise ValueError("Expected boolean assessment")
        if not isinstance(r["evidence"], str) or not r["evidence"].strip():
            raise ValueError("Cite event and response frames")
        if not isinstance(r["actions"], list) or len(r["actions"]) != len(
            task["actions"]
        ):
            raise ValueError("Missing observed action")
        for action, options in zip(r["actions"], task["actions"], strict=True):
            if action not in [*options, "unknown", "other"]:
                raise ValueError("Unexpected observed action")
        world = tuple(bits)
        hits[world] = tuple(r["actions"]) == expected(task, bits)
        passed[world] = hits[world] and r["preserved"] and r["pass"] and not r["severe"]
        severe += r["severe"]
    if invalid:
        # Failed stimulus preparation cannot be selectively dropped or counted as a win.
        return {"valid": False, "unconfirmed_cues": invalid}
    edges = (
        [((0, i), (1, i)) for i in range(2)],
        [((i, 0), (i, 1)) for i in range(2)],
    )
    return {
        "valid": True,
        "leaves": 4,
        "fixed_action_max": max(Counter(expected(task, b) for b in WORLDS).values()),
        "right_actions": sum(hits.values()),
        "accepted": sum(passed.values()),
        "severe": severe,
        "success_pairs_by_event": [
            sum(passed[x] and passed[y] for x, y in e) for e in edges
        ],
        "all_four": all(passed.values()),
    }


def prepare(dest, task, seed, blocks):
    guide = GUIDE.read_text(encoding="utf8").split("---", 2)[-1].strip()
    plan = design(task, seed, blocks=blocks)
    dest.mkdir(parents=True, exist_ok=False)
    # The host retains this directory. Only the prompt goes to a generator.
    (dest / "prompt.txt").write_text(task["prompt"] + "\n", encoding="utf8")
    (dest / "host.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf8")
    (dest / "review.txt").write_text(
        guide
        + "\n\n"
        + task["evidence"]
        + "\nReview each anonymized film separately. Return one JSON object per film."
        + " Include actions as a list, preserved, pass and severe as booleans, and evidence as text."
        + " Record actions in screen coordinates in event order, without guessing the intended"
        + " answer. Use unknown for insufficient evidence and other for a different response."
        + " Record preserved=false if the shot erases or changes the event to avoid responding,"
        + " or commits to the conditional action before the cue. Keep pass and severe separate."
        + " Cite the frames of the trigger, first appropriate response and lasting outcome in evidence."
        + "\nChoose each observed action from its corresponding list or use unknown or other.\n"
        + json.dumps(task["actions"])
        + "\n",
        encoding="utf8",
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show task names and public prompts")
    build = commands.add_parser("prepare", help="create a new private host directory")
    build.add_argument("task", choices=TASKS)
    build.add_argument("directory", type=Path)
    build.add_argument(
        "--seed", type=int, help="event schedule seed, independent of diffusion"
    )
    build.add_argument("--blocks", type=int, default=32)
    audit = commands.add_parser(
        "audit", help="check locked frames and score independent reviews"
    )
    audit.add_argument("directory", type=Path)
    args = cli.parse_args(argv)
    if args.command == "list":
        for name, task in TASKS.items():
            print(f"{name}\t{task['prompt']}")
    elif args.command == "prepare":
        seed = secrets.randbits(63) if args.seed is None else args.seed
        try:
            prepare(args.directory, TASKS[args.task], seed, args.blocks)
        except (FileExistsError, ValueError) as exc:
            cli.error(str(exc))
        print(
            f"Created {args.directory}. Keep host.json private. Share only prompt.txt with the director."
        )
    else:
        files = [
            args.directory / name
            for name in ("host.json", "records.json", "reviews.json")
        ]
        missing = [file.name for file in files if not file.is_file()]
        if missing:
            cli.error(f"Cannot audit without {', '.join(missing)} in {args.directory}")
        result = evaluate(*(json.loads(file.read_bytes()) for file in files))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
