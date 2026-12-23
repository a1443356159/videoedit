"""Check the on-disk Motion20 probes before aggregating the paired experiment."""

import argparse
import hashlib
import json
from functools import cache
from pathlib import Path

from videoedit.generation_protocol import digest, read


@cache
def fingerprint(folder):
    frames = sorted((folder / "frames").glob("*.jpg"))
    if len(frames) != (9 if folder.name == "b0001" else 12):
        raise ValueError(f"Incomplete block {folder}")
    return digest(folder / "latent.pt"), tuple(digest(f) for f in frames)


def audit(root, name, task):
    run = root / name
    probe = read(run / "probe.json")
    spec = probe["plan"]
    (item,) = spec["timeline"]
    n = 32 if name.startswith("tail") else 12
    if item != {"first": 1, "last": n, "seed": task["seed"], "prompt": task["prompt"]}:
        raise ValueError(f"Unmatched prompt or seed {name}")
    parent = Path(probe.get("parent") or probe["source"])
    s = name[-2:]
    schedule = probe.get("decision", {}).get("actions", [])
    start = schedule[0]["block"] + probe.get("shift", 0) if schedule else spec["start"]
    if name.startswith("base"):
        ref = parent
        relation = "source"
    else:
        relation = (
            name[4:]
            if name.startswith("tail")
            else ("rewind" if name.startswith("second") else "base") + s
        )
        ref = root / relation
        if (
            name.startswith("tail")
            and digest(ref / "probe.mp4") != probe["input_sha256"]
        ):
            raise ValueError(f"Wrong extension {name}")
    by_block = {r["block"] + probe.get("shift", 0): r for r in schedule}
    changes = []
    prefix = hashlib.sha256()
    for b in range(1, n + 1):
        key = f"b{b:04}"
        loc = (run / key).resolve()
        state = fingerprint(loc)
        ev = read(loc / "events.json")
        if ev["seed"] != task["seed"] or ev["block"] != b:
            raise ValueError(f"Changed noise index {name} {key}")
        if b < start:
            if state != fingerprint((ref / key).resolve()):
                raise ValueError(f"History differs before first action {name} {key}")
            prefix.update(repr(state).encode())
            continue
        if (
            b == start
            and relation != "source"
            and n == 12
            and state == fingerprint((ref / key).resolve())
        ):
            raise ValueError(f"Unchanged trajectory {name} {key}")
        action = by_block.get(b, {})
        code = action.get("program", "")
        if ev.get("history", "full") != ("scene" if action.get("scene") else "full"):
            raise ValueError(f"Unexpected history mode {name} {key}")
        if [(r["step"], r["program"]) for r in ev["edits"]] != (
            [(2, code)] if code.strip() else []
        ):
            raise ValueError(f"Unexpected edit {name} {key}")
        if action:
            changes.append({"block": b, "history": ev["history"], "edits": ev["edits"]})
    return dict(
        sha256=digest(run / "probe.mp4"),
        parent=relation,
        seed=task["seed"],
        blocks=n,
        matched_through=start - 1,
        prefix_sha256=prefix.hexdigest(),
        applied=changes,
        **{k: probe[k] for k in ("plan_digest", "shift", "cut") if k in probe},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    cases = {
        r["id"][1:]: r for r in read(Path(__file__).with_name("cases.json"))["cases"]
    }
    data = {}
    for path in sorted(args.root.glob("*/probe.mp4")):
        name = path.parent.name
        data[name] = audit(args.root, name, cases[name[-2:]])
    args.dest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print(f"Checked {len(data)} files")


if __name__ == "__main__":
    main()
