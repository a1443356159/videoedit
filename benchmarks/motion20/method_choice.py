"""Blind audit of full alternatives or a new arm against fixed references."""

import argparse
import hashlib
import secrets
from pathlib import Path

from method_judge import judge, protocol
from method_metrics import decisions, events
from method_review import complete, write_packet
from method_run import put, read

from videoedit.free.session import name_of


def candidates(content, log):
    """Never select an alternative based on a label, score or the observed footage."""
    info = decisions(content, log)
    if not 2 <= info["complete_candidates"] <= 4:
        raise ValueError(
            "A four-way choice audit requires two to four completed branches"
        )
    names = [
        name_of(t["branch"])
        for t in log
        if t["kind"] == "compute"
        and t["ok"]
        and t["block"] == content["task"]["blocks"]
    ]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate branch in completion log")
    chosen = content["selection"]["name"]
    return [chosen] + [x for x in names if x != chosen]


def audit(root, out, key, *, assess=False, trusted=False, against=None, review=1):
    """Use an isolated output directory for each cohort. Do not alter old reviews."""
    source = (out if against else root) / name_of(key)
    receipt = read(source / "receipt.json")
    case, arm, task = receipt["case"], receipt["arm"], receipt["task"]
    record = read(source / "evidence.json")
    if (
        case + arm != key
        or record["task"] != task
        or record["selection"] != receipt["selection"]
        or record["sha256"] != receipt["sha256"]
    ):
        raise ValueError("Unexpected assignment or submission")
    files, expected, labels, names = {}, {}, [], []
    if against:
        if (
            len(against) != 3
            or len(set(against + arm)) != 4
            or any(a not in "ABCD" for a in against)
            or root.resolve() == out.resolve()
        ):
            raise ValueError("Expected three different controls in a separate study")
    else:
        names = candidates(record, events(source / "events.jsonl"))
        exports = out / "exports" / key
        manifest = read(exports / "hashes.json")
        if set(manifest) != set(names) or manifest[names[0]] != receipt["sha256"]:
            raise ValueError("Candidate exports do not match the original submission")
        for i, name in enumerate(names):
            field = f"other{i}" if i else "chosen"
            files[field] = exports / (name + ".mp4") if i else source / "final.mp4"
            expected[field] = manifest[name]
            labels.append(f"{arm}  Alternative {i}" if i else f"{arm}  Submitted")
    # Fill remaining anonymous slots with fixed, same-task reference clips.
    # References are excluded from the within-agent decision.
    for a in against or "ABCD":
        if len(files) == 4:
            break
        if a == arm:
            continue
        d = root / (case + a)
        ref = read(d / "receipt.json")
        if ref["task"] != task or (ref["case"], ref["arm"]) != (case, a):
            raise ValueError("Different task in reference slot")
        files[a] = d / "final.mp4"
        expected[a] = ref["sha256"]
        labels.append(f"{a}  Reference")
    if against:
        files[arm] = source / "final.mp4"
        expected[arm] = receipt["sha256"]
        labels.append(f"{arm}  New arm")
        key = name_of(case)
    target = out / "review" / key
    target.mkdir(parents=True, exist_ok=True)
    if review not in (1, 2) or (
        review == 2 and not (target / "analysis.json").is_file()
    ):
        raise ValueError("Seal the first assessment before independent replication")
    hashes = {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()}
    if any(hashes[k] != v for k, v in expected.items()):
        raise ValueError("Unverified reference or submission")
    private = target / "private.json"
    if not private.exists():
        order = list(files)
        secrets.SystemRandom().shuffle(order)
        put(private, {"order": order, "hashes": hashes, "names": names})
    saved = read(private)
    if (
        saved["hashes"] != hashes
        or saved["names"] != names
        or sorted(saved["order"]) != sorted(files)
    ):
        raise ValueError("Changed comparison")

    def render(folder, order, labels, width):
        dest = target / folder
        if not complete(dest):
            write_packet(
                dest,
                task["prompt"],
                [(files[k], hashes[k]) for k in order],
                labels,
                width=width,
            )

    render("blind", saved["order"], "WXYZ", 544)
    if not assess:
        return
    ratings = judge(out, key, trusted, n=review)
    decoded = {k: ratings[l] for k, l in zip(saved["order"], "WXYZ", strict=True)}
    result = {
        "key": key,
        "protocol": protocol(target / f"independent{review}"),
        "branches": names,
        "hashes": hashes,
        "verdict": decoded,
    }
    if names:
        result["missed_pass"] = not decoded["chosen"]["pass"] and any(
            row["pass"] for name, row in decoded.items() if name.startswith("other")
        )
    put(target / ("analysis.json" if review == 1 else "analysis2.json"), result)
    render("labelled", list(files), labels, 832)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("keys", nargs="+")
    p.add_argument("--judge", action="store_true")
    p.add_argument("--trusted", action="store_true")
    p.add_argument("--against", help="Three control arms, e.g. ABD, for an extra arm")
    p.add_argument("--round", type=int, choices=(1, 2), default=1)
    a = p.parse_args()
    for key in a.keys:
        audit(
            a.root,
            a.out,
            key,
            assess=a.judge,
            trusted=a.trusted,
            against=a.against,
            review=a.round,
        )
        print(key, "ready", flush=True)
