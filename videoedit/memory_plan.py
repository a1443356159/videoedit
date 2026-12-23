"""Convert an isolated history or material agent reply to a replayable plan."""

import argparse
import json
from pathlib import Path

from .active import validate
from .contracts import check_plan
from .retention import check


def make(task, name, start, category, history=None, material=None, method="score"):
    branch = {"id": name, "start": start}
    reasons = []
    if history is not None:
        if not isinstance(history, dict) or set(history) != {
            "reason",
            "weights",
            "recent",
            "anchors",
            "threshold",
        }:
            raise ValueError("Invalid retention agent reply")
        branch["history"] = check(dict(history, category=category, method=method))
        reasons.append(history["reason"])
    if material is not None:
        reply = validate(material, start, 3)
        if reply["action"] == "edit":
            if (
                not reply["program"]
                .strip()
                .startswith((f"memory:{category}:", f"surface:{category}:"))
            ):
                raise ValueError("Mismatched material program")
            branch["edits"] = [
                {
                    "program": reply["program"],
                    "block": start,
                    "step": 3,
                    "through": task["blocks"],
                    "every": 1,
                }
            ]
        reasons.append(reply["evidence"])
    branches = [branch] if "edits" in branch or "history" in branch else []
    return check_plan(
        {
            "action": "repair" if branches else "keep",
            "branches": branches,
            "diagnosis": " ".join(reasons) or "No changes",
            "state": "Keep motion, framing and colour. Use the original prompt and noise.",
        },
        task,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("start", type=int)
    parser.add_argument("category")
    parser.add_argument("--history", type=Path)
    parser.add_argument("--material", type=Path)
    parser.add_argument("--method", default="score", choices=("score", "fixed", "local", "framing"))
    args = parser.parse_args()

    def read(file):
        return json.loads(file.read_text(encoding="utf-8-sig")) if file else None

    plan = make(
        read(args.task),
        args.name,
        args.start,
        args.category,
        read(args.history),
        read(args.material),
        args.method,
    )
    with args.output.open("x", encoding="utf8") as out:
        json.dump(plan, out, ensure_ascii=False, indent=2)
