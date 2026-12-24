"""Submit one original Motion20 text to the online, guarded renderer."""

import argparse
import json
from pathlib import Path

from videoedit.generate import mailbox
from videoedit.generation_protocol import verify_generation
from videoedit.guard import generate, verify_lineage


def main():
    here = Path(__file__).parent
    source = json.loads((here / "cases.json").read_text())
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=[i["id"] for i in source["cases"]])
    parser.add_argument("out", type=Path)
    parser.add_argument("--blocks", type=int, default=source["blocks"])
    parser.add_argument("--replan", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--profile", choices=("cabin", "scenery"), default="cabin")
    parser.add_argument("--forecast", type=int, default=4)
    parser.add_argument("--view-anchor", type=int, default=0)
    args = parser.parse_args()
    case = next(c for c in source["cases"] if c["id"] == args.case)
    config = json.loads(
        (here.parents[1] / f"examples/generation/{args.profile}.json").read_text()
    )
    if not 0 <= args.view_anchor < args.blocks:
        parser.error("The view reference must precede the final block")
    config["view_anchor"] = args.view_anchor
    args.out.mkdir(parents=True, exist_ok=False)
    result = generate(
        case["prompt"],
        lambda: mailbox,
        root=args.out,
        blocks=args.blocks,
        seed=case["seed"],
        forecast=args.forecast,
        rolling=args.rolling,
        track=True,
        replan=args.replan,
        retries=args.retries,
        config=config,
    )
    verify_generation(result.parent)
    verify_lineage(result.parent)
    print(result, flush=True)


if __name__ == "__main__":
    main()
