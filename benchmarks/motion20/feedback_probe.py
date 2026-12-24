"""Paired intervention study. Run from the model workspace, never on the live trajectory."""

import argparse
import json
import time
from pathlib import Path

import torch

from videoedit.adapters.self_forcing import render
from videoedit.adapters.sf_model import encode_prompts, load_net, load_vae


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def mae(v):
    return (v.float().abs().flatten(1).mean(1) * 255).tolist()


class Trace:
    """Compare predictions before subsequent denoising, then compare raw final RGB."""

    def __init__(self, path, baseline):
        self.path, self.baseline = path, baseline
        self.rows = {}

    def writeback(self, b, step, old, new, original, target, actual, start):
        torch.cuda.synchronize()
        desired = target - original
        actual = actual.float()
        change = actual - original
        mask = desired.abs().amax(-1) > 1e-6
        err = actual - target
        self.rows[b] = {
            "step": step,
            "desired": mae(desired),
            "immediate": mae(change),
            "latent": (new.float() - old.float())
            .square()
            .mean((0, 2, 3, 4))
            .sqrt()
            .tolist(),
            "target_mae": (err[mask].abs().mean() * 255).item() if mask.any() else 0,
            "collateral": (change[~mask].abs().mean() * 255).item()
            if (~mask).any()
            else 0,
            "realized": (change * desired).sum().item()
            / max(desired.square().sum().item(), 1e-8),
            "inspect_seconds": time.monotonic() - start,
        }

    def final(self, b, x):
        name = f"b{b:04}/decoded.pt"
        if self.baseline is None:
            torch.save(x.detach().cpu().clone(), self.path / name)
        else:
            ref = torch.load(
                self.baseline / name, map_location="cuda", weights_only=True
            )
            self.rows.setdefault(b, {})["final"] = mae(x.float() - ref.float())


def actions(row, start, step):
    if not row.get("program") and not row.get("plan"):
        return []
    return [
        {"block": start + i, "step": step, "program": program}
        for i, program in enumerate(row.get("plan") or [row["program"]])
        if program
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--keys", nargs="+")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--future", type=int, default=4)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    root = args.root
    cases = read(root / "cases.json")
    keys = (args.keys or list(cases))[args.shard :: args.workers]
    if not keys:
        return
    tasks = {k: read(Path(cases[k][0]) / "task.json") for k in keys}
    prompts = {task["prompt"]: None for task in tasks.values()}
    for prompt in prompts:
        prompts[prompt] = encode_prompts({"base": prompt})["base"]
    weights = load_net(), load_vae(), prompts
    for key in keys:
        source, b, step, control, old = cases[key]
        task = tasks[key]
        end = args.end or b + args.future
        if end > task["blocks"] or end < b:
            raise ValueError("Invalid horizon")
        task.update(blocks=end, previews=[])
        for arm in args.arms:
            out = root / arm / key
            if (out / "done.json").exists():
                raise FileExistsError(out)
            if arm == "off":
                row = {}
            else:
                row = read(root / (arm + ".json"))[key]
            if row.get("mode", "base") not in {
                "base",
                "feedback",
                "spatial",
                "bounded",
            }:
                raise ValueError("Unknown writeback")
            if row.get("mode", "base") != "base" and not args.trace:
                raise ValueError("Experimental writebacks require --trace")
            edits = actions(row, b, step)
            if any(e["block"] > end for e in edits):
                raise ValueError("Plan beyond end")
            plan = {
                "start": b,
                "timeline": [
                    {
                        "first": 1,
                        "last": end,
                        "prompt": task["prompt"],
                        "seed": task["seed"],
                    }
                ],
                "edits": edits,
                "writeback": row.get("mode", "base"),
            }
            trace = (
                Trace(
                    out,
                    None if arm == "off" else root / "off" / key,
                )
                if args.trace
                else None
            )
            out.mkdir(parents=True, exist_ok=False)
            print("start", arm, key, flush=True)
            start = time.monotonic()
            render(task, plan, out, prefix=source, weights=weights, probe=trace)
            same = {}
            reference = (
                control
                if arm == "off" or not edits
                else old
                if arm == "original"
                else None
            )
            if reference:
                for block in range(b, end + 1):
                    name = f"b{block:04}/latent.pt"
                    if (Path(reference) / name).exists():
                        a, c = [
                            torch.load(
                                Path(d) / name, map_location="cpu", weights_only=True
                            )
                            for d in (reference, out)
                        ]
                        same[block] = torch.equal(a, c)
            dump(
                out / "done.json",
                {
                    "case": key,
                    "plan": plan,
                    "arm": arm,
                    "source": source,
                    "match": same,
                    "seconds": time.monotonic() - start,
                    "rows": trace.rows if trace else None,
                },
            )
            print("done", arm, key, same, flush=True)


if __name__ == "__main__":
    main()
