"""Reproducible matched-prefix rollouts for the Self Forcing adapter."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from videoedit.subject import masks

from .self_forcing import u8
from .sf_model import TOKENS, F, Rollout, encode_prompts, load_net, load_vae


def prepare(r, history):
    # B1 is invariant throughout one rollout. Discard all later modified entries.
    for kv in r.kv:
        for key in ("global_end_index", "local_end_index"):
            kv[key].fill_(F * TOKENS if history else 0)
    for i, z in enumerate(history[1:], 1):
        r.commit(i, z)
    return len(history)


def run(r, vae, task, args, method, seed):
    path = args.out / task["id"] / str(seed)
    dst = path / method
    src = args.replay / task["id"] / str(seed) / method if args.replay else None
    if src is not None:
        if src.resolve() == dst.resolve():
            raise ValueError("Use a fresh destination for the extension")
        meta = json.loads((src / "task.json").read_text())
        if (meta["seed"], meta["prompt"], meta["category"], meta["method"]) != (
            seed,
            task["prompt"],
            args.category,
            method,
        ):
            raise ValueError("Replay metadata mismatch")
        if not 5 <= meta["blocks"] < task["blocks"]:
            raise ValueError("Set --blocks beyond the source length")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "task.json").write_text(
        json.dumps(task | {"seed": seed, "category": args.category, "method": method})
    )
    r.seed = seed
    history = {}
    vae.model.clear_cache()
    router = None
    if method not in ("long", "short"):
        policy = json.loads((args.policies / f"{method}.json").read_text())
        if src is not None and json.loads((src / "policy.json").read_text()) != policy:
            raise ValueError("Replay policy mismatch")
        if policy["mode"] == "zones":
            from .refresh import Refresh

            router = Refresh(policy, r, vae, args.category)
        elif policy["mode"] == "clean":
            from .palette_history import PaletteHistory

            router = PaletteHistory(policy, vae)
        else:
            from videoedit.routing import Router

            router = Router(policy)
        (dst / "policy.json").write_text(json.dumps(router.policy))
    start = time.monotonic()
    for b in range(1, task["blocks"] + 1):
        name = f"b{b:04}"
        kept = sorted(history_ids(b))
        if b >= 6 and method == "short":
            kept = [1, b - 1]
        event = {"b": b, "kept": kept}
        replay = src is not None and b <= meta["blocks"]
        if replay:
            z = torch.load(src / (name + ".pt"), map_location="cuda", weights_only=True)
            event = json.loads((src / (name + ".json")).read_text())
        elif method != "short" and b < 6:
            z = torch.load(path / "short" / (name + ".pt"), map_location="cuda", weights_only=True)
        else:
            selected = [history[i] for i in kept]
            hook = None
            if router and b >= 6:
                selected, hook = router.apply(r, kept, selected, event)
            pos = prepare(r, selected)
            z = r.sample(pos, hook, noise_index=b - 1, refine=getattr(router, "refine", None))
        if b == 1:
            prepare(r, [])
            r.commit(0, z)
        history = {i: history[i] for i in kept if i in history}
        history[b] = z
        rgb = u8(vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5 + 0.5)
        assert len(rgb) == (9 if b == 1 else 12)
        if replay:
            if not np.array_equal(rgb, np.load(src / (name + ".npy"))):
                raise RuntimeError(f"Decoder mismatch at {b}")
            alpha = np.load(src / (name + "m.npy"))
        else:
            alpha = np.rint(255 * masks(rgb, args.category)).astype(np.uint8)
        if router:
            router.observe(b, rgb, alpha, event)
            if b <= 3 and hasattr(router, "anchor"):
                router.anchor(b, z)
        np.save(dst / (name + ".npy"), rgb)
        np.save(dst / (name + "m.npy"), alpha)
        torch.save(z.cpu().clone(), dst / (name + ".pt"))
        (dst / (name + ".json")).write_text(json.dumps(event))
        print(
            task["id"],
            seed,
            method,
            b,
            round(time.monotonic() - start, 2),
            int((alpha > 160).sum() / len(rgb)),
            event.get("action", ""),
            flush=True,
        )


def history_ids(b):
    return ({1} if b > 1 else set()) | set(range(max(1, b - 5), b))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", type=Path)
    p.add_argument("category")
    p.add_argument("out", type=Path)
    p.add_argument("--policies", type=Path)
    p.add_argument("--replay", type=Path, help="Root with an existing trajectory for each arm")
    p.add_argument("--blocks", type=int, help="Override total length, including the replay")
    p.add_argument("--seeds", nargs="+", type=int, default=[91401, 91402, 91403])
    p.add_argument("--methods", nargs="+", default=["short", "long"])
    args = p.parse_args()
    cv2.setNumThreads(1)
    task = json.loads(args.task.read_text())
    if args.blocks is not None:
        task["blocks"] = args.blocks
    text = encode_prompts({"base": task["prompt"]})["base"]
    r = Rollout(load_net(), text, args.seeds[0])
    vae = load_vae()
    for method in args.methods:
        for seed in args.seeds:
            run(r, vae, task, args, method, seed)


if __name__ == "__main__":
    main()
