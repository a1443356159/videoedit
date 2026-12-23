"""Isolate four calls to scene guidance. This is an open-loop ablation without an agent."""

import argparse
from pathlib import Path

import torch

from videoedit.adapters.scene import Scene
from videoedit.adapters.self_forcing import prefill, store, u8
from videoedit.adapters.sf_model import Rollout, encode_prompts, load_net, load_vae
from videoedit.generation_protocol import digest, read
from videoedit.render import save

HORIZON = 22
STARTS = (9, 13)


@torch.inference_mode()
def run(template, seed, root):
    task = dict(read(template), seed=seed, blocks=HORIZON)
    if task["director_category"] != "car":
        raise ValueError("Use the S5 car render task")
    root.mkdir(parents=True, exist_ok=False)
    save(root / "task.json", task)
    prompt = encode_prompts({"base": task["prompt"]})["base"]
    net, vae = load_net(), load_vae()
    main, aux = Rollout(net, prompt, seed), Rollout(net, prompt, seed)
    baseline = []
    for start in (0, *STARTS):
        arm = root / (f"b{start}" if start else "raw")
        arm.mkdir()
        scene = Scene(aux, 0.82)
        history = []
        events = []
        vae.model.clear_cache()
        for b in range(1, HORIZON + 1):
            event = {"block": b}
            refine = None
            if b < start:
                z = baseline[b - 1]
            else:
                kept = sorted(({1} if b > 1 else set()) | set(range(max(1, b - 5), b)))
                prefix = [history[i - 1] for i in kept]
                if start and start <= b < start + 4:
                    scene.apply(kept, prefix, event)
                    refine = scene.refine
                pos = prefill(main, prefix, prompt)
                z = main.sample(pos, noise_index=b - 1, refine=refine)
            scene.anchor(b, z)
            history.append(z)
            if not start:
                baseline.append(z)
            rgb = u8(vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5 + 0.5)
            block = f"b{b:04}/frames"
            store(arm / block, rgb)
            if b < start:
                for f in (arm / block).glob("*.jpg"):
                    assert digest(f) == digest(root / "raw" / block / f.name)
            print(start, b, event, flush=True)
            events.append(event)
        save(arm / "events.json", events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
