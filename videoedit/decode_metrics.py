"""Decode an existing Self Forcing rollout to pre-codec RGB8 and segmentation masks.
Run this in the same model environment and use fresh output paths.
"""

import argparse
from pathlib import Path

import numpy as np


def decode(run, output, category):
    import torch

    from .adapters.sf_model import load_vae
    from .subject import masks

    rgb = output / (run.name + "_rgb")
    probs = output / (run.name + "_m")
    blocks = sorted(run.glob("b[0-9][0-9][0-9][0-9]"))
    if not blocks or any(p.name != f"b{i:04}" for i, p in enumerate(blocks, 1)):
        raise ValueError("Contiguous blocks from the beginning of the run are required")
    rgb.mkdir(parents=True, exist_ok=False)
    probs.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        vae = load_vae()
        vae.model.clear_cache()
        for path in blocks:
            z = torch.load(path / "latent.pt", map_location="cuda", weights_only=True)
            x = vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5 + 0.5
            frames = x.clamp(0, 1).mul(255).round().byte().cpu().numpy()
            np.save(rgb / (path.name + ".npy"), frames)
            subject = masks(frames, category)
            np.save(probs / (path.name + ".npy"), (subject * 255).round().astype("uint8"))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("run", type=Path)
    arg.add_argument("output", type=Path)
    arg.add_argument("category")
    decode(**vars(arg.parse_args()))
