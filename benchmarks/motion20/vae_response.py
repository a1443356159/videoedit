"""Deterministic spatiotemporal writeback calibration on real final latent blocks."""

import argparse
import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from videoedit.adapters.sf_model import DT, encode, load_vae


@torch.inference_mode()
def run(roots, dest, block):
    vae = load_vae()

    def decode(z):
        return vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1) * 0.5 + 0.5

    def enc(x):
        return encode(vae, x.to(DT))[:, -3:].float()

    with dest.open("x", newline="") as f:
        writer = None
        for root in roots:
            vae.model.clear_cache()
            tail = []
            for i in range(1, block + 1):
                z = torch.load(
                    root / f"b{i:04}/latent.pt", weights_only=True, map_location="cuda"
                )
                cache = vae.model._feat_map
                if i == block:
                    cache = [v.clone() if torch.is_tensor(v) else v for v in cache]
                tail = (tail + [decode(z)])[-3:]
            x = torch.cat(tail)[-33:].float()
            if len(x) != 33:
                raise ValueError("Require a 33 frame aligned window")
            orig = enc(x)
            current = x[-12:]

            def restore(candidate, cache=cache):
                vae.model.clear_cache()
                vae.model._feat_map = [
                    v.clone() if torch.is_tensor(v) else v for v in cache
                ]
                return decode(candidate)

            assert torch.equal(current, restore(z))
            assert torch.equal(orig, enc(x))
            windows = [(j, 1) for j in range(12)] + [
                (s, n) for n in [2, 4, 6] for s in [0, 2, 12 - n]
            ]
            for s, n in windows:
                y = x.clone()
                region = y[-12:][s : s + n, 192:288, 344:488]
                region.add_(
                    torch.tensor([24.0, -8.0, 12.0], device="cuda") / 255
                ).clamp_(0, 1)
                goal = y[-12:] - current
                edit = goal.abs().amax(-1) > 0
                code = enc(y)
                delta = code - orig
                gate = F.max_pool3d(edit.float()[None, None], (4, 8, 8), (4, 8, 8))
                gate = F.avg_pool3d(
                    F.max_pool3d(gate, (1, 3, 3), 1, (0, 1, 1)), (1, 3, 3), 1, (0, 1, 1)
                ).transpose(1, 2)
                for method, dz in [
                    ("base", delta),
                    ("spatial", delta * gate.amax(1, keepdim=True)),
                    ("local", delta * gate),
                ]:
                    recovered = restore((z.float() + dz).to(DT))
                    change = recovered - current
                    e = (change - goal).abs() * 255
                    frame = e.flatten(1).mean(1)
                    rec = {
                        "case": root.name,
                        "block": block,
                        "start": s + 1,
                        "length": n,
                        "method": method,
                        "target": e[edit].mean().item(),
                        "outside": e[~edit].mean().item(),
                        "realized": (
                            (goal * change).sum() / goal.square().sum()
                        ).item(),
                        "before": frame[:s].sum().item(),
                        "after": frame[s + n :].sum().item(),
                    }
                    rec.update({f"f{i + 1}": v for i, v in enumerate(frame.tolist())})
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(rec))
                        writer.writeheader()
                    writer.writerow(rec)
                f.flush()
            print("done", root, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--block", type=int, default=17)
    a = p.parse_args()
    run(a.roots, a.dest, a.block)
