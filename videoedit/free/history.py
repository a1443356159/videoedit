"""Self Forcing only. Interventions affect the active prediction, never saved prefix tensors."""

import numpy as np
import torch

from .methods import weights
from .session import digest


def prepare(request, selection, parents, load, kv, layout, dtype):
    f, tokens = layout
    ids = selection["read"]
    reads = [load(parents[i - 1]) for i in ids]
    device = kv[0]["k"].device
    trace = {"read": ids, "extra_prefill": 0}
    alt = patch = None
    if "patch_kv" in request:
        item = request["patch_kv"]
        if set(item) != {"block", "aligned", "weight"} or item["block"] not in ids:
            raise ValueError(
                "Patch requires a selected block, aligned latent, and KV weight"
            )
        slot = ids.index(item["block"])
        array = np.asarray(item["aligned"], dtype=np.float32)
        if array.shape != tuple(reads[slot].shape[1:]) or not np.isfinite(array).all():
            raise ValueError("Aligned latent must be finite and match one target block")
        donor = torch.tensor(array.copy(), device=device, dtype=dtype)[None]
        if not torch.isfinite(donor).all():
            raise ValueError("Nonfinite latent after dtype conversion")
        _, _, h, w = array.shape
        a = weights(item["weight"], (f, h // 2, w // 2))
        if a.size != f * tokens:
            raise ValueError("Wrong KV layout")
        trace["patch_kv"] = {
            "block": item["block"],
            "donor": digest(array),
            "weight": digest(a),
            "active": int(np.count_nonzero(a)),
        }
        if a.any() and not torch.equal(donor, reads[slot]):
            patch = (
                slot,
                donor,
                torch.tensor(a.copy(), device=device).reshape(1, -1, 1, 1),
            )
            trace["extra_prefill"] += slot + 1
    if "reread" in request:
        item = request["reread"]
        if set(item) != {"ids", "weight", "steps"}:
            raise ValueError("reread needs ids, weight and steps")
        steps = sorted(set(item["steps"]))
        if not steps or any(type(s) is not int or s not in (1, 2, 3, 4) for s in steps):
            raise ValueError("Invalid reread steps")
        ref_ids = selection["reread"]
        a = weights(item["weight"], (f, *reads[0].shape[-2:]))
        trace["reread"] = {
            "ids": ref_ids,
            "weight": digest(a),
            "steps": steps,
            "active": int(np.count_nonzero(a)),
        }
        if a.any():
            alt = (
                [load(parents[i - 1]) for i in ref_ids],
                torch.tensor(a.copy(), device=device)[None, :, None],
                steps,
            )
            trace["extra_prefill"] += len(ref_ids)
    return reads, patch, alt, trace


def install(r, emb, reads, patch, prefill, size):
    if not patch:
        return prefill(r, reads, emb)
    slot, donor, weight = patch
    # Rebuild at the target time, within the same preceding history. Reusing keys
    # from another position directly would also copy its positional encoding.
    zone = slice(slot * size, (slot + 1) * size)
    prefill(r, [*reads[:slot], donor], emb)
    saved = [(q["k"][:, zone].clone(), q["v"][:, zone].clone()) for q in r.kv]
    pos = prefill(r, reads, emb)
    for layer, pair in zip(r.kv, saved, strict=True):
        for k, ref in zip(("k", "v"), pair, strict=True):
            dst = layer[k][:, zone]
            dst.copy_(torch.lerp(dst.float(), ref.float(), weight).to(dst.dtype))
    return pos
