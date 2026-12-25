"""Self Forcing only. Interventions affect the active prediction, never saved prefix tensors."""

import numpy as np

from ..director.methods import weights
from ..director.session import digest

HISTORY_SIZE = 6
STEPS = (1, 2, 3, 4)


def selection(request, b, available):
    if request is None:
        return {}
    if not isinstance(request, dict) or set(request) - {"read", "patch_kv", "reread"}:
        raise ValueError("Unknown history option")
    out = {}
    for option, ids in (
        ("read", request.get("read", available)),
        ("reread", request.get("reread", {}).get("ids", [])),
    ):
        if (
            not isinstance(ids, (list, tuple))
            or len(ids) > HISTORY_SIZE
            or any(type(i) is not int or not 1 <= i < b for i in ids)
            or sorted(set(ids)) != list(ids)
        ):
            raise ValueError(
                "Use up to six distinct past blocks in chronological order"
            )
        if option in request and not ids:
            raise ValueError("An explicit history must not be empty")
        out[option] = list(ids)
    return out


def prepare(request, selection, parents, load, kv, layout, dtype):
    import torch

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
        if not steps or any(type(s) is not int or s not in STEPS for s in steps):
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
    import torch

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
