"""Same-noise opening-shot ablation. Reweight a literal text span via cross attention."""

import argparse
import json
from pathlib import Path

import torch

from videoedit.adapters.self_forcing import prefill, store, u8
from videoedit.adapters.sf_model import (
    WAN,
    HuggingfaceTokenizer,
    Rollout,
    encode_prompts,
    load_net,
    load_vae,
)
from videoedit.media import ordered, write_streams
from videoedit.render import save


def focus_span(tok, source, span, context, copies):
    """Duplicate contextual token vectors into padding. Does not add text, crop or resample."""
    if not span or source.count(span) != 1 or type(copies) is not int or copies < 1:
        raise ValueError("Specify an unambiguous, verbatim prompt span")
    tokens, valid = tok(source, return_mask=True, add_special_tokens=True)
    n = int(valid.sum())
    phrase = tok.tokenizer.encode(span, add_special_tokens=False)
    seq = tokens[0, :n].tolist()
    matches = [
        i for i in range(n - len(phrase) + 1) if seq[i : i + len(phrase)] == phrase
    ]
    if len(matches) != 1 or n + copies * len(phrase) > context.shape[1]:
        raise ValueError(
            "Need an exact token subsequence and sufficient unused padding"
        )
    i = matches[0]
    result = context.clone()
    result[:, n : n + copies * len(phrase)] = context[:, i : i + len(phrase)].repeat(
        1, copies, 1
    )
    return result, {"first_token": i, "count": len(phrase), "copies": copies}


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--ids", nargs="+", required=True)
    p.add_argument("--copies", type=int, default=5)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--span", required=True)
    q = p.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())["cases"]
    inputs = {r["id"]: r for r in cases}
    prompt = inputs[q.ids[0]]["prompt"]
    if not all(inputs[k]["prompt"] == prompt for k in q.ids):
        raise ValueError("Use a single prompt per job")
    base = encode_prompts({"base": prompt})["base"]
    tok = HuggingfaceTokenizer(
        name=str(WAN / "google/umt5-xxl"), seq_len=512, clean="whitespace"
    )
    changed, details = focus_span(tok, prompt, q.span, base, q.copies)
    net, vae = load_net(), load_vae()
    r = Rollout(net, base, 0)
    for key in q.ids:
        seed = inputs[key]["seed"]
        out = q.out / key
        out.mkdir(parents=True, exist_ok=False)
        save(
            out / "probe.json",
            dict(
                kind="attention_probe",
                seed=seed,
                prompt=prompt,
                span=q.span,
                blocks=q.blocks,
                **details,
            ),
        )
        r.seed = seed
        vae.model.clear_cache()
        history = []
        lengths = [9] + [12] * (q.blocks - 1)
        for b in range(1, q.blocks + 1):
            pos = prefill(r, history, changed)
            z = r.sample(pos, noise_index=b - 1)
            x = vae.decode_to_pixel(z, use_cache=True)[0].permute(0, 2, 3, 1)
            frames = u8((x + 1) * 0.5)
            store(out / f"b{b:04}" / "frames", frames)
            history.append(z)
        write_streams([ordered(out, lengths)], out / "probe.mp4", 16, None)
        print(key, details, flush=True)


if __name__ == "__main__":
    main()
