"""Offline replay, never attached to a generation workspace.

For each block on the selected trajectory, compare acting vs skipping that block.
The next block on each side receives no edit. Compare the entire committed plan
with retaining only its first edited block as a separate long-run contrast.
"""

import argparse
from pathlib import Path

import torch

from videoedit.free.session import put, read
from videoedit.free.wan import Wan, identify


def trace(folder):
    return read(folder / "trace.json")


def save_or_load(model, d, b):
    if (d / "trace.json").is_file():
        z = model.load(d)
        assert identify(z) == trace(d)["latent"]
        assert [identify(x) for x in model.history] == trace(d)["history"]
        model._append(z, model._decode(z))
    else:
        d.mkdir(exist_ok=True, parents=True)
        model.block(d, b, None, ())


def link(source, dest):
    if not dest.exists():
        dest.symlink_to(source.resolve(strict=True))
    assert source.resolve() == dest.resolve()


@torch.inference_mode()
def main(root, key, scope):
    agent = root / "expts" / key
    task = read(agent / "task.json")
    data = agent / "data"
    selected = read(data / "final.json")["name"]
    owners = read(data / selected / "branch.json")["owners"]
    assert len(owners) == task["blocks"]
    actual = {b: data / o / f"b{b:04}" for b, o in enumerate(owners, 1)}
    for b in range(task["blocks"] + 1, task["blocks"] + task["audit"] + 1):
        actual[b] = agent / "audit" / f"b{b:04}"
    changed = [b for b in actual if trace(actual[b])["edits"]]
    print(key, changed, flush=True)
    dest = root / "ablation" / key
    dest.mkdir(exist_ok=True, parents=True)
    if not changed:
        put(dest / "no-edits.json", {"branch": selected})
        return
    w = Wan(task["prompt"])
    if scope in ("first", "both"):
        folder = dest / "first"
        folder.mkdir(exist_ok=True)
        w.restore([], task["seed"])
        for b, p in actual.items():
            d = folder / p.name
            if b <= changed[0]:
                link(p, d)
            save_or_load(w, d, b)
            print("first", b, flush=True)
        put(folder / "done.json", {"first": changed[0]})
    if scope in ("local", "both"):
        w.restore([], task["seed"])
        real = {b: trace(p) for b, p in actual.items()}

        # Only copies of VAE state are reused. KV is always reset by prefill.
        def snapshot():
            return (
                w.history.copy(),
                w.tail.copy(),
                [v.clone() if torch.is_tensor(v) else v for v in w.vae.model._feat_map],
            )

        def restore(s):
            w.history, w.tail, w.vae.model._feat_map = s

        witnesses = []
        for b in range(1, task["blocks"] + 1):
            if b in changed:
                prefix = snapshot()
                d = dest / f"skip{b:04}"
                save_or_load(w, d, b)
                assert trace(d)["history"] == real[b]["history"]
                n = dest / f"next{b:04}"
                save_or_load(w, n, b + 1)
                assert trace(n)["history"][-1] == trace(d)["latent"]
                restore(prefix)
                # If the next block is edited, its own skip is the clean continuation.
                witnesses.append(
                    {
                        "block": b,
                        "with": str(actual[b]),
                        "without": str(d),
                        "next_with": str(
                            dest / f"skip{b + 1:04}"
                            if b + 1 in changed
                            else actual[b + 1]
                        ),
                        "next_without": str(n),
                    }
                )
                print("paired", b, flush=True)
            save_or_load(w, actual[b], b)
        for r in witnesses:
            next_with = trace(Path(r["next_with"]))
            assert (
                next_with["history"][-1] == real[r["block"]]["latent"]
                and not next_with["edits"]
            )
        put(dest / "pairs.json", witnesses)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("key")
    p.add_argument("scope", choices=["first", "local", "both"])
    a = p.parse_args()
    main(a.root, a.key, a.scope)
