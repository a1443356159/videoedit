"""Counterfactual evidence for an editor and a separate blind verifier.

A branch is one folder with bNNNN/frames/*.jpg per block. This module needs
neither model weights nor an agent provider. Only hand off the public folder.
"""

import hashlib
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw


def decision_set(first, last_action, visible=2, holdout=2):
    if not all(
        type(n) is int and n >= 1 for n in (first, last_action, visible, holdout)
    ):
        raise ValueError("Positive block numbers and horizons required")
    if last_action < first:
        raise ValueError("End of intervention precedes its start")
    split = last_action + visible + 1
    return range(first, split), range(split, split + holdout)


def anonymize(arms, key, seed):
    names = sorted(arms)
    if len(names) != len(set(names)) or not 2 <= len(names) <= 26:
        raise ValueError("Need 2 to 26 distinct branches")
    random.Random(f"{seed}/{key}").shuffle(names)
    return {chr(65 + i): name for i, name in enumerate(names)}


def paths(root, block):
    frames = sorted((Path(root) / f"b{block:04}" / "frames").glob("*.jpg"))
    if not frames:
        raise ValueError(f"Missing block {block}")
    return frames


def evidence(dest, branches, blocks, count=4, width=288, height=166):
    """One set of rows per block. Never read beyond the supplied interval."""
    blocks = list(blocks)
    if count < 2 or not blocks or not branches:
        raise ValueError("Empty evidence interval or insufficient sampling")
    sheet = Image.new(
        "RGB", (width * count + 32, height * len(blocks) * len(branches)), "#14202a"
    )
    draw = ImageDraw.Draw(sheet)
    for i, b in enumerate(blocks):
        lengths = set()
        for r, (label, directory) in enumerate(branches.items()):
            files = paths(directory, b)
            lengths.add(len(files))
            if len(lengths) != 1 or count > len(files):
                raise ValueError(f"Unaligned frames in block {b}")
            y = height * (i * len(branches) + r)
            draw.text((16, y + height // 2 - 10), label, anchor="mm", font_size=15)
            draw.text((16, y + height // 2 + 10), str(b), anchor="mm", font_size=12)
            for j in range(count):
                file = files[round((len(files) - 1) * j / (count - 1))]
                with Image.open(file) as frame:
                    sheet.paste(
                        frame.convert("RGB").resize(
                            (width, height), Image.Resampling.LANCZOS
                        ),
                        (32 + width * j, y),
                    )
    dest = Path(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    sheet.save(dest, quality=96, subsampling=0)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def packet(
    root, key, arms, seed, first, last_action, *, phase="edit", visible=2, holdout=2
):
    """Keep blind keys, paths and decision hashes out of agent-facing images."""
    root = Path(root)
    seen, unseen = decision_set(first, last_action, visible, holdout)
    if phase == "edit":
        order = {"0": "off", "1": "p1"}
    elif phase in ("judge", "audit"):
        order = anonymize(arms, key, seed)
    else:
        raise ValueError("Unknown evidence phase")
    interval = unseen if phase == "audit" else seen
    dest = root / phase / f"{key}.jpg"
    if dest.exists():
        raise FileExistsError(dest)
    digest = evidence(
        dest, {label: arms[name] for label, name in order.items()}, interval
    )
    record = {
        "key": key,
        "phase": phase,
        "blocks": list(interval),
        "order": order,
        "sha256": digest,
    }
    secret = root / "private" / phase
    secret.mkdir(exist_ok=True, parents=True)
    (secret / f"{key}.json").write_text(json.dumps(record, indent=2))
    return record
