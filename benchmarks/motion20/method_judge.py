"""Blind qualitative assessment in a new context. Keep the answer frozen before unblinding."""

import argparse
import json
import shutil
from pathlib import Path

from method_review import complete, prepare, read
from method_run import command_agent, put

PROMPT = """You are an independent video verifier. Work only in this directory.
Read prompt.txt and view all eight blocks-*.jpg in order with the image viewer. Columns W X Y Z are
anonymous full videos submitted for the same prompt. Each group of three rows shows first,
middle and last frames of a block, with four blocks per sheet, in temporal order.
Use python frames.py START END for an inclusive range of up to 12 consecutive frames
(numbered 1..381, 16 fps) to examine uncertain transitions, then open the resulting interval.jpg.
Block 1 has 9 frames, later blocks 12. Inspect at least one consecutive interval.
Assess each submitted video independently. Respect the requested camera and physics, identity,
contact and true action progress. Look for slipping, phase resets, repeated cycles, texture,
background deformation, implausible effects and severe degradation. Don't reward a frozen subject
or a slower action merely for smoothness. Infer occluded contact only with support. If uncertain,
say so. Use two consecutive blocks to confirm sustained major errors, and report any clear severe
transient separately. Then rank overall preference, allowing ties. Do not infer the methods.
Return only JSON with keys W, X, Y, Z. For each use fields
rank (integer, 1 best, ties permitted), pass (boolean), severe (boolean), first_block
(integer first sustained major error 1..32, null if none), evidence (specific observations with block
numbers including uncertainty in Chinese). No other tools or external sources."""
EXTRACT = """import sys
import imageio_ffmpeg as ff
from PIL import Image
first,last = map(int,sys.argv[1:])
assert 1<=first<=last<=381 and last-first<12
stream=ff.read_frames("comparison.mp4")
w,h=next(stream)["size"]
sheet=Image.new("RGB",(w, (h//2)*((last-first+2)//2)))
for i,buf in enumerate(stream,1):
    if first<=i<=last:
        im=Image.frombytes("RGB",(w,h),buf)
        sheet.paste(im.resize((w//2,h//2)),((i-first)%2*(w//2),(i-first)//2*(h//2)))
    if i>=last: break
sheet.save("interval.jpg",quality=94)
"""


def verdict(text):
    raw = json.loads(
        text.strip()
        .removeprefix("\x60\x60\x60json")
        .removesuffix("\x60\x60\x60")
        .strip()
    )
    if set(raw) != set("WXYZ"):
        raise ValueError("Missing video")
    if not any(row.get("rank") == 1 for row in raw.values()):
        raise ValueError("No preferred video")
    for row in raw.values():
        first = row["first_block"]
        if (
            type(row["rank"]) is not int
            or not 1 <= row["rank"] <= 4
            or type(row["pass"]) is not bool
            or type(row["severe"]) is not bool
            or not isinstance(row["evidence"], str)
            or not row["evidence"].strip()
            or (first is not None and (type(first) is not int or not 1 <= first <= 32))
        ):
            raise ValueError("Invalid rating")
    return raw


def judge(root, key, trusted=False, n=1):
    target = root / "review" / key
    folder = target / f"independent{n}"
    if (folder / "sealed.json").is_file():
        return read(folder / "sealed.json")
    packet = target / "blind"
    if not complete(packet):
        packet = prepare(root, key)
    (packet / "frames.py").write_text(EXTRACT, encoding="utf8")
    folder.mkdir(exist_ok=True)
    # Each assessor gets a fresh copy without previous crop, grade or mapping.
    local = folder / "sample"
    if not local.exists():
        shutil.copytree(packet, local, ignore=shutil.ignore_patterns("interval.jpg"))
    if not complete(local):
        raise ValueError("Verifier has incomplete media")
    log = folder / "turn.jsonl"
    if not log.exists():
        usage = command_agent(local, PROMPT, log, trusted)
        put(folder / "usage.json", usage)
    rows = [json.loads(x) for x in log.read_text(encoding="utf8").splitlines()]
    replies = [
        x["item"]["text"]
        for x in rows
        if x.get("type") == "item.completed"
        and x.get("item", {}).get("type") == "agent_message"
    ]
    if not replies or rows[-1]["type"] != "turn.completed":
        raise ValueError("Incomplete review")
    ratings = verdict(replies[-1])
    put(folder / "sealed.json", ratings)
    return ratings


def unblind(root, key, n=1):
    target = root / "review" / key
    ratings = read(target / f"independent{n}" / "sealed.json")
    mapping = read(target / "private.json")
    if sorted(mapping["order"]) != list("ABCD") or any(
        read(root / (key + arm) / "receipt.json")["sha256"] != mapping["hashes"][arm]
        for arm in "ABCD"
    ):
        raise ValueError("Changed review inputs")
    return {a: ratings[l] for l, a in zip("WXYZ", mapping["order"], strict=True)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("key")
    p.add_argument("--trusted", action="store_true")
    p.add_argument("--round", type=int, default=1)
    a = p.parse_args()
    judge(a.root, a.key, a.trusted, a.round)
    print(unblind(a.root, a.key, a.round))
