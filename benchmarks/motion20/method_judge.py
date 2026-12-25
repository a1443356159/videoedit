"""Blind qualitative assessment in a new context. Keep the answer frozen before unblinding."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from method_review import complete, prepare, read
from method_run import command_agent, put

SKILL = Path(__file__).resolve().parents[2] / "skills/video-verifier/SKILL.md"
DIMENSIONS = ("prompt", "physics", "motion", "continuity", "appearance")
PROTOCOL = "video-verifier-v2"
INSTRUCTIONS = """Work only inside this anonymous review directory.
Read prompt.txt as the shot specification. Use the image viewer to examine all eight
blocks-*.jpg in order. Each sheet contains four blocks with first, middle and last
frames. Columns W X Y Z are anonymous submissions for the same prompt. Run
python frames.py START END for at least one important interval of 2 to 12 consecutive
frames (inclusive, 1..381, 16 fps), then view interval.jpg. Block 1 has 9 frames,
later blocks 12. Check further intervals when the evidence is ambiguous.
Return only a JSON object with four keys W, X, Y, Z. In each entry supply
rank (integer, 1 best, ties allowed), pass (boolean), severe (boolean),
first_block (first block of a major failure lasting two or more successive blocks,
1..32 or null), evidence (Chinese observations with specific block or frame numbers,
including uncertainty and any severe transient), and five separate fields
prompt, physics, motion, continuity, appearance, each one of ok, minor, major, unknown.
A severe incident or a sustained major error requires pass=false. A clip can fail
without a sustained defect. No external sources or other tools."""


def instructions():
    skill = SKILL.read_text(encoding="utf8")
    return INSTRUCTIONS + "\n\n" + skill.split("---", 2)[-1].strip()


def protocol(folder):
    path = folder / "protocol.json"
    return read(path)["id"] if path.exists() else "legacy-v1"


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


def verdict(text, *, graded=False):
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
        if graded:
            labels = [row.get(d) for d in DIMENSIONS]
            if any(v not in ("ok", "minor", "major", "unknown") for v in labels):
                raise ValueError("Missing or invalid diagnostic grade")
            if row["pass"] and (
                row["severe"] or first is not None or "major" in labels
            ):
                raise ValueError("Acceptance conflicts with a reported major failure")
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
        prompt = instructions()
        put(
            folder / "protocol.json",
            {
                "id": PROTOCOL,
                "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "instructions": prompt,
            },
        )
        usage = command_agent(local, prompt, log, trusted)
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
    ratings = verdict(replies[-1], graded=protocol(folder) == PROTOCOL)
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
