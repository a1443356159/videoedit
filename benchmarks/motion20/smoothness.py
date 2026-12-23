"""Post hoc localization of VBench-Long motion smoothness changes by time and RGB edits."""

import argparse
import csv
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def collect(roots):
    clips = {}
    for root in roots:
        path = root / "scores/long/motion_smoothness_eval_results.json"
        for item in read(path)["motion_smoothness"][1]:
            stem = Path(item["video_path"]).stem
            key, index = stem.split("_")
            sample, arm = key.split("-")
            clip = clips.setdefault((sample, int(index)), {})
            if arm in clip:
                raise ValueError("Duplicate clip")
            clip[arm] = float(item["video_results"])
    return clips


def analyze(clips, actions):
    result = []
    for (key, i), scores in sorted(clips.items()):
        start = min(349, i * 32)
        end = start + 32
        mass = 0.0
        coverage = 0
        total = 0
        for b in range(1, 33):
            lo = max(0, (b - 1) * 12 - 3)
            hi = b * 12 - 3
            overlap = max(0, min(end, hi) - max(start, lo))
            total += overlap
            for e in actions[key][b - 1]:
                if e["program"].startswith(("tone:", "surface:", "memory:")):
                    continue
                mass += overlap * e["rgb_mae"]
                coverage += overlap
        if total != 32 or coverage > 32:
            raise ValueError("Invalid frame accounting")
        result.append(
            {
                "id": key,
                "clip": i + 1,
                "first_frame": start + 1,
                "edited_frames": coverage,
                "geometry_rgb_mae": mass / 32,
                "original": scores["0"],
                "agent": scores["1"],
                "delta_pp": 100 * (scores["1"] - scores["0"]),
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("edits", type=Path)
    p.add_argument("--root", type=Path, help="Extract edits from completed runs")
    p.add_argument("--work", type=Path, nargs="+", help="Evaluated batches")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.root:
        edits = {}
        for m in sorted((a.root / "runs").glob("m[0-9][0-9]/*/manifest.json")):
            render = m.parent / "render"
            edits[m.parent.parent.name] = [
                read(render / f"b{b:04d}/events.json")["edits"] for b in range(1, 33)
            ]
        a.edits.write_text(json.dumps(edits, indent=2), encoding="utf8")
    if a.work:
        edits = read(a.edits)
        clips = collect(a.work)
        if set(clips) != {(key, i) for key in edits for i in range(12)}:
            raise ValueError("Need all twelve clips per video")
        rows = analyze(clips, edits)
        with a.out.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
