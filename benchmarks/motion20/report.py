"""Create the offline paired video gallery and its overview from verified evidence."""

import argparse
import csv
import json
import shutil
from pathlib import Path

from videoedit.generation_protocol import digest, read
from videoedit.review_page import item, write_page

HERE = Path(__file__).resolve().parent
NAMES = {
    "retriever": "海滩金毛",
    "rally": "追拍赛车",
    "horse": "草地奔马",
    "sedan": "山路轿车",
    "collie": "河岸边牧",
}


def publish(root, dest, results, partial=False):
    entries, rows, files = [], [], []
    spec = read(HERE / "cases.json")
    scores = {}
    if (results / "pairs.csv").exists():
        with (results / "pairs.csv").open(encoding="utf8") as f:
            scores = {r["id"]: r for r in csv.DictReader(f)}
    ratings = {}
    for suite in ("standard", "long"):
        file = results / f"vbench_{suite}.csv"
        if file.is_file():
            with file.open(encoding="utf8") as f:
                for metrics in csv.DictReader(f):
                    ratings[metrics["id"], suite, metrics["arm"]] = metrics
    dest.mkdir(parents=True, exist_ok=True)
    for case in spec["cases"]:
        key = case["id"]
        pair = root / "pairs" / key
        row = {
            "id": key,
            "name": NAMES[case["scene"]],
            "seed": case["seed"],
            "score": scores.get(key),
        }

        def supply(name, source, key=key):
            path = dest / f"{key}-{name}.mp4"
            if not path.exists():
                shutil.copyfile(source, path)
            files.append(path.name)
            return path.name

        if (pair / "declined.json").is_file():
            info = read(pair / "declined.json")
            for name in ("original", "declined"):
                file = supply(name, pair / f"{name}.mp4")
                if digest(dest / file) != info[name + "_sha256"]:
                    raise ValueError("Mismatched diagnostic")
            if case["seed"] != info["seed"] or case["prompt"] != info["prompt"]:
                raise ValueError("Mismatched refusal")
            row.update(stop=info["block"], reason=info["assessment"])
        elif (pair / "pair.json").is_file():
            p = read(pair / "pair.json")
            if (
                not p["prefix_matches"]
                or p["seed"] != case["seed"]
                or p["prompt"] != case["prompt"]
            ):
                raise ValueError("Mismatched comparison")
            raw = supply("original", pair / "original.mp4")
            comp = supply("compare", pair / "comparison.mp4")
            run = root / "export" / key
            if not (run / "timeline.json").exists():
                (manifest,) = (root / "runs" / key).glob("*/manifest.json")
                run = manifest.parent
            direct = supply("agent", run / "video.mp4")
            if p["director_report"]["revised_blocks"]:
                supply("revisions", pair / "revisions.mp4")
            label = f"{key.upper()} {NAMES[case['scene']]}"
            entries.append(
                item(label, run / "timeline.json", pair / "pair.json", dest, comp, raw, direct)
            )
            row.update(index=len(entries))
            if ratings:
                table = {}
                for suite in ("standard", "long"):
                    table[suite] = {}
                    for arm, filename in (("original", raw), ("agent", direct)):
                        data = ratings[key, suite, arm]
                        if data["sha256"] != digest(dest / filename):
                            raise ValueError("VBench input checksum mismatch")
                        table[suite][arm] = {
                            metric: float(value)
                            for metric, value in data.items()
                            if metric not in ("id", "arm", "suite", "sha256")
                        }
                row["ratings"] = table
        elif not partial:
            raise ValueError(f"Missing {key}")
        else:
            continue
        rows.append(row)
    if entries:
        write_page(dest / "review.html", entries)
    data = json.dumps(rows, ensure_ascii=False).replace("<", r"\u003c")
    content = (HERE / "gallery.html").read_text(encoding="utf8")
    link = ""
    if (dest / "preview.mp4").exists():
        link = '<nav><a href="./preview.mp4">60 秒看完全部结尾</a>'
        if (dest / "checkpoints.jpg").exists():
            link += '<a href="./checkpoints.jpg">三个案例的抽帧图</a>'
        link += "</nav>"
    (dest / "index.html").write_text(
        content.replace("_PREVIEW_", link).replace("_ROWS_", data), encoding="utf8"
    )
    print(len(rows), "requests", len(entries), "verified pairs", len(files), "videos")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    publish(args.root, args.dest, args.results, args.partial)


if __name__ == "__main__":
    main()
