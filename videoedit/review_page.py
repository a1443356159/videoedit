"""Offline, frame-steppable timeline of one or more synchronized comparisons."""

import argparse
import json
from pathlib import Path

from .generation_protocol import digest, read


def collect(label, timeline, pair):
    reviews = []
    revision = None
    report = pair["director_report"]
    history = {item["block"]: item for item in report["history_calls"]}
    n = 0
    pending = first = None
    for row in timeline:
        b = row["block"]
        if row["phase"] == "predict":
            pending = row
            if first is None:
                first = row
        if row["phase"] != "review":
            continue
        if not pending or pending["block"] != b or b != len(reviews) + 1:
            raise ValueError("Missing prediction or out-of-order review")
        if row["action"] == "revise":
            revision = row["assessment"] + "\n" + pending["program"]
        elif row["action"] in ("continue", "finish"):
            end = n + pair["lengths"][b - 1]
            reviews.append(
                {
                    "start": n,
                    "end": end,
                    "review": row["assessment"],
                    "alarm": first.get("alarm"),
                    "initial_evidence": first.get("evidence"),
                    **{k: row.get("state", {}).get(k) for k in ("status", "contact", "wake")},
                    "revision": revision,
                    "history": history.get(b),
                    **{k: pending[k] for k in ("step", "evidence", "program", "action")},
                }
            )
            n = end
            revision = None
            first = None
        else:
            raise ValueError("Unreleased video")
        pending = None
    if n != report["frames"] or timeline[-1]["action"] != "finish":
        raise ValueError("Incomplete timeline")
    return {
        "label": label,
        "blocks": reviews,
        "frames": n,
        **{k: pair[k] for k in ("fps", "seed", "prompt", "settings")},
    }


def item(label, timeline, pair, directory, video, original, agent):
    info = read(pair)
    if digest(timeline) != info["director_report"]["timeline_sha256"]:
        raise ValueError("Different timeline")
    entry = collect(label, read(timeline), info)
    for key, file, expected in (
        ("video", video, info["comparison_sha256"]),
        ("original", original, info["original_sha256"]),
        ("agent", agent, info["director_report"]["video_sha256"]),
    ):
        if (
            Path(file).name != file
            or not file.endswith(".mp4")
            or digest(directory / file) != expected
        ):
            raise ValueError(f"Invalid or mismatched video {file}")
        entry[key] = file
    # Companion reel is optional for existing runs. Only link a sibling file.
    if info["director_report"]["revised_blocks"]:
        reel = (
            "revisions.mp4"
            if video == "comparison.mp4"
            else video.removesuffix("-compare.mp4") + "-revisions.mp4"
        )
        if (directory / reel).is_file():
            entry["revisions"] = reel
    return entry


def write_page(target, items, extras=()):
    if not items:
        raise ValueError("No comparisons")
    template = (Path(__file__).parent / "templates/comparison.html").read_text(encoding="utf8")
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    import html

    links = []
    for label, name in extras:
        file = target.parent / name
        if file.name != name or file.suffix != ".mp4" or not file.is_file():
            raise ValueError("Expected a local supplemental MP4")
        links.append(f'<a href="./{html.escape(name)}">{html.escape(label)}</a>')
    extra = ""
    if links:
        extra = "<h2>更多同步对照</h2><nav>" + "".join(links) + "</nav>"
    # Extras precede the embedded data. Never substitute into the input text.
    target.write_text(
        template.replace("_DATA_", data, 1).replace("_EXTRAS_", extra, 1), encoding="utf8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument(
        "--shot",
        nargs=6,
        action="append",
        required=True,
        metavar=("LABEL", "TIMELINE", "PAIR", "COMPARE_MP4", "RAW_MP4", "AGENT_MP4"),
    )
    p.add_argument("--extra", nargs=2, action="append", default=[], metavar=("LABEL", "VIDEO"))
    args = p.parse_args()
    items = [
        item(label, Path(timeline), Path(pair), args.target.parent, *names)
        for label, timeline, pair, *names in args.shot
    ]
    write_page(args.target, items, args.extra)


if __name__ == "__main__":
    main()
