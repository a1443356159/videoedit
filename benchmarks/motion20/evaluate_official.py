"""Run unmodified VBench and VBench-Long custom-input metrics on verified paired MP4s."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

DIMS = (
    "subject_consistency",
    "background_consistency",
    "aesthetic_quality",
    "imaging_quality",
    "motion_smoothness",
    "dynamic_degree",
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root, work, ids):
    if root.is_file():
        manifest = json.loads(root.read_text(encoding="utf8"))
        if set(manifest) != set(ids) or len(ids) != len(set(ids)):
            raise ValueError("Expected every file in the manifest exactly once")
        videos = {}
        for key in ids:
            entry = manifest[key]
            if not key.isalnum() or not key.isascii():
                raise ValueError("Use distinct alphanumeric video IDs")
            path = (root.parent / entry["path"]).resolve(strict=True)
            if path.suffix != ".mp4" or sha(path) != entry["sha256"]:
                raise ValueError(f"File checksum mismatch for {key}")
            videos[f"{key}.mp4"] = path
        return link_inputs(work, videos)
    videos = {}
    for key in ids:
        pair = root / "pairs" / key
        p = json.loads((pair / "pair.json").read_text())
        if not p["prefix_matches"] or p["lengths"] != [9] + [12] * 31:
            raise ValueError("Invalid video pair")
        run = root / "export" / key
        video = run / "video.mp4"
        if not video.is_file():
            (video,) = (root / "runs" / key).glob("*/video.mp4")
        for i, (path, expected) in enumerate(
            (
                (pair / "original.mp4", p["original_sha256"]),
                (video, p["director_report"]["video_sha256"]),
            )
        ):
            if sha(path) != expected:
                raise ValueError(f"Mismatch {path}")
            name = f"{key}-{i}.mp4"
            videos[name] = path
    return link_inputs(work, videos)


def link_inputs(work, videos):
    files = {name: sha(path) for name, path in videos.items()}
    previous = work / "videos.json"
    if previous.is_file() and json.loads(previous.read_text()) != files:
        raise ValueError("Changed batch inputs. Use a fresh work directory.")
    for name, path in videos.items():
        for sub in ("whole", "filtered_clips"):
            link = work / sub / name
            link.parent.mkdir(exist_ok=True, parents=True)
            if link.is_symlink() and link.resolve() == path.resolve():
                continue
            link.symlink_to(path.resolve())
    for sub in ("whole", "filtered_clips"):
        if {p.name for p in (work / sub).glob("*.mp4")} != set(files):
            raise ValueError("Unexpected batch membership. Use a fresh work directory.")
    (work / "videos.json").write_text(json.dumps(files, indent=2))


def one(suite, dim, src, work):
    import socket

    import torch
    from vbench import VBench
    from vbench2_beta_long import VBenchLong

    # Torch Hub checks the default branch before using a local DINOv2 checkout.
    # Limit the network wait when running on an offline compute node.
    socket.setdefaulttimeout(8)
    if os.getenv("HF_HUB_OFFLINE") == "1":
        # Make Torch Hub use its on-disk fallback without reaching GitHub.
        os.environ["https_proxy"] = "http://127.0.0.1:9"
    long = suite == "long"
    mod = src / ("vbench2_beta_long" if long else "vbench")
    config = mod / "configs"
    out = work / "scores" / suite
    out.mkdir(parents=True, exist_ok=True)
    engine = (VBenchLong if long else VBench)(
        torch.device("cuda"), str(mod / "VBench_full_info.json"), str(out)
    )
    kwargs = {"imaging_quality_preprocessing_mode": "longer"}
    if long:
        kwargs.update(
            sb_clip2clip_feat_extractor="dinov2",
            bg_clip2clip_feat_extractor="dreamsim",
            clip_length_config="clip_length_mix.yaml",
            use_semantic_splitting=False,
            w_inclip=1.0,
            w_clip2clip=0.0,
            dev_flag=True,
            slow_fast_eval_config=str(config / "slow_fast_params.yaml"),
            sb_mapping_file_path=str(config / "subject_mapping_table.yaml"),
            bg_mapping_file_path=str(config / "background_mapping_table.yaml"),
            num_of_samples_per_prompt=5,
            static_filter_flag=False,
        )
    engine.evaluate(
        videos_path=str(work / ("filtered_clips" if long else "whole")),
        name=dim,
        prompt_list=[],
        dimension_list=[dim],
        local=True,
        read_frame=False,
        mode="long_custom_input" if long else "custom_input",
        **kwargs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("ids", nargs="+")
    p.add_argument(
        "--suites", nargs="+", choices=["standard", "long"], default=["standard", "long"]
    )
    p.add_argument("--dimensions", nargs="+", choices=DIMS, default=list(DIMS))
    p.add_argument("--worker", nargs=2)
    args = p.parse_args()
    src, root, work = (x.resolve() for x in (args.src, args.root, args.work))
    if args.worker:
        sys.path.insert(0, str(src))
        one(*args.worker, src, work)
        return
    prepare(root, work, args.ids)
    failed = []
    for suite in args.suites:
        for dim in args.dimensions:
            result = work / "scores" / suite / (dim + "_eval_results.json")
            if result.exists():
                if dim not in json.loads(result.read_text()):
                    raise ValueError(f"Incomplete {result}")
                continue
            print(suite, dim, flush=True)
            logfile = work / f"{suite}-{dim}.log"
            with logfile.open("w") as log:
                proc = subprocess.run(
                    [sys.executable, "-u", __file__, *sys.argv[1:], "--worker", suite, dim],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                    env=os.environ.copy(),
                )
            if proc.returncode or not result.exists():
                print("FAILED", logfile, logfile.read_text(errors="replace")[-450:], flush=True)
                failed.append((suite, dim))
    if failed:
        raise SystemExit(f"Failed {failed}")


if __name__ == "__main__":
    main()
