"""Per-block audit from lossless decoded RGB. Run once per trajectory."""

import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def appearance(im, mask, box):
    # An independent audit: gradients at 2 scales and colour quartiles, not the router score.
    x, y, w, h = box
    if w < 64 or h < 32 or h > 4 * w:
        return {}
    size = (192, round(192 * h / w))
    inside = cv.resize(mask[y : y + h, x : x + w], size, interpolation=cv.INTER_AREA)
    inside = (
        cv.erode(inside, np.ones((11, 11), np.uint8), borderType=cv.BORDER_CONSTANT, borderValue=0)
        > 190
    )
    if inside.sum() < 160:
        return {}
    rgb = cv.resize(
        im[y : y + h, x : x + w], size, interpolation=cv.INTER_AREA if w > 192 else cv.INTER_LINEAR
    )
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    y = lab[:, :, 0].astype(np.float32)
    a, b = np.percentile(lab[inside, 1:], [25, 50, 75], axis=0).T
    data = {f"{k}{i}": v for k, channel in zip("ab", (a, b)) for i, v in enumerate(channel)}
    for name, sigma in [("grad", 0.65), ("coarse", 2.0)]:
        g = cv.GaussianBlur(y, (0, 0), sigma)
        gx, gy = [cv.Scharr(g, cv.CV_32F, i, 1 - i) / 32 for i in (0, 1)]
        strength = np.hypot(gx[inside], gy[inside])
        data[name] = np.percentile(strength, 55)
    return data


def geometry(im, mask):
    fg = (mask > 160).astype(np.uint8)
    area = fg.mean()
    if area < 0.002:
        return {}
    x, y, w, h = cv.boundingRect(fg)
    height, width = fg.shape
    border = int(x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2)
    return dict(
        area=area,
        cx=(x + w / 2) / width,
        cy=(y + h / 2) / height,
        edge=border,
        **appearance(im, mask, (x, y, w, h)),
    )


def motion(prev, now, mask, category, engine):
    # Adjacent-frame flow in a camera-relative coordinate system.
    fg = cv.resize(mask, prev.shape[::-1], interpolation=cv.INTER_AREA)
    bg = cv.dilate(fg, np.ones((17, 17), np.uint8)) < 50
    if (fg > 175).sum() < 120 or bg.sum() < 500:
        return {}
    f = engine.calc(prev, now, None)
    if category == "car":
        y, x = np.indices(prev.shape, dtype=np.float32)
        x -= np.mean(x[fg > 175])
        y -= np.mean(y[fg > 175])
        r = np.hypot(x, y)
        bg &= (r > 45) & (y > -50)
        if bg.sum() < 500:
            return {}
        direction = np.median((f[..., 0] * x + f[..., 1] * y)[bg] / r[bg])
    else:
        direction = np.median(f[..., 0][fg > 175]) - np.median(f[..., 0][bg])
    return {"flow": direction, "speed": np.median(np.hypot(*f[bg].T))}


def median(rows, key):
    vals = [r[key] for r in rows if key in r]
    return float(np.median(vals)) if vals else float("nan")


def audit(path):
    category = json.loads((path / "task.json").read_text())["category"]
    engine = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
    last = None
    rows = []
    for meta in sorted(path.glob("b????.json")):
        event = json.loads(meta.read_text())
        images = np.load(meta.with_suffix(".npy"))
        masks = np.load(path / (meta.stem + "m.npy"))
        for j, (im, m) in enumerate(zip(images, masks, strict=True)):
            row = dict(b=event["b"], j=j + 1, action=event.get("action", 0), **geometry(im, m))
            gray = cv.resize(
                cv.cvtColor(im, cv.COLOR_RGB2GRAY), (416, 240), interpolation=cv.INTER_AREA
            )
            if last is not None:
                prev, pm, previous = last
                row.update(motion(prev, gray, pm, category, engine))
                if "cx" in row and "cx" in previous:
                    row["jump"] = np.hypot(row["cx"] - previous["cx"], row["cy"] - previous["cy"])
            rows.append(row)
            last = (gray, m, row)
    ref = [r for r in rows if 2 <= r["b"] <= 5]
    anchor = {k: median(ref, k) for k in set().union(*ref)}
    if sum("grad" in r for r in ref) < 24:
        raise ValueError("Insufficient common prefix")
    for r in rows:
        r["det"] = int("area" in r)
        r["framed"] = 0
        if "area" in r:
            r["scale"] = r["area"] / anchor["area"]
            r["offset"] = np.hypot(r["cx"] - anchor["cx"], r["cy"] - anchor["cy"])
            r["framed"] = int(not r["edge"] and (0.55 <= r["scale"] <= 1.8) and r["offset"] <= 0.18)
        if "grad" in r:

            def drift(k, r=r):
                return abs(np.log((r[k] + 0.1) / (anchor[k] + 0.1)))

            r["tex"] = 0.65 * drift("grad") + 0.35 * drift("coarse")
            r["color"] = np.mean(
                [
                    np.hypot(r["a" + i] - anchor["a" + i], r["b" + i] - anchor["b" + i])
                    for i in "012"
                ]
            )
            r["material"] = r["tex"] + r["color"] / 32
        if "flow" in r:
            r["positive"] = int(r["flow"] > 0)
            r["active"] = int(
                r["flow"] * anchor["flow"] > 0
                and 0.33 <= r["speed"] / max(anchor["speed"], 0.1) <= 3
            )
        r["pass"] = int(
            r["framed"]
            and r.get("active", 0)
            and r.get("tex", 99) <= 0.45
            and r.get("color", 99) <= 15
        )
    return rows


def blocks(rows):
    for b in sorted({r["b"] for r in rows}):
        group = [r for r in rows if r["b"] == b]
        block = {"b": b, "action": group[0]["action"]}
        for k in ["det", "framed", "positive", "active", "pass"]:
            block[k] = np.mean([r.get(k, 0) for r in group])
        for k in [
            "edge",
            "jump",
            "area",
            "scale",
            "offset",
            "flow",
            "speed",
            "tex",
            "grad",
            "coarse",
            "color",
            "material",
        ]:
            vals = [r[k] for r in group if k in r]
            block[k] = float(np.mean(vals) if k == "edge" else np.median(vals)) if vals else ""
        yield block


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    cv.setNumThreads(1)
    for path in args.paths:
        rows = audit(path)
        write_csv(path / "frames.csv", rows)
        data = list(blocks(rows))
        write_csv(path / "blocks.csv", data)
        print(
            path,
            len(data),
            {
                k: round(median([r for r in data[-8:] if r[k] != ""], k), 2)
                for k in ("material", "framed", "active", "pass", "scale", "flow")
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
