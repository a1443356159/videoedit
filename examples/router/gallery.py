"""Build an offline viewer for the 3-scene matched experiment."""

import csv
import json
import sys
from pathlib import Path


def main(root):
    def read(name):
        with (root / "data" / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    rows = read("pairs")
    traces = read("traces")
    local = read("local")
    for row in rows:

        def same(x, row=row):
            return all(x[k] == row[k] for k in ("method", "seed", "scene"))

        matches = [x for x in local if same(x)]
        if matches:
            row.update(matches[0])
        row["timeline"] = [
            [round(float(x["pass"]), 2), int(float(x["action"]) > 0)] for x in traces if same(x)
        ]
    cases = {
        (scene, str(n), method)
        for scene in ("beach", "prairie", "rally")
        for n in range(91401, 91404)
        for method in ("short", "long", "value", "refresh", "clean")
    }
    if len(rows) != len(cases) or {(x["scene"], x["seed"], x["method"]) for x in rows} != cases:
        raise ValueError("Incomplete experiment")
    if not all(len(x["timeline"]) == 40 for x in rows):
        raise ValueError("Expected 40 blocks")
    template = Path(__file__).with_name("view.template").read_text(encoding="utf8")
    if (
        not all((root / f"probe/beach-{n}.mp4").is_file() for n in range(91401, 91404))
        or not (root / "extended/beach-91403.mp4").is_file()
    ):
        template = (
            template.split("<details open>")[0]
            + "</main><script>"
            + template.split("</main><script>")[1]
        )
    (root / "index.html").write_text(
        template.replace("/*DATA*/", json.dumps(rows).replace("<", "\\u003c")), encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
