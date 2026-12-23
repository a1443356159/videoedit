import csv
import json
import tempfile
import unittest
from pathlib import Path

from videoedit.paired_report import collect, match


class PairedAuditTest(unittest.TestCase):
    def test_missing_observations_and_alarm(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "task.json").write_text(json.dumps({"id": "sample", "seed": 7}))
            with (path / "frames.csv").open("w", newline="") as fp:
                w = csv.writer(fp)
                w.writerow(["b", "j", "det", "framed", "pass", "flow", "active", "positive"])
                for b in range(1, 41):
                    (path / f"b{b:04}.json").write_text(
                        json.dumps({"b": b, "action": int(b == 13)})
                    )
                    if b <= 5:
                        (path / f"b{b:04}.npy").write_bytes(b"test")
                    for j in range(1, 10 if b == 1 else 13):
                        good = int(b >= 6 and b not in (9, 12, 13))
                        w.writerow(
                            (b, j, good, good, good, 2 if good else "", 1 if j <= 6 else "", 1)
                        )
            row, scores = collect(path)
            self.assertEqual(row["alarm"], 12)
            self.assertEqual(row["active"], 0.5)
            self.assertEqual(row["late_n"], 0)
            self.assertEqual(row["material"], "")
            self.assertEqual(row["first"], 13)
            self.assertEqual(len(scores), 40)

    def test_false_trigger(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for m in ("a", "b"):
                path = root / m
                path.mkdir()
                (path / "frames.csv").write_text("b,j,area,cx,cy,flow\n")
                (path / "b0006.npy").write_text(m)
            with self.assertRaisesRegex(ValueError, "diverged"):
                match(root / "a", root / "b", 7)
