#!/usr/bin/env python3
"""Split HOTA into its detection and association factors for every method.

`HOTA = sqrt(DetA * AssA)` by definition, and a run that logs FP/FN lets us recover both
factors without the tracker internals:

    TP    = detections - FP
    DetA  = TP / (TP + FN + FP)
    AssA  = HOTA^2 / DetA

That answers the question a HOTA deficit raises: did the codec lose *detections* or did
it lose *identities*?

    python scripts/detection_vs_association.py runs/kaggle/xxx/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def factors(row: dict) -> dict | None:
    det = row.get("det_rows")
    fp, fn, hota = row.get("fp"), row.get("fn"), row.get("hota")
    if None in (det, fp, fn, hota) or hota != hota or det == 0:
        return None
    tp = det - fp
    denominator = tp + fn + fp
    if tp <= 0 or denominator <= 0:
        return None
    det_a = tp / denominator
    ass_a = (hota / 100.0) ** 2 / det_a if det_a > 0 else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "deta": det_a, "assa": ass_a, "hota": hota,
            "idf1": row.get("idf1"), "mota": row.get("mota")}


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else next(
        Path("runs/kaggle").rglob("results.json"), Path("missing.json"))
    if not path.exists():
        print(f"_no results at {path}_")
        return 1
    rows = json.loads(path.read_text())["results"]
    print(f"# Detection vs association — {path}\n")
    for method, label in (("raw", "raw"), ("tadvc", "TA-DVC"), ("x265", "x265")):
        group = [r for r in rows if r.get("method") == method]
        if not group:
            continue
        print(f"## {label}\n")
        print("| clip | point | TP | FP | FN | DetA | AssA | HOTA | MOTA |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in group:
            f = factors(row)
            if not f:
                continue
            point = row.get("lambda_vis") or row.get("qstep") or row.get("crf") or "—"
            print(f"| {row['seq']}@{row['start']} | {point} | {f['tp']:.0f} | {f['fp']:.0f} | {f['fn']:.0f} | "
                  f"{f['deta'] * 100:.1f} | {f['assa'] * 100:.1f} | {f['hota']:.2f} | {f['mota']:.2f} |")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
