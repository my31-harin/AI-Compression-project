#!/usr/bin/env python3
"""Decompose MOTA into detections, misses and false positives.

MOTA is ``1 - (FN + FP + IDSW) / N_gt``. Given the ground-truth box count and the
number of detections a method emitted, that identity pins the *sum* of the error terms
even when the run only logged MOTA — which is how the "MOTA > raw video" result is
explained without re-running anything.

    python scripts/explain_mota.py            # table for every run under runs/kaggle
    python scripts/explain_mota.py --gt-cache runs/kaggle/gt-counts.json

If the run logged ``fp``/``fn`` directly (newer kernels do), those are printed and the
implied values are shown next to them for cross-checking.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ground-truth pedestrian boxes (class 1, mark == 1) per eval clip, counted from the
# official MOT17Labels.zip; regenerate with --recount if a run uses other windows
GT_BOXES = {
    ("MOT17-09", 1): 1645,
    ("MOT17-09", 251): 2267,
    ("MOT17-05", 1): 1687,
}


def decompose(mota: float, detections: int, n_gt: int) -> dict[str, float]:
    """Implied TP/FP/FN from the MOTA identity, assuming IDSW is folded into the residual."""
    if not (0 <= mota <= 100) or n_gt <= 0 or detections < 0:
        return {}
    errors = (1.0 - mota / 100.0) * n_gt          # FN + FP + IDSW
    tp = (n_gt + detections - errors) / 2.0       # N_gt + det - (FN+FP) = 2 TP
    return {
        "errors": errors,
        "tp": tp,
        "fp": detections - tp,
        "fn": n_gt - tp,
        "precision": tp / detections if detections else float("nan"),
        "recall": tp / n_gt,
    }


def rows_from_logs() -> list[dict]:
    """Pull MOTA + detection counts out of the archived kernel logs."""
    out: list[dict] = []
    for path in sorted((ROOT / "runs" / "kaggle" / "logs").glob("*.body.txt")):
        run = path.name.replace(".body.txt", "")
        clip = None
        for line in path.read_text().splitlines():
            if line.startswith("[") and "prepared MOT17-" in line and "clip" not in line:
                continue
            if "] clip MOT17-" in line:
                tag = line.split("clip ", 1)[1].split(" (")[0]
                seq, start = tag.split(" @ ")
                clip = (f"MOT17-{seq.split('-')[-1]}", int(start))
            if "MOTA=" in line and clip is not None:
                fields = dict(part.split("=") for part in line.split() if "=" in part)
                out.append({
                    "run": run,
                    "label": line.split("]")[1].split(":")[0].strip(),
                    "clip": f"{clip[0]}@{clip[1]}",
                    "n_gt": GT_BOXES.get(clip),
                    "mota": float(fields.get("MOTA", "nan")),
                    "idf1": float(fields.get("IDF1", "nan")),
                    "hota": float(fields.get("HOTA", "nan")),
                    "detections": int(float(fields.get("rows", 0))),
                    "fp_logged": float(fields["FP"]) if "FP" in fields else float("nan"),
                    "fn_logged": float(fields["FN"]) if "FN" in fields else float("nan"),
                    "idsw_logged": float(fields["IDSW"]) if "IDSW" in fields else float("nan"),
                })
    return out


def main(argv: list[str]) -> int:
    rows = rows_from_logs()
    if not rows:
        print("_no archived logs with MOTA lines_")
        return 0
    print("| run | clip | method | MOTA | IDF1 | HOTA | dets | TP* | FP* | FN* | FP logged | FN logged | ΔFP | precision* | recall* |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        if row["n_gt"] is None:
            continue
        d = decompose(row["mota"], row["detections"], row["n_gt"])
        if not d:
            continue
        fp_log = "—" if row["fp_logged"] != row["fp_logged"] else f"{row['fp_logged']:.0f}"
        fn_log = "—" if row["fn_logged"] != row["fn_logged"] else f"{row['fn_logged']:.0f}"
        delta = "—" if row["fp_logged"] != row["fp_logged"] else f"{row['fp_logged'] - d['fp']:+.0f}"
        print(
            f"| {row['run'].replace('tadvc-run-', '').replace('tadvc-', '')} | {row['clip']} | {row['label']} | "
            f"{row['mota']:.2f} | {row['idf1']:.2f} | {row['hota']:.2f} | {row['detections']} | "
            f"{d['tp']:.0f} | {d['fp']:.0f} | {d['fn']:.0f} | {fp_log} | {fn_log} | {delta} | "
            f"{d['precision']:.3f} | {d['recall']:.3f} |"
        )
    print("\n\\* implied by the MOTA identity `MOTA = 1 - (FN + FP + IDSW)/N_gt`, with IDSW folded into")
    print("the residual. Exact FP/FN/IDSW are printed in the kernel log for runs made after the")
    print("`FP=`/`FN=`/`IDSW=` logging change; compare the two columns to validate the assumption.")
    logged = [r for r in rows if r["fp_logged"] == r["fp_logged"]]
    if logged:
        print(f"\n{len(logged)} rows carry exact FP/FN — see the run logs.")
        (ROOT / "runs" / "kaggle" / "logs" / "mota-decomposition.json").write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
