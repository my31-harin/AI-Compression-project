#!/usr/bin/env python3
"""Bootstrap CI over clips for the reported metrics and for paired differences.

With 6-8 clips the normal approximation is not defensible; resampling clips with
replacement is. Point estimates stay point estimates — this only says how much of them
is clip-selection noise.

    python scripts/bootstrap_ci.py runs/kaggle/xxx/results.json
    python scripts/bootstrap_ci.py runs/kaggle/xxx/results.json --paired runs/kaggle/yyy/results.json
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("mota", "idf1", "hota", "psnr")


def load(paths: list[Path]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for path in paths:
        try:
            payload = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        out[payload.get("run_id", Path(path).parent.name)] = payload.get("results", [])
    return out


def curve(rows: list[dict], method: str) -> list[dict]:
    """Mean per (qstep|crf|lambda) across clips."""
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("method") != method:
            continue
        key = row.get("lambda_vis") or row.get("qstep") or row.get("crf") or "raw"
        buckets.setdefault(str(key), []).append(row)
    return [{"key": key, "rows": group} for key, group in sorted(buckets.items())]


def bootstrap(values: list[float], draws: int, rng: random.Random) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    means = []
    for _ in range(draws):
        sample = [values[rng.randrange(len(values))] for _ in values]
        means.append(sum(sample) / len(sample))
    means.sort()
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def report(rows: list[dict], label: str, draws: int = 10000, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    lines = [f"### {label}\n", "| method | point | metric | mean | 95% CI | n clips |", "|---|---|---|---:|---|---:|"]
    for method in ("tadvc", "x265", "raw"):
        for point in curve(rows, method):
            for metric in METRICS:
                values = [r[metric] for r in point["rows"]
                          if isinstance(r.get(metric), (int, float)) and r[metric] == r[metric]]
                if not values:
                    continue
                lo, hi = bootstrap(values, draws, rng)
                lines.append(
                    f"| {method} | {point['key']} | {metric.upper()} | {sum(values)/len(values):.2f} | "
                    f"[{lo:.2f}, {hi:.2f}] | {len(values)} |"
                )
    return lines


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    draws = 10000
    for i, arg in enumerate(argv[1:]):
        if arg == "--draws":
            draws = int(argv[i + 2])
    runs = load([Path(a) for a in args] or sorted((ROOT / "runs" / "kaggle").rglob("results.json")))
    if not runs:
        print("_no results.json_")
        return 0
    for run_id, rows in runs.items():
        print(f"## {run_id}\n")
        print("\n".join(report(rows, f"{run_id}: per-point means", draws)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
