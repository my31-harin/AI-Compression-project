#!/usr/bin/env python3
"""Paired analysis of the TA-DVC runs: same clip, same tracker, different codec.

Why paired: two clips of the same sequence differ by up to 10 MOTA points, so a
difference of means over three clips is dominated by which clips were chosen. Pairing
removes that: for every clip we ask "how much did this method change the metric
*on this clip*", then look at the distribution of those three differences.

    python scripts/paired_analysis.py                     # all runs under runs/kaggle
    python scripts/paired_analysis.py runs/kaggle/xxx/results.json --target-bpp 0.121

Each comparison needs a common bitrate, so every method's curve on that clip is
interpolated in log10(bpp) to the target (default: the codec's median bpp across
clips). Clips where a curve does not span the target are reported as gaps, never
silently dropped.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def _flags(argv: list[str]) -> tuple[dict[str, str], list[str]]:
    """Accept both ``--flag=value`` and ``--flag value``."""
    flags: dict[str, str] = {}
    rest: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg.startswith("--") and "=" in arg:
            key, value = arg[2:].split("=", 1)
            flags[key] = value
        elif arg.startswith("--") and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            flags[arg[2:]] = argv[i + 1]
            i += 1
        elif not arg.startswith("--"):
            rest.append(arg)
        i += 1
    return flags, rest

METRICS = ("mota", "idf1", "hota")


def load_results(paths: list[Path]) -> dict[str, list[dict]]:
    """``{run_id: rows}`` from results.json files (or from every run under runs/kaggle)."""
    if not paths:
        paths = sorted((ROOT / "runs" / "kaggle").rglob("results.json"))
    runs: dict[str, list[dict]] = {}
    for path in paths:
        try:
            payload = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        runs[payload.get("run_id", Path(path).parent.name)] = payload.get("results", [])
    return runs


def clip_series(rows: list[dict], method: str, param: float | None = None) -> dict[tuple[str, int], list[tuple[float, dict]]]:
    """``{(seq, start): [(bpp, row), ...]}`` for one method, sorted by bpp."""
    out: dict[tuple[str, int], list[tuple[float, dict]]] = {}
    for row in rows:
        if row.get("method") != method:
            continue
        if param is not None and row.get("qstep") != param and row.get("crf") != param:
            continue
        if "lambda_vis" in row and param is None:
            pass  # every lambda point stays in the curve; the sweep is the x axis
        key = (row["seq"], int(row["start"]))
        bpp = row.get("bpp")
        if method != "raw" and (not isinstance(bpp, (int, float)) or not (bpp > 0)):
            continue
        out.setdefault(key, []).append((float(bpp) if isinstance(bpp, (int, float)) and bpp > 0 else 0.0, row))
    for key in out:
        out[key].sort(key=lambda item: item[0])
    return out


def interp_at(series: list[tuple[float, dict]], key: str, target: float) -> float:
    """Interpolate ``key`` at ``target`` bpp on a log-rate axis; nan if out of range."""
    points = [(math.log(b), r[key]) for b, r in series if isinstance(r.get(key), (int, float)) and r[key] == r[key]]
    if len(points) < 2:
        return float("nan")
    lo, hi = points[0][0], points[-1][0]
    x = math.log(target)
    if not (lo <= x <= hi):
        return float("nan")
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (max(x1 - x0, 1e-12))
    return float("nan")


def sign_test(deltas: list[float]) -> float:
    """Exact two-sided sign test p-value (n small; no distributional assumption)."""
    n = len([d for d in deltas if d != 0])
    if n == 0:
        return 1.0
    positives = len([d for d in deltas if d > 0])
    tail = min(positives, n - positives)
    p = 2 * sum(math.comb(n, k) for k in range(tail + 1)) / (2 ** n)
    return float(min(p, 1.0))


def compare(rows: list[dict], method: str, reference: str, target: float | None = None) -> dict:
    """Per-clip paired differences ``method - reference`` at a common bpp."""
    left = clip_series(rows, method)
    right = clip_series(rows, reference)
    shared = sorted(set(left) & set(right))
    if not shared:
        return {"method": method, "reference": reference, "note": "no clips in common"}
    per_clip_target: dict[tuple[str, int], float] = {}
    if target is None:
        # one target per clip: the geometric middle of the range both curves cover on
        # *that* clip. A single global target lands outside a clip whose sweep is narrower
        # and would silently drop it from the comparison.
        for key in shared:
            lo = max(left[key][0][0], right[key][0][0])
            hi = min(left[key][-1][0], right[key][-1][0])
            per_clip_target[key] = math.sqrt(lo * hi) if hi > lo else float("nan")
    per_clip = []
    for key in shared:
        if reference == "raw":
            # raw video has no bitrate: pair at the codec's own operating points instead
            middle = left[key][len(left[key]) // 2]
            a = {m: middle[1].get(m, float("nan")) for m in METRICS}
            b = {m: right[key][0][1].get(m, float("nan")) for m in METRICS}
            target = middle[0]
        else:
            point = per_clip_target.get(key, target) if per_clip_target else target
            a = {m: interp_at(left[key], m, point) for m in METRICS}
            b = {m: interp_at(right[key], m, point) for m in METRICS}
            target = point
        entry = {"clip": f"{key[0]}@{key[1]}", "bpp": target}
        for m in METRICS:
            entry[m] = a[m] - b[m] if a[m] == a[m] and b[m] == b[m] else float("nan")
        per_clip.append(entry)
    summary = {}
    for m in METRICS:
        deltas = [c[m] for c in per_clip if c[m] == c[m]]
        summary[m] = {
            "n": len(deltas),
            "mean": float(np.mean(deltas)) if deltas else float("nan"),
            "median": float(np.median(deltas)) if deltas else float("nan"),
            "sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan"),
            "ci95": float(1.96 * np.std(deltas, ddof=1) / math.sqrt(len(deltas))) if len(deltas) > 1 else float("nan"),
            "sign_p": sign_test(deltas),
            "clips_positive": int(sum(d > 0 for d in deltas)),
            "clips_negative": int(sum(d < 0 for d in deltas)),
        }
    return {"method": method, "reference": reference, "target_bpp": target, "per_clip": per_clip, "summary": summary}


def main(argv: list[str]) -> int:
    flags, args = _flags(argv[1:])
    target = float(flags["target-bpp"]) if "target-bpp" in flags else None
    runs = load_results([Path(a) for a in args])
    if not runs:
        print("_no results.json found (run a `run` stage first)_")
        return 0

    for run_id, rows in runs.items():
        print(f"## {run_id}\n")
        for method, reference in (("tadvc", "x265"), ("tadvc", "raw")):
            result = compare(rows, method, reference, target)
            if "note" in result:
                print(f"- {method} vs {reference}: {result['note']}")
                continue
            where = ("at the codec operating points (raw has no bitrate)" if reference == "raw"
                     else f"at {result['target_bpp']:.4f} bpp")
            print(f"### {method} − {reference} {where}\n")
            print("| clip | bpp | " + " | ".join(f"Δ{m.upper()}" for m in METRICS) + " |")
            print("|---|---:|" + "---:|" * len(METRICS))
            for clip in result["per_clip"]:
                cells = " | ".join("—" if c[f"{m}"] != c[f"{m}"] else f"{c[f'{m}']:+.2f}" for m in METRICS for c in [clip])
                print(f"| {clip['clip']} | {clip['bpp']:.4f} | {cells} |")
            print()
            for m in METRICS:
                s = result["summary"][m]
                if s["n"] == 0:
                    continue
                print(
                    f"- Δ{m.upper()}: mean {s['mean']:+.2f} ± {s['ci95']:.2f} (95% CI), median {s['median']:+.2f}, "
                    f"{s['clips_positive']}/{s['n']} clips positive, sign-test p={s['sign_p']:.3f}"
                )
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
