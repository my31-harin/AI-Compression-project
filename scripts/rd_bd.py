#!/usr/bin/env python3
"""Bjøntegaard deltas between any two curves in the run artefacts, and an RD plot.

    python scripts/rd_bd.py runs/kaggle/tadvc-run-lambda-rd/results.json
    python scripts/rd_bd.py runs/kaggle/xxx/results.json --metric psnr --out docs/figures/rd-psnr.png

TA-DVC points are keyed by `lambda_vis` when present (one model per operating point),
otherwise by `qstep`; x265 points are keyed by CRF. Both curves are averaged over clips
and the delta is computed with the same convention as `tadvc.metrics.bd_rate`:
cubic fit of the metric against log10(rate), integrated over the overlapping metric
range — and it refuses with fewer than four monotone points instead of inventing one.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text())["results"]


def points(rows: list[dict], method: str, metric: str) -> list[tuple[float, float, str]]:
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        if row.get("method") != method:
            continue
        key = row.get("lambda_vis") or row.get("qstep") or row.get("crf")
        if key is None or not isinstance(row.get("bpp"), (int, float)):
            continue
        buckets.setdefault(str(key), []).append(row)
    out = []
    for key, group in buckets.items():
        vals = [g[metric] for g in group if isinstance(g.get(metric), (int, float)) and g[metric] == g[metric]]
        bpps = [g["bpp"] for g in group if isinstance(g.get("bpp"), (int, float))]
        if vals and bpps:
            out.append((sum(bpps) / len(bpps), sum(vals) / len(vals), key))
    return sorted(out)


def bd(curve_a, curve_b) -> tuple[float, str]:
    """Return ``(value, reason_when_undefined)``."""
    from tadvc.metrics import bd_rate

    a = sorted((rate, value) for rate, value, _ in curve_a)
    b = sorted((rate, value) for rate, value, _ in curve_b)
    try:
        return bd_rate([x for x, _ in a], [y for _, y in a], [x for x, _ in b], [y for _, y in b]), ""
    except ValueError as exc:
        return float("nan"), str(exc)


def matched_delta(curve_a, curve_b) -> float:
    """Mean metric gap at common bitrates, when the quality ranges do not overlap.

    BD-rate is undefined without an overlapping metric range; the honest substitute is
    "at the same bitrate, how many dB apart are they", interpolated in log-rate and
    averaged over the overlap of the *rate* ranges.
    """
    import numpy as np

    a = sorted((rate, value) for rate, value, _ in curve_a)
    b = sorted((rate, value) for rate, value, _ in curve_b)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    lo = max(a[0][0], b[0][0])
    hi = min(a[-1][0], b[-1][0])
    if hi <= lo:
        return float("nan")
    xs = np.geomspace(lo, hi, 24)

    def interp(points):
        logs = np.log10([p[0] for p in points])
        vals = [p[1] for p in points]
        return np.interp(np.log10(xs), logs, vals)

    return float(np.mean(interp(a) - interp(b)))


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    metric = "psnr"
    out = None
    for i, arg in enumerate(argv[1:]):
        if arg == "--metric":
            metric = argv[i + 2]
        if arg == "--out":
            out = Path(argv[i + 2])
    path = Path(args[0]) if args else next(Path("runs/kaggle").rglob("results.json"), Path("missing.json"))
    if not path.exists():
        print(f"_no results at {path}_")
        return 1
    rows = load(path)

    curves = {m: points(rows, m, metric) for m in ("tadvc", "x265")}
    for method, pts in curves.items():
        print(f"## {method} ({len(pts)} points)\n")
        print("| point | bpp | " + metric.upper() + " |")
        print("|---|---:|---:|")
        for rate, value, key in pts:
            print(f"| {key} | {rate:.4f} | {value:.2f} |")
        print()

    delta, reason = bd(curves["tadvc"], curves["x265"])
    a_values = [v for _, v, _ in curves["tadvc"]]
    b_values = [v for _, v, _ in curves["x265"]]
    if a_values and b_values:
        print(f"Quality ranges — TA-DVC {min(a_values):.2f}..{max(a_values):.2f} {metric.upper()}, "
              f"x265 {min(b_values):.2f}..{max(b_values):.2f}.")
    if delta == delta:
        print(f"**BD-rate of TA-DVC vs x265 on {metric.upper()}: {delta:+.1f}%** "
              f"(positive = TA-DVC needs more bits for the same {metric.upper()})")
    else:
        print(f"**BD-rate undefined on {metric.upper()}**: {reason or 'insufficient points'}.")
        gap = matched_delta(curves["tadvc"], curves["x265"])
        if gap == gap:
            print(f"Substitute when the ranges do not overlap: **{gap:+.2f} {metric.upper()} at matched bpp** "
                  f"(interpolated in log-rate over the common rate range).")

    if out:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 4.2))
        for method, style in (("x265", dict(color="black", marker="s", linestyle="--")),
                              ("tadvc", dict(color="tab:blue", marker="o"))):
            pts = curves[method]
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=method.upper() if method != "tadvc" else "TA-DVC",
                    linewidth=1.6, markersize=5, **style)
        ax.set(xscale="log", xlabel="bpp (log scale)", ylabel=metric.upper(), title="Rate–distortion")
        ax.grid(alpha=0.3)
        ax.legend()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
