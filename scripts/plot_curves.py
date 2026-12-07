#!/usr/bin/env python3
"""Plot tracking metrics against bitrate for every method in the run artefacts.

    python scripts/plot_curves.py                    # -> docs/figures/tracking-vs-bpp.png
    python scripts/plot_curves.py --metric mota --out /tmp/mota.png

Curves are mean over clips with the per-clip spread shown as a band; a method with a
single point is drawn as a marker, never as a line.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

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

METRICS = {"mota": "MOTA", "idf1": "IDF1", "hota": "HOTA"}


def load_rows(paths: list[Path]) -> dict[str, list[dict]]:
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


def aggregate(rows: list[dict], method: str) -> list[dict]:
    """One point per (qstep|crf): mean bpp, mean metric, std across clips."""
    buckets: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get("method") != method:
            continue
        if "lambda_vis" in row:                     # CompressAI-entropy runs: one model per lambda
            param = ("lam", round(float(row["lambda_vis"]), 3))
        else:
            param = row.get("qstep", row.get("crf"))
        bpp = row.get("bpp")
        if param is None or not isinstance(bpp, (int, float)) or not (bpp > 0):
            continue
        buckets.setdefault(float(param), []).append(row)
    points = []
    for param, group in sorted(buckets.items(), key=lambda kv: str(kv[0])):
        point = {"param": param, "clips": len(group)}
        for key in ("bpp", *METRICS):
            values = [g[key] for g in group if isinstance(g.get(key), (int, float)) and g[key] == g[key]]
            point[key] = sum(values) / len(values) if values else float("nan")
            point[f"{key}_sd"] = (
                math.sqrt(sum((v - point[key]) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
            )
        points.append(point)
    return points


def main(argv: list[str]) -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    flags, args = _flags(argv[1:])
    metric = flags.get("metric", "mota")
    out = Path(flags.get("out", ROOT / "docs" / "figures" / "tracking-vs-bpp.png"))
    if metric not in METRICS:
        raise SystemExit(f"metric must be one of {sorted(METRICS)}")

    runs = load_rows([Path(a) for a in args])
    if not runs:
        print("_no results.json found_")
        return 0

    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4.2), squeeze=False)
    for ax, (run_id, rows) in zip(axes[0], runs.items()):
        for method, style in (
            ("x265", dict(color="black", marker="s", linestyle="--")),
            ("tadvc", dict(color="tab:blue", marker="o")),
            ("raw", dict(color="tab:gray", marker="*", linestyle=":")),
        ):
            points = aggregate(rows, method)
            if not points:
                continue
            xs = [p["bpp"] for p in points]
            ys = [p[metric] for p in points]
            label = {"x265": "x265", "tadvc": "TA-DVC", "raw": "raw video"}[method]
            if len(points) > 1:
                ax.plot(xs, ys, label=label, linewidth=1.6, markersize=5, **style)
                sd = [p.get(f"{metric}_sd", 0.0) for p in points]
                ax.fill_between(xs, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)],
                                color=style.get("color", "tab:blue"), alpha=0.15)
            else:
                ax.axhline(ys[0], label=f"{label} (rate —)", color=style.get("color", "gray"), linestyle=":")
        ax.set(xscale="log", xlabel="bpp (log scale)", ylabel=METRICS[metric], title=run_id)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"Tracking metric vs bitrate — {METRICS[metric]}")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
