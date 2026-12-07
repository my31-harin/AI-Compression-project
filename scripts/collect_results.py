#!/usr/bin/env python3
"""Collect Kaggle run artefacts into docs/results.md.

    python scripts/collect_results.py                       # all runs under runs/kaggle
    python scripts/collect_results.py runs/kaggle/tadvc-run_gate_task

Reads every `results.json` / `rate_report.json` / `smoke.json` / `prep.json` it
finds, prints the markdown tables that go into the report, and never invents a
number: a missing run shows up as a missing row.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "runs" / "kaggle"


def load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def find(pattern: str, roots: list[Path]) -> list[tuple[Path, dict]]:
    out = []
    for root in roots:
        for path in sorted(root.rglob(pattern)):
            data = load(path)
            if data is not None:
                out.append((path, data))
    return out


def fmt(value, digits: int = 3, signed: bool = False) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        if value != value:  # nan
            return "—"
        if value in (float("inf"), float("-inf")):
            return "∞" if value > 0 else "−∞"
        return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return str(value)


def results_table(runs: list[tuple[Path, dict]]) -> list[str]:
    lines = [
        "| method | point | bpp | PSNR | MS-SSIM | MOTA | IDF1 | HOTA | clips |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for path, payload in runs:
        label = payload.get("run_id", path.parent.name)
        for point in payload.get("curves", {}).get("tadvc", []):
            lines.append(
                f"| TA-DVC · {label} | q={fmt(point.get('qstep'), 2)} | {fmt(point['bpp'], 4)} | "
                f"{fmt(point['psnr'], 2)} | {fmt(point['msssim'], 4)} | {fmt(point['mota'], 2)} ±{fmt(point.get('mota_std'), 1)} | "
                f"{fmt(point['idf1'], 2)} | {fmt(point['hota'], 2)} ±{fmt(point.get('hota_std'), 1)} | {fmt(point.get('clips'), 0)} |"
            )
        for point in payload.get("curves", {}).get("x265", []):
            lines.append(
                f"| x265 · {label} | CRF {fmt(point.get('crf'), 0)} | {fmt(point['bpp'], 4)} | "
                f"{fmt(point['psnr'], 2)} | {fmt(point['msssim'], 4)} | {fmt(point['mota'], 2)} ±{fmt(point.get('mota_std'), 1)} | "
                f"{fmt(point['idf1'], 2)} | {fmt(point['hota'], 2)} ±{fmt(point.get('hota_std'), 1)} | {fmt(point.get('clips'), 0)} |"
            )
        for point in payload.get("curves", {}).get("raw", []):
            lines.append(
                f"| raw video · {label} | — | — | — | — | {fmt(point['mota'], 2)} ±{fmt(point.get('mota_std'), 1)} | "
                f"{fmt(point['idf1'], 2)} | {fmt(point['hota'], 2)} ±{fmt(point.get('hota_std'), 1)} | {fmt(point.get('clips'), 0)} |"
            )
    return lines


def bd_table(runs: list[tuple[Path, dict]]) -> list[str]:
    lines = ["| run | BD-rate vs x265 (%) | BD-PSNR vs x265 (dB) |", "|---|---:|---:|"]
    for path, payload in runs:
        bd = payload.get("bd") or {}
        label = payload.get("run_id", path.parent.name)
        if not bd or "error" in bd:
            lines.append(f"| {label} | {bd.get('error', '—')} | — |")
            continue
        for key, value in sorted(bd.items()):
            if key.endswith("_rate"):
                method = key[: -len("_rate")]
                lines.append(f"| {label} · {method} | {fmt(value, 1, signed=True)} | "
                             f"{fmt(bd.get(f'{method}_psnr'), 3, signed=True)} |")
    return lines


def matched_bpp_table(runs: list[tuple[Path, dict]], targets: list[float] | None = None) -> list[str]:
    """Interpolate each method's MOTA/PSNR at common bitrates (log-rate interpolation).

    This is what "ablation at matched bpp" means: compare quality at the same rate,
    not the rate at whatever the grid happened to produce.
    """
    import math

    curves: dict[str, list[tuple[float, dict]]] = {}
    for _, payload in runs:
        label = payload.get("run_id", "run")
        for point in payload.get("curves", {}).get("tadvc", []):
            curves.setdefault(f"tadvc:{label}", []).append((point["bpp"], point))
        for point in payload.get("curves", {}).get("x265", []):
            curves.setdefault("x265", []).append((point["bpp"], point))

    if not curves:
        return ["_no curves yet_"]

    if targets is None:
        xs = sorted(x for pts in curves.values() for x, _ in pts)
        targets = [xs[int(len(xs) * q)] for q in (0.25, 0.5, 0.75)]

    def interp(points: list[tuple[float, dict]], key: str, x: float) -> float:
        pts = sorted((math.log(p[0]), p[1][key]) for p in points if p[0] > 0 and p[1].get(key) == p[1].get(key))
        if len(pts) < 2 or not (pts[0][0] <= math.log(x) <= pts[-1][0]):
            return float("nan")
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            if x0 <= math.log(x) <= x1:
                return y0 + (y1 - y0) * (math.log(x) - x0) / (x1 - x0)
        return float("nan")

    header = "| method | bpp | PSNR | MOTA | HOTA |"
    lines = [header, "|---|---:|---:|---:|---:|"]
    for bpp in targets:
        for name, points in sorted(curves.items()):
            lines.append(
                f"| {name} | {bpp:.4f} | {fmt(interp(points, 'psnr', bpp), 2)} | "
                f"{fmt(interp(points, 'mota', bpp), 2)} | {fmt(interp(points, 'hota', bpp), 2)} |"
            )
    return lines


def rate_table(reports: list[tuple[Path, dict]]) -> list[str]:
    lines = [
        "| experiment | setting | bpp | PSNR | MOTA |",
        "|---|---|---:|---:|---:|",
    ]
    for path, payload in reports:
        experiments = payload.get("experiments", {})
        for row in experiments.get("lambda_vis", []):
            lines.append(f"| λ_vis sweep | λ={fmt(row.get('lambda_vis'), 2)} | {fmt(row['bpp'], 4)} | {fmt(row['psnr'], 2)} | — |")
        for row in experiments.get("rho_task", []):
            lines.append(f"| λ_task sweep | ρ={fmt(row.get('rho_task'), 2)} | {fmt(row['bpp'], 4)} | {fmt(row['psnr'], 2)} | — |")
        for row in experiments.get("gate", []):
            lines.append(f"| gate on/off | gate={row.get('use_gate')} | {fmt(row['bpp'], 4)} | {fmt(row['psnr'], 2)} | — |")
        if "spearman_lambda_bpp" in payload:
            lines.append(f"| — | Spearman(λ_vis, bpp) | {fmt(payload['spearman_lambda_bpp'], 3, signed=True)} | — | — |")
    return lines


def main(argv: list[str]) -> int:
    paths = [arg for arg in argv[1:] if not arg.startswith("--")]
    roots = [Path(p) for p in paths] or [KAGGLE]
    runs = find("results.json", roots)
    rates = find("rate_report.json", roots)
    smoke = find("smoke.json", roots)
    prep = find("prep.json", roots)

    print("## Run artefacts\n")
    print(f"- results.json: {len(runs)}")
    print(f"- rate_report.json: {len(rates)}")
    print(f"- smoke.json: {len(smoke)}")
    print(f"- prep.json: {len(prep)}")
    for path, payload in smoke:
        log_tail = payload.get("train", {})
        print(f"- smoke `{path.parent}`: {json.dumps(log_tail)[:300]}")
    print()
    if runs:
        print("\n".join(results_table(runs)))
        print()
        print("\n".join(bd_table(runs)))
        print()
    if rates:
        print("\n".join(rate_table(rates)))
        print()
    if not runs and not rates:
        print("_No completed stage artefacts yet._")

    if "--write" in sys.argv:
        target = ROOT / "docs" / "results-tables.md"
        body = ["# Results\n",
                "_Mechanical tables generated by `scripts/collect_results.py --write` from `runs/kaggle/`. "
                "Regenerate instead of editing this file by hand._\n",
                f"Artefacts found: {len(runs)} results.json, {len(rates)} rate_report.json, "
                f"{len(smoke)} smoke.json, {len(prep)} prep.json.\n"]
        if smoke:
            body.append("## Smoke stage\n")
            body.append("```json")
            body.append(json.dumps([payload for _, payload in smoke], indent=2)[:4000])
            body.append("```\n")
        if rates:
            body.append("## Rate-control diagnostics\n")
            body.append("\n".join(rate_table(rates)) + "\n")
        if runs:
            body.append("## Rate-distortion-task table\n")
            body.append("\n".join(results_table(runs)) + "\n")
            body.append("## Matched-bitrate comparison (interpolated)\n")
            body.append("\n".join(matched_bpp_table(runs)) + "\n")
            body.append("## Bjoentegaard deltas vs x265\n")
            body.append("\n".join(bd_table(runs)) + "\n")
            body.append(
                "Reading notes: `bpp` for TA-DVC is an entropy-model estimate (no arithmetic coder), "
                "x265 `bpp` is measured bytes; ± is the standard deviation across clips, not frames; "
                "HOTA is the local per-identity implementation, not the TrackEval leaderboard number.\n"
            )
        if not runs and not rates:
            body.append("_No completed stage artefacts yet._\n")
        target.write_text("\n".join(body))
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
