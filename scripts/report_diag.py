#!/usr/bin/env python3
"""Report the inference-only diagnostics produced by the `diag` Kaggle stage.

    python scripts/report_diag.py runs/kaggle/tadvc-diag/diag/diag.json

Four tables, one per question:

1. PSNR / rate by GOP position — bad I-frame or P-frame drift.
2. Rate split into I-frame, motion and residual, per clip.
3. x265 in the same geometry: encoded size, frame count and PSNR measured in the same
   RGB [0,1] domain as the codec, so "0.1 bpp" means the same difficulty for both.
4. FP / FN / IDSW for raw, TA-DVC and x265 — detection or association.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def gop_table(payload: dict) -> list[str]:
    rows = payload.get("gop", [])
    positions = sorted({int(r["gop_pos"]) for r in rows})
    lines = ["| GOP position | PSNR | bpp | motion bpp | residual bpp | frames |",
             "|---:|---:|---:|---:|---:|---:|"]
    for position in positions:
        group = [r for r in rows if int(r["gop_pos"]) == position]
        lines.append(
            f"| {position}{' (I)' if position == 0 else ''} | "
            f"{_mean([r['psnr'] for r in group]):.2f} | {_mean([r['bpp'] for r in group]):.4f} | "
            f"{_mean([r['mv_bpp'] for r in group]):.4f} | {_mean([r['res_bpp'] for r in group]):.4f} | "
            f"{sum(int(r['n']) for r in group)} |"
        )
    return lines


def split_table(payload: dict) -> list[str]:
    lines = ["| clip | bpp | I-frame bpp | motion bpp | residual bpp | PSNR |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in payload.get("clips", []):
        lines.append(
            f"| {row['clip']} | {row['bpp']:.4f} | {row['i_bpp']:.4f} | {row['mv_bpp']:.4f} | "
            f"{row['res_bpp']:.4f} | {row['psnr']:.2f} |"
        )
    return lines


def x265_table(payload: dict) -> list[str]:
    lines = ["| clip | CRF | bpp | kbps | encoded | frames | PSNR (same domain) |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for row in payload.get("x265", []):
        width, height = row["encoded_wh"]
        lines.append(
            f"| {row['clip']} | {row['crf']} | {row['bpp']:.4f} | {row['kbps']:.0f} | "
            f"{width}x{height} | {row['frames']} | {row['psnr_same_domain']:.2f} |"
        )
    return lines


def tracking_table(payload: dict) -> list[str]:
    rows = payload.get("tracking", [])
    lines = ["| method | bpp | MOTA | IDF1 | HOTA | FP | FN | IDSW |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in ("raw", "tadvc", "x265"):
        group = [r for r in rows if r["method"] == method]
        if not group:
            continue
        lines.append(
            f"| {method} | {_mean([r.get('bpp') or 0.0 for r in group]):.4f} | "
            f"{_mean([r['mota'] for r in group]):.2f} | {_mean([r['idf1'] for r in group]):.2f} | "
            f"{_mean([r['hota'] for r in group]):.2f} | {_mean([r['fp'] for r in group]):.0f} | "
            f"{_mean([r['fn'] for r in group]):.0f} | {_mean([r['idsw'] for r in group]):.0f} |"
        )
    return lines


def verdict(payload: dict) -> list[str]:
    notes: list[str] = []
    gop = payload.get("gop", [])
    if gop:
        per_position = {}
        for row in gop:
            per_position.setdefault(int(row["gop_pos"]), []).append(row)
        intra_psnr = _mean([r["psnr"] for r in per_position.get(0, [])])
        last = max(per_position)
        last_psnr = _mean([r["psnr"] for r in per_position[last]])
        drop = intra_psnr - last_psnr
        notes.append(
            f"I-frame PSNR {intra_psnr:.2f} dB, last GOP position ({last}) {last_psnr:.2f} dB "
            f"→ spread {drop:+.2f} dB. "
            + ("P-frames drift downward inside the GOP." if drop > 1.0
               else "no meaningful drift inside the GOP; the P-frame level itself is the limit.")
        )
        intra_bpp = _mean([r["bpp"] for r in per_position.get(0, [])])
        notes.append(f"I-frame rate {intra_bpp:.4f} bpp vs sequence average "
                     f"{_mean([c['bpp'] for c in payload.get('clips', [])]):.4f} bpp.")
    x265 = payload.get("x265", [])
    if x265:
        sizes = {(row["encoded_wh"][0], row["encoded_wh"][1]) for row in x265}
        notes.append(f"x265 encoded geometry: {sorted(sizes)} (one geometry per clip expected).")
        best = min(x265, key=lambda r: abs(r["bpp"] - 0.1))
        notes.append(
            f"Closest x265 point to 0.1 bpp is CRF {best['crf']} at {best['bpp']:.4f} bpp, "
            f"PSNR {best['psnr_same_domain']:.2f} dB measured on the decoded RGB frames."
        )
    return notes


def main(argv: list[str]) -> int:
    path = Path(argv[1]) if len(argv) > 1 else next(
        Path("runs/kaggle").rglob("diag/diag.json"), Path("missing.json"))
    if not path.exists():
        print(f"_no diagnostics at {path}_")
        return 1
    payload = json.loads(path.read_text())
    print("## GOP-position profile\n")
    print("\n".join(gop_table(payload)))
    print("\n## Rate split per clip\n")
    print("\n".join(split_table(payload)))
    print("\n## x265 in the same geometry and PSNR domain\n")
    print("\n".join(x265_table(payload)))
    print("\n## Tracking split (raw / TA-DVC / x265)\n")
    print("\n".join(tracking_table(payload)))
    print("\n## Verdict\n")
    for note in verdict(payload):
        print(f"- {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
