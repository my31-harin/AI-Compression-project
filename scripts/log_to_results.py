#!/usr/bin/env python3
"""Turn a Kaggle kernel log into a `results.json`-shaped file.

Kernel output downloads are unreliable at the sizes these runs produce (gigabytes of
decoded frames), but `kaggle kernels logs` always works and the run script prints one
line per (clip, method, point). Parsing that log is the dependable path.

    kaggle kernels logs trncaotrngqu/tadvc-run-intra-long > /tmp/run.log
    python scripts/log_to_results.py /tmp/run.log --run-id run_intra_long \
        --out runs/kaggle/tadvc-run-intra-long/results.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

CLIP = re.compile(r"clip (MOT17-[0-9]+) @ (\d+) \((\d+) frames\)")
CODEC = re.compile(r"codec q=([0-9.]+): bpp=([0-9.]+) psnr=([0-9.]+) msssim=([0-9.]+)")
X265 = re.compile(r"x265 crf(\d+): bpp=([0-9.]+) kbps=([0-9.]+)(?: psnr=([0-9.]+) msssim=([0-9.]+))? bytes=(\d+)")
SCORE = re.compile(
    r"(raw|codec-q[0-9.]+|x265-crf\d+): MOTA=(-?[0-9.]+) IDF1=([0-9.]+) HOTA=([0-9.]+)"
    r"(?: FP=(\d+) FN=(\d+) IDSW=(\d+))? rows=(\d+)"
)


def parse(text: str) -> list[dict]:
    rows: list[dict] = []
    clip = None
    pending: dict[str, dict] = {}
    for line in text.splitlines():
        match = CLIP.search(line)
        if match:
            clip = (f"MOT17-{match.group(1).split('-')[-1]}", int(match.group(2)), int(match.group(3)))
            continue
        if clip is None:
            continue
        match = CODEC.search(line)
        if match:
            pending[f"codec-q{match.group(1)}"] = {
                "bpp": float(match.group(2)),
                "psnr": float(match.group(3)),
                "msssim": float(match.group(4)),
            }
            continue
        match = X265.search(line)
        if match:
            entry = {"bpp": float(match.group(2)), "kbps": float(match.group(3)), "n_bytes": float(match.group(6))}
            if match.group(4):
                entry["psnr"] = float(match.group(4))
                entry["msssim"] = float(match.group(5))
            pending[f"x265-crf{match.group(1)}"] = entry
            continue
        match = SCORE.search(line)
        if not match:
            continue
        label = match.group(1)
        point = pending.pop(label, {})
        method = "raw" if label == "raw" else ("tadvc" if label.startswith("codec") else "x265")
        row = {
            "method": method,
            "seq": clip[0],
            "start": clip[1],
            "frames": clip[2],
            "mota": float(match.group(2)),
            "idf1": float(match.group(3)),
            "hota": float(match.group(4)),
            "fp": float(match.group(5)) if match.group(5) else float("nan"),
            "fn": float(match.group(6)) if match.group(6) else float("nan"),
            "idsw": float(match.group(7)) if match.group(7) else float("nan"),
            "det_rows": int(match.group(8)),
            **point,
        }
        if method == "tadvc":
            row["qstep"] = float(label.split("q")[1])
        elif method == "x265":
            row["crf"] = int(label.split("crf")[1])
        row.setdefault("bpp", float("nan") if method == "raw" else row.get("bpp", float("nan")))
        rows.append(row)
    return rows


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if not a.startswith("--")]
    run_id = "run"
    out = None
    for i, arg in enumerate(argv[1:]):
        if arg == "--run-id":
            run_id = argv[i + 2]
        if arg == "--out":
            out = Path(argv[i + 2])
    if not args:
        raise SystemExit("usage: log_to_results.py <log> [--run-id ID] [--out results.json]")
    text = Path(args[0]).read_text(errors="replace")
    if text.lstrip().startswith(("[{", "{")):
        # raw `kaggle kernels logs` output is JSON lines of {"stream_name","data"}
        try:
            import json as _json

            text = "".join(entry.get("data", "") for entry in _json.loads("[" + text.strip().rstrip(",") + "]"))
        except Exception:  # noqa: BLE001
            pass
    rows = parse(text)
    payload = {"run_id": run_id, "results": rows}
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2))
        print(f"wrote {out} ({len(rows)} rows)")
    else:
        print(json.dumps(rows[:3], indent=2))
        print(f"... {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
