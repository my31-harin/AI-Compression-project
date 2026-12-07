"""H.265/x265 anchor for the learned-codec comparison.

Encodes a folder of PNG/JPG frames with libx265 at a fixed CRF (bf=0, fixed GOP
= low latency, deterministic), then decodes the result back to tensors so the
learned codec can be scored against it at matched resolution. ffmpeg is driven
through ``subprocess`` only; no ffmpeg-python dependency.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

FFMPEG = "ffmpeg"
_EXTS = (".png", ".jpg", ".jpeg")


@dataclass
class X265Result:
    """Measured outcome of one x265 encode."""

    crf: int
    path: Path
    n_bytes: int
    n_frames: int
    height: int
    width: int
    bpp: float
    kbps: float


def _run(cmd: list[str], what: str, binary: bool = False) -> subprocess.CompletedProcess:
    """Run an ffmpeg command, raising RuntimeError with the stderr tail on failure."""
    proc = subprocess.run(cmd, capture_output=True, text=not binary)
    if proc.returncode != 0:
        err = proc.stderr if not binary else proc.stderr.decode("utf-8", "replace")
        raise RuntimeError(f"{what} failed (exit {proc.returncode}): {err[-800:]}")
    return proc


def _frames(frames_dir: Path) -> list[Path]:
    """Return the frame files of a folder in numeric (or lexicographic) order."""
    if not frames_dir.is_dir():
        raise FileNotFoundError(f"frame folder not found: {frames_dir}")
    for ext in _EXTS:
        files = sorted(frames_dir.glob(f"*{ext}"))
        if files:
            return sorted(files, key=lambda p: (int(p.stem) if p.stem.isdigit() else 0, p.stem))
    raise FileNotFoundError(f"no frames in {frames_dir} (looked for {', '.join(_EXTS)})")


def _input_args(frames_dir: Path) -> tuple[list[str], int, tuple[int, int]]:
    """Build the ffmpeg image2 input arguments plus (n_frames, (width, height))."""
    files = _frames(frames_dir)
    stems = [p.stem for p in files]
    nums = [int(s) for s in stems if s.isdigit()]
    numbered = (
        len(nums) == len(stems)
        and nums == list(range(1, len(stems) + 1))
        and len({len(s) for s in stems}) == 1
    )
    if numbered:
        args = ["-i", str(frames_dir / f"%0{len(stems[0])}d{files[0].suffix}")]
    else:
        # image2 glob reads names in collation order; fine for any naming scheme.
        args = ["-pattern_type", "glob", "-i", str(frames_dir / f"*{files[0].suffix}")]
    with Image.open(files[0]) as im:
        size = im.size
    return args, len(files), size


def encode_x265(
    frames_dir: str | Path, out_path: str | Path, crf: int, gop: int = 8,
    fps: int = 30, preset: str = "veryfast", pix_fmt: str = "yuv420p",
) -> X265Result:
    """Encode a frame folder with libx265 at ``crf`` and measure the real bitrate."""
    frames_dir, out_path = Path(frames_dir), Path(out_path)
    input_args, n_frames, (width, height) = _input_args(frames_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG, "-y", "-v", "error", "-framerate", str(fps), *input_args,
        "-c:v", "libx265", "-preset", preset, "-crf", str(crf),
        "-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0", "-bf", "0",
        "-pix_fmt", pix_fmt, "-x265-params", "log-level=error:info=0", str(out_path),
    ]
    _run(cmd, "ffmpeg x265 encode")
    n_bytes = out_path.stat().st_size
    return X265Result(
        crf=crf, path=out_path, n_bytes=n_bytes, n_frames=n_frames,
        height=height, width=width,
        bpp=n_bytes * 8 / (height * width * n_frames),
        kbps=n_bytes * 8 / 1000 / (n_frames / fps),
    )


def decode_frames(video: str | Path, image_size: tuple[int, int] | None = None) -> torch.Tensor:
    """Decode a video to a float RGB tensor [T,3,H,W] in [0,1] via rawvideo piping."""
    video = Path(video)
    cmd = [FFMPEG, "-v", "error", "-i", str(video)]
    if image_size is not None:
        height, width = image_size
        cmd += ["-vf", f"scale={width}:{height}"]
    else:
        # ffmpeg exits 1 without an output file and prints the stream banner to stderr.
        proc = subprocess.run([FFMPEG, "-i", str(video)], capture_output=True, text=True)
        m = re.search(r"Video:.*?(\d{2,5})x(\d{2,5})", proc.stderr)
        if not m:
            raise RuntimeError(f"cannot read video size: {proc.stderr[-800:]}")
        height, width = int(m.group(2)), int(m.group(1))
    out = _run(cmd + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"], "ffmpeg decode", binary=True)
    buf = np.frombuffer(out.stdout, np.uint8)
    stride = height * width * 3
    if not buf.size or buf.size % stride:
        raise RuntimeError(f"rawvideo payload {buf.size} B is not a multiple of {width}x{height}x3")
    frames = torch.from_numpy(buf.reshape(-1, height, width, 3).copy())
    return frames.permute(0, 3, 1, 2).float().div_(255.0)


def _load_frame(path: Path, image_size: tuple[int, int]) -> torch.Tensor:
    """Load one source frame as a float RGB tensor [3,H,W] in [0,1]."""
    height, width = image_size
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB").resize((width, height), Image.BILINEAR), np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div_(255.0)


def _metric_fns():
    """(psnr, msssim|None) from .metrics; inline PSNR when the package is unusable."""
    try:
        from .metrics import msssim, psnr

        return psnr, msssim
    except Exception:
        try:
            from .metrics import psnr  # type: ignore[no-redef]

            return psnr, None
        except Exception:

            def psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return 10.0 * torch.log10(1.0 / torch.mean((a - b) ** 2).clamp_min(1e-12))

            return psnr, None


def quality_vs_source(
    src_frames_dir: str | Path, video: str | Path, image_size: tuple[int, int]
) -> dict[str, float]:
    """Mean PSNR and mean MS-SSIM of a decoded video against its source frames."""
    recon = decode_frames(video, image_size)
    src = torch.stack([_load_frame(p, image_size) for p in _frames(Path(src_frames_dir))])
    n = min(src.shape[0], recon.shape[0])
    if n == 0:
        raise RuntimeError(f"{video} decoded to zero frames")
    src, recon = src[:n], recon[:n]
    psnr_fn, msssim_fn = _metric_fns()
    # metrics.msssim yields one score per frame; average the per-frame scores.
    return {
        "psnr": sum(float(psnr_fn(src[i : i + 1], recon[i : i + 1])) for i in range(n)) / n,
        "msssim": float("nan") if msssim_fn is None else float(msssim_fn(src, recon).mean()),
        "n_frames": n,
    }


def x265_sweep(
    frames_dir: str | Path, crfs: list[int], out_dir: str | Path,
    gop: int = 8, fps: int = 30, preset: str = "veryfast",
) -> list[X265Result]:
    """Encode one file per CRF into ``out_dir/crf<NN>.mp4``, in the given order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        encode_x265(frames_dir, out_dir / f"crf{crf:02d}.mp4", crf, gop, fps, preset)
        for crf in crfs
    ]
