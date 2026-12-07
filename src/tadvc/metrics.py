"""Rate-distortion metrics for the TADVC pipeline.

Image metrics are pure torch, take ``[B, C, H, W]`` tensors in ``[0, 1]`` and
return one value per batch element. Rate and correlation helpers accept python
lists, numpy arrays or torch tensors and return python floats. No scipy, pandas
or sklearn.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = [
    "MSSSIM_WEIGHTS", "bd_psnr", "bd_rate", "bits_to_bpp", "estimated_kbps", "kbps",
    "msssim", "psnr", "psnr_float", "spearman", "ssim",
]

MSSSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)  # Wang et al. 2003
_WINDOW, _SIGMA = 11, 1.5
_SSIM_K = (0.01, 0.03)  # luminance / contrast-structure stabilisers, relative to data_range


def _check_pair(a: Tensor, b: Tensor) -> None:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.dim() != 4:
        raise ValueError(f"expected [B, C, H, W], got {tuple(a.shape)}")


def _kernels(size: int, channels: int, ref: Tensor) -> tuple[Tensor, Tensor]:
    """Separable gaussian 1-D kernels as depthwise weights [C, 1, 1, k] and [C, 1, k, 1]."""
    coords = torch.arange(size, dtype=ref.dtype, device=ref.device) - (size - 1) / 2.0
    gauss = torch.exp(-coords * coords / (2.0 * _SIGMA**2))
    gauss = gauss / gauss.sum()
    return (
        gauss.view(1, 1, 1, size).expand(channels, 1, 1, size).contiguous(),
        gauss.view(1, 1, size, 1).expand(channels, 1, size, 1).contiguous(),
    )


def _windows(height: int, width: int, channels: int, ref: Tensor) -> tuple[Tensor, Tensor]:
    """Window clamped to the odd value ``min(11, H, W)`` so small inputs still work."""
    size = max(min(_WINDOW, height, width), 1)
    return _kernels(size - 1 if size % 2 == 0 else size, channels, ref)


def _blur(x: Tensor, kernels: tuple[Tensor, Tensor]) -> Tensor:
    """Depthwise gaussian blur (two 1-D passes, reflect padding) keeping H and W."""
    horizontal, vertical = kernels
    pad, channels = horizontal.shape[-1] // 2, x.shape[1]
    out = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), horizontal, groups=channels)
    return F.conv2d(F.pad(out, (0, 0, pad, pad), mode="reflect"), vertical, groups=channels)


def _moments(x: Tensor, y: Tensor, kernels: tuple[Tensor, Tensor]) -> tuple[Tensor, ...]:
    mu_x, mu_y = _blur(x, kernels), _blur(y, kernels)
    var_x = _blur(x * x, kernels) - mu_x * mu_x
    var_y = _blur(y * y, kernels) - mu_y * mu_y
    return mu_x * mu_x, mu_y * mu_y, mu_x * mu_y, var_x, var_y, _blur(x * y, kernels) - mu_x * mu_y


def psnr(a: Tensor, b: Tensor, data_range: float = 1.0) -> Tensor:
    """Per-sample PSNR in dB, shape ``[B]``; identical inputs give ``+inf``."""
    _check_pair(a, b)
    mse = (a - b).to(torch.float64).pow(2).flatten(1).mean(dim=1)
    return (10.0 * torch.log10(float(data_range) ** 2 / mse)).to(a.dtype)


def ssim(a: Tensor, b: Tensor, data_range: float = 1.0) -> Tensor:
    """Per-sample SSIM, shape ``[B]``: gaussian 11x11 / sigma 1.5, channel-averaged."""
    _check_pair(a, b)
    x, y = a.to(torch.float64), b.to(torch.float64)
    kernels = _windows(x.shape[2], x.shape[3], x.shape[1], x)
    c1, c2 = (_SSIM_K[0] * data_range) ** 2, (_SSIM_K[1] * data_range) ** 2
    mu_x2, mu_y2, mu_xy, var_x, var_y, cov = _moments(x, y, kernels)
    ssim_map = ((2 * mu_xy + c1) * (2 * cov + c2)) / ((mu_x2 + mu_y2 + c1) * (var_x + var_y + c2))
    return ssim_map.flatten(1).mean(dim=1).to(a.dtype)


def msssim(a: Tensor, b: Tensor, data_range: float = 1.0, levels: int = 5) -> Tensor:
    """Per-sample MS-SSIM, shape ``[B]``; levels truncate early on small inputs."""
    _check_pair(a, b)
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    dtype = torch.float32 if a.dtype in (torch.float16, torch.float32, torch.bfloat16) else torch.float64
    x, y = a.to(dtype), b.to(dtype)
    c1, c2 = (_SSIM_K[0] * data_range) ** 2, (_SSIM_K[1] * data_range) ** 2
    used: list[float] = []
    cs_means: list[Tensor] = []
    last_ssim = torch.zeros(x.shape[0], dtype=dtype)
    for level in range(levels):
        height, width = x.shape[2], x.shape[3]
        if min(height, width) < _WINDOW:
            break  # map smaller than the window: stop and renormalise the weights
        kernels = _windows(height, width, x.shape[1], x)
        mu_x2, mu_y2, mu_xy, var_x, var_y, cov = _moments(x, y, kernels)
        cs_map = (2 * cov + c2) / (var_x + var_y + c2)
        ssim_map = ((2 * mu_xy + c1) * cs_map) / (mu_x2 + mu_y2 + c1)
        used.append(MSSSIM_WEIGHTS[min(level, len(MSSSIM_WEIGHTS) - 1)])
        cs_means.append(cs_map.flatten(1).mean(dim=1).clamp_min(0.0))
        last_ssim = ssim_map.flatten(1).mean(dim=1)
        if level == levels - 1 or min(height, width) // 2 < _WINDOW:
            break
        x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)

    total = math.fsum(used)
    scores = torch.ones_like(last_ssim)
    for weight, term in zip(used[:-1], cs_means[:-1]):
        scores = scores * term ** (weight / total)
    return (scores * last_ssim.clamp_min(0.0) ** (used[-1] / total)).to(a.dtype)


def bits_to_bpp(total_bits: float, height: int, width: int, n_frames: int) -> float:
    """bpp from **bits**; multiply encoded bytes by 8 before calling (an 8x error trap)."""
    """Bits per pixel: ``total_bits / (height * width * n_frames)``."""
    pixels = float(height) * float(width) * float(n_frames)
    if pixels <= 0:
        raise ValueError(f"non-positive pixel count: {pixels:g}")
    return float(total_bits) / pixels


def kbps(total_bytes: float, n_frames: int, fps: float) -> float:
    """Bitrate in kbit/s: ``total_bytes * 8 / 1000 / (n_frames / fps)``."""
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    return float(total_bytes) * 8.0 / 1000.0 / (float(n_frames) / float(fps))


def estimated_kbps(bpp: float, width: int, height: int, fps: float) -> float:
    """Proxy kbps from proxy bpp; not a real encoded bitrate."""
    return float(bpp) * float(width) * float(height) * float(fps) / 1000.0


def _curve(rate: Sequence[float], metric: Sequence[float], label: str) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rate, dtype=float).ravel()
    m = np.asarray(metric, dtype=float).ravel()
    if r.size != m.size:
        raise ValueError(f"{label}: rate/metric length mismatch ({r.size} vs {m.size})")
    if r.size < 4:
        raise ValueError(f"{label}: BD metrics need at least 4 points, got {r.size}")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(m))):
        raise ValueError(f"{label}: non-finite input")
    if not np.all(np.diff(r) > 0):
        raise ValueError(f"{label}: rates must be strictly increasing")
    return np.log10(r), m


def _overlap(lo_a: float, hi_a: float, lo_b: float, hi_b: float) -> tuple[float, float]:
    lo, hi = max(lo_a, lo_b), min(hi_a, hi_b)
    if not hi > lo:
        raise ValueError("A/B ranges do not overlap")
    return lo, hi


def bd_rate(rate_a, metric_a, rate_b, metric_b) -> float:
    """Bjoentegaard delta rate of curve A vs B in percent (positive = A better).

    Cubic ``log10(rate)`` fit against the metric, integrated over the overlapping
    metric range: ``avg = int(x_b - x_a) dm / (m_hi - m_lo)`` and
    ``100 * (10**avg - 1)``. A uniform ``+d`` dB shift of A yields
    ``100 * (10**(d / slope) - 1)``.
    """
    xa, ma = _curve(rate_a, metric_a, "A")
    xb, mb = _curve(rate_b, metric_b, "B")
    if np.ptp(ma) == 0 or np.ptp(mb) == 0:
        raise ValueError("A/B metric values must not be constant")
    lo, hi = _overlap(ma.min(), ma.max(), mb.min(), mb.max())
    ia = np.poly1d(np.polyfit(ma, xa, 3)).integ()
    ib = np.poly1d(np.polyfit(mb, xb, 3)).integ()
    avg = ((ib(hi) - ib(lo)) - (ia(hi) - ia(lo))) / (hi - lo)
    return float(100.0 * (10.0**avg - 1.0))


def bd_psnr(rate_a, psnr_a, rate_b, psnr_b) -> float:
    """Bjoentegaard delta PSNR of curve A vs B in dB (positive = A better).

    Cubic metric fit against ``log10(rate)``, averaged over the overlapping
    log-rate range.
    """
    xa, ma = _curve(rate_a, psnr_a, "A")
    xb, mb = _curve(rate_b, psnr_b, "B")
    lo, hi = _overlap(xa.min(), xa.max(), xb.min(), xb.max())
    ia = np.poly1d(np.polyfit(xa, ma, 3)).integ()
    ib = np.poly1d(np.polyfit(xb, mb, 3)).integ()
    return float(((ia(hi) - ia(lo)) - (ib(hi) - ib(lo))) / (hi - lo))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ordered = values[order]
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start
        while stop + 1 < values.size and ordered[stop + 1] == ordered[start]:
            stop += 1
        ranks[order[start : stop + 1]] = (start + stop) / 2.0 + 1.0
        start = stop + 1
    return ranks


def spearman(x, y) -> float:
    """Spearman rank correlation (average ranks, Pearson on ranks); nan if degenerate."""
    xs = np.asarray(x, dtype=float).ravel()
    ys = np.asarray(y, dtype=float).ravel()
    if xs.size != ys.size:
        raise ValueError(f"length mismatch: {xs.size} vs {ys.size}")
    if xs.size < 2 or np.ptp(xs) == 0 or np.ptp(ys) == 0:
        return float("nan")
    rx, ry = _average_ranks(xs), _average_ranks(ys)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom else float("nan")


def psnr_float(a: Tensor, b: Tensor) -> float:
    """Mean PSNR over the batch as a python float (pipeline logging helper)."""
    return float(psnr(a, b).detach().mean().cpu())
