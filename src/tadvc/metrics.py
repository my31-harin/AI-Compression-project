from __future__ import annotations

import math

import torch
from torch import Tensor
import torch.nn.functional as F


def mse(original: Tensor, reconstructed: Tensor) -> Tensor:
    return F.mse_loss(original, reconstructed)


def psnr(original: Tensor, reconstructed: Tensor, data_range: float = 1.0) -> Tensor:
    error = mse(original, reconstructed)
    return 10.0 * torch.log10((data_range**2) / error.clamp_min(1e-12))


def estimated_kbps(bpp: float, width: int, height: int, fps: float) -> float:
    """Convert proxy bpp to proxy kbps; this is not actual encoded bitrate."""
    return bpp * width * height * fps / 1000.0


def psnr_float(original: Tensor, reconstructed: Tensor) -> float:
    return float(psnr(original, reconstructed).detach().cpu())
