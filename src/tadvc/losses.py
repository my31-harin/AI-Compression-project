from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor
import torch.nn.functional as F


def rate_distortion_task_loss(
    bpp_estimate: Tensor,
    original: Tensor,
    reconstructed: Tensor,
    *,
    lambda_rate: float = 0.01,
    lambda_visual: float = 1.0,
    lambda_task: float = 0.0,
    task_loss_fn: Callable[[Tensor], Tensor] | None = None,
) -> dict[str, Tensor]:
    """Combine codec proxy rate, MSE distortion, and optional tracker task loss.

    `original` and `reconstructed` may be [B,T,C,H,W] or [B,C,H,W]. The
    optional callback receives reconstructed frames and must return a scalar loss.
    """
    visual = F.mse_loss(reconstructed, original)
    if lambda_task and task_loss_fn is None:
        raise ValueError("lambda_task is nonzero but task_loss_fn was not provided")
    task = task_loss_fn(reconstructed) if task_loss_fn is not None else visual.new_zeros(())
    total = lambda_rate * bpp_estimate + lambda_visual * visual + lambda_task * task
    return {"total": total, "rate": bpp_estimate, "visual": visual, "task": task}
