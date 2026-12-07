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


def weighted_mse(original: Tensor, reconstructed: Tensor, mask: Tensor | None, object_weight: float = 5.0) -> Tensor:
    """MSE with object pixels weighted ``object_weight`` times the background."""
    err = (original - reconstructed) ** 2
    if mask is None:
        return err.mean()
    weight = 1.0 + (object_weight - 1.0) * mask
    return (err * weight).mean() / weight.mean()


def tadvc_loss(
    out,
    original: Tensor,
    mask: Tensor | None = None,
    *,
    lambda_vis: float = 1.0,
    rho_task: float = 0.1,
    lambda_task: float | None = None,
    lambda_gate: float = 0.05,
    task_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    gate_loss_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    object_weight: float = 5.0,
    aux_weight: float = 1.0,
) -> dict[str, Tensor]:
    """Rate-distortion-task objective used by the v2 codec.

    The rate is per coded pixel, so a single ``lambda_vis`` sets the operating
    point. ``lambda_task`` defaults to ``rho_task * lambda_vis``, which is the
    rate-control fix under test: both weights move together with the operating
    point, so a lambda sweep actually changes the bitrate.
    """
    pixels = original.shape[0] * original.shape[-2] * original.shape[-1]
    rate = out.bits_total / pixels
    visual = weighted_mse(original, out.recon, mask, object_weight)
    if lambda_task is None:
        lambda_task = rho_task * lambda_vis

    if task_fn is not None and lambda_task:
        task = task_fn(out.recon, original)
    else:
        task = visual.new_zeros(())
    if gate_loss_fn is not None and out.gate is not None and mask is not None and lambda_gate:
        gate = gate_loss_fn(out.gate, mask)
    else:
        gate = visual.new_zeros(())

    # rate is the anchor (weight 1); lambda_vis moves the operating point along the
    # rate-distortion curve. Scaling the whole sum by lambda_vis instead would be a
    # no-op under Adam + gradient clipping, which is how the v2 runs ended up with a
    # flat 0.18-0.24 bpp at every setting.
    aux = out.aux if getattr(out, "aux", None) is not None else visual.new_zeros(())
    total = rate + lambda_vis * visual + lambda_task * task + lambda_gate * gate + aux_weight * aux
    return {
        "total": total,
        "rate": rate,
        "visual": visual,
        "task": task,
        "gate": gate,
        "aux": aux,
        "lambda_task": torch.as_tensor(lambda_task),
    }
