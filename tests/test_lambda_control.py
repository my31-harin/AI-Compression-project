from __future__ import annotations

import pytest
import torch

from tadvc.codec import CodecConfig, TADVCCodec
from tadvc.losses import tadvc_loss


def _grad_norm_pair(lambda_vis: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Same weights, same quantisation noise, two different lambda_vis values."""
    torch.manual_seed(0)
    codec = TADVCCodec(
        CodecConfig(flow="learned", latent_channels=8, hidden_channels=8, mv_channels=4, gop=2)
    ).train()
    x = torch.rand(1, 3, 32, 64)
    ref = torch.rand(1, 3, 32, 64)
    torch.manual_seed(7)
    out = codec(x, ref, qstep_res=1.0, qstep_mv=0.5)
    loss = tadvc_loss(out, x, None, lambda_vis=lambda_vis, rho_task=0.0, lambda_gate=0.0)["total"]
    codec.zero_grad(set_to_none=True)
    loss.backward()
    flat = torch.cat([p.grad.flatten() for p in codec.parameters() if p.grad is not None])
    return flat, torch.tensor(float(loss))


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-12))


def test_lambda_vis_moves_the_gradient_towards_rate():
    """The v2 bug was that lambda_vis only rescaled the whole loss, so Adam saw an
    identical objective at every setting. Rate must stay outside the lambda factor:
    a small lambda has to keep a substantial rate component in the gradient."""
    g_rate, _ = _grad_norm_pair(0.0)          # pure rate gradient
    g_low, _ = _grad_norm_pair(25.0)
    g_high, _ = _grad_norm_pair(4000.0)
    assert _cos(g_low, g_high) < 0.99, "gradients are identical across lambda_vis"
    assert _cos(g_rate, g_low) > _cos(g_rate, g_high) + 0.02, (
        f"lambda_vis does not trade rate for distortion: "
        f"cos(rate, low)={_cos(g_rate, g_low):.4f} vs cos(rate, high)={_cos(g_rate, g_high):.4f}"
    )


def test_rate_term_is_not_multiplied_by_lambda_vis():
    torch.manual_seed(0)
    codec = TADVCCodec(
        CodecConfig(flow="learned", latent_channels=8, hidden_channels=8, mv_channels=4, gop=2)
    ).eval()
    x = torch.rand(1, 3, 32, 64)
    with torch.no_grad():
        out = codec(x, torch.rand_like(x))
        a = tadvc_loss(out, x, None, lambda_vis=1.0, rho_task=0.0, lambda_gate=0.0)
        b = tadvc_loss(out, x, None, lambda_vis=1000.0, rho_task=0.0, lambda_gate=0.0)
    # rate is reported unscaled and unchanged by lambda_vis; only the total moves
    assert float(a["rate"]) == float(b["rate"])
    assert float(b["total"]) - float(a["total"]) == pytest.approx((1000.0 - 1.0) * float(a["visual"]), rel=1e-4)
