"""Entropy models: factorized prior and a scale hyperprior.

Rate is reported in bits as ``-log2 p`` under a Laplace likelihood, which is what
the trainer optimises. It is a *rate proxy*: no arithmetic coder is implemented,
so bpp here is an estimate of the ideal coder's size, not a measured bitstream.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GELU(),
        )


def quantize(value: Tensor, qstep: float = 1.0, training: bool = False) -> Tensor:
    """Round to a multiple of ``qstep``; uniform noise keeps gradients alive in training.

    ``training`` must come from ``Module.training``, not from ``torch.is_grad_enabled()``:
    a grad-enabled eval call would otherwise return noisy values and silently change
    the measured rate.
    """
    scaled = value / qstep
    if training:
        return (scaled + torch.empty_like(scaled).uniform_(-0.5, 0.5)) * qstep
    return torch.round(scaled) * qstep


def _laplace_cdf(t: Tensor, b: Tensor) -> Tensor:
    ratio = (t / b).clamp(-50.0, 50.0)
    return torch.where(ratio < 0, 0.5 * torch.exp(ratio), 1.0 - 0.5 * torch.exp(-ratio))


def laplace_bits(value: Tensor, loc: Tensor | float, scale: Tensor | float, qstep: float = 1.0) -> Tensor:
    """Total bits of ``value`` under a Laplace(loc, scale) *discretized* into bins.

    The probability of a bin is the CDF mass over ``[v - qstep/2, v + qstep/2]``,
    which keeps the estimate a proper probability mass: it is always in (0, 1], so
    the rate is non-negative, and a wider quantization step genuinely costs fewer
    bits instead of being absorbed by the scale parameter.
    """
    b = torch.as_tensor(scale, dtype=value.dtype, device=value.device).clamp_min(1e-6)
    mu = torch.as_tensor(loc, dtype=value.dtype, device=value.device)
    half = 0.5 * qstep
    upper = _laplace_cdf(value - mu + half, b)
    lower = _laplace_cdf(value - mu - half, b)
    prob = (upper - lower).clamp_min(1e-9)
    return -torch.log2(prob).sum()


def _softplus_inv(x: float) -> float:
    return math.log(math.expm1(x))


class FactorizedPrior(nn.Module):
    """Per-channel learnable scale, used for the hyper-latent."""

    def __init__(self, channels: int, init_scale: float = 0.1):
        super().__init__()
        self.log_scale = nn.Parameter(torch.full((1, channels, 1, 1), _softplus_inv(init_scale)))

    def forward(self, z: Tensor, qstep: float = 1.0) -> Tensor:
        return laplace_bits(z, 0.0, F.softplus(self.log_scale), qstep=qstep)


class ScaleHyperprior(nn.Module):
    """Analysis/synthesis latent codec with a scale hyperprior (Ballé et al. 2018).

    Encodes a latent ``y`` into a hyper-latent ``z`` (factorized prior), decodes
    ``(mu, sigma)`` from the quantized ``z``, and charges ``y`` under
    Laplace(mu, sigma) after quantization at step ``qstep``.

    The caller may pass a multiplicative ``sigma_gate`` in [0, 1] of the same
    spatial size as ``sigma`` (upsampled here). ``sigma`` is then scaled by the
    gate, which is what makes a gating signal actually save bits: with a free
    sigma the model would simply absorb any amplitude change into the learned
    scale and the rate would not move.
    """

    def __init__(self, channels: int, hyper_channels: int = 64, levels: int = 2):
        super().__init__()
        self.channels = channels
        self.levels = levels
        analysis: list[nn.Module] = []
        ch = channels
        for _ in range(levels):
            analysis.append(ConvBlock(ch, hyper_channels, stride=2))
            ch = hyper_channels
        analysis.append(nn.Conv2d(ch, hyper_channels, 3, padding=1))

        synthesis: list[nn.Module] = [ConvBlock(hyper_channels, hyper_channels)]
        ch = hyper_channels
        for _ in range(levels - 1):
            synthesis += [nn.ConvTranspose2d(ch, hyper_channels, 4, stride=2, padding=1), nn.GELU()]
            ch = hyper_channels
        synthesis.append(nn.ConvTranspose2d(ch, channels * 2, 4, stride=2, padding=1))

        self.h_a = nn.Sequential(*analysis)
        self.h_s = nn.Sequential(*synthesis)
        self.z_prior = FactorizedPrior(hyper_channels)

    def forward(
        self,
        y: Tensor,
        qstep: float = 1.0,
        sigma_gate: Tensor | None = None,
        training: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(y_hat, bits_y, bits_z)``."""
        z = self.h_a(y)
        z_hat = quantize(z, qstep=qstep, training=training)
        bits_z = self.z_prior(z_hat, qstep=qstep)
        params = self.h_s(z_hat)
        if params.shape[-2:] != y.shape[-2:]:
            # stride-2 padding floors odd sizes; align back to the latent grid
            params = F.interpolate(params, size=y.shape[-2:], mode="nearest")
        mu, log_sigma = params.chunk(2, dim=1)
        sigma = F.softplus(log_sigma + _softplus_inv(0.05)).clamp_min(1e-3)
        if sigma_gate is not None:
            gate = F.interpolate(sigma_gate, size=sigma.shape[-2:], mode="bilinear", align_corners=False)
            sigma = sigma * gate.clamp(1e-3, 1.0)
        y_hat = quantize(y, qstep=qstep, training=training)
        bits_y = laplace_bits(y_hat, mu, sigma, qstep=qstep)
        return y_hat, bits_y, bits_z


class LatentCodec(nn.Module):
    """Analysis transform -> hyperprior -> synthesis transform, in one call."""

    def __init__(
        self,
        in_channels: int,
        latent_channels: int,
        hidden_channels: int = 64,
        levels: int = 2,
        entropy_kind: str = "hyperprior",
    ):
        super().__init__()
        self.levels = levels
        self.entropy_kind = entropy_kind
        self.analysis = self._make_analysis(in_channels, latent_channels, hidden_channels, levels)
        self.synthesis = self._make_synthesis(latent_channels, in_channels, hidden_channels, levels)
        if entropy_kind == "compressai":
            from .ca_entropy import CompressAIEntropy

            self.entropy = CompressAIEntropy(latent_channels, hyper_channels=max(32, latent_channels // 2), levels=levels)
        elif entropy_kind == "hyperprior":
            self.entropy = ScaleHyperprior(latent_channels, hyper_channels=max(32, latent_channels // 2), levels=levels)
        else:
            raise ValueError(f"unknown entropy_kind {entropy_kind!r}; use 'hyperprior' or 'compressai'")

    @staticmethod
    def _make_analysis(in_channels: int, latent_channels: int, hidden: int, levels: int) -> nn.Sequential:
        layers: list[nn.Module] = []
        ch = in_channels
        for _ in range(levels):
            layers.append(ConvBlock(ch, hidden, stride=2))
            ch = hidden
        layers.append(nn.Conv2d(ch, latent_channels, 3, padding=1))
        return nn.Sequential(*layers)

    @staticmethod
    def _make_synthesis(latent_channels: int, out_channels: int, hidden: int, levels: int) -> nn.Sequential:
        layers: list[nn.Module] = [ConvBlock(latent_channels, hidden)]
        for _ in range(levels):
            layers += [
                nn.ConvTranspose2d(hidden, hidden, 4, stride=2, padding=1),
                nn.GELU(),
            ]
        layers.append(nn.Conv2d(hidden, out_channels, 3, padding=1))
        return nn.Sequential(*layers)

    def forward(
        self,
        x: Tensor,
        qstep: float = 1.0,
        sigma_gate: Tensor | None = None,
        training: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(x_hat, bits, aux_loss)``. ``aux_loss`` is zero for the Laplace model."""
        y = self.analysis(x)
        if self.entropy_kind == "compressai":
            y_hat, bits, aux = self.entropy(y, training=training)
        else:
            y_hat, bits_y, bits_z = self.entropy(y, qstep=qstep, sigma_gate=sigma_gate, training=training)
            bits, aux = bits_y + bits_z, x.new_zeros(())
        return self.synthesis(y_hat), bits, aux
