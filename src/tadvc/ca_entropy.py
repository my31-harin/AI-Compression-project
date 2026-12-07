"""Entropy model from CompressAI (GaussianConditional + EntropyBottleneck).

The hand-rolled hyperprior in :mod:`tadvc.entropy` estimates rate from a Laplace bin
mass. This module swaps in the reference implementation so the rate is estimated by a
*learned* conditional Gaussian plus the hyperprior's own bottleneck, including its
auxiliary loss — the piece the review asked for.

Differences that matter:
* rate is controlled by ``lambda_vis`` only. CompressAI's entropy model has no
  quantisation-step knob, so one model is trained per operating point (that is how
  CompressAI itself does it); ``qstep`` still applies to the motion coder.
* ``aux_loss`` (``EntropyBottleneck.loss()``) must be added to the objective, otherwise
  the bottleneck's CDF does not train. It is returned by ``forward`` and summed by
  :class:`tadvc.codec.TADVCCodec`.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .modules import ConvBlock


class CompressAIEntropy(nn.Module):
    def __init__(self, channels: int, hyper_channels: int = 64, levels: int = 2):
        super().__init__()
        from compressai.entropy_models import EntropyBottleneck, GaussianConditional  # lazy

        self.channels = channels
        self.levels = levels
        analysis: list[nn.Module] = []
        ch = channels
        for _ in range(levels):
            analysis.append(ConvBlock(ch, hyper_channels, stride=2))
            ch = hyper_channels
        analysis.append(nn.Conv2d(ch, hyper_channels, 3, padding=1))

        synthesis: list[nn.Module] = [ConvBlock(hyper_channels, hyper_channels)]
        for _ in range(levels - 1):
            synthesis += [nn.ConvTranspose2d(hyper_channels, hyper_channels, 4, stride=2, padding=1), nn.GELU()]
        synthesis.append(nn.ConvTranspose2d(hyper_channels, channels * 2, 4, stride=2, padding=1))

        self.h_a = nn.Sequential(*analysis)
        self.h_s = nn.Sequential(*synthesis)
        self.entropy_bottleneck = EntropyBottleneck(hyper_channels)
        self.gaussian_conditional = GaussianConditional(None)

    def forward(self, y: Tensor, training: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Return ``(y_hat, bits, aux_loss)``."""
        z = self.h_a(y)
        z_hat, z_likelihoods = self.entropy_bottleneck(z, training=training)
        params = self.h_s(z_hat)
        if params.shape[-2:] != y.shape[-2:]:
            params = F.interpolate(params, size=y.shape[-2:], mode="nearest")
        mu, log_sigma = params.chunk(2, dim=1)
        sigma = F.softplus(log_sigma + 2.0).clamp_min(1e-3)
        y_hat, y_likelihoods = self.gaussian_conditional(y, sigma, means=mu)
        bits = -torch.log2(y_likelihoods.clamp_min(1e-9)).sum()
        bits = bits - torch.log2(z_likelihoods.clamp_min(1e-9)).sum()
        aux = self.entropy_bottleneck.loss() if self.training else y.new_zeros(())
        return y_hat, bits, aux

    def named_bottleneck_parameters(self):
        return self.entropy_bottleneck.parameters()
