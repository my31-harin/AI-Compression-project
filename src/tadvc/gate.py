"""Importance gate: a decoder-side bit-allocation map.

The gate is predicted from the *reference* frame only (plus the warped prediction,
which the decoder can also build), so it carries no information from the frame
being coded. It is used in two places:

* as a multiplicative weight on the residual latent (bit allocation), and
* as a multiplicative prior on the entropy-model scale, which is what actually
  lowers the rate instead of letting the learned scale absorb the change.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .modules import ConvBlock


class ImportanceGate(nn.Module):
    def __init__(self, hidden_channels: int = 24, levels: int = 2, floor: float = 0.05):
        super().__init__()
        self.levels = levels
        self.floor = floor
        layers: list[nn.Module] = []
        ch = 6
        for _ in range(levels):
            layers.append(ConvBlock(ch, hidden_channels, stride=2))
            ch = hidden_channels
        layers.append(nn.Conv2d(ch, 1, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, reference: Tensor, warped: Tensor | None = None) -> Tensor:
        """Return a map in [floor, 1] at 1/2**levels of the input resolution."""
        if warped is None:
            warped = reference
        logits = self.net(torch.cat((reference, warped), dim=1))
        gate = torch.sigmoid(logits)
        return self.floor + (1.0 - self.floor) * gate

    def gate_loss(self, gate: Tensor, mask: Tensor) -> Tensor:
        """Binary cross-entropy pulling the gate towards the object mask."""
        target = F.interpolate(mask, size=gate.shape[-2:], mode="area").clamp(0.0, 1.0)
        return F.binary_cross_entropy(gate.clamp(1e-4, 1 - 1e-4), target)
