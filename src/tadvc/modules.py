from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
            nn.GELU(),
        )


class MotionEstimator(nn.Module):
    def __init__(self, hidden_channels: int = 96, flow_scale: float = 1.0):
        super().__init__()
        self.flow_scale = flow_scale
        self.network = nn.Sequential(
            ConvBlock(6, hidden_channels, 2),
            ConvBlock(hidden_channels, hidden_channels, 2),
            ConvBlock(hidden_channels, hidden_channels),
            nn.Conv2d(hidden_channels, 2, 3, padding=1),
        )

    def forward(self, current: Tensor, reference: Tensor) -> Tensor:
        low_res_flow = self.network(torch.cat((current, reference), dim=1))
        flow = F.interpolate(low_res_flow, size=current.shape[-2:], mode="bilinear", align_corners=False)
        return flow * self.flow_scale


class ResidualAnalysis(nn.Module):
    def __init__(self, latent_channels: int = 64, hidden_channels: int = 96):
        super().__init__()
        self.network = nn.Sequential(
            ConvBlock(3, hidden_channels, 2),
            ConvBlock(hidden_channels, hidden_channels, 2),
            nn.Conv2d(hidden_channels, latent_channels, 3, padding=1),
        )

    def forward(self, residual: Tensor) -> Tensor:
        return self.network(residual)


class ResidualSynthesis(nn.Module):
    def __init__(self, latent_channels: int = 64, hidden_channels: int = 96):
        super().__init__()
        self.network = nn.Sequential(
            ConvBlock(latent_channels, hidden_channels),
            nn.ConvTranspose2d(hidden_channels, hidden_channels, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(hidden_channels, 3, 4, stride=2, padding=1),
        )

    def forward(self, latent: Tensor) -> Tensor:
        """Signed residual: `prediction + residual` must be able to go *down*.

        A Sigmoid here would confine the residual to (0, 1) and make every P-frame
        reconstruction brighter than its prediction; the caller already clamps the
        final frame to [0, 1], so no output activation belongs on this path.
        """
        return self.network(latent)


def warp(reference: Tensor, flow: Tensor) -> Tensor:
    """Backward warp reference using pixel-space flow [B,2,H,W]."""
    batch, _, height, width = reference.shape
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, height, device=reference.device, dtype=reference.dtype),
        torch.linspace(-1, 1, width, device=reference.device, dtype=reference.dtype),
        indexing="ij",
    )
    base = torch.stack((xs, ys), dim=-1).expand(batch, -1, -1, -1)
    normalized_flow = torch.stack(
        (flow[:, 0] * (2.0 / max(width - 1, 1)), flow[:, 1] * (2.0 / max(height - 1, 1))),
        dim=-1,
    )
    return F.grid_sample(reference, base + normalized_flow, mode="bilinear", padding_mode="border", align_corners=True)
