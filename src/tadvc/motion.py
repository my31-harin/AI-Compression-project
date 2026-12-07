"""Motion estimation and motion-vector coding.

Two backbones are supported:

* ``raft``    - torchvision RAFT-small, frozen (the configuration reported in the
                mid-project review). Imported lazily so that a CPU-only checkout
                without a matching torchvision can still run the rest of the code.
* ``learned`` - the small trainable flow network from :mod:`tadvc.modules`, used
                as a fallback and as an ablation.

Flow is coded at 1/4 resolution with its own hyperprior, which is what makes the
motion rate respond to the quantization step instead of sitting at a constant.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .entropy import LatentCodec
from .modules import ConvBlock, MotionEstimator


def _raft_small(device: torch.device) -> nn.Module:
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    try:
        model = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "RAFT-small pretrained weights are unavailable; the frozen flow backbone is "
            "required for these experiments (install torchvision and allow the download)"
        ) from exc
    model.eval().to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


class FlowNet(nn.Module):
    """Returns pixel-space flow [B,2,H,W] warping ``reference`` onto ``frame``."""

    def __init__(self, mode: str = "learned", hidden_channels: int = 48, iters: int = 8, downscale: int = 2):
        super().__init__()
        if mode not in {"raft", "learned"}:
            raise ValueError(f"unknown flow mode: {mode}")
        self.mode = mode
        self.iters = iters
        self.downscale = max(1, int(downscale))
        self._raft: nn.Module | None = None
        if mode == "learned":
            self.learned = MotionEstimator(hidden_channels=hidden_channels, flow_scale=1.0)

    def train(self, mode: bool = True):  # keep the frozen RAFT backbone in eval mode
        super().train(mode)
        if self._raft is not None:
            self._raft.eval()
        return self

    def _ensure_raft(self, device: torch.device) -> nn.Module:
        if self._raft is None:
            self._raft = _raft_small(device)
        return self._raft

    def forward(self, frame: Tensor, reference: Tensor) -> Tensor:
        if self.mode == "learned":
            return self.learned(frame, reference)

        raft = self._ensure_raft(frame.device)
        d = self.downscale
        if d > 1:
            small_frame = F.interpolate(frame, scale_factor=1.0 / d, mode="bilinear", align_corners=False)
            small_ref = F.interpolate(reference, scale_factor=1.0 / d, mode="bilinear", align_corners=False)
        else:
            small_frame, small_ref = frame, reference
        with torch.no_grad():
            predictions = raft(small_frame * 2.0 - 1.0, small_ref * 2.0 - 1.0, num_flow_updates=self.iters)
        flow = predictions[-1]
        if d > 1:
            flow = F.interpolate(flow, size=frame.shape[-2:], mode="bilinear", align_corners=False) * d
        return flow


class MotionCoder(nn.Module):
    """Code the flow field at 1/4 resolution with a hyperprior.

    ``qstep`` is expressed in pixels: 0.25 reproduces quarter-pixel motion
    precision, 0.5-1.0 trades motion accuracy for rate.
    """

    def __init__(self, latent_channels: int = 32, hidden_channels: int = 32, levels: int = 2):
        super().__init__()
        self.last_aux = torch.zeros(())
        self.codec = LatentCodec(
            in_channels=2,
            latent_channels=latent_channels,
            hidden_channels=hidden_channels,
            levels=levels,
            entropy_kind="hyperprior",   # motion stays on the cheap Laplace model
        )

    def forward(
        self,
        flow: Tensor,
        qstep: float = 0.5,
        sigma_gate: Tensor | None = None,
        training: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(flow_hat in pixel units, bits)``."""
        h, w = flow.shape[-2:]
        low_size = (max(1, h // 4), max(1, w // 4))
        low = F.interpolate(flow, size=low_size, mode="area")
        low_hat, bits, aux = self.codec(low, qstep=qstep, sigma_gate=sigma_gate, training=training)
        flow_hat = F.interpolate(low_hat, size=(h, w), mode="bilinear", align_corners=False)
        self.last_aux = aux
        return flow_hat, bits

