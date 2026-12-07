from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .entropy import laplace_bits
from .modules import MotionEstimator, ResidualAnalysis, ResidualSynthesis, warp


@dataclass
class CodecOutput:
    reconstruction: Tensor
    bpp_estimate: Tensor
    motion_bits_estimate: Tensor
    residual_bits_estimate: Tensor


class TADVC(nn.Module):
    """Small task-aware inter-frame codec research prototype.

    This model estimates entropy from factorized Laplace likelihoods; it does not
    write a compressed bitstream. Inputs and outputs are RGB tensors in [0, 1].
    """

    def __init__(self, latent_channels: int = 64, hidden_channels: int = 96, flow_scale: float = 1.0):
        super().__init__()
        self.motion = MotionEstimator(hidden_channels=hidden_channels, flow_scale=flow_scale)
        self.analysis = ResidualAnalysis(latent_channels, hidden_channels)
        self.synthesis = ResidualSynthesis(latent_channels, hidden_channels)
        self.log_motion_scale = nn.Parameter(torch.tensor(-1.0))
        self.log_residual_scale = nn.Parameter(torch.tensor(-1.0))

    @staticmethod
    def _quantize(value: Tensor, training: bool = False) -> Tensor:
        if training:
            return value + torch.empty_like(value).uniform_(-0.5, 0.5)
        return torch.round(value)

    @staticmethod
    def _laplace_bits(value: Tensor, log_scale: Tensor) -> Tensor:
        # discretized Laplace: a proper bin probability, so the proxy is non-negative
        return laplace_bits(value, 0.0, log_scale.exp().clamp_min(1e-4), qstep=1.0)

    def forward(self, frame: Tensor, reference: Tensor | None = None) -> CodecOutput:
        if frame.ndim != 4 or frame.shape[1] != 3:
            raise ValueError("frame must have shape [batch, 3, height, width]")
        if frame.min().item() < 0 or frame.max().item() > 1:
            raise ValueError("frame values must be in [0, 1]")

        if reference is None:
            reference = torch.zeros_like(frame)
        elif reference.shape != frame.shape:
            raise ValueError("reference and frame must have the same shape")

        flow = self.motion(frame, reference)
        prediction = warp(reference, flow)
        residual = frame - prediction
        latent = self.analysis(residual)
        quantized_latent = self._quantize(latent, self.training)
        reconstructed_residual = self.synthesis(quantized_latent)
        reconstruction = (prediction + reconstructed_residual).clamp(0.0, 1.0)

        # Flow is quantized to quarter-pixel precision for the proxy-rate estimate.
        quantized_flow = self._quantize(flow * 4.0, self.training)
        motion_bits = self._laplace_bits(quantized_flow, self.log_motion_scale)
        residual_bits = self._laplace_bits(quantized_latent, self.log_residual_scale)
        pixels = frame.shape[0] * frame.shape[2] * frame.shape[3]
        bpp = (motion_bits + residual_bits) / pixels
        return CodecOutput(reconstruction, bpp, motion_bits, residual_bits)

    def encode_sequence(self, frames: Tensor) -> tuple[Tensor, Tensor]:
        """Encode a [B,T,3,H,W] clip recurrently; returns reconstructions and mean proxy bpp."""
        if frames.ndim != 5:
            raise ValueError("frames must have shape [batch, time, 3, height, width]")
        reconstructions: list[Tensor] = []
        rates: list[Tensor] = []
        reference = None
        for index in range(frames.shape[1]):
            output = self(frames[:, index], reference)
            reconstructions.append(output.reconstruction)
            rates.append(output.bpp_estimate)
            reference = output.reconstruction
        return torch.stack(reconstructions, dim=1), torch.stack(rates).mean()
