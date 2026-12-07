"""Intra-frame coding with a frozen CompressAI hyperprior.

The mid-term deck specifies I-frames coded by the CompressAI hyperprior, frozen.
This module is that path: it loads a pretrained model, never trains it, and reports
the rate its own likelihoods imply. Import of :mod:`compressai` is lazy so a checkout
without the dependency (or with a torchvision that does not match torch) can still
run the P-frame pipeline.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _load(quality: int, model: str) -> nn.Module:
    from compressai import zoo  # lazy: heavy, and requires a matching torchvision

    names = {
        "bmshj2018-hyperprior": "bmshj2018_hyperprior",
        "bmshj2018-factorized": "bmshj2018_factorized",
        "mbt2018-mean": "mbt2018_mean",
    }
    if model not in names:
        raise ValueError(f"unknown CompressAI model {model!r}; choose from {sorted(names)}")
    factory = getattr(zoo, names[model])  # resolved at call time, not at import time
    net = factory(quality=quality, pretrained=True, progress=False)
    net.eval()
    for param in net.parameters():
        param.requires_grad_(False)
    return net


class CompressAIIntra(nn.Module):
    """Frozen pretrained intra coder: ``frame -> (reconstruction, bits)``."""

    def __init__(self, quality: int = 3, model: str = "bmshj2018-hyperprior", min_size: int = 16):
        super().__init__()
        self.quality = quality
        self.model_name = model
        self.min_size = min_size
        self.net = _load(quality, model)

    def train(self, mode: bool = True):
        super().train(False)
        self.net.eval()
        return self

    def forward(self, frame: Tensor) -> tuple[Tensor, Tensor]:
        if frame.ndim != 4 or frame.shape[1] != 3:
            raise ValueError("frame must be [B,3,H,W]")
        h, w = frame.shape[-2:]
        pad_h = (self.min_size - h % self.min_size) % self.min_size
        pad_w = (self.min_size - w % self.min_size) % self.min_size
        padded = torch.nn.functional.pad(frame, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else frame
        with torch.no_grad():
            out = self.net(padded)
            recon = out["x_hat"]
            likelihoods = out.get("likelihoods") or {}
            bits = sum(float(-torch.log2(lik.clamp_min(1e-9)).sum()) for lik in likelihoods.values())
        recon = recon[:, :, :h, :w].clamp(0.0, 1.0)
        # the padded rows/cols are coded too: charge them, they are part of the bitstream
        scale = (h + pad_h) * (w + pad_w) / max(h * w, 1)
        return recon, frame.new_tensor(bits * scale)

    @property
    def available(self) -> bool:
        return self.net is not None
