from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .losses import rate_distortion_task_loss
from .metrics import psnr_float
from .model import TADVC


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    model: TADVC,
    loader: DataLoader,
    *,
    epochs: int,
    learning_rate: float,
    device: torch.device,
    output_dir: Path,
    lambda_rate: float,
    lambda_visual: float,
    lambda_task: float,
    task_loss_fn=None,
    log_every: int = 20,
) -> None:
    if lambda_task and task_loss_fn is None:
        raise ValueError("task loss requested; provide a tracker/annotation task_loss_fn")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.to(device)
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        totals = {"total": 0.0, "rate": 0.0, "visual": 0.0, "task": 0.0}
        for step, clips in enumerate(loader, start=1):
            clips = clips.to(device)
            reconstructed, rate = model.encode_sequence(clips)
            losses = rate_distortion_task_loss(
                rate,
                clips,
                reconstructed,
                lambda_rate=lambda_rate,
                lambda_visual=lambda_visual,
                lambda_task=lambda_task,
                task_loss_fn=task_loss_fn,
            )
            optimizer.zero_grad(set_to_none=True)
            losses["total"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            for name in totals:
                totals[name] += float(losses[name].detach())
            if log_every > 0 and step % log_every == 0:
                print(f"epoch={epoch + 1} step={step} loss={float(losses['total']):.5f}")
        count = max(len(loader), 1)
        summary = {name: value / count for name, value in totals.items()}
        print(f"epoch={epoch + 1}/{epochs} metrics={summary}")
        torch.save(
            {"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "metrics": summary},
            output_dir / "checkpoint.pt",
        )
