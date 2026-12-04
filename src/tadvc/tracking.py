from __future__ import annotations

from torch import nn


class FrozenPerceptionModel(nn.Module):
    """Freeze a perception model's parameters while preserving input gradients.

    The wrapped model must expose a differentiable task objective separately if
    task-aware codec training is desired. This wrapper alone does not provide a
    tracking loss or annotations/evaluator.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
