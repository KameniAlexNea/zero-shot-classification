"""Exponential moving average target encoder for the predictive JEPA branch."""

import copy
import math

import torch
from torch import nn


def cosine_momentum(
    step: int,
    total_steps: int | None,
    start: float = 0.99,
    end: float = 0.9999,
) -> float:
    """Cosine schedule from ``start`` to ``end`` over ``total_steps``."""
    if not 0.0 < start < 1.0 or not 0.0 < end < 1.0:
        raise ValueError("momentum start and end must be in (0, 1)")
    if end < start:
        raise ValueError("momentum end must be >= momentum start")
    if total_steps is None or total_steps <= 0:
        return float(end)
    progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
    cos_term = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(end - (end - start) * cos_term)


class EMATargetEncoder(nn.Module):
    """Frozen copy of the online encoder updated with an exponential moving average.

    The target encoder never receives gradients and is kept in eval mode even
    when the surrounding model is switched to training mode. Buffers (e.g.
    BatchNorm running statistics) are copied directly from the online encoder
    at each update.
    """

    def __init__(self, online_module: nn.Module, momentum: float = 0.99):
        super().__init__()
        if not 0.0 < momentum < 1.0:
            raise ValueError("momentum must be in (0, 1)")
        self.target = copy.deepcopy(online_module)
        self.target.requires_grad_(False)
        self.target.eval()
        self.momentum = float(momentum)

    def train(self, mode: bool = True):
        super().train(mode)
        self.target.eval()
        return self

    def forward(self, *args, **kwargs):
        self.target.eval()
        with torch.no_grad():
            return self.target(*args, **kwargs)

    @torch.no_grad()
    def update(
        self,
        online_module: nn.Module,
        momentum: float | None = None,
    ) -> float:
        """Update target parameters/buffers from the online module.

        Returns:
            The momentum value applied.
        """
        m = self.momentum if momentum is None else float(momentum)
        if not 0.0 < m < 1.0:
            raise ValueError("momentum must be in (0, 1)")
        self.momentum = m

        online_params = list(online_module.parameters())
        target_params = list(self.target.parameters())
        if len(online_params) != len(target_params):
            raise ValueError(
                "Online and target encoders must have the same parameter structure"
            )
        for target_param, online_param in zip(target_params, online_params):
            if target_param.shape != online_param.shape:
                raise ValueError(
                    "Online and target encoders must have matching parameter shapes"
                )
            target_param.mul_(m).add_(online_param.detach(), alpha=1.0 - m)

        for target_buf, online_buf in zip(
            self.target.buffers(), online_module.buffers()
        ):
            if target_buf.shape == online_buf.shape:
                target_buf.copy_(online_buf.detach())
        return m
