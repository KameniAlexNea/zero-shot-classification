"""Exponential moving average target encoder for the predictive JEPA branch."""

import copy

import torch
from torch import nn


class EMATargetEncoder(nn.Module):
    """Frozen copy of the online encoder updated with an exponential moving average.

    The target encoder never receives gradients and is kept in eval mode even
    when the surrounding model is switched to training mode. Buffers (e.g.
    BatchNorm running statistics) are copied directly from the online encoder
    at each update.
    """

    def __init__(self, online_module: nn.Module, momentum: float = 0.99925):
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
