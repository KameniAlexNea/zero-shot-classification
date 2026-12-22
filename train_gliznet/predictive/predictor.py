"""Narrow self-attention predictor for the I-JEPA branch."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import PredictiveConfig


def sinusoidal_embedding(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Fixed sin/cos embedding of integer positions: (...,) -> (..., dim)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=positions.device, dtype=torch.float32)
        / half
    )
    angles = positions.float().unsqueeze(-1) * freqs
    emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
    return F.pad(emb, (0, dim - emb.shape[-1]))


class TargetLatentPredictor(nn.Module):
    """Predict the target encoder's per-token outputs for one target block.

    As in I-JEPA, the predictor is a narrow transformer over the context
    encoder outputs (projected to the predictor width) followed by one shared
    mask token per target position. Every token gets a fixed sinusoidal
    embedding of its position in the full sequence, so the predictor knows
    where the context tokens sit and where each target token belongs. The
    outputs at the mask tokens are the predictions.
    """

    def __init__(self, config: PredictiveConfig):
        super().__init__()
        width = config.predictor_hidden_size
        self.width = width
        self.input_projection = nn.Linear(config.hidden_size, width)
        self.mask_token = nn.Parameter(torch.zeros(width))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=config.predictor_heads,
            dim_feedforward=4 * width,
            dropout=config.predictor_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=config.predictor_layers, enable_nested_tensor=False
        )
        self.output_norm = nn.LayerNorm(width)
        self.output_projection = nn.Linear(width, config.hidden_size)

    def forward(
        self,
        context_states: torch.Tensor,
        context_mask: torch.Tensor,
        context_positions: torch.Tensor,
        target_positions: torch.Tensor,
        target_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict target latents; one row per (sample, target block).

        Args:
            context_states: (N, Lc, D) context encoder outputs.
            context_mask: (N, Lc) valid context tokens.
            context_positions: (N, Lc) full-sequence positions of context tokens.
            target_positions: (N, Lb) full-sequence positions to predict.
            target_mask: (N, Lb) valid target tokens.

        Returns:
            (N, Lb, D) predicted target-encoder outputs.
        """
        context = self.input_projection(context_states)
        dtype = context.dtype
        context = context + sinusoidal_embedding(context_positions, self.width).to(
            dtype
        )
        queries = self.mask_token.to(dtype) + sinusoidal_embedding(
            target_positions, self.width
        ).to(dtype)
        tokens = torch.cat([context, queries], dim=1)
        padding = ~torch.cat([context_mask.bool(), target_mask.bool()], dim=1)
        out = self.blocks(tokens, src_key_padding_mask=padding)
        out = out[:, context.shape[1] :]
        return self.output_projection(self.output_norm(out))
