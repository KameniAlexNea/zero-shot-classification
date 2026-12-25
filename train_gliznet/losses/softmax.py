"""One-vs-negatives softmax loss."""

from dataclasses import dataclass

import torch
from torch import nn

from .base import LossConfig


@dataclass
class SoftmaxLossConfig(LossConfig):
    # One-vs-negatives margin: negatives are shifted up by this value before
    # logsumexp, forcing a gap of at least `margin` between positive and
    # negative logits.
    margin: float = 0.0

    @classmethod
    def from_args(cls, args) -> "SoftmaxLossConfig":
        return cls(weight=args.supcon_loss_weight, margin=args.supcon_margin)


class SoftmaxLoss(nn.Module):
    """One-vs-negatives softmax loss with optional additive margin."""

    config_class = SoftmaxLossConfig

    def __init__(self, config: SoftmaxLossConfig, hidden_size: int, max_labels: int):
        super().__init__()
        self.margin = config.margin

    def forward(
        self, dense_logits: torch.Tensor, labels: torch.Tensor, **_
    ) -> torch.Tensor:
        mask_valid = labels != -100
        targets_clean = torch.where(mask_valid, labels, torch.zeros_like(labels))

        pos_mask = targets_clean > 0.5
        has_positives = pos_mask.any(dim=1)
        if not has_positives.any():
            return dense_logits.new_zeros(1, requires_grad=True).squeeze()

        logits = dense_logits[has_positives]
        pos_mask = pos_mask[has_positives]
        mask_valid = mask_valid[has_positives]
        neg_mask = mask_valid & ~pos_mask

        neg_logits = logits.masked_fill(~neg_mask, -1e9)
        if self.margin > 0.0:
            neg_logits = neg_logits + self.margin

        # Skip samples with no negatives — logsumexp over all -1e9 adds fake negative
        # mass and distorts the denominator even if numerically small.
        has_negatives = neg_mask.any(dim=1)
        if not has_negatives.any():
            return dense_logits.new_zeros(1, requires_grad=True).squeeze()
        logits = logits[has_negatives]
        pos_mask = pos_mask[has_negatives]
        neg_logits = neg_logits[has_negatives]

        neg_lse = torch.logsumexp(neg_logits, dim=1)

        neg_lse_exp = neg_lse.unsqueeze(1).expand_as(logits)
        denom_lse = torch.logsumexp(torch.stack([logits, neg_lse_exp], dim=2), dim=2)
        per_pos_loss = denom_lse - logits

        valid_pos = pos_mask
        per_pos_loss = per_pos_loss.masked_fill(~valid_pos, 0.0)

        num_pos = valid_pos.sum(dim=1).float().clamp(min=1e-6)
        return (per_pos_loss.sum(dim=1) / num_pos).mean()
