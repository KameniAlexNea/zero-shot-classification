"""Text-label cosine alignment."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .base import LossConfig


@dataclass
class AlignmentLossConfig(LossConfig):
    weight: float = 0.0

    @classmethod
    def from_args(cls, args) -> "AlignmentLossConfig":
        return cls(weight=args.alignment_loss_weight)


class AlignmentLoss(nn.Module):
    """Cosine alignment regularization between text and label embeddings.

    Forces cos(text_repr_i, label_i) to be high for positive pairs and low
    for negative pairs. This prevents the bilinear scorer from learning
    arbitrary projections that ignore embedding geometry.

    Uses CosineEmbeddingLoss (margin-based hinge) with asymmetric weighting:
    positives are pushed toward cos=1 with full weight, negatives only need
    cos < margin and receive reduced weight to avoid fighting the bilinear head.
    """

    config_class = AlignmentLossConfig

    def __init__(self, config: AlignmentLossConfig, hidden_size: int, max_labels: int):
        super().__init__()
        self.margin = 0.2
        self.weight_pos = 1.0
        self.weight_neg = 0.5

    def forward(
        self,
        label_embeddings: torch.Tensor,
        text_embeddings: torch.Tensor,
        batch_indices: torch.Tensor,
        label_ids: torch.Tensor,
        labels: torch.Tensor,
        **_,
    ) -> torch.Tensor:
        if label_embeddings.numel() == 0 or text_embeddings is None:
            return label_embeddings.new_zeros(1, requires_grad=True).squeeze()

        # Get ground truth for each (batch, label) pair
        targets = labels[batch_indices, label_ids - 1]
        valid = targets != -100
        if not valid.any():
            return label_embeddings.new_zeros(1, requires_grad=True).squeeze()

        targets = targets[valid].float()
        le = label_embeddings[valid]
        te = text_embeddings[valid]

        # Convert 0/1 targets to +1/-1 for CosineEmbeddingLoss convention
        y = 2 * targets - 1

        # Per-element loss with asymmetric weighting
        loss = F.cosine_embedding_loss(te, le, y, margin=self.margin, reduction="none")
        weights = torch.where(y > 0, self.weight_pos, self.weight_neg)
        return (loss * weights).mean()
