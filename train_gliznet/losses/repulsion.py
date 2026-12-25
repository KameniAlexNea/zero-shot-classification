"""VICReg-style label repulsion."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .base import LossConfig


@dataclass
class RepulsionLossConfig(LossConfig):
    weight: float = 0.0

    @classmethod
    def from_args(cls, args) -> "RepulsionLossConfig":
        return cls(weight=args.label_repulsion_weight)


class RepulsionLoss(nn.Module):
    """Per-sample VICReg-style regularization to prevent label embedding collapse.

    Computes variance and covariance terms WITHIN each sample's labels
    independently (not globally across the batch), preserving contextual
    sensitivity — the same label can have different embeddings in different
    text contexts.

    Fully vectorized via dense (B, K, D) tensor and batched matmul.

    Reference: Bardes et al., "VICReg: Variance-Invariance-Covariance
    Regularization for Self-Supervised Learning", ICLR 2022.
    """

    config_class = RepulsionLossConfig

    def __init__(self, config: RepulsionLossConfig, hidden_size: int, max_labels: int):
        super().__init__()
        self.variance_target = 0.05
        self.eps = 1e-4
        self.covariance_weight = 0.04
        self.max_labels = max_labels

    def forward(
        self,
        label_embeddings: torch.Tensor,
        batch_indices: torch.Tensor,
        label_ids: torch.Tensor,
        **_,
    ) -> torch.Tensor:
        if label_embeddings.numel() == 0 or label_embeddings.shape[0] < 2:
            return label_embeddings.new_zeros(1, requires_grad=True).squeeze()

        D = label_embeddings.shape[1]
        device = label_embeddings.device
        B = batch_indices.max().item() + 1
        K = self.max_labels

        # L2-normalize (detached magnitude) so variance/covariance operate in
        # directional space only.
        mag = label_embeddings.norm(dim=-1, keepdim=True).detach().clamp(min=1e-6)
        normalized = label_embeddings / mag

        # Build dense (B, K, D) tensor — zeros for empty slots
        dense = normalized.new_zeros(B, K, D)
        dense[batch_indices, label_ids - 1] = normalized

        # Validity mask (B, K) and per-sample label counts
        valid = torch.zeros(B, K, dtype=torch.bool, device=device)
        valid[batch_indices, label_ids - 1] = True
        counts = valid.sum(dim=1).float()  # (B,)

        # Only compute for samples with >= 2 labels
        multi_label = counts >= 2
        if not multi_label.any():
            return label_embeddings.new_zeros(1, requires_grad=True).squeeze()

        dense = dense[multi_label]  # (B', K, D)
        valid_m = valid[multi_label]  # (B', K)
        counts_m = counts[multi_label]  # (B',)

        # Float mask for arithmetic: (B', K, 1)
        fmask = valid_m.unsqueeze(-1).float()

        # Per-sample mean: (B', 1, D)
        mean = (dense * fmask).sum(dim=1, keepdim=True) / counts_m.view(-1, 1, 1)

        # Center (zeroing invalid positions)
        centered = (dense - mean) * fmask  # (B', K, D)

        # ── Variance term: per-sample, per-dimension std ──
        # Var = sum((x - mu)^2) / (N - 1) for each sample & dim
        var = (centered.pow(2)).sum(dim=1) / (counts_m.unsqueeze(1) - 1)  # (B', D)
        std = torch.sqrt(var + self.eps)  # (B', D)
        variance_loss = F.relu(self.variance_target - std).mean()

        # ── Covariance term: per-sample off-diagonal covariance ──
        # cov_b = centered_b^T @ centered_b / (N_b - 1)  →  (D, D) per sample
        # Using bmm: (B', D, K) @ (B', K, D) → (B', D, D)
        cov = torch.bmm(centered.transpose(1, 2), centered)  # (B', D, D)
        cov = cov / (counts_m.view(-1, 1, 1) - 1)

        # Zero diagonal (we only penalize off-diagonal correlations)
        diag_mask = torch.eye(D, dtype=torch.bool, device=device).unsqueeze(0)
        cov = cov.masked_fill(diag_mask, 0.0)

        # Mean of squared off-diagonal entries, averaged over samples
        covariance_loss = cov.pow(2).sum(dim=(1, 2)).mean() / D

        return variance_loss + self.covariance_weight * covariance_loss
