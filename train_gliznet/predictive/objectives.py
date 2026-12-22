"""Latent prediction and VICReg regularization objectives for GliZNet-JEPA."""

import torch
import torch.nn.functional as F
from torch import nn

from .config import PredictiveConfig


class LatentPredictionLoss(nn.Module):
    """Distance between predicted and stop-gradient target representations."""

    def __init__(self, config: PredictiveConfig):
        super().__init__()
        self.loss_type = config.loss_type

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        target = target.detach().to(predicted.dtype)
        if target_mask is not None:
            valid = target_mask.bool()
            if not valid.any():
                return (predicted * 0.0).sum()
            predicted = predicted[valid]
            target = target[valid]
        elif predicted.numel() == 0:
            return (predicted * 0.0).sum()

        predicted_norm = F.normalize(predicted, p=2, dim=-1)
        target_norm = F.normalize(target, p=2, dim=-1)
        if self.loss_type == "cosine":
            return (1.0 - (predicted_norm * target_norm).sum(dim=-1)).mean()
        return F.smooth_l1_loss(predicted_norm, target_norm, reduction="mean")


class VICRegRegularizer(nn.Module):
    """Variance and covariance regularization on predicted embeddings.

    Embeddings are L2-normalised and scaled by ``sqrt(D)`` first. The
    prediction loss is cosine (scale-free), so on raw outputs the predictor
    could satisfy the variance hinge just by growing its output norm. After
    normalisation only the *direction* spread counts, and ``gamma = 1`` means
    "as spread as isotropic random vectors" (per-dimension std ~ 1).
    """

    def __init__(self, config: PredictiveConfig):
        super().__init__()
        self.gamma = config.variance_gamma

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if embeddings.dim() == 3:
            if mask is not None:
                embeddings = embeddings[mask.bool()]
            else:
                embeddings = embeddings.reshape(-1, embeddings.shape[-1])

        if embeddings.shape[0] < 2 or embeddings.shape[-1] == 0:
            zero = (embeddings * 0.0).sum()
            return {"variance": zero, "covariance": zero}

        embeddings = F.normalize(embeddings, p=2, dim=-1) * embeddings.shape[-1] ** 0.5
        std = embeddings.std(dim=0, unbiased=False)
        variance = F.relu(self.gamma - std).pow(2).mean()

        centered = embeddings - embeddings.mean(dim=0)
        denom = max(embeddings.shape[0] - 1, 1)
        covariance_matrix = centered.T @ centered / denom
        off_diagonal = covariance_matrix.pow(2)
        off_diagonal = off_diagonal - torch.diag(off_diagonal.diagonal())
        covariance = off_diagonal.sum() / embeddings.shape[-1]
        return {"variance": variance, "covariance": covariance}


class PredictiveObjective(nn.Module):
    """Weighted sum of the latent prediction and VICReg terms."""

    def __init__(self, config: PredictiveConfig):
        super().__init__()
        self.config = config
        self.prediction_loss = LatentPredictionLoss(config)
        self.vicreg = VICRegRegularizer(config)

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        target_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prediction = self.prediction_loss(predicted, target, target_mask)
        regularizer = self.vicreg(predicted, target_mask)
        variance = regularizer["variance"]
        covariance = regularizer["covariance"]
        total = (
            self.config.loss_weight * prediction
            + self.config.variance_weight * variance
            + self.config.covariance_weight * covariance
        )
        return {
            "predictive": prediction,
            "variance": variance,
            "covariance": covariance,
            "total": total,
        }
