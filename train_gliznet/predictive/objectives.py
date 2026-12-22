"""JEPA latent prediction loss."""

import torch


def latent_prediction_loss(
    predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """L1 distance between predicted and target token latents (V-JEPA 2.1, Eq. 1).

    Averaged over feature dimensions and valid target tokens.

    Args:
        predicted: (..., D) predictions.
        target: (..., D) stop-gradient targets.
        mask: (...) valid target tokens.
    """
    mask = mask.bool()
    if not mask.any():
        return (predicted * 0.0).sum()
    error = (predicted.float() - target.detach().float()).abs().mean(dim=-1)
    return error[mask].mean()
