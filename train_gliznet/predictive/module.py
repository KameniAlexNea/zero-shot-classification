"""High-level training-only JEPA module composed of predictor, target encoder and loss."""

import torch
from torch import nn

from .config import PredictiveConfig
from .ema import EMATargetEncoder, cosine_momentum
from .objectives import PredictiveObjective
from .predictor import TargetLatentPredictor


def infer_hidden_size(backbone: nn.Module) -> int:
    config = getattr(backbone, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(
            "Cannot infer hidden size: backbone.config.hidden_size is missing"
        )
    return int(hidden_size)


def masked_mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    mask = attention_mask.bool().unsqueeze(-1).to(hidden_states.dtype)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return (hidden_states * mask).sum(dim=1) / denom


class PredictiveModule(nn.Module):
    """Self-supervised latent prediction branch attached during training only.

    The module owns an EMA copy of the online backbone, a small target-latent
    predictor, and the predictive/VICReg objective. It is attached to the
    GliZNet model as a training-only submodule, so its trainable predictor
    parameters are optimized while target-encoder parameters stay frozen.
    """

    def __init__(self, online_backbone: nn.Module, config: PredictiveConfig):
        super().__init__()
        hidden_size = infer_hidden_size(online_backbone)
        if hidden_size != config.hidden_size:
            raise ValueError(
                f"Backbone hidden size {hidden_size} does not match "
                f"predictive config hidden_size {config.hidden_size}"
            )
        self.config = config
        self.target_encoder = EMATargetEncoder(
            online_backbone, momentum=config.target_momentum_start
        )
        self.predictor = TargetLatentPredictor(config)
        projection_dim = config.projection_dim or config.hidden_size
        if projection_dim != hidden_size:
            self.target_projection = nn.Linear(hidden_size, projection_dim)
        else:
            self.target_projection = nn.Identity()
        self.objective = PredictiveObjective(config)

    def zero_loss(self, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiable zero that still touches trainable parameters.

        Keeping predictor parameters in the autograd graph on skipped steps
        prevents DDP from treating them as unused parameters.
        """
        zero = reference.new_zeros(()) if reference is not None else None
        for param in self.parameters():
            if not param.requires_grad:
                continue
            term = param.sum() * 0.0
            zero = term if zero is None else zero + term
        if zero is None:
            zero = torch.zeros(())
        return zero

    def update_target_encoder(
        self,
        online_backbone: nn.Module,
        step: int | None = None,
        total_steps: int | None = None,
        momentum: float | None = None,
    ) -> float:
        if momentum is None:
            momentum = cosine_momentum(
                step or 0,
                total_steps,
                start=self.config.target_momentum_start,
                end=self.config.target_momentum_end,
            )
        return self.target_encoder.update(online_backbone, momentum=momentum)

    def _encode_targets(
        self,
        target_input_ids: torch.Tensor,
        target_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.target_encoder(
            input_ids=target_input_ids,
            attention_mask=target_attention_mask,
            return_dict=True,
        )
        hidden_states = outputs.last_hidden_state
        return masked_mean_pool(hidden_states, target_attention_mask)

    def forward(
        self,
        online_backbone: nn.Module,
        jepa_context_input_ids: torch.Tensor,
        jepa_context_attention_mask: torch.Tensor,
        jepa_target_input_ids: torch.Tensor,
        jepa_target_attention_mask: torch.Tensor,
        jepa_target_positions: torch.Tensor,
        jepa_target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        valid = jepa_target_mask.bool()
        if not valid.any() or not jepa_context_attention_mask.bool().any():
            zero = self.zero_loss(jepa_context_input_ids)
            return {
                "predictive": zero,
                "variance": zero,
                "covariance": zero,
                "total": zero,
            }

        context_outputs = online_backbone(
            input_ids=jepa_context_input_ids,
            attention_mask=jepa_context_attention_mask,
            return_dict=True,
        )
        predicted = self.predictor(
            context_outputs.last_hidden_state,
            jepa_context_attention_mask,
            jepa_target_positions,
        )

        flat_target_ids = jepa_target_input_ids[valid]
        flat_target_mask = jepa_target_attention_mask[valid]
        target_embeddings = self._encode_targets(flat_target_ids, flat_target_mask)
        target_embeddings = self.target_projection(target_embeddings)
        predicted_valid = predicted[valid]
        return self.objective(predicted_valid, target_embeddings)
