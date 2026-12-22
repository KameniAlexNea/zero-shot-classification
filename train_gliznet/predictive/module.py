"""High-level training-only JEPA module composed of predictor, target encoder and loss."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import PredictiveConfig
from .ema import EMATargetEncoder, cosine_momentum
from .masking import PREDICTIVE_KEYS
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


def span_mean_pool(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    spans: torch.Tensor,
) -> torch.Tensor:
    """Mean-pool ``[start, end)`` spans: (B, L, D), (B, L), (B, K, 2) -> (B, K, D)."""
    positions = torch.arange(hidden_states.shape[1], device=hidden_states.device)
    inside = (positions >= spans[..., :1]) & (positions < spans[..., 1:])
    inside = inside & attention_mask.bool().unsqueeze(1)
    weights = inside.to(hidden_states.dtype)
    denom = weights.sum(dim=-1, keepdim=True).clamp(min=1.0)
    return torch.bmm(weights, hidden_states) / denom


def pop_predictive_inputs(inputs: dict) -> dict[str, torch.Tensor] | None:
    """Remove JEPA fields from a batch; ``None`` unless all of them are present."""
    fields = {key: inputs.pop(key, None) for key in PREDICTIVE_KEYS}
    if any(value is None for value in fields.values()):
        return None
    return fields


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
        self.objective = PredictiveObjective(config)
        self.register_buffer("target_center", torch.zeros(hidden_size))
        self.register_buffer("target_center_ready", torch.zeros((), dtype=torch.bool))

    def zero_loss(self, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiable zero that still touches trainable parameters.

        Keeping predictor parameters in the autograd graph when no sample has a
        valid target prevents DDP from treating them as unused parameters.
        """
        zero = (
            reference.new_zeros((), dtype=torch.float32)
            if reference is not None
            else None
        )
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

    def compute(
        self, online_backbone: nn.Module, inputs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Run the branch on the leading ``batch_fraction`` of the batch.

        Running on a slice of every step (rather than every 1/fraction steps)
        keeps the same average cost while spreading the gradient evenly.
        """
        batch_size = inputs["jepa_context_input_ids"].shape[0]
        n = max(1, math.ceil(batch_size * self.config.batch_fraction))
        if n < batch_size:
            inputs = {key: value[:n] for key, value in inputs.items()}
        return self(online_backbone, **inputs)

    def _layer_states(self, outputs, attention_mask: torch.Tensor) -> torch.Tensor:
        k = self.config.target_layers
        if k == 1:
            layers = [outputs.last_hidden_state]
        else:
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None or len(hidden_states) - 1 < k:
                raise ValueError(
                    f"target_layers={k} exceeds the encoder's available layers"
                )
            layers = hidden_states[-k:]
        layers = [layer.float() for layer in layers]
        if self.config.target_layer_norm:
            layers = [F.layer_norm(layer, layer.shape[-1:]) for layer in layers]
        return torch.stack(layers).mean(dim=0)

    @torch.no_grad()
    def _encode_targets(self, valid: torch.Tensor, inputs: dict) -> torch.Tensor:
        """Return (N_valid, D) target latents from the EMA encoder."""
        want_layers = self.config.target_layers > 1
        if self.config.target_mode == "full":
            mask = inputs["jepa_full_attention_mask"]
            outputs = self.target_encoder(
                input_ids=inputs["jepa_full_input_ids"],
                attention_mask=mask,
                output_hidden_states=want_layers,
                return_dict=True,
            )
            states = self._layer_states(outputs, mask)
            return span_mean_pool(states, mask, inputs["jepa_target_spans"])[valid]

        mask = inputs["jepa_target_attention_mask"][valid]
        outputs = self.target_encoder(
            input_ids=inputs["jepa_target_input_ids"][valid],
            attention_mask=mask,
            output_hidden_states=want_layers,
            return_dict=True,
        )
        return masked_mean_pool(self._layer_states(outputs, mask), mask)

    def _center(self, targets: torch.Tensor) -> torch.Tensor:
        momentum = self.config.target_center_momentum
        if momentum <= 0.0:
            return targets
        batch_mean = targets.detach().mean(dim=0)
        if self.training:
            with torch.no_grad():
                if not bool(self.target_center_ready):
                    self.target_center.copy_(batch_mean)
                    self.target_center_ready.fill_(True)
                else:
                    self.target_center.mul_(momentum).add_(
                        batch_mean, alpha=1.0 - momentum
                    )
        return targets - self.target_center.to(targets.dtype)

    def forward(
        self,
        online_backbone: nn.Module,
        jepa_context_input_ids: torch.Tensor,
        jepa_context_attention_mask: torch.Tensor,
        jepa_target_positions: torch.Tensor,
        jepa_target_mask: torch.Tensor,
        jepa_full_input_ids: torch.Tensor | None = None,
        jepa_full_attention_mask: torch.Tensor | None = None,
        jepa_target_spans: torch.Tensor | None = None,
        jepa_target_input_ids: torch.Tensor | None = None,
        jepa_target_attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        valid = jepa_target_mask.bool()
        if not valid.any() or not jepa_context_attention_mask.bool().any():
            zero = self.zero_loss(jepa_context_input_ids)
            return {
                "predictive": zero,
                "variance": zero,
                "covariance": zero,
                "total": zero,
                "metrics": {},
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
        )[valid].float()

        target_inputs = {
            "jepa_full_input_ids": jepa_full_input_ids,
            "jepa_full_attention_mask": jepa_full_attention_mask,
            "jepa_target_spans": jepa_target_spans,
            "jepa_target_input_ids": jepa_target_input_ids,
            "jepa_target_attention_mask": jepa_target_attention_mask,
        }
        targets = self._encode_targets(valid, target_inputs)
        targets = self._center(targets.float())

        result = self.objective(predicted, targets)
        with torch.no_grad():
            cos = F.cosine_similarity(predicted, targets, dim=-1).mean()
            target_std = (
                targets.std(dim=0, unbiased=False).mean()
                if targets.shape[0] > 1
                else targets.new_zeros(())
            )
        result["metrics"] = {
            "cos": cos,
            "target_std": target_std,
            "num_targets": valid.sum().float(),
        }
        return result
