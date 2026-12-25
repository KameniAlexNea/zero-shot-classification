"""Training-only JEPA module: EMA target encoder, predictor and loss."""

import os

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

from .config import PredictiveConfig
from .ema import EMATargetEncoder
from .masking import PREDICTIVE_KEYS
from .objectives import latent_prediction_loss
from .predictor import TargetLatentPredictor


def infer_hidden_size(backbone: nn.Module) -> int:
    config = getattr(backbone, "config", None)
    hidden_size = getattr(config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError(
            "Cannot infer hidden size: backbone.config.hidden_size is missing"
        )
    return int(hidden_size)


def pop_predictive_inputs(inputs: dict) -> dict[str, torch.Tensor] | None:
    """Remove JEPA fields from a batch; ``None`` unless all of them are present."""
    fields = {key: inputs.pop(key, None) for key in PREDICTIVE_KEYS}
    if any(value is None for value in fields.values()):
        return None
    return fields


class PredictiveModule(nn.Module):
    """Self-supervised I-JEPA branch attached during training only.

    The context encoder (the online GliZNet backbone) sees only the visible
    tokens; the EMA target encoder sees the full text and its layer-normed
    per-token outputs are the targets; the predictor regresses them for every
    target block. The predictor is trained; the target encoder is frozen and
    updated by EMA after each optimizer step.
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
            online_backbone, momentum=config.target_momentum
        )
        self.predictor = TargetLatentPredictor(config)

    def load_checkpoint(self, checkpoint_dir: str) -> bool:
        """Restore the predictor and EMA encoder from a training checkpoint.

        Returns ``False`` when there is nothing to restore: a hub model, or an
        exported model, which carries no JEPA weights.
        """
        path = os.path.join(checkpoint_dir, "model.safetensors")
        if not os.path.isfile(path):
            return False
        prefix = "predictive."
        with safe_open(path, framework="pt") as weights:
            names = weights.keys()
            state = {
                name.removeprefix(prefix): weights.get_tensor(name)
                for name in names
                if name.startswith(prefix)
            }
        if not state:
            return False
        self.load_state_dict(state)
        return True

    def zero_loss(self, reference: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiable zero that still touches trainable parameters.

        Keeping predictor parameters in the autograd graph when no sample has a
        target block prevents DDP from treating them as unused parameters.
        """
        zero = (
            reference.new_zeros((), dtype=torch.float32)
            if reference is not None
            else torch.zeros(())
        )
        for param in self.parameters():
            if param.requires_grad:
                zero = zero + param.sum() * 0.0
        return zero

    def update_target_encoder(self, online_backbone: nn.Module) -> float:
        """EMA step of the target encoder towards the online backbone."""
        return self.target_encoder.update(online_backbone)

    @torch.no_grad()
    def _encode_targets(
        self, full_input_ids: torch.Tensor, full_attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """(B, L, D) layer-normed EMA encoder outputs of the full text."""
        hidden = self.target_encoder(
            input_ids=full_input_ids,
            attention_mask=full_attention_mask,
            return_dict=True,
        ).last_hidden_state.float()
        return F.layer_norm(hidden, hidden.shape[-1:])

    def forward(
        self,
        online_backbone: nn.Module,
        jepa_context_input_ids: torch.Tensor,
        jepa_context_attention_mask: torch.Tensor,
        jepa_context_positions: torch.Tensor,
        jepa_full_input_ids: torch.Tensor,
        jepa_full_attention_mask: torch.Tensor,
        jepa_target_positions: torch.Tensor,
        jepa_target_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        target_mask = jepa_target_mask.bool()  # (B, M, Lb)
        block_valid = target_mask.any(dim=-1)  # (B, M)
        if not block_valid.any():
            zero = self.zero_loss(jepa_context_input_ids)
            return {"predictive": zero, "total": zero, "metrics": {}}

        context = online_backbone(
            input_ids=jepa_context_input_ids,
            attention_mask=jepa_context_attention_mask,
            return_dict=True,
        ).last_hidden_state  # (B, Lc, D)

        # One predictor row per valid (sample, block): context + that block.
        sample_idx, block_idx = block_valid.nonzero(as_tuple=True)
        predicted = self.predictor(
            context[sample_idx],
            jepa_context_attention_mask[sample_idx],
            jepa_context_positions[sample_idx],
            jepa_target_positions[sample_idx, block_idx],
            target_mask[sample_idx, block_idx],
        )  # (N, Lb, D)

        targets = self._encode_targets(jepa_full_input_ids, jepa_full_attention_mask)
        positions = jepa_target_positions[sample_idx, block_idx]  # (N, Lb)
        targets = targets[sample_idx.unsqueeze(-1), positions]  # (N, Lb, D)
        mask = target_mask[sample_idx, block_idx]

        loss = latent_prediction_loss(predicted, targets, mask)
        with torch.no_grad():
            pred_valid, target_valid = predicted[mask].float(), targets[mask]
            metrics = {
                "cos": F.cosine_similarity(pred_valid, target_valid, dim=-1).mean(),
                "target_std": target_valid.std(dim=0, unbiased=False).mean(),
                "num_targets": mask.sum().float(),
            }
        return {
            "predictive": loss,
            "total": self.config.loss_weight * loss,
            "metrics": metrics,
        }
