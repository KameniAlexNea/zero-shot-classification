from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class GliZNetOutput(ModelOutput):
    """Output class for GliZNet model.

    Args:
        logits: Classification logits, shape (N, 1) — one score per label span
        batch_indices: Batch index for each label span (N,)
        label_ids: Label ID for each label span (N,)
        label_embeddings: Projected label embeddings (N, D)
        text_embeddings: Label-specific attended text representations (N, D).
                         One row per label span; NOT the CLS token.
        hidden_states: Backbone hidden states (B, L, D), returned only when
                       ``return_stats=True`` (used by training auxiliary losses).
    """

    logits: torch.Tensor | None = None
    batch_indices: torch.Tensor | None = None
    label_ids: torch.Tensor | None = None
    label_embeddings: torch.Tensor | None = None
    text_embeddings: torch.Tensor | None = (
        None  # label-specific attended text (one row per label span)
    )
    hidden_states: torch.Tensor | None = None
