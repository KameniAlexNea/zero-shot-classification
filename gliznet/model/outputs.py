from dataclasses import dataclass

import torch
from transformers.modeling_outputs import ModelOutput


@dataclass
class GliZNetOutput(ModelOutput):
    """Output class for GliZNet model.

    Args:
        loss: Training loss (optional)
        logits: Classification logits, shape (N, 1) — one score per label span
        batch_indices: Batch index for each label span (N,)
        label_ids: Label ID for each label span (N,)
        label_embeddings: Projected label embeddings (N, D)
        text_embeddings: Label-specific attended text representations (N, D).
                         One row per label span; NOT the CLS token.
    """

    loss: torch.FloatTensor | None = None
    logits: torch.Tensor | None = None
    batch_indices: torch.Tensor | None = None
    label_ids: torch.Tensor | None = None
    label_embeddings: torch.Tensor | None = None
    text_embeddings: torch.Tensor | None = (
        None  # label-specific attended text (one row per label span)
    )
