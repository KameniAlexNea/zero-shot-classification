"""Collation and dataset transforms for predictive JEPA examples."""

import torch

from .config import PredictiveConfig
from .masking import PREDICTIVE_KEYS, build_predictive_example

__all__ = [
    "PREDICTIVE_KEYS",
    "add_predictive_tokenization",
    "collate_predictive",
    "collate_predictive_single",
    "has_predictive_fields",
]


def _as_tensor(value, *, dtype=None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor


def collate_predictive(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Pad predictive examples into a batch with a leading batch dimension."""
    if not samples:
        raise ValueError("collate_predictive requires at least one sample")

    contexts = [
        _as_tensor(sample["jepa_context_input_ids"], dtype=torch.long)
        for sample in samples
    ]
    context_masks = [
        _as_tensor(sample["jepa_context_attention_mask"], dtype=torch.long)
        for sample in samples
    ]
    targets = [
        _as_tensor(sample["jepa_target_input_ids"], dtype=torch.long)
        for sample in samples
    ]
    target_masks = [
        _as_tensor(sample["jepa_target_attention_mask"], dtype=torch.long)
        for sample in samples
    ]
    positions = [
        _as_tensor(sample["jepa_target_positions"], dtype=torch.long)
        for sample in samples
    ]
    valid_masks = [
        _as_tensor(sample["jepa_target_mask"], dtype=torch.bool) for sample in samples
    ]

    batch_size = len(samples)
    max_context = max(context.shape[0] for context in contexts)
    max_targets = max(target.shape[0] for target in targets)
    max_target_len = max(target.shape[1] for target in targets)

    context_ids = torch.zeros((batch_size, max_context), dtype=torch.long)
    context_attention = torch.zeros((batch_size, max_context), dtype=torch.long)
    target_ids = torch.zeros(
        (batch_size, max_targets, max_target_len), dtype=torch.long
    )
    target_attention = torch.zeros(
        (batch_size, max_targets, max_target_len), dtype=torch.long
    )
    target_positions = torch.zeros((batch_size, max_targets), dtype=torch.long)
    target_valid = torch.zeros((batch_size, max_targets), dtype=torch.bool)

    for idx in range(batch_size):
        lc = contexts[idx].shape[0]
        if lc:
            context_ids[idx, :lc] = contexts[idx]
            context_attention[idx, :lc] = context_masks[idx]
        k = targets[idx].shape[0]
        if k:
            lt = targets[idx].shape[1]
            if lt:
                target_ids[idx, :k, :lt] = targets[idx]
                target_attention[idx, :k, :lt] = target_masks[idx]
            target_positions[idx, :k] = positions[idx]
            target_valid[idx, :k] = valid_masks[idx]

    return {
        "jepa_context_input_ids": context_ids,
        "jepa_context_attention_mask": context_attention,
        "jepa_target_input_ids": target_ids,
        "jepa_target_attention_mask": target_attention,
        "jepa_target_positions": target_positions,
        "jepa_target_mask": target_valid,
    }


def add_predictive_tokenization(
    hf_dataset,
    tokenizer,
    config: PredictiveConfig,
    text_column: str = "text",
    as_transform: bool = True,
):
    """Attach predictive context/target fields to a text-only dataset.

    Useful for two-stage predictive pretraining on unlabeled corpora. The
    output batch tensors have a leading batch dimension, matching the existing
    ``add_tokenized_function`` convention.
    """
    if not as_transform:
        raise ValueError(
            "add_predictive_tokenization requires as_transform=True because "
            "predictive target fields have variable shapes across samples."
        )

    def transform(examples):
        texts = examples[text_column]
        samples = [build_predictive_example(text, tokenizer, config) for text in texts]
        return collate_predictive(samples)

    return hf_dataset.with_transform(transform)


def has_predictive_fields(sample: dict) -> bool:
    return "jepa_context_input_ids" in sample


def collate_predictive_single(sample: dict) -> dict[str, torch.Tensor]:
    """Convert one already-canonicalized predictive sample to tensors."""
    result = {}
    for key in PREDICTIVE_KEYS:
        if key not in sample:
            continue
        dtype = torch.bool if key == "jepa_target_mask" else torch.long
        result[key] = _as_tensor(sample[key], dtype=dtype)
    return result
