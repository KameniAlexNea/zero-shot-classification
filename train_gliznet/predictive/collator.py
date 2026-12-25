"""Collation and dataset transforms for predictive JEPA examples."""

import torch
from datasets import Dataset

from .config import PredictiveConfig
from .masking import PREDICTIVE_KEYS, build_predictive_example

__all__ = [
    "PREDICTIVE_KEYS",
    "PredictiveTextTransform",
    "add_predictive_tokenization",
    "collate_predictive",
    "collate_predictive_fields",
    "collate_predictive_single",
    "has_predictive_fields",
]


def _as_tensor(value, *, dtype=None) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor


def _dtype_for(key: str) -> torch.dtype:
    return torch.bool if key == "jepa_target_mask" else torch.long


def _pad_stack(tensors: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """Zero-pad tensors of equal rank to the per-dimension max and stack them."""
    shape = [max(t.shape[d] for t in tensors) for d in range(tensors[0].dim())]
    out = torch.zeros((len(tensors), *shape), dtype=dtype)
    for idx, tensor in enumerate(tensors):
        out[(idx, *(slice(0, size) for size in tensor.shape))] = tensor
    return out


def collate_predictive(
    samples: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """Pad predictive examples into a batch with a leading batch dimension.

    Sequence fields are padded along their length; per-target fields along the
    target dimension (and span length). Padded targets have
    ``jepa_target_mask == False``.
    """
    if not samples:
        raise ValueError("collate_predictive requires at least one sample")
    return {
        key: _pad_stack(
            [_as_tensor(sample[key], dtype=_dtype_for(key)) for sample in samples],
            _dtype_for(key),
        )
        for key in PREDICTIVE_KEYS
    }


class PredictiveTextTransform:
    """Text feature builder: batch of texts -> batched JEPA fields.

    Plugged into ``add_tokenized_function(text_feature_builders=[...])`` so it
    sees the same augmented texts as the classifier, without the data pipeline
    knowing about JEPA. A class (not a closure) so DataLoader workers can
    pickle it under any start method.
    """

    def __init__(self, tokenizer, config: PredictiveConfig):
        self.tokenizer = tokenizer
        self.config = config

    def __call__(self, texts: list[str]) -> dict[str, torch.Tensor]:
        return collate_predictive(
            [
                build_predictive_example(text, self.tokenizer, self.config)
                for text in texts
            ]
        )


def collate_predictive_fields(batch) -> dict[str, torch.Tensor]:
    """Field collator for ``GliZNetCollator``: JEPA fields or ``{}`` if absent.

    Accepts either a list of per-sample dicts or an already-batched dict
    (the ``with_transform`` fast path).
    """
    if isinstance(batch, dict):
        return collate_predictive_single(batch) if has_predictive_fields(batch) else {}
    if batch and all(has_predictive_fields(item) for item in batch):
        return collate_predictive(batch)
    return {}


def add_predictive_tokenization(
    hf_dataset: Dataset,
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

    build = PredictiveTextTransform(tokenizer, config)
    return hf_dataset.with_transform(lambda examples: build(examples[text_column]))


def has_predictive_fields(sample: dict) -> bool:
    return "jepa_context_input_ids" in sample


def collate_predictive_single(sample: dict) -> dict[str, torch.Tensor]:
    """Convert one already-canonicalized predictive sample to tensors."""
    result = {}
    for key in PREDICTIVE_KEYS:
        if key not in sample:
            continue
        result[key] = _as_tensor(sample[key], dtype=_dtype_for(key))
    return result
