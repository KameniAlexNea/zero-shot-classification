"""
Efficient DataLoader implementation for GliZNet training.

This module provides PyTorch DataLoader-based data loading for improved efficiency
compared to the original HuggingFace datasets approach.
"""

import os
import random
from collections.abc import Callable, Sequence

import datasets
import torch
from torch.nn.utils.rnn import pad_sequence

from gliznet.tokenizer import GliZNETTokenizer

from .augmentation import AugmentationPipeline, LabelAugmentationPipeline, LabelLimit
from .training_config import LabelName

TextFeatureBuilder = Callable[[list[str]], dict[str, torch.Tensor]]
"""Maps a batch of (augmented) texts to extra batched fields, e.g. JEPA inputs."""

FieldCollator = Callable[[list[dict] | dict], dict[str, torch.Tensor]]
"""Collates extra fields from per-sample dicts or an already-batched dict;
returns ``{}`` when its fields are absent."""


def load_dataset(
    path: str,
    name: str | None = None,
    split: str = "train",
    text_column: str = "text",
    positive_column: str = "labels",
    negative_column: str = "not_labels",
    shuffle_labels: bool = True,
    min_label_length: int = 2,
):
    """Load and preprocess a HuggingFace dataset for GliZNet training.

    The dataset must have columns for text, positive labels, and negative labels.
    The function normalises it into the GliZNet format:
        ``text``, ``ltext`` (list of label strings), ``lint`` (list of 0/1 ints).

    Args:
        path: HuggingFace dataset path (e.g., 'user/dataset-name')
        name: Dataset configuration name (optional)
        split: Dataset split to load ('train', 'validation', 'test')
        text_column: Column name containing text samples
        positive_column: Column name containing positive labels
        negative_column: Column name containing negative labels
        shuffle_labels: Whether to shuffle labels within each sample
        min_label_length: Minimum character length for valid labels

    Returns:
        HuggingFace Dataset with columns: 'text', LabelName.ltext, LabelName.lint
    """

    def mapper(x: dict[str, list[str]]):
        pos = [
            i.strip() for i in x[positive_column] if len(i.strip()) > min_label_length
        ]
        neg = [
            i.strip() for i in x[negative_column] if len(i.strip()) > min_label_length
        ]
        labels = pos + neg
        labels_int = [1] * len(pos) + [0] * len(neg)

        if shuffle_labels and labels:
            combined = list(zip(labels, labels_int))
            random.shuffle(combined)
            labels, labels_int = zip(*combined)
            labels = list(labels)
            labels_int = list(labels_int)

        return {
            "text": x[text_column],
            LabelName.ltext: labels,
            LabelName.lint: labels_int,
        }

    ds = datasets.load_dataset(path, name)[split]
    ds = ds.map(mapper)
    ds = ds.filter(lambda x: len(x[LabelName.ltext]) > 0)

    return ds.select_columns(["text", LabelName.ltext, LabelName.lint])


def _corrupt_label_tokens(
    input_ids: torch.Tensor,
    lmask: torch.Tensor,
    labels: torch.Tensor,
    mask_token_id: int,
    corruption_rate: float,
    vocab_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Corrupt label tokens and return clean reconstruction targets.

    Corruption follows the paper's 80/10/10 scheme: 80% ``[MASK]``, 10% random
    token, 10% unchanged. Every label-token position is a reconstruction target;
    ``reconstruction_targets`` stores the clean token ids, and
    ``reconstruction_mask`` marks those positions. Labels containing at least
    one corrupted token are set to -100 so the main classification loss ignores
    their corrupted representations.
    """
    input_ids = input_ids.clone()
    reconstruction_mask = lmask > 0
    reconstruction_targets = torch.full_like(input_ids, -100)
    reconstruction_targets[reconstruction_mask] = input_ids[reconstruction_mask]

    label_positions = torch.nonzero(reconstruction_mask, as_tuple=True)[0]
    if label_positions.numel() == 0 or corruption_rate <= 0.0:
        return input_ids, labels, reconstruction_targets, reconstruction_mask

    corrupt = torch.rand(label_positions.numel(), generator=generator) < corruption_rate
    corrupt_positions = label_positions[corrupt]
    if corrupt_positions.numel() == 0:
        return input_ids, labels, reconstruction_targets, reconstruction_mask

    draw = torch.rand(corrupt_positions.numel(), generator=generator)
    mask_sel = draw < 0.8
    random_sel = (draw >= 0.8) & (draw < 0.9)
    input_ids[corrupt_positions[mask_sel]] = mask_token_id
    if random_sel.any():
        random_ids = torch.randint(
            0,
            vocab_size,
            (int(random_sel.sum()),),
            generator=generator,
        )
        input_ids[corrupt_positions[random_sel]] = random_ids

    corrupted_labels = torch.unique(lmask[corrupt_positions])
    labels[corrupted_labels - 1] = -100.0
    return input_ids, labels, reconstruction_targets, reconstruction_mask


def add_tokenized_function(
    hf_dataset: datasets.Dataset,
    tokenizer: GliZNETTokenizer,
    text_column: str = "text",
    labels_text_column: str = LabelName.ltext,
    labels_int_column: str = LabelName.lint,
    max_labels=50,
    shuffle_labels: bool = True,
    as_transform: bool = True,
    augmentation_pipeline: AugmentationPipeline | None = None,
    label_augmentation_pipeline: LabelAugmentationPipeline | None = None,
    mask_token_id: int | None = None,
    reconstruction_corruption_rate: float = 0.0,
    vocab_size: int | None = None,
    text_feature_builders: Sequence[TextFeatureBuilder] = (),
) -> datasets.Dataset:
    """Tokenize the HuggingFace dataset using the GliZNETTokenizer.

    Args:
        hf_dataset: Input HuggingFace dataset
        tokenizer: GliZNETTokenizer instance
        text_column: Column name containing text
        labels_text_column: Column name containing label texts
        labels_int_column: Column name containing label integers (0/1)
        max_labels: Maximum number of labels to keep per sample
        shuffle_labels: Whether to shuffle labels (positives are always preserved)
        as_transform: If True, apply as lazy transform; if False, map eagerly
        augmentation_pipeline: Optional AugmentationPipeline to apply to text (training only)
        label_augmentation_pipeline: Optional LabelAugmentationPipeline to apply to labels
        text_feature_builders: Callables receiving the batch's augmented texts
            and returning extra batched fields (e.g. ``PredictiveTextTransform``).
            They see exactly the text the classifier sees.

    Returns:
        Tokenized dataset
    """
    if text_feature_builders and not as_transform:
        raise ValueError(
            "text_feature_builders require as_transform=True: their fields may "
            "have variable shapes and must be rebuilt for each augmented text."
        )

    # Default label augmentation: just LabelLimit (same behavior as before)
    if label_augmentation_pipeline is None:
        label_augmentation_pipeline = LabelAugmentationPipeline(
            [LabelLimit(max_labels=max_labels, shuffle_labels=shuffle_labels)]
        )

    def tokenize_function(examples):
        # Handle batched input format
        texts = examples[text_column]
        raw_texts_batch = examples[labels_text_column]
        raw_ints_batch = examples[labels_int_column]

        # Prepare (text, labels) tuples for tokenizer
        tokenizer_inputs = []
        labels_batch = []
        augmented_texts = []

        for text, raw_texts, raw_ints in zip(texts, raw_texts_batch, raw_ints_batch):
            # Apply text augmentation pipeline if provided
            if augmentation_pipeline is not None:
                text = augmentation_pipeline(text)

            # Apply label augmentation pipeline
            label_texts, label_ints = label_augmentation_pipeline(raw_texts, raw_ints)

            tokenizer_inputs.append((text, label_texts))
            labels_batch.append(torch.tensor(label_ints, dtype=torch.float32))
            augmented_texts.append(text)

        # Tokenize all examples in batch
        tokenized: dict[str, torch.Tensor] = tokenizer(
            tokenizer_inputs, return_tensors="pt"
        )

        # Determine how many labels actually fit by checking lmask
        # lmask contains label IDs (1, 2, 3, ...) for each label's tokens
        truncated_labels = []

        for lmask_row, label_tensor in zip(tokenized["lmask"], labels_batch):
            num_fitted = int(lmask_row.max().item()) if lmask_row.any() else 0
            truncated_labels.append(label_tensor[:num_fitted])

        reconstruction_targets = None
        reconstruction_mask = None
        if mask_token_id is not None and reconstruction_corruption_rate > 0.0:
            input_ids = tokenized["input_ids"].clone()
            targets_list = []
            masks_list = []
            for i in range(input_ids.shape[0]):
                (
                    input_ids[i],
                    truncated_labels[i],
                    targets_i,
                    mask_i,
                ) = _corrupt_label_tokens(
                    input_ids[i],
                    tokenized["lmask"][i],
                    truncated_labels[i],
                    mask_token_id,
                    reconstruction_corruption_rate,
                    vocab_size or len(tokenizer.tokenizer),
                )
                targets_list.append(targets_i)
                masks_list.append(mask_i)
            tokenized["input_ids"] = input_ids
            reconstruction_targets = torch.stack(targets_list)
            reconstruction_mask = torch.stack(masks_list)

        result = {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
            "lmask": tokenized["lmask"],
            "labels": truncated_labels,
        }
        if reconstruction_targets is not None:
            result["reconstruction_targets"] = reconstruction_targets
            result["reconstruction_mask"] = reconstruction_mask
        for build in text_feature_builders:
            result.update(build(augmented_texts))
        return result

    if as_transform:
        return hf_dataset.with_transform(tokenize_function)

    return hf_dataset.map(
        tokenize_function,
        batched=True,
        batch_size=10_000,
        remove_columns=hf_dataset.column_names,
        desc="Tokenizing dataset",
        num_proc=os.cpu_count(),
    )


def _collate_core(
    batch: list[dict[str, torch.Tensor]] | dict,
) -> dict[str, torch.Tensor]:
    """Collate the classification (and reconstruction) fields.

    Args:
        batch: List of tokenized samples, or an already-batched dict

    Returns:
        Batched tensors with proper padding
    """
    # Handle single dict (from with_transform)
    if isinstance(batch, dict):
        result = {
            "input_ids": (
                batch["input_ids"]
                if isinstance(batch["input_ids"], torch.Tensor)
                else torch.tensor(batch["input_ids"])
            ),
            "attention_mask": (
                batch["attention_mask"]
                if isinstance(batch["attention_mask"], torch.Tensor)
                else torch.tensor(batch["attention_mask"])
            ),
            "lmask": (
                batch["lmask"]
                if isinstance(batch["lmask"], torch.Tensor)
                else torch.tensor(batch["lmask"])
            ),
            "labels": (
                batch["labels"]
                if isinstance(batch["labels"], torch.Tensor)
                else torch.tensor(batch["labels"])
            ),
        }
        if "reconstruction_targets" in batch:
            result["reconstruction_targets"] = torch.as_tensor(
                batch["reconstruction_targets"]
            )
            result["reconstruction_mask"] = torch.as_tensor(
                batch["reconstruction_mask"]
            ).bool()
        return result

    # Dynamic padding: pad input_ids / attention_mask / lmask to the longest
    # sequence in the batch. This avoids wasting compute on padding tokens.
    input_ids = pad_sequence(
        [item["input_ids"] for item in batch], batch_first=True, padding_value=0
    )
    attention_mask = pad_sequence(
        [item["attention_mask"] for item in batch], batch_first=True, padding_value=0
    )
    lmask = pad_sequence(
        [item["lmask"] for item in batch], batch_first=True, padding_value=0
    )

    # Pad labels (variable length per sample) here at collation time
    labels = pad_sequence(
        [item["labels"] for item in batch], batch_first=True, padding_value=-100
    )

    reconstruction_targets = None
    reconstruction_mask = None
    if batch and "reconstruction_targets" in batch[0]:
        reconstruction_targets = pad_sequence(
            [item["reconstruction_targets"] for item in batch],
            batch_first=True,
            padding_value=-100,
        )
        reconstruction_mask = pad_sequence(
            [item["reconstruction_mask"].to(torch.long) for item in batch],
            batch_first=True,
            padding_value=0,
        ).bool()

    result = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lmask": lmask,
        "labels": labels,
    }
    if reconstruction_targets is not None:
        result["reconstruction_targets"] = reconstruction_targets
        result["reconstruction_mask"] = reconstruction_mask
    return result


class GliZNetCollator:
    """Batch collator: core GliZNet fields plus optional extra field collators.

    A class (not a closure) so DataLoader workers can pickle it.

    Example:
        ``GliZNetCollator([collate_predictive_fields])`` adds JEPA inputs.
    """

    def __init__(self, field_collators: Sequence[FieldCollator] = ()):
        self.field_collators = tuple(field_collators)

    def __call__(self, batch) -> dict[str, torch.Tensor]:
        result = _collate_core(batch)
        for collate in self.field_collators:
            result.update(collate(batch))
        return result


collate_fn = GliZNetCollator()
"""Default collator without extra fields (backward compatible)."""
