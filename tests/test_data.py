"""Pytest tests for gliznet data module (tokenized dataset + collate_fn)."""

import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader

from gliznet.tokenizer import GliZNETTokenizer
from train_gliznet import LabelName
from train_gliznet.data import add_tokenized_function, collate_fn


@pytest.fixture(scope="module")
def dataset():
    hf_data = Dataset.from_dict(
        {
            "text": ["hello", "worlds"],
            LabelName.ltext: [["a"], ["b", "c"]],
            LabelName.lint: [[1], [0, 1]],
        }
    )
    tokenizer = GliZNETTokenizer.from_pretrained(
        "bert-base-uncased", model_max_length=512
    )
    return add_tokenized_function(
        hf_dataset=hf_data,
        tokenizer=tokenizer,
        shuffle_labels=False,
    )


def test_len(dataset):
    assert len(dataset) == 2


def test_getitem_shapes(dataset):
    item = dataset[0]
    item2 = dataset[1]
    assert "input_ids" in item
    assert len(item) == 4  # input_ids, attention_mask, lmask, labels
    # Dynamic padding: shape depends on actual content, not model_max_length
    L = item["input_ids"].shape[0]
    assert item["attention_mask"].shape == (L,)
    assert item["lmask"].shape == (L,)
    assert item["labels"].shape == (1,)
    assert item2["labels"].shape == (2,)


def test_getitems_shapes(dataset):
    item = dataset[:2]
    assert "input_ids" in item
    # Dynamic padding: batch padded to longest in the batch
    L = item["input_ids"].shape[1]
    assert item["input_ids"].shape == (2, L)
    assert item["attention_mask"].shape == (2, L)
    assert item["lmask"].shape == (2, L)
    assert isinstance(item["labels"], list)
    assert len(item["labels"]) == 2
    assert item["labels"][0].shape == (1,)
    assert item["labels"][1].shape == (2,)


def test_collate_fn(dataset):
    item = collate_fn([dataset[0], dataset[1]])
    assert "input_ids" in item
    # Dynamic padding: padded to longest in the batch
    L = item["input_ids"].shape[1]
    assert item["input_ids"].shape == (2, L)
    assert item["attention_mask"].shape == (2, L)
    assert item["lmask"].shape == (2, L)
    assert isinstance(item["labels"], torch.Tensor)
    assert item["labels"].shape == (2, 2)
    # Sample 0: labels_int=[1] -> [1.0, -100]
    # Sample 1: labels_int=[0, 1] -> [0.0, 1.0]
    assert item["labels"][0, 0].item() == 1.0
    assert item["labels"][0, 1].item() == -100
    assert item["labels"][1, 0].item() == 0.0
    assert item["labels"][1, 1].item() == 1.0


def test_dataloader_with_collate(dataset):
    loader = DataLoader(dataset, batch_size=2, collate_fn=collate_fn)
    item = next(iter(loader))
    assert "input_ids" in item
    # Dynamic padding: padded to longest in the batch
    L = item["input_ids"].shape[1]
    assert item["input_ids"].shape == (2, L)
    assert item["attention_mask"].shape == (2, L)
    assert item["lmask"].shape == (2, L)
    assert isinstance(item["labels"], torch.Tensor)
    assert item["labels"].shape == (2, 2)


def test_corrupt_label_tokens():
    from train_gliznet.data import _corrupt_label_tokens

    input_ids = torch.tensor([1, 2, 3, 11, 12, 10, 21, 22, 23, 10])
    lmask = torch.tensor([0, 0, 0, 1, 1, 0, 2, 2, 2, 0])
    labels = torch.tensor([1.0, 0.0])

    corrupted, new_labels, targets, mask = _corrupt_label_tokens(
        input_ids,
        lmask,
        labels,
        mask_token_id=99,
        corruption_rate=1.0,
        vocab_size=32,
        generator=torch.Generator().manual_seed(0),
    )

    assert mask.tolist() == (lmask > 0).tolist()
    assert targets[mask].tolist() == input_ids[mask].tolist()
    assert (new_labels == -100).all()
    assert not torch.equal(corrupted, input_ids)
    assert (corrupted[mask] == 99).any()


def test_tokenized_dataset_with_predictive_fields():
    from train_gliznet.data import GliZNetCollator
    from train_gliznet.predictive import (
        PredictiveConfig,
        PredictiveTextTransform,
        collate_predictive_fields,
    )

    hf_data = Dataset.from_dict(
        {
            "text": [
                "Alpha beta gamma. Delta epsilon zeta.",
                "One two three. Four five six.",
            ],
            LabelName.ltext: [["a"], ["b", "c"]],
            LabelName.lint: [[1], [0, 1]],
        }
    )
    tokenizer = GliZNETTokenizer.from_pretrained(
        "bert-base-uncased", model_max_length=128
    )
    predictive_config = PredictiveConfig(
        hidden_size=8,
        min_context_tokens=2,
        min_target_tokens=2,
        max_target_spans=2,
        max_length=64,
        predictor_hidden_size=16,
        predictor_heads=2,
        predictor_layers=1,
    )
    tokenized = add_tokenized_function(
        hf_dataset=hf_data,
        tokenizer=tokenizer,
        shuffle_labels=False,
        text_feature_builders=[PredictiveTextTransform(tokenizer, predictive_config)],
    )
    item = tokenized[0]
    assert "jepa_context_input_ids" in item
    assert item["jepa_target_mask"].any()

    # The default collator ignores JEPA fields; the JEPA collator adds them.
    assert "jepa_context_input_ids" not in collate_fn([tokenized[0], tokenized[1]])
    collator = GliZNetCollator([collate_predictive_fields])
    batch = collator([tokenized[0], tokenized[1]])
    assert batch["jepa_context_input_ids"].shape[0] == 2
    assert batch["jepa_target_input_ids"].shape[0] == 2
    assert batch["jepa_target_mask"].dtype == torch.bool


def test_collate_with_reconstruction_fields():
    item0 = {
        "input_ids": torch.tensor([1, 2, 3, 4]),
        "attention_mask": torch.ones(4, dtype=torch.long),
        "lmask": torch.tensor([0, 1, 1, 0]),
        "labels": torch.tensor([1.0]),
        "reconstruction_targets": torch.tensor([-100, 11, 12, -100]),
        "reconstruction_mask": torch.tensor([False, True, True, False]),
    }
    item1 = {
        "input_ids": torch.tensor([1, 5, 6]),
        "attention_mask": torch.ones(3, dtype=torch.long),
        "lmask": torch.tensor([0, 1, 0]),
        "labels": torch.tensor([0.0]),
        "reconstruction_targets": torch.tensor([-100, 21, -100]),
        "reconstruction_mask": torch.tensor([False, True, False]),
    }

    out = collate_fn([item0, item1])

    assert out["reconstruction_targets"].shape == (2, 4)
    assert out["reconstruction_mask"].shape == (2, 4)
    assert out["reconstruction_targets"][1, 3].item() == -100
    assert out["reconstruction_mask"][1, 3].item() is False
    assert out["reconstruction_mask"].dtype == torch.bool


def test_text_feature_builder_sees_augmented_text():
    seen = []

    def builder(texts):
        seen.extend(texts)
        return {"extra": torch.zeros(len(texts))}

    hf_data = Dataset.from_dict(
        {"text": ["hello world"], LabelName.ltext: [["a"]], LabelName.lint: [[1]]}
    )
    tokenizer = GliZNETTokenizer.from_pretrained(
        "bert-base-uncased", model_max_length=64
    )
    tokenized = add_tokenized_function(
        hf_dataset=hf_data,
        tokenizer=tokenizer,
        shuffle_labels=False,
        augmentation_pipeline=lambda text: text.upper(),
        text_feature_builders=[builder],
    )
    assert "extra" in tokenized[0]
    assert seen == ["HELLO WORLD"]


def test_text_feature_builders_require_transform():
    hf_data = Dataset.from_dict(
        {"text": ["x"], LabelName.ltext: [["a"]], LabelName.lint: [[1]]}
    )
    tokenizer = GliZNETTokenizer.from_pretrained(
        "bert-base-uncased", model_max_length=64
    )
    with pytest.raises(ValueError, match="as_transform"):
        add_tokenized_function(
            hf_dataset=hf_data,
            tokenizer=tokenizer,
            as_transform=False,
            text_feature_builders=[lambda texts: {}],
        )
