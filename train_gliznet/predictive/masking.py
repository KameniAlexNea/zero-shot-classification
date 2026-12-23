"""I-JEPA multi-block masking on token sequences.

The predictive branch never sees candidate labels: it learns label-free
representations from text alone. For each text this module samples
``num_target_blocks`` contiguous target blocks (they may overlap) and one large
context block, removes every target token from the context, and returns:

* the context sequence for the online encoder (visible tokens only, no mask
  tokens), with each token's position in the full sequence;
* the full sequence for the EMA target encoder;
* the full-sequence positions of every target block's tokens.

Positions use full-sequence coordinates: ``[CLS]`` is 0, text token ``i`` is
``i + 1`` and ``[SEP]`` is ``n + 1`` (when the tokenizer has those tokens).
"""

import random

import torch

from .config import PredictiveConfig

PREDICTIVE_KEYS = (
    "jepa_context_input_ids",
    "jepa_context_attention_mask",
    "jepa_context_positions",
    "jepa_full_input_ids",
    "jepa_full_attention_mask",
    "jepa_target_positions",
    "jepa_target_mask",
)
"""Fields produced for every sample.

``jepa_target_positions`` is (M, Lb): the full-sequence positions of each target
block's tokens; ``jepa_target_mask`` marks the real (non-padding) entries.
"""

_MAX_TRIES = 20


def _get_hf_tokenizer(tokenizer):
    """Return the underlying HuggingFace tokenizer from a GliZNETTokenizer or HF one."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def _sample_block(n_tokens: int, scale: tuple[float, float], rng) -> range:
    length = max(1, min(n_tokens, round(rng.uniform(*scale) * n_tokens)))
    start = rng.randrange(0, n_tokens - length + 1)
    return range(start, start + length)


def sample_blocks(
    n_tokens: int, config: PredictiveConfig, rng
) -> tuple[list[int], list[list[int]]] | None:
    """Sample (context token indices, target blocks) over ``n_tokens`` tokens.

    Returns ``None`` if no draw keeps ``min_context_tokens`` context tokens.
    """
    for _ in range(_MAX_TRIES):
        blocks = [
            list(_sample_block(n_tokens, config.target_scale, rng))
            for _ in range(config.num_target_blocks)
        ]
        hidden = {i for block in blocks for i in block}
        context_block = _sample_block(n_tokens, config.context_scale, rng)
        context = [i for i in context_block if i not in hidden]
        if len(context) >= config.min_context_tokens:
            return context, blocks
    return None


def _long(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


def build_predictive_example(
    text: str,
    tokenizer,
    config: PredictiveConfig,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """Build one I-JEPA example (leading-dimension-free tensors).

    Returns, see ``PREDICTIVE_KEYS``:
        jepa_context_input_ids / _attention_mask / _positions: (Lc,)
        jepa_full_input_ids / _attention_mask:                 (L,)
        jepa_target_positions / jepa_target_mask:              (M, Lb)

    Texts too short to keep ``min_context_tokens`` get zero target blocks; the
    module then contributes a zero loss for them.
    """
    rng = rng if rng is not None else random
    hf_tokenizer = _get_hf_tokenizer(tokenizer)
    cls_id = getattr(hf_tokenizer, "cls_token_id", None)
    sep_id = getattr(hf_tokenizer, "sep_token_id", None)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []

    ids = list(
        hf_tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=config.max_length - len(prefix) - len(suffix),
        )["input_ids"]
    )
    offset = len(prefix)
    full = _long(prefix + ids + suffix)

    sampled = sample_blocks(len(ids), config, rng) if len(ids) > 1 else None
    if sampled is None:
        return {
            "jepa_context_input_ids": full.clone(),
            "jepa_context_attention_mask": torch.ones_like(full),
            "jepa_context_positions": torch.arange(len(full)),
            "jepa_full_input_ids": full,
            "jepa_full_attention_mask": torch.ones_like(full),
            "jepa_target_positions": torch.zeros((0, 0), dtype=torch.long),
            "jepa_target_mask": torch.zeros((0, 0), dtype=torch.bool),
        }

    context, blocks = sampled
    context_ids = _long(prefix + [ids[i] for i in context] + suffix)
    context_positions = _long(
        [0] * len(prefix)
        + [i + offset for i in context]
        + [len(full) - 1] * len(suffix)
    )
    max_block = max(len(block) for block in blocks)
    target_positions = torch.zeros((len(blocks), max_block), dtype=torch.long)
    target_mask = torch.zeros((len(blocks), max_block), dtype=torch.bool)
    for row, block in enumerate(blocks):
        target_positions[row, : len(block)] = _long([i + offset for i in block])
        target_mask[row, : len(block)] = True

    return {
        "jepa_context_input_ids": context_ids,
        "jepa_context_attention_mask": torch.ones_like(context_ids),
        "jepa_context_positions": context_positions,
        "jepa_full_input_ids": full,
        "jepa_full_attention_mask": torch.ones_like(full),
        "jepa_target_positions": target_positions,
        "jepa_target_mask": target_mask,
    }
