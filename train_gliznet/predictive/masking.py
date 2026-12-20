"""Text-only masking utilities for the predictive JEPA branch.

The predictive branch must never see candidate labels: it learns label-free
semantic representations from text alone. This module tokenizes text, selects
contiguous sentence or token blocks as prediction targets, and builds the
context/target sequences consumed by the EMA target encoder and predictor.
"""

import random
import re

import torch

from .config import PredictiveConfig

PREDICTIVE_KEYS = (
    "jepa_context_input_ids",
    "jepa_context_attention_mask",
    "jepa_target_input_ids",
    "jepa_target_attention_mask",
    "jepa_target_positions",
    "jepa_target_mask",
)

_SENTENCE_BREAK_RE = re.compile(r"[.!?]+(?:\s+|$)|\n+")
_FALLBACK_SENTENCE_TOKENS = 12


def _get_hf_tokenizer(tokenizer):
    """Return the underlying HuggingFace tokenizer from a GliZNETTokenizer or HF one."""
    return getattr(tokenizer, "tokenizer", tokenizer)


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Split text into character spans roughly corresponding to sentences."""
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        end = match.end()
        if text[start:end].strip():
            spans.append((start, end))
        start = end
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    if not spans:
        stripped = text.strip()
        if not stripped:
            return []
        core_start = text.index(stripped[0])
        spans.append((core_start, core_start + len(stripped)))
    return spans


def _tokenize_with_offsets(tokenizer, text: str, max_length: int):
    hf_tokenizer = _get_hf_tokenizer(tokenizer)
    try:
        encoded = hf_tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        ids = list(encoded["input_ids"])
        offsets = list(encoded["offset_mapping"])
    except (TypeError, NotImplementedError, ValueError, KeyError):
        encoded = hf_tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )
        ids = list(encoded["input_ids"])
        offsets = None
    return ids, offsets


def _sentence_token_spans(ids, offsets, text: str) -> list[tuple[int, int]]:
    """Map sentence character spans to contiguous token-index spans."""
    if offsets is None:
        spans = [
            (start, min(start + _FALLBACK_SENTENCE_TOKENS, len(ids)))
            for start in range(0, len(ids), _FALLBACK_SENTENCE_TOKENS)
        ]
        return [(s, e) for s, e in spans if e > s]

    char_sentences = split_sentences(text)
    if not char_sentences:
        return []

    sentence_of_token: list[int | None] = []
    for start, _end in offsets:
        if start >= len(text):
            sentence_of_token.append(None)
            continue
        assigned = None
        for idx, (sent_start, sent_end) in enumerate(char_sentences):
            if sent_start <= start < sent_end:
                assigned = idx
                break
        if assigned is None:
            assigned = len(char_sentences) - 1
        sentence_of_token.append(assigned)

    spans: list[tuple[int, int]] = []
    current_sentence = None
    token_start = 0
    for token_idx, sentence_idx in enumerate(sentence_of_token):
        if sentence_idx != current_sentence:
            if current_sentence is not None and token_idx > token_start:
                spans.append((token_start, token_idx))
            current_sentence = sentence_idx
            token_start = token_idx
    if current_sentence is not None and len(sentence_of_token) > token_start:
        spans.append((token_start, len(sentence_of_token)))
    return spans


def _select_sentence_targets(
    sentence_spans: list[tuple[int, int]],
    n_tokens: int,
    target_tokens: int,
    config: PredictiveConfig,
    rng,
) -> list[tuple[int, int]]:
    max_budget = n_tokens - config.min_context_tokens
    if max_budget < config.min_target_tokens:
        return []

    starts = list(range(len(sentence_spans)))
    rng.shuffle(starts)
    for start in starts:
        selected: list[tuple[int, int]] = []
        total = 0
        for idx in range(
            start, min(len(sentence_spans), start + config.max_target_spans)
        ):
            span = sentence_spans[idx]
            length = span[1] - span[0]
            if total + length > max_budget:
                break
            if total + length > target_tokens and total >= config.min_target_tokens:
                break
            selected.append(span)
            total += length
        if total >= config.min_target_tokens:
            return selected
    return []


def _select_token_target(
    n_tokens: int,
    target_tokens: int,
    config: PredictiveConfig,
    rng,
) -> list[tuple[int, int]]:
    max_budget = n_tokens - config.min_context_tokens
    if max_budget < config.min_target_tokens:
        return []
    target_len = max(config.min_target_tokens, min(target_tokens, max_budget))
    target_len = min(target_len, max_budget)
    if target_len < config.min_target_tokens:
        return []
    start = rng.randrange(0, n_tokens - target_len + 1)
    return [(start, start + target_len)]


def _invalid_example(ids: list[int]) -> dict[str, torch.Tensor]:
    context_ids = torch.tensor(ids, dtype=torch.long)
    return {
        "jepa_context_input_ids": context_ids,
        "jepa_context_attention_mask": torch.ones_like(context_ids),
        "jepa_target_input_ids": torch.zeros((0, 0), dtype=torch.long),
        "jepa_target_attention_mask": torch.zeros((0, 0), dtype=torch.long),
        "jepa_target_positions": torch.zeros((0,), dtype=torch.long),
        "jepa_target_mask": torch.zeros((0,), dtype=torch.bool),
    }


def build_predictive_example(
    text: str,
    tokenizer,
    config: PredictiveConfig,
    rng: random.Random | None = None,
) -> dict[str, torch.Tensor]:
    """Build a text-only context/target masking example for the JEPA branch.

    Returns leading-dimension-free tensors (one sample):
        jepa_context_input_ids: (Lc,)
        jepa_context_attention_mask: (Lc,)
        jepa_target_input_ids: (K, Lt)
        jepa_target_attention_mask: (K, Lt)
        jepa_target_positions: (K,)  center token index in the original sequence
        jepa_target_mask: (K,) bool  valid target span selector
    """
    rng = rng if rng is not None else random
    ids, offsets = _tokenize_with_offsets(tokenizer, text, config.max_length)
    n_tokens = len(ids)
    if n_tokens < config.min_context_tokens + config.min_target_tokens:
        return _invalid_example(ids)

    target_tokens = max(1, round(n_tokens * config.mask_ratio))
    target_spans: list[tuple[int, int]] = []
    if config.mask_unit == "sentence":
        sentence_spans = _sentence_token_spans(ids, offsets, text)
        target_spans = _select_sentence_targets(
            sentence_spans, n_tokens, target_tokens, config, rng
        )
    if not target_spans:
        target_spans = _select_token_target(n_tokens, target_tokens, config, rng)
    if not target_spans:
        return _invalid_example(ids)

    target_flags = torch.zeros(n_tokens, dtype=torch.bool)
    for start, end in target_spans:
        target_flags[start:end] = True

    context_ids = [
        token for token, is_target in zip(ids, target_flags) if not is_target
    ]
    context_tensor = torch.tensor(context_ids, dtype=torch.long)

    max_span_len = max(end - start for start, end in target_spans)
    k = len(target_spans)
    target_ids = torch.zeros((k, max_span_len), dtype=torch.long)
    target_attention = torch.zeros((k, max_span_len), dtype=torch.long)
    target_positions = torch.zeros(k, dtype=torch.long)
    for idx, (start, end) in enumerate(target_spans):
        span_ids = ids[start:end]
        target_ids[idx, : len(span_ids)] = torch.tensor(span_ids, dtype=torch.long)
        target_attention[idx, : len(span_ids)] = 1
        target_positions[idx] = (start + end - 1) // 2

    return {
        "jepa_context_input_ids": context_tensor,
        "jepa_context_attention_mask": torch.ones_like(context_tensor),
        "jepa_target_input_ids": target_ids,
        "jepa_target_attention_mask": target_attention,
        "jepa_target_positions": target_positions,
        "jepa_target_mask": torch.ones(k, dtype=torch.bool),
    }
