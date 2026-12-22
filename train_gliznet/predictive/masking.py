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
    "jepa_full_input_ids",
    "jepa_full_attention_mask",
    "jepa_target_spans",
    "jepa_target_input_ids",
    "jepa_target_attention_mask",
    "jepa_target_positions",
    "jepa_target_mask",
)
"""Fields produced for every sample, whatever the query/target mode.

``jepa_target_positions`` is the query index: the ``[MASK]`` index in the
context (``query_mode="mask_token"``) or the span centre index in the original
text (``query_mode="position"``). ``jepa_target_spans`` holds ``[start, end)``
in ``jepa_full_input_ids`` coordinates (used by ``target_mode="full"``);
``jepa_target_input_ids`` holds each span alone (``target_mode="isolated"``).
"""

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
    for start, end in offsets:
        # SentencePiece offsets include the leading space ("▁word" -> " word"),
        # which belongs to the previous sentence span. Use the first visible char.
        while start < end and text[start].isspace():
            start += 1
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


def _special_ids(tokenizer, config: PredictiveConfig) -> tuple[list, list, int | None]:
    hf_tokenizer = _get_hf_tokenizer(tokenizer)
    cls_id = getattr(hf_tokenizer, "cls_token_id", None)
    sep_id = getattr(hf_tokenizer, "sep_token_id", None)
    mask_id = getattr(hf_tokenizer, "mask_token_id", None)
    if config.query_mode == "mask_token" and mask_id is None:
        raise ValueError("query_mode='mask_token' requires a tokenizer mask token")
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    return prefix, suffix, mask_id


def _long(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.long)


def _invalid_example(ids: list[int], prefix: list, suffix: list) -> dict:
    full = _long(prefix + ids + suffix)
    return {
        "jepa_context_input_ids": full.clone(),
        "jepa_context_attention_mask": torch.ones_like(full),
        "jepa_full_input_ids": full,
        "jepa_full_attention_mask": torch.ones_like(full),
        "jepa_target_spans": torch.zeros((0, 2), dtype=torch.long),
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

    Returns leading-dimension-free tensors (one sample), see ``PREDICTIVE_KEYS``:
        jepa_context_input_ids / _attention_mask: (Lc,)
        jepa_full_input_ids / _attention_mask:    (L,)   unmasked text
        jepa_target_spans:                        (K, 2) [start, end) in full ids
        jepa_target_input_ids / _attention_mask:  (K, Lt) each span alone
        jepa_target_positions:                    (K,)   query index
        jepa_target_mask:                         (K,)   valid target selector
    """
    rng = rng if rng is not None else random
    prefix, suffix, mask_id = _special_ids(tokenizer, config)
    max_text = config.max_length - len(prefix) - len(suffix)
    ids, offsets = _tokenize_with_offsets(tokenizer, text, max_text)
    n_tokens = len(ids)
    if n_tokens < config.min_context_tokens + config.min_target_tokens:
        return _invalid_example(ids, prefix, suffix)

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
        return _invalid_example(ids, prefix, suffix)
    target_spans = sorted(target_spans)

    # Context: hidden spans are replaced by one [MASK] each (mask_token) or
    # deleted (position). Query index follows the same choice.
    context = list(prefix)
    query_positions = []
    cursor = 0
    for start, end in target_spans:
        context += ids[cursor:start]
        if config.query_mode == "mask_token":
            query_positions.append(len(context))
            context.append(mask_id)
        else:
            query_positions.append((start + end - 1) // 2)
        cursor = end
    context += ids[cursor:] + suffix
    context_tensor = _long(context)

    offset = len(prefix)
    full_tensor = _long(prefix + ids + suffix)
    k = len(target_spans)
    max_span_len = max(end - start for start, end in target_spans)
    target_ids = torch.zeros((k, max_span_len), dtype=torch.long)
    target_attention = torch.zeros((k, max_span_len), dtype=torch.long)
    for idx, (start, end) in enumerate(target_spans):
        target_ids[idx, : end - start] = _long(ids[start:end])
        target_attention[idx, : end - start] = 1

    return {
        "jepa_context_input_ids": context_tensor,
        "jepa_context_attention_mask": torch.ones_like(context_tensor),
        "jepa_full_input_ids": full_tensor,
        "jepa_full_attention_mask": torch.ones_like(full_tensor),
        "jepa_target_spans": _long([[s + offset, e + offset] for s, e in target_spans]),
        "jepa_target_input_ids": target_ids,
        "jepa_target_attention_mask": target_attention,
        "jepa_target_positions": _long(query_positions),
        "jepa_target_mask": torch.ones(k, dtype=torch.bool),
    }
