# GliZNet Reports

Documentation and evaluation artifacts for GliZNet. The library is split into two packages:

- [`gliznet/`](../gliznet) — model, tokenizer, inference pipeline, and head export.
- [`train_gliznet/`](../train_gliznet) — training data pipeline, augmentations, losses, metrics, and trainer.

## Contents

| Document | Description |
| --- | --- |
| [model_card.md](model_card.md) | Hugging Face model card, usage examples, benchmark results, and training details. |
| [gliznet_article.md](gliznet_article.md) | Paper-style overview: motivation, methodology, training objective, and evaluation. |
| [gliznet_mathematical_formulation.md](gliznet_mathematical_formulation.md) | Detailed mathematical formulation of the tokenizer, label aggregation, cross-attention, scoring, and losses. |
| [forward_pass.md](forward_pass.md) | Tensor-flow diagram and walkthrough of the forward pass, including the training-only loss path. |
| [gliznet_performance.png](gliznet_performance.png) | Macro-F1 comparison against GLiClass baselines (also embedded in the model card). |

## Quick Reference

- **Input format:** `[CLS] text [SEP] label_1 [LAB] label_2 [LAB] ...`
- **Default sequence budget:** 512 tokens (`model_max_length`)
- **Inference output:** `GliZNetOutput` with sparse per-label logits and indices; call `return_stats=True` to also retrieve embeddings and hidden states.
- **Training loss:** orchestrated by `GliZNetTrainer` in `train_gliznet`; the model itself is loss-free.
- **Training entrypoint:** `python -m train_gliznet.train`

## Validation

```bash
uv sync --all-groups
uv run pytest tests/ -q
tox -e test
```

## Compatibility With Older Checkpoints

Checkpoints trained before the `gliznet` / `train_gliznet` split remain usable for inference.
Their `loss_fn.*` tensors (e.g. the training-only reconstruction decoder) are reported as
`UNEXPECTED` by `from_pretrained` and skipped; backbone and aggregator weights load normally.
