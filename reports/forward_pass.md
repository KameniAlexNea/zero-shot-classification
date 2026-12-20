
# GliZNet Forward Pass

This document maps the data flow through GliZNet, from tokenization to scoring, and
separates the inference path (`gliznet`) from the training loss path (`train_gliznet`).

```mermaid
flowchart TD
    subgraph Data["Data Pipeline (train_gliznet)"]
        A["Raw batch<br/>text + labels + label mask"] --> B["GliZNETTokenizer<br/>sequence construction"]
        B --> C["Dynamic padding<br/>input_ids, attention_mask, lmask"]
        C --> D["Training-only corruption<br/>reconstruction_targets / reconstruction_mask"]
    end

    subgraph Model["GliZNet Forward Pass (gliznet)"]
        D --> E["Backbone transformer<br/>H: (B, L, D)"]
        E --> F["L2 normalisation<br/>Z = H / ||H||"]
        F --> G["LabelAggregator<br/>extract [LAB] states via input_ids"]
        G --> H{"enrich_labels?"}
        H -->|Yes| I["LabelContextAttention<br/>fuse label + first-pass text evidence,<br/>cooperative MHA, residual + L2 norm"]
        H -->|No| J["Label embeddings"]
        I --> J
        J --> K["Text cross-attention<br/>label queries over text tokens"]
        K --> L["Bilinear scoring<br/>logit = Bilinear(text_repr, label_repr)"]
        L --> M["GliZNetOutput<br/>logits, batch_indices, label_ids"]
    end

    subgraph Train["Training Loss Path (train_gliznet)"]
        M --> N["return_stats=True<br/>+ label_embeddings, text_embeddings, hidden_states"]
        N --> O["GliZNetTrainer.compute_loss"]
        O --> P["Softmax + Focal + Repulsion<br/>+ Alignment"]
        O --> Q["Boundary-window<br/>label reconstruction"]
        P --> R["Weighted total loss"]
        Q --> R
    end

    style A fill:#ffecb3
    style C fill:#e1f5fe
    style M fill:#c8e6c9
    style R fill:#c8e6c9
```

## Inference Path (`gliznet`)

1. **Tokenize** — `GliZNETTokenizer` builds `[CLS] text [SEP] label_1 [LAB] label_2 [LAB] ...`.
   `lmask` is `0` for text/special tokens and `1..K` for each label's tokens; `[LAB]`
   positions are encoded in `input_ids`.
2. **Encode** — the backbone returns hidden states `H` of shape `(B, L, D)`.
3. **Aggregate labels** — `LabelAggregator` L2-normalises `H`, gathers the hidden state at
   each `[LAB]` position, and (optionally) runs `LabelContextAttention` so labels can attend
   to peers and their first-pass text evidence.
4. **Label-conditioned text attention** — each label embedding queries the text tokens via
   temperature-scaled dot-product attention, producing a label-specific text vector.
5. **Score** — `BilinearScoring` produces one logit per label span `(N_spans, 1)`.
   `GliZNetOutput` returns the sparse logits and span metadata.

`ZeroShotClassificationPipeline` groups span scores by batch item; callers apply `sigmoid`
(multi-label) or `softmax` over the label axis (multi-class).

## Training Path (`train_gliznet`)

The model does **not** compute loss or hold loss modules. `GliZNetTrainer` attaches a
`GliZNetLoss` module to the model and calls the model with `return_stats=True`, which adds
`label_embeddings`, `text_embeddings`, and `hidden_states` to `GliZNetOutput`.

`GliZNetLoss` combines the configured objective terms:

- **Softmax** — one-vs-negatives ranking with optional additive margin.
- **Focal** — class-balanced, scenario-adaptive focal loss.
- **Repulsion** — per-sample VICReg variance/covariance regularisation on label embeddings.
- **Alignment** — cosine embedding loss between text and label representations.
- **Reconstruction** — boundary-window label-token reconstruction using a small
  training-only FFN head projected onto the backbone token embeddings.

Checkpoints saved by `GliZNetTrainer` include `loss_fn.*` tensors. They are ignored by
`GliZNetForSequenceClassification.from_pretrained`; only `backbone.*` and `aggregator.*`
are required for inference.
