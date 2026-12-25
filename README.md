# GliZNet: Zero-Shot Text Classification

GliZNet is a generalist and lightweight model for zero-shot sequence classification, inspired by [GLiNER](https://github.com/urchade/GLiNER) and [GLiClass](https://github.com/Knowledgator/GLiClass). It achieves efficient classification by encoding both text and labels in a single forward pass.

## ✨ Features

- **Zero-Shot Classification**: Works out-of-the-box with pretrained transformers (no task-specific training required)
- **Efficient Architecture**: Single forward pass for all labels (10x faster than cross-encoders)
- **Flexible Design**: Supports multi-label and multi-class classification
- **Multiple Similarity Metrics**: Cosine, dot product, or bilinear similarity
- **Configurable**: Optional projection layers, multiple loss functions for training
- **Production Ready**: Clean pipeline interface inspired by GLiClass

## 🚀 Quick Start

### Installation

```bash
pip install -e .
```

The published library only depends on the model/tokenizer stack (`torch`, `transformers`,
`sentencepiece`, `safetensors`, `pydantic`). Training dependencies live in the optional
`train` dependency group:

```bash
uv sync --group train
```

### Basic Usage

```python
from gliznet import GliZNetForSequenceClassification, ZeroShotClassificationPipeline
from gliznet.tokenizer import GliZNETTokenizer

# Load model and tokenizer
model_name = "alexneakameni/gliznet-ModernBERT-base"
model = GliZNetForSequenceClassification.from_pretrained(model_name)
tokenizer = GliZNETTokenizer.from_pretrained(model_name)

# Create pipeline
pipeline = ZeroShotClassificationPipeline(
    model, tokenizer, 
    classification_type='multi-label',
    device='cuda:0'
)

# Classify text
text = "One day I will see the world!"
labels = ["travel", "dreams", "sport", "science", "politics"]
results = pipeline(text, labels, threshold=0.5)

for result in results[0]:
    print(f"{result['label']} => {result['score']:.3f}")
```

### Zero-Shot with Pretrained Backbone

GliZNet works immediately with any pretrained transformer:

```python
from gliznet import GliZNetConfig, GliZNetForSequenceClassification
from gliznet.tokenizer import GliZNETTokenizer

# Default config: no projection, cosine similarity, mean pooling
config = GliZNetConfig(backbone_model="microsoft/deberta-v3-small")
tokenizer = GliZNETTokenizer.from_backbone_pretrained(config.backbone_model)
model = GliZNetForSequenceClassification.from_backbone_pretrained(config, tokenizer)

# Use immediately for zero-shot!
pipeline = ZeroShotClassificationPipeline(model, tokenizer)
results = pipeline("I love this movie!", ["positive", "negative", "neutral"])
```

## 📊 Architecture

- **Backbone**: Any HuggingFace transformer (DeBERTa, RoBERTa, BERT, etc.)
- **Text Encoding**: [CLS] token representation
- **Label Encoding**: Mean pooling over label tokens
- **Similarity**: Configurable (cosine, dot product, bilinear)
- **Projection**: Optional (default: identity, uses raw embeddings)

### Input Format

```
[CLS] text tokens [SEP] label1 [LAB] label2 [LAB] label3 [SEP]
```

## 📈 Performance

Evaluated on the **GLiClass benchmark** — 10 standard text-classification datasets, reported as **macro F1**.

| Model | Avg macro F1 |
|---|---|
| GLiClass-large-v3.0 | 0.7417 |
| GLiClass-base-v3.0 | 0.7056 |
| **GliZNet-deberta-v3-base (ours)** | **0.6888** |
| **GliZNet-ModernBERT-base (ours)** | **0.6634** |
| GLiClass-modern-base-v3.0 | 0.6170 |

Both GliZNet variants outperform GLiClass-modern-base and surpass GLiClass-base on AG News, SST-5, and Emotion — while using a single-stage training pipeline. See [`reports/model_card.md`](reports/model_card.md) for the full per-dataset breakdown.

## 🎯 Use Cases

- **Sentiment Analysis**: Classify text as positive/negative/neutral
- **Topic Classification**: Categorize documents into topics
- **Intent Detection**: Identify user intent in conversations
- **Content Moderation**: Flag inappropriate content
- **News Categorization**: Organize articles by category
- **Document Organization**: Tag and organize large document collections

## 🛠️ Training

Train on your own data:

```bash
# Single GPU training
python -m train_gliznet.train \
    --config configs/your_config.yaml \
    --output_dir models/your-model

# Multi-GPU training
bash train_gliznet.sh
```

Training code lives in the `train_gliznet` package, which is kept separate from the
published `gliznet` model package.

### Training Data Format

```json
[
  {
    "text": "Sample text here",
    "all_labels": ["label1", "label2", "label3"],
    "true_labels": ["label1", "label3"]
  }
]
```

See `train_gliznet/train.py` for detailed training configuration.

### Predictive (JEPA) Branch

GliZNet supports an optional, training-only JEPA branch that follows I-JEPA
(Assran et al., 2023) and V-JEPA 2.1 (Mur-Labadia et al., 2026) on token
sequences. It never sees candidate labels, and the predictor and target encoder
are discarded after training, so inference cost and architecture are unchanged.

```bash
python -m train_gliznet.train --jepa_enabled --jepa_loss_weight 0.2 ...

# Or use the ready-to-run multi-GPU script
bash train_gliznet_jepa.sh
```

How it works:

- **Masking**: 4 contiguous target blocks, each 15-20% of the text (they may
  overlap), and one context block covering 85-100% of the text minus all
  target tokens.
- **Context encoder**: the online GliZNet backbone reads only the visible tokens.
- **Target encoder**: an EMA copy of the backbone (momentum 0.99925) reads the
  full text; its layer-normed per-token outputs are the targets.
- **Predictor**: a narrow transformer (width 384, 6 layers) over the projected
  context states plus one shared mask token per target token, all with
  sinusoidal embeddings of their original positions; it runs once per block.
- **Loss**: L1 between predicted and target token latents, weighted by
  `--jepa_loss_weight` and added to the classification loss.
- **Monitoring**: `jepa/pred`, `jepa/cos`, `jepa/target_std`, `jepa/num_targets`
  and `jepa/momentum` are logged with the training loss.

See `train_gliznet/predictive/` for masking, the EMA target encoder, predictor,
loss, collator, and trainer callback.

### Boundary-Window Reconstruction

An optional, training-only objective from ModernELECTRA §3.4. Every token that
is neither padding nor special (text and label words) is reconstructed from only
the two boundary hidden states of a window that strictly contains it:

```bash
python -m train_gliznet.train --window_enabled --window_loss_weight 0.003 ...
```

- **Window**: width `w` uniform over the feasible widths in [3, 12], left
  boundary `l` uniform over `{i-w+2, ..., i-1}`, `r = l+w-1`, inside the real
  tokens of the sequence.
- **Representation**: `b_i = LN((1-α)·h_l + α·h_r)` with `α = (i-l)/(w-1)`,
  from the final-layer states of the classification forward pass; the target's
  own state is never used.
- **Decoder**: FFN `d → 4d → d` (GELU), projected onto the backbone's own token
  embeddings (tied, trained by this loss) plus a trainable vocabulary bias.
- **Loss**: cross-entropy against the clean token, weighted by
  `--window_loss_weight` (paper λ = 0.003); training steps only, so the eval
  loss stays the classification loss. Logged as `window/loss`, `window/acc`,
  `window/num_targets`.
- Without an ELECTRA generator there is no generator LM transform before the
  embeddings, and the bias starts at zero. It cannot be combined with the
  `reconstruction` loss (label-token corruption). The head is not exported.

See `train_gliznet/window/`.

## 📁 Repository Structure

```
gliznet/                  # Model, tokenizer and inference package
├── model/               # GliZNet architecture and configuration
├── tokenizer.py         # Custom tokenizer with label masking
├── predictor.py         # Inference pipeline
└── export.py            # Inference-only head packaging

train_gliznet/            # Training package (excluded from published distribution)
├── train.py             # Training entrypoint (`python -m train_gliznet.train`)
├── losses.py            # Training loss modules
├── data.py              # Data loading, tokenization and collation
├── augmentation/        # Text and label augmentations
├── predictive/          # Training-only JEPA branch (masking, EMA, predictor, losses)
├── window/              # Training-only boundary-window reconstruction (ModernELECTRA §3.4)
├── config/              # Training arguments and extra dataset loaders
├── metrics.py           # Evaluation metrics
└── trainer.py           # Custom Trainer with discriminative learning rates

train_gliznet.sh          # Multi-GPU training script
train_gliznet_jepa.sh     # Multi-GPU training script with the JEPA branch enabled
```

## 🔧 Configuration

```python
from gliznet import GliZNetConfig

config = GliZNetConfig(
    backbone_model="microsoft/deberta-v3-small",
    projected_dim=None,              # None = no projection
    similarity_metric="cosine",      # "cosine", "dot", "bilinear"
    use_projection_layernorm=False,  # LayerNorm after projection
)
```

Training losses are configured separately in the training package, either via
`train_gliznet/config/args.py` CLI flags or directly with `GliZNetLossConfig`:

```python
from train_gliznet.losses import GliZNetLossConfig

loss_config = GliZNetLossConfig(
    hidden_size=768,                 # Backbone hidden size
    losses=["softmax", "repulsion", "focal", "alignment", "reconstruction"],
    supcon_loss_weight=0.8,          # One-vs-negatives softmax
    focal_loss_weight=1.2,           # Scenario-adaptive focal
    label_repulsion_weight=0.4,      # VICReg-style label decorrelation
    alignment_loss_weight=0.2,       # Cosine alignment regularization
    label_reconstruction_weight=0.003,  # Boundary-window label reconstruction (paper λ)
    reconstruction_max_targets=256,     # Bounds the V x M projection memory
    reconstruction_chunk_size=256,      # Rows projected per chunk
    supcon_margin=0.25,              # Additive margin for softmax
    focal_gamma=1.85,                # Focal loss gamma
)
```

Label reconstruction also requires a mask-token-capable tokenizer and a positive
corruption rate (`--reconstruction_corruption_rate`, e.g. `0.3` for 80/10/10
label-token corruption).

## 🤝 Citation

If you use GliZNet in your research, please cite:

```bibtex
@software{gliznet2025,
  title = {GliZNet: Generalized Ligthweights Zero-Shot Text Classification},
  author = {Alex Kameni},
  year = {2025},
  url = {https://github.com/KameniAlexNea/zero-shot-classification}
}
```

## 📝 License

MIT License

## 🙏 Acknowledgments

- Inspired by [GLiNER](https://github.com/urchade/GLiNER) and [GLiClass](https://github.com/Knowledgator/GLiClass)
- Built on [HuggingFace Transformers](https://github.com/huggingface/transformers)
