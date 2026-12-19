"""
GliZNet: Zero-shot text classification system.

A zero-shot classification system inspired by the GLiNER paper, designed to classify text
into positive or negative labels using BERT-based embeddings and contrastive learning.

This package contains the model, tokenizer, and inference pipeline. Training code lives
in the separate ``train_gliznet`` package.

Architecture:
    - Custom tokenizer that formats input as: [CLS] text [SEP] [LAB] label1 [LAB] label2 ...
    - Backbone transformer for encoding text and labels jointly
    - Token-level cross-attention to build label-specific text representations
    - Bilinear head for scoring text-label pairs
"""

from .model import (
    GliZNetConfig,
    GliZNetForSequenceClassification,
    GliZNetOutput,
    GliZNetPreTrainedModel,
)
from .predictor import (
    LabelScore,
    ModelOutput,
    ZeroShotClassificationPipeline,
)
from .tokenizer import GliZNETTokenizer

__all__ = [
    "GliZNETTokenizer",
    "GliZNetConfig",
    "GliZNetForSequenceClassification",
    "GliZNetOutput",
    "GliZNetPreTrainedModel",
    "LabelScore",
    "ModelOutput",
    "ZeroShotClassificationPipeline",
]
