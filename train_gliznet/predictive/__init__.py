"""Training-only JEPA representation learning for GliZNet (I-JEPA / V-JEPA 2.1)."""

from .callback import PredictiveEMACallback
from .collator import (
    PREDICTIVE_KEYS,
    PredictiveTextTransform,
    add_predictive_tokenization,
    collate_predictive,
    collate_predictive_fields,
    collate_predictive_single,
    has_predictive_fields,
)
from .config import PredictiveArgs, PredictiveConfig
from .ema import EMATargetEncoder
from .masking import build_predictive_example, sample_blocks
from .module import PredictiveModule, infer_hidden_size, pop_predictive_inputs
from .objectives import latent_prediction_loss
from .predictor import TargetLatentPredictor, sinusoidal_embedding

__all__ = [
    "PREDICTIVE_KEYS",
    "EMATargetEncoder",
    "PredictiveArgs",
    "PredictiveConfig",
    "PredictiveEMACallback",
    "PredictiveModule",
    "PredictiveTextTransform",
    "TargetLatentPredictor",
    "add_predictive_tokenization",
    "build_predictive_example",
    "collate_predictive",
    "collate_predictive_fields",
    "collate_predictive_single",
    "has_predictive_fields",
    "infer_hidden_size",
    "latent_prediction_loss",
    "pop_predictive_inputs",
    "sample_blocks",
    "sinusoidal_embedding",
]
