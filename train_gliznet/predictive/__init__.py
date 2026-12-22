"""Training-only predictive (JEPA-style) representation learning for GliZNet."""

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
from .ema import EMATargetEncoder, cosine_momentum
from .masking import build_predictive_example, split_sentences
from .module import (
    PredictiveModule,
    infer_hidden_size,
    masked_mean_pool,
    pop_predictive_inputs,
    span_mean_pool,
)
from .objectives import (
    LatentPredictionLoss,
    PredictiveObjective,
    VICRegRegularizer,
)
from .predictor import TargetLatentPredictor

__all__ = [
    "PREDICTIVE_KEYS",
    "EMATargetEncoder",
    "LatentPredictionLoss",
    "PredictiveArgs",
    "PredictiveConfig",
    "PredictiveEMACallback",
    "PredictiveModule",
    "PredictiveObjective",
    "PredictiveTextTransform",
    "TargetLatentPredictor",
    "VICRegRegularizer",
    "add_predictive_tokenization",
    "build_predictive_example",
    "collate_predictive",
    "collate_predictive_fields",
    "collate_predictive_single",
    "cosine_momentum",
    "has_predictive_fields",
    "infer_hidden_size",
    "masked_mean_pool",
    "pop_predictive_inputs",
    "span_mean_pool",
    "split_sentences",
]
