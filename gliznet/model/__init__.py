from transformers import AutoConfig, AutoModel

from gliznet.model.aggregator import LabelAggregator
from gliznet.model.config import GliZNetConfig
from gliznet.model.gliznet_modelling import (
    GliZNetForSequenceClassification,
    GliZNetPreTrainedModel,
)
from gliznet.model.losses import (
    BoundaryWindowReconstructionHead,
    GliZNetLoss,
    LabelReconstructionLoss,
)
from gliznet.model.outputs import GliZNetOutput

# Register with HuggingFace Auto* classes so that
#   AutoConfig.from_pretrained(path)  →  GliZNetConfig
#   AutoModel.from_pretrained(path)   →  GliZNetForSequenceClassification
# and the "model type `gliznet`" warning disappears.
AutoConfig.register("gliznet", GliZNetConfig)
AutoModel.register(GliZNetConfig, GliZNetForSequenceClassification)

__all__ = [
    "BoundaryWindowReconstructionHead",
    "GliZNetConfig",
    "GliZNetForSequenceClassification",
    "GliZNetLoss",
    "GliZNetOutput",
    "GliZNetPreTrainedModel",
    "LabelAggregator",
    "LabelReconstructionLoss",
]
