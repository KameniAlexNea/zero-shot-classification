"""Loss name -> loss class. Each class points to its config via ``config_class``."""

from torch import nn

from .alignment import AlignmentLoss
from .focal import FocalLoss
from .repulsion import RepulsionLoss
from .softmax import SoftmaxLoss

LOSS_REGISTRY: dict[str, type[nn.Module]] = {
    "softmax": SoftmaxLoss,
    "repulsion": RepulsionLoss,
    "focal": FocalLoss,
    "alignment": AlignmentLoss,
}

DEFAULT_LOSSES = list(LOSS_REGISTRY)


def get_loss_class(name: str) -> type[nn.Module]:
    if name not in LOSS_REGISTRY:
        raise ValueError(f"Unknown loss '{name}'. Available: {list(LOSS_REGISTRY)}")
    return LOSS_REGISTRY[name]
