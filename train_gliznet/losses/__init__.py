"""GliZNet training losses.

Each loss lives in its own module with its own config class (a ``LossConfig``
subclass) and points to it through ``config_class``. ``LOSS_REGISTRY`` maps
names to loss classes; ``GliZNetLossConfig`` holds one config per selected
loss, and ``GliZNetLoss`` builds and combines them.
"""

from .alignment import AlignmentLoss, AlignmentLossConfig
from .base import LossConfig
from .config import GliZNetLossConfig
from .focal import FocalLoss, FocalLossConfig
from .loss import GliZNetLoss
from .registry import DEFAULT_LOSSES, LOSS_REGISTRY, get_loss_class
from .repulsion import RepulsionLoss, RepulsionLossConfig
from .softmax import SoftmaxLoss, SoftmaxLossConfig

__all__ = [
    "DEFAULT_LOSSES",
    "LOSS_REGISTRY",
    "AlignmentLoss",
    "AlignmentLossConfig",
    "FocalLoss",
    "FocalLossConfig",
    "GliZNetLoss",
    "GliZNetLossConfig",
    "LossConfig",
    "RepulsionLoss",
    "RepulsionLossConfig",
    "SoftmaxLoss",
    "SoftmaxLossConfig",
    "get_loss_class",
]
