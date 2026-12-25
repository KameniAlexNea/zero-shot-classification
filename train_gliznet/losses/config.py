"""Training-time loss configuration: which losses run, each with its own config."""

from dataclasses import dataclass, field

from .base import LossConfig
from .registry import DEFAULT_LOSSES, get_loss_class


@dataclass
class GliZNetLossConfig:
    """Training-time loss configuration, independent of the GliZNet model config.

    ``losses`` maps each loss name to its own config (``FocalLossConfig``, ...).
    A list of names is accepted and expanded to each loss's default config.
    """

    hidden_size: int
    max_labels: int = 20
    losses: dict[str, LossConfig] | list[str] = field(
        default_factory=lambda: list(DEFAULT_LOSSES)
    )

    def __post_init__(self):
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if self.max_labels <= 0:
            raise ValueError("max_labels must be a positive integer")
        if isinstance(self.losses, (list, tuple)):
            self.losses = {
                name: get_loss_class(name).config_class() for name in self.losses
            }
        for name, config in self.losses.items():
            expected = get_loss_class(name).config_class
            if not isinstance(config, expected):
                raise TypeError(
                    f"Loss '{name}' expects {expected.__name__}, "
                    f"got {type(config).__name__}"
                )

    @classmethod
    def from_args(cls, args, hidden_size: int) -> "GliZNetLossConfig":
        """Build from training ``ModelArgs``: each loss reads its own flags."""
        return cls(
            hidden_size=hidden_size,
            max_labels=args.max_labels,
            losses={
                name: get_loss_class(name).config_class.from_args(args)
                for name in args.losses
            },
        )
