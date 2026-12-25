"""Base class for per-loss configurations."""

from dataclasses import dataclass


@dataclass
class LossConfig:
    """Configuration shared by every loss: its weight in the total.

    Each loss defines a subclass with its own fields and a ``from_args`` that
    reads them from the training CLI arguments.
    """

    weight: float = 1.0

    @classmethod
    def from_args(cls, args) -> "LossConfig":
        return cls()
