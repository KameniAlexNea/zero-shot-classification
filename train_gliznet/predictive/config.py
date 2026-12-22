"""Configuration for GliZNet's predictive (I-JEPA style) training branch."""

from dataclasses import dataclass, field


@dataclass
class PredictiveConfig:
    """Training-only latent prediction (JEPA) configuration.

    Follows I-JEPA / V-JEPA 2.1 on token sequences: the context encoder sees
    only visible tokens, the EMA target encoder sees the full text, and a
    narrow predictor regresses the target encoder's per-token outputs (L1) for
    ``num_target_blocks`` masked blocks. The branch never changes the GliZNet
    inference path; the predictor and target encoder are discarded after
    training.
    """

    hidden_size: int
    # Masking (paper values): M target blocks, each covering a random
    # target_scale fraction of the tokens (blocks may overlap), and one context
    # block covering context_scale of the tokens, minus all target tokens.
    num_target_blocks: int = 4
    target_scale: tuple[float, float] = (0.15, 0.2)
    context_scale: tuple[float, float] = (0.85, 1.0)
    min_context_tokens: int = 4
    max_length: int = 512
    # Narrow self-attention predictor (paper: width 384, depth 6 for ViT-B).
    predictor_layers: int = 6
    predictor_heads: int = 12
    predictor_hidden_size: int = 384
    predictor_dropout: float = 0.0
    # Constant EMA momentum of the target encoder (V-JEPA 2.1: 0.99925).
    target_momentum: float = 0.99925
    loss_weight: float = 0.2

    def __post_init__(self):
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if self.num_target_blocks < 1:
            raise ValueError("num_target_blocks must be at least 1")
        for name in ("target_scale", "context_scale"):
            low, high = getattr(self, name)
            if not 0.0 < low <= high <= 1.0:
                raise ValueError(f"{name} must satisfy 0 < min <= max <= 1")
        if self.min_context_tokens < 1:
            raise ValueError("min_context_tokens must be at least 1")
        if self.max_length <= self.min_context_tokens:
            raise ValueError("max_length must be > min_context_tokens")
        if self.predictor_layers < 1 or self.predictor_heads < 1:
            raise ValueError("predictor_layers and predictor_heads must be >= 1")
        if self.predictor_hidden_size % self.predictor_heads != 0:
            raise ValueError(
                "predictor_hidden_size must be divisible by predictor_heads"
            )
        if not 0.0 <= self.predictor_dropout < 1.0:
            raise ValueError("predictor_dropout must be in [0, 1)")
        if not 0.0 < self.target_momentum < 1.0:
            raise ValueError("target_momentum must be in (0, 1)")
        if self.loss_weight < 0.0:
            raise ValueError("loss_weight must be non-negative")

    @classmethod
    def from_args(cls, args, hidden_size: int) -> "PredictiveConfig":
        """Build from training ``PredictiveArgs`` and the backbone hidden size."""
        return cls(
            hidden_size=hidden_size,
            num_target_blocks=args.jepa_num_target_blocks,
            max_length=args.jepa_max_length,
            predictor_layers=args.jepa_predictor_layers,
            predictor_heads=args.jepa_predictor_heads,
            predictor_hidden_size=args.jepa_predictor_hidden_size,
            target_momentum=args.jepa_target_momentum,
            loss_weight=args.jepa_loss_weight,
        )


@dataclass
class PredictiveArgs:
    """CLI arguments for the predictive JEPA training branch."""

    jepa_enabled: bool = field(
        default=False,
        metadata={"help": "Enable the training-only I-JEPA latent prediction branch."},
    )
    jepa_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight of the latent prediction loss."},
    )
    jepa_num_target_blocks: int = field(
        default=4,
        metadata={"help": "Number of target blocks per text (paper: 4)."},
    )
    jepa_max_length: int = field(
        default=512,
        metadata={"help": "Maximum text-only sequence length for the JEPA branch."},
    )
    jepa_predictor_layers: int = field(
        default=6, metadata={"help": "Self-attention layers in the predictor."}
    )
    jepa_predictor_heads: int = field(
        default=12, metadata={"help": "Attention heads in the predictor."}
    )
    jepa_predictor_hidden_size: int = field(
        default=384, metadata={"help": "Width of the predictor (paper: 384)."}
    )
    jepa_target_momentum: float = field(
        default=0.99925,
        metadata={"help": "Constant EMA momentum (V-JEPA 2.1: 0.99925)."},
    )

    def to_config(self, hidden_size: int) -> PredictiveConfig | None:
        """Build a ``PredictiveConfig`` when the branch is enabled."""
        if not self.jepa_enabled:
            return None
        return PredictiveConfig.from_args(self, hidden_size=hidden_size)
