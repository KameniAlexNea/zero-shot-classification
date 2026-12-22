"""Configuration for GliZNet's predictive (JEPA-style) training branch."""

from dataclasses import dataclass, field

VALID_MASK_UNITS = ("sentence", "token")
VALID_LOSS_TYPES = ("cosine", "smooth_l1")
VALID_QUERY_MODES = ("mask_token", "position")
VALID_TARGET_MODES = ("full", "isolated")


@dataclass
class PredictiveConfig:
    """Training-only latent prediction (JEPA) configuration.

    The predictive branch never changes the GliZNet inference path: the
    predictor, EMA target encoder, and regularization terms are discarded after
    training.
    """

    hidden_size: int
    mask_ratio: float = 0.35
    mask_unit: str = "sentence"
    min_context_tokens: int = 8
    min_target_tokens: int = 2
    max_target_spans: int = 4
    max_length: int = 512
    max_target_positions: int = 512
    predictor_layers: int = 2
    predictor_heads: int = 8
    predictor_hidden_size: int = 512
    predictor_dropout: float = 0.1
    target_momentum_start: float = 0.99
    target_momentum_end: float = 0.9999
    loss_type: str = "cosine"
    loss_weight: float = 0.2
    # VICReg terms on L2-normalised predictions scaled by sqrt(D); off by
    # default because the classification loss and EMA already prevent collapse.
    variance_weight: float = 0.0
    covariance_weight: float = 0.0
    variance_gamma: float = 1.0
    batch_fraction: float = 0.25
    # How the predictor locates each hidden span:
    #   mask_token: each span is replaced by one [MASK] in the context and the
    #               query is that token's contextual hidden state.
    #   position:   spans are deleted and the query is a learned embedding of
    #               the span centre index in the original text (legacy).
    query_mode: str = "mask_token"
    # How target latents are produced by the EMA encoder:
    #   full:     encode the full unmasked text, mean-pool each span (I-JEPA).
    #   isolated: encode each span alone (legacy).
    target_mode: str = "full"
    # Average the top-k EMA encoder layers as the target (data2vec).
    target_layers: int = 1
    # Parameter-free LayerNorm on each target layer before averaging.
    target_layer_norm: bool = True
    # EMA momentum of the running target centre subtracted before the loss;
    # removes the direction shared by all targets. 0 disables centering.
    target_center_momentum: float = 0.9

    def __post_init__(self):
        if self.hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        if not 0.0 < self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must be in (0, 1)")
        if self.mask_unit not in VALID_MASK_UNITS:
            raise ValueError(
                f"Unknown mask_unit '{self.mask_unit}'. Available: {VALID_MASK_UNITS}"
            )
        if self.min_context_tokens < 1:
            raise ValueError("min_context_tokens must be at least 1")
        if self.min_target_tokens < 1:
            raise ValueError("min_target_tokens must be at least 1")
        if self.max_target_spans < 1:
            raise ValueError("max_target_spans must be at least 1")
        if self.max_length < self.min_context_tokens + self.min_target_tokens:
            raise ValueError(
                "max_length must be >= min_context_tokens + min_target_tokens"
            )
        if self.max_target_positions < 1:
            raise ValueError("max_target_positions must be at least 1")
        if self.predictor_layers < 1:
            raise ValueError("predictor_layers must be at least 1")
        if self.predictor_heads < 1:
            raise ValueError("predictor_heads must be at least 1")
        if self.predictor_hidden_size < 1:
            raise ValueError("predictor_hidden_size must be at least 1")
        if self.predictor_hidden_size % self.predictor_heads != 0:
            raise ValueError(
                "predictor_hidden_size must be divisible by predictor_heads"
            )
        if not 0.0 <= self.predictor_dropout < 1.0:
            raise ValueError("predictor_dropout must be in [0, 1)")
        if not 0.0 < self.target_momentum_start < 1.0:
            raise ValueError("target_momentum_start must be in (0, 1)")
        if not 0.0 < self.target_momentum_end < 1.0:
            raise ValueError("target_momentum_end must be in (0, 1)")
        if self.target_momentum_end < self.target_momentum_start:
            raise ValueError("target_momentum_end must be >= target_momentum_start")
        if self.loss_type not in VALID_LOSS_TYPES:
            raise ValueError(
                f"Unknown loss_type '{self.loss_type}'. Available: {VALID_LOSS_TYPES}"
            )
        for name in ("loss_weight", "variance_weight", "covariance_weight"):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be non-negative")
        if self.variance_gamma <= 0.0:
            raise ValueError("variance_gamma must be positive")
        if not 0.0 < self.batch_fraction <= 1.0:
            raise ValueError("batch_fraction must be in (0, 1]")
        if self.query_mode not in VALID_QUERY_MODES:
            raise ValueError(
                f"Unknown query_mode '{self.query_mode}'. Available: {VALID_QUERY_MODES}"
            )
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"Unknown target_mode '{self.target_mode}'. "
                f"Available: {VALID_TARGET_MODES}"
            )
        if self.target_layers < 1:
            raise ValueError("target_layers must be at least 1")
        if not 0.0 <= self.target_center_momentum < 1.0:
            raise ValueError("target_center_momentum must be in [0, 1)")

    @classmethod
    def from_args(cls, args, hidden_size: int) -> "PredictiveConfig":
        """Build from training ``PredictiveArgs`` and the backbone hidden size."""
        return cls(
            hidden_size=hidden_size,
            mask_ratio=args.jepa_mask_ratio,
            mask_unit=args.jepa_mask_unit,
            min_context_tokens=args.jepa_min_context_tokens,
            min_target_tokens=args.jepa_min_target_tokens,
            max_target_spans=args.jepa_max_target_spans,
            max_length=args.jepa_max_length,
            max_target_positions=args.jepa_max_target_positions,
            predictor_layers=args.jepa_predictor_layers,
            predictor_heads=args.jepa_predictor_heads,
            predictor_hidden_size=args.jepa_predictor_hidden_size,
            predictor_dropout=args.jepa_predictor_dropout,
            target_momentum_start=args.jepa_target_momentum_start,
            target_momentum_end=args.jepa_target_momentum_end,
            loss_type=args.jepa_loss_type,
            loss_weight=args.jepa_loss_weight,
            variance_weight=args.jepa_variance_weight,
            covariance_weight=args.jepa_covariance_weight,
            variance_gamma=args.jepa_variance_gamma,
            batch_fraction=args.jepa_batch_fraction,
            query_mode=args.jepa_query_mode,
            target_mode=args.jepa_target_mode,
            target_layers=args.jepa_target_layers,
            target_layer_norm=args.jepa_target_layer_norm,
            target_center_momentum=args.jepa_target_center_momentum,
        )


@dataclass
class PredictiveArgs:
    """CLI arguments for the predictive JEPA training branch."""

    jepa_enabled: bool = field(
        default=False,
        metadata={"help": "Enable the training-only JEPA latent prediction branch."},
    )
    jepa_mask_ratio: float = field(
        default=0.35,
        metadata={"help": "Fraction of text tokens hidden as prediction targets."},
    )
    jepa_mask_unit: str = field(
        default="sentence",
        metadata={"help": "Masking granularity: 'sentence' or 'token'."},
    )
    jepa_min_context_tokens: int = field(
        default=8,
        metadata={"help": "Minimum visible context tokens kept after masking."},
    )
    jepa_min_target_tokens: int = field(
        default=2,
        metadata={"help": "Minimum number of hidden target tokens."},
    )
    jepa_max_target_spans: int = field(
        default=4,
        metadata={"help": "Maximum number of target spans per sample."},
    )
    jepa_max_length: int = field(
        default=512,
        metadata={"help": "Maximum text-only sequence length for the JEPA branch."},
    )
    jepa_max_target_positions: int = field(
        default=512,
        metadata={"help": "Size of the predictor position embedding table."},
    )
    jepa_predictor_layers: int = field(
        default=2, metadata={"help": "Transformer decoder layers in the predictor."}
    )
    jepa_predictor_heads: int = field(
        default=8, metadata={"help": "Attention heads in the predictor."}
    )
    jepa_predictor_hidden_size: int = field(
        default=512, metadata={"help": "Internal width of the predictor."}
    )
    jepa_predictor_dropout: float = field(
        default=0.1, metadata={"help": "Dropout inside the predictor."}
    )
    jepa_target_momentum_start: float = field(
        default=0.99, metadata={"help": "Initial EMA momentum for the target encoder."}
    )
    jepa_target_momentum_end: float = field(
        default=0.9999,
        metadata={"help": "Final cosine-scheduled EMA momentum."},
    )
    jepa_loss_type: str = field(
        default="cosine",
        metadata={"help": "Latent prediction loss: 'cosine' or 'smooth_l1'."},
    )
    jepa_loss_weight: float = field(
        default=0.2,
        metadata={"help": "Weight of the latent prediction loss."},
    )
    jepa_variance_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the VICReg variance term."},
    )
    jepa_covariance_weight: float = field(
        default=0.0,
        metadata={"help": "Weight of the VICReg covariance term."},
    )
    jepa_variance_gamma: float = field(
        default=1.0,
        metadata={
            "help": "Target per-dimension std of sqrt(D)-scaled unit predictions "
            "(1.0 = as spread as isotropic random vectors)."
        },
    )
    jepa_batch_fraction: float = field(
        default=0.25,
        metadata={
            "help": "Fraction of each micro-batch (leading samples) used by the "
            "predictive branch. The branch runs on every step."
        },
    )
    jepa_query_mode: str = field(
        default="mask_token",
        metadata={
            "help": "'mask_token': one [MASK] per hidden span, queried by its "
            "hidden state. 'position': delete spans, query by original index."
        },
    )
    jepa_target_mode: str = field(
        default="full",
        metadata={
            "help": "'full': targets pooled from the EMA encoding of the full "
            "text. 'isolated': each span encoded alone."
        },
    )
    jepa_target_layers: int = field(
        default=1,
        metadata={"help": "Average the top-k EMA encoder layers as targets."},
    )
    jepa_target_layer_norm: bool = field(
        default=True,
        metadata={"help": "Parameter-free LayerNorm on target layers."},
    )
    jepa_target_center_momentum: float = field(
        default=0.9,
        metadata={"help": "EMA momentum of the running target centre (0 disables)."},
    )

    def to_config(self, hidden_size: int) -> PredictiveConfig | None:
        """Build a ``PredictiveConfig`` when the branch is enabled."""
        if not self.jepa_enabled:
            return None
        return PredictiveConfig.from_args(self, hidden_size=hidden_size)
