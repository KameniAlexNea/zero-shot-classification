from transformers import AutoConfig, PretrainedConfig


class GliZNetConfig(PretrainedConfig):
    """Configuration class for GliZNet model.

    Args:
        backbone_model: Name or path of the backbone transformer model
        backbone_config: Backbone model configuration.  Pass explicitly to avoid a
                         network call; resolved lazily at model creation if None.
        dropout_rate: Dropout probability for projections
        lab_token_id: Token ID of the [LAB] separator token (set automatically from tokenizer)
        bce_loss_weight: Weight for binary cross-entropy loss
        focal_loss_weight: Weight for focal loss
        focal_gamma: Focusing parameter for focal loss (higher = more focus on hard examples)
        supcon_loss_weight: Weight for multi-label softmax loss (legacy name; not true SupCon)
        label_repulsion_weight: Weight for VICReg collapse-prevention loss (default 0.0 — disabled).
        alignment_loss_weight: Weight for cosine alignment regularization between text/label embeddings.
        label_reconstruction_weight: Weight for boundary-window label reconstruction
                                     (default 0.003 — the paper's λ).
        reconstruction_corruption_rate: Fraction of label tokens corrupted in the input
                                        (80% [MASK], 10% random, 10% unchanged).
        reconstruction_min_window: Minimum boundary-window width (paper: 3).
        reconstruction_max_window: Maximum boundary-window width (paper: 12).
        reconstruction_max_targets: Maximum label tokens reconstructed per batch
                                    (0 = no cap). Bounds the vocabulary projection cost.
        reconstruction_dropout: Dropout applied inside the reconstruction decoder.
        reconstruction_detach_embeddings: Detach the token embedding matrix in the decoder
                                          (avoids tug-of-war with the main objective).
        reconstruction_chunk_size: Target positions decoded per chunk (peak-memory control).
    """

    model_type = "gliznet"

    def __init__(
        self,
        backbone_model: str = "answerdotai/ModernBERT-base",
        backbone_config: PretrainedConfig | None = None,
        dropout_rate: float = 0.1,
        lab_token_id: int | None = None,
        # Loss weights
        bce_loss_weight: float = 1.0,
        focal_loss_weight: float = 1.0,
        focal_gamma: float = 2.0,
        supcon_loss_weight: float = 1.0,
        label_repulsion_weight: float = 0.0,
        alignment_loss_weight: float = 0.0,
        label_reconstruction_weight: float = 0.003,
        reconstruction_corruption_rate: float = 0.3,
        reconstruction_min_window: int = 3,
        reconstruction_max_window: int = 12,
        reconstruction_max_targets: int = 256,
        reconstruction_dropout: float = 0.1,
        reconstruction_detach_embeddings: bool = True,
        reconstruction_chunk_size: int = 256,
        # One-vs-negatives margin: negatives are shifted up by this value before logsumexp,
        # forcing the model to maintain a gap of at least `m` between positive and negative logits.
        supcon_margin: float = 0.0,
        # Label count upper bound (compile-time constant, eliminates .item() graph breaks)
        max_labels: int = 20,
        # Scoring head: "bilinear"
        scoring_method: str = "bilinear",
        # Self-attention over [CLS + all labels] before cross-attention scoring
        enrich_labels: bool = False,
        # Active loss modules — any subset of LOSS_REGISTRY keys
        losses: list | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if max_labels <= 0:
            raise ValueError("max_labels must be a positive integer")
        if not 0.0 <= reconstruction_corruption_rate <= 1.0:
            raise ValueError("reconstruction_corruption_rate must be in [0.0, 1.0]")
        if reconstruction_min_window < 3:
            raise ValueError("reconstruction_min_window must be at least 3")
        if reconstruction_max_window < reconstruction_min_window:
            raise ValueError(
                "reconstruction_max_window must be >= reconstruction_min_window"
            )
        if reconstruction_max_targets < 0:
            raise ValueError("reconstruction_max_targets must be >= 0")
        if reconstruction_chunk_size <= 0:
            raise ValueError("reconstruction_chunk_size must be a positive integer")

        self.backbone_model = backbone_model
        self.dropout_rate = dropout_rate
        self.lab_token_id = lab_token_id

        # Loss configuration
        self.bce_loss_weight = bce_loss_weight
        self.focal_loss_weight = focal_loss_weight
        self.focal_gamma = focal_gamma
        self.supcon_loss_weight = supcon_loss_weight
        self.label_repulsion_weight = label_repulsion_weight
        self.alignment_loss_weight = alignment_loss_weight
        self.label_reconstruction_weight = label_reconstruction_weight
        self.reconstruction_corruption_rate = reconstruction_corruption_rate
        self.reconstruction_min_window = reconstruction_min_window
        self.reconstruction_max_window = reconstruction_max_window
        self.reconstruction_max_targets = reconstruction_max_targets
        self.reconstruction_dropout = reconstruction_dropout
        self.reconstruction_detach_embeddings = reconstruction_detach_embeddings
        self.reconstruction_chunk_size = reconstruction_chunk_size
        self.supcon_margin = supcon_margin
        self.max_labels = max_labels
        self.scoring_method = scoring_method
        self.enrich_labels = enrich_labels
        self.losses = (
            list(losses)
            if losses is not None
            else ["softmax", "repulsion", "focal", "alignment", "reconstruction"]
        )

        # Resolve backbone_config without any network I/O.
        # AutoConfig.from_pretrained() is intentionally NOT called here — config
        # __init__ must be side-effect-free (no network calls, no disk I/O).
        # The model's __init__ resolves it lazily, or callers can pass it explicitly.
        if isinstance(backbone_config, dict):
            backbone_config = AutoConfig.for_model(**backbone_config)
        self.backbone_config = (
            backbone_config  # may be None; resolved at model creation
        )
