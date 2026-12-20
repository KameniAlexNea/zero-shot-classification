from transformers import AutoConfig, PretrainedConfig


class GliZNetConfig(PretrainedConfig):
    """Configuration class for GliZNet model.

    Args:
        backbone_model: Name or path of the backbone transformer model
        backbone_config: Backbone model configuration.  Pass explicitly to avoid a
                         network call; resolved lazily at model creation if None.
        dropout_rate: Dropout probability for projections
        lab_token_id: Token ID of the [LAB] separator token (set automatically from tokenizer)
        max_labels: Label count upper bound (compile-time constant, eliminates .item() graph breaks)
        scoring_method: Scoring head: "bilinear" or "cosine"
        enrich_labels: Self-attention over [CLS + all labels] before cross-attention scoring
    """

    model_type = "gliznet"

    def __init__(
        self,
        backbone_model: str = "answerdotai/ModernBERT-base",
        backbone_config: PretrainedConfig | None = None,
        dropout_rate: float = 0.1,
        lab_token_id: int | None = None,
        max_labels: int = 20,
        scoring_method: str = "bilinear",
        enrich_labels: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if max_labels <= 0:
            raise ValueError("max_labels must be a positive integer")

        self.backbone_model = backbone_model
        self.dropout_rate = dropout_rate
        self.lab_token_id = lab_token_id
        self.max_labels = max_labels
        self.scoring_method = scoring_method
        self.enrich_labels = enrich_labels

        # Resolve backbone_config without any network I/O.
        # AutoConfig.from_pretrained() is intentionally NOT called here — config
        # __init__ must be side-effect-free (no network calls, no disk I/O).
        # The model's __init__ resolves it lazily, or callers can pass it explicitly.
        if isinstance(backbone_config, dict):
            backbone_config = AutoConfig.for_model(**backbone_config)
        self.backbone_config = (
            backbone_config  # may be None; resolved at model creation
        )
