from dataclasses import dataclass, field


@dataclass
class ModelArgs:
    # Model configuration
    model_name: str = field(
        default="microsoft/mdeberta-v3-base",
        metadata={"help": "Pretrained model name or path"},
    )

    # Architecture parameters
    dropout_rate: float = field(
        default=0.1,
        metadata={"help": "Dropout rate for model"},
    )

    # Loss configuration
    focal_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for focal loss"},
    )
    focal_gamma: float = field(
        default=2.0,
        metadata={
            "help": "Focusing parameter for focal loss (higher = more focus on hard examples)"
        },
    )
    supcon_loss_weight: float = field(
        default=1.0,
        metadata={"help": "Weight for supervised contrastive loss"},
    )
    label_repulsion_weight: float = field(
        default=0.1,
        metadata={
            "help": "Weight for label repulsion loss (prevents embedding collapse)"
        },
    )
    alignment_loss_weight: float = field(
        default=0.0,
        metadata={
            "help": "Weight for cosine alignment loss between text and label embeddings"
        },
    )
    label_reconstruction_weight: float = field(
        default=0.003,
        metadata={
            "help": "Weight for boundary-window label reconstruction "
            "(training-only decoder head). Paper: 0.003; 0.0 disables it."
        },
    )
    reconstruction_corruption_rate: float = field(
        default=0.3,
        metadata={
            "help": "Fraction of label tokens corrupted in the input "
            "(80%% [MASK], 10%% random, 10%% unchanged)"
        },
    )
    reconstruction_min_window: int = field(
        default=3,
        metadata={"help": "Minimum boundary-window width (paper: 3)"},
    )
    reconstruction_max_window: int = field(
        default=12,
        metadata={"help": "Maximum boundary-window width (paper: 12)"},
    )
    reconstruction_max_targets: int = field(
        default=256,
        metadata={
            "help": "Maximum label tokens reconstructed per batch (0 = no cap). "
            "Bounds the V x M vocabulary projection: 2*V*M bytes are retained "
            "until backward."
        },
    )
    reconstruction_dropout: float = field(
        default=0.1,
        metadata={"help": "Dropout applied inside the reconstruction decoder"},
    )
    reconstruction_detach_embeddings: bool = field(
        default=True,
        metadata={
            "help": "Detach the backbone token embeddings in the reconstruction "
            "decoder to avoid tug-of-war with the main objective"
        },
    )
    reconstruction_chunk_size: int = field(
        default=256,
        metadata={
            "help": "Label-token positions decoded per chunk (peak-memory control). "
            "Each chunk allocates V*chunk_size elements."
        },
    )

    supcon_margin: float = field(
        default=0.0,
        metadata={
            "help": "Additive margin for one-vs-negatives loss: negative logits are shifted up "
            "by this value, forcing positives to exceed negatives by at least `m`."
        },
    )
    scoring_method: str = field(
        default="bilinear",
        metadata={"help": "Scoring head: 'bilinear' or 'cosine'"},
    )
    enrich_labels: bool = field(
        default=False,
        metadata={
            "help": "Enable self-attention over [CLS + all labels] before cross-attention scoring."
        },
    )

    losses: list[str] = field(
        default_factory=lambda: ["softmax", "repulsion", "focal", "reconstruction"],
        metadata={
            "help": "Active loss modules. Any subset of: softmax, repulsion, focal, "
            "alignment, reconstruction"
        },
    )

    # Data configuration
    eval_size: float = field(
        default=0.05,
        metadata={"help": "Proportion of training data to use for evaluation"},
    )
    dataset_path: str = field(
        default="alexneakameni/synthetic-classification-dataset",
        metadata={"help": "HuggingFace dataset path"},
    )
    dataset_name: str = field(
        default=None,
        metadata={"help": "Dataset configuration name"},
    )
    max_labels: int = field(
        default=50, metadata={"help": "Maximum number of labels per sample"}
    )
    shuffle_labels: bool = field(
        default=True, metadata={"help": "Shuffle labels (maintains natural proportion)"}
    )
    min_label_length: int = field(
        default=2,
        metadata={"help": "Minimum character length for valid labels"},
    )
    max_extended_ds_size: int = field(
        default=10_000,
        metadata={"help": "Max size of the extended dataset added for training"},
    )
    max_train_samples: int = field(
        default=0,
        metadata={
            "help": "Seeded random subset of the training set (0 = use all). "
            "Runs with the same data_seed share the same subset."
        },
    )
    max_eval_samples: int = field(
        default=0,
        metadata={"help": "Seeded random subset of the validation set (0 = all)."},
    )

    # Tokenizer configuration
    use_fast_tokenizer: bool = field(
        default=True,
        metadata={"help": "Use fast tokenizer if available"},
    )
    model_max_length: int = field(
        default=512,
        metadata={"help": "Maximum sequence length for the model"},
    )
    lab_cls_token: str = field(
        default="[LAB]",
        metadata={"help": "Separator token for labels ([LAB] or ;)"},
    )
    max_tokens_per_span: int = field(
        default=64,
        metadata={"help": "Maximum number of tokens per label span"},
    )
    min_text_tokens: int = field(
        default=10,
        metadata={"help": "Minimum number of tokens reserved for text when truncating"},
    )
    min_label_tokens: int = field(
        default=2,
        metadata={"help": "Minimum number of tokens kept per label when truncating"},
    )

    # Training configuration
    early_stopping_patience: int = field(
        default=3,
        metadata={"help": "Early stopping patience"},
    )

    # Whether to augment the training set with additional datasets
    use_additional_datasets: bool = field(
        default=False,
        metadata={
            "help": "Whether to augment the training set with additional datasets defined in training_data.py"
        },
    )

    # Text augmentation (noise injection for robustness)
    text_augmentation: bool = field(
        default=False,
        metadata={
            "help": "Whether to apply text augmentation to simulate real-world noisy text (typos, missing words, etc.)"
        },
    )
    augmentation_config: str = field(
        default=None,
        metadata={
            "help": "Path to YAML file configuring the augmentation pipeline. "
            "If not provided, uses the default pipeline."
        },
    )
