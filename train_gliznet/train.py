import os
import random
import warnings

import datasets
import torch
from loguru import logger
from transformers import (
    EarlyStoppingCallback,
    HfArgumentParser,
    TrainingArguments,
)

from gliznet.model import GliZNetConfig, GliZNetForSequenceClassification
from gliznet.tokenizer import GliZNETTokenizer
from train_gliznet.augmentation import (
    load_augmentation_pipeline,
    load_label_augmentation_pipeline,
)
from train_gliznet.config.args import ModelArgs
from train_gliznet.config.training_data import additional_datasets
from train_gliznet.data import GliZNetCollator, add_tokenized_function, load_dataset
from train_gliznet.losses import GliZNetLoss, GliZNetLossConfig
from train_gliznet.metrics import compute_metrics
from train_gliznet.predictive import (
    PredictiveArgs,
    PredictiveModule,
    PredictiveTextTransform,
    collate_predictive_fields,
)
from train_gliznet.trainer import GliZNetTrainer
from train_gliznet.training_config import GliZNetDataConfig
from train_gliznet.window import WindowArgs

os.environ["WANDB_PROJECT"] = os.getenv("WANDB_PROJECT", "gliznet")
os.environ["WANDB_WATCH"] = "none"
# os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"

warnings.filterwarnings("ignore", message=".*torch._prims_common.check.*")


def create_model_tokenizer(args: ModelArgs):
    """Create GliZNet model and tokenizer from arguments.

    Args:
        args: ModelArgs containing model configuration

    Returns:
        Tuple of (model, tokenizer)
    """
    # Initialize tokenizer with new API
    tokenizer = GliZNETTokenizer.from_pretrained(
        args.model_name,
        lab_token=args.lab_cls_token,
        model_max_length=args.model_max_length,
        max_tokens_per_span=args.max_tokens_per_span,
        min_text_tokens=args.min_text_tokens,
        min_label_tokens=args.min_label_tokens,
        fix_mistral_regex=True,
    )

    # Load full model (including bilinear head) if resuming from a saved checkpoint
    if os.path.isdir(args.model_name) or args.model_name.startswith("alexneakameni/"):
        config = GliZNetConfig.from_pretrained(
            args.model_name,
            dropout_rate=args.dropout_rate,
            scoring_method=args.scoring_method,
            lab_token_id=tokenizer.lab_token_id,
            max_labels=args.max_labels,
            enrich_labels=args.enrich_labels,
        )
        model = GliZNetForSequenceClassification.from_pretrained(
            args.model_name, config=config
        )
        logger.info(f"Loaded full model from {args.model_name}")
        return model, tokenizer

    # Create GliZNet configuration
    config = GliZNetConfig(
        backbone_model=args.model_name,
        dropout_rate=args.dropout_rate,
        enrich_labels=args.enrich_labels,
        scoring_method=args.scoring_method,
        lab_token_id=tokenizer.lab_token_id,
        max_labels=args.max_labels,
    )
    model = GliZNetForSequenceClassification.from_backbone_pretrained(config, tokenizer)
    logger.info(f"Model configuration: {config.to_dict()}")

    return model, tokenizer


def sample_dataset(ds: datasets.Dataset, max_size: int = 50_000):
    if len(ds) < max_size:
        return ds
    index = list(range(len(ds)))
    rand = random.Random(42)
    rand.shuffle(index)
    return ds.select(index[:max_size])


def add_additional_ds(
    base_ds: datasets.Dataset, max_size: int = 50_000, seed: int = 42
):
    ds = datasets.concatenate_datasets(
        [base_ds]
        + [ds_loader(max_size, seed) for ds_loader in additional_datasets.values()]
    )
    return ds


def resolve_predictive_loss_conflict(
    model_args: ModelArgs, predictive_enabled: bool
) -> None:
    """Disable boundary-window reconstruction when JEPA prediction is enabled."""
    if not predictive_enabled or "reconstruction" not in model_args.losses:
        return
    if model_args.label_reconstruction_weight > 0:
        logger.warning(
            "JEPA predictive learning replaces boundary-window label "
            "reconstruction; disabling reconstruction for this run."
        )
    model_args.losses = [name for name in model_args.losses if name != "reconstruction"]
    model_args.label_reconstruction_weight = 0.0


def seed_everything(seed: int = 42):
    """Set random seed for reproducibility."""
    import random

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


ArgsTuple = tuple[ModelArgs, TrainingArguments, PredictiveArgs, WindowArgs]


def parse_args() -> ArgsTuple:
    """Parse and validate the command-line arguments."""
    parser = HfArgumentParser(
        (ModelArgs, TrainingArguments, PredictiveArgs, WindowArgs)
    )
    model_args, training_args, predictive_args, window_args = (
        parser.parse_args_into_dataclasses()
    )
    if window_args.window_enabled and "reconstruction" in model_args.losses:
        raise ValueError(
            "--window_enabled replaces the 'reconstruction' loss (label-token "
            "corruption); remove 'reconstruction' from --losses."
        )
    return model_args, training_args, predictive_args, window_args


def load_splits(
    model_args: ModelArgs, training_args: TrainingArguments, min_label_length: int
) -> tuple[datasets.Dataset, datasets.Dataset, datasets.Dataset]:
    """Load the train, validation and final benchmark (test) splits."""
    logger.info(f"Loading dataset from {model_args.dataset_path}...")
    # Final benchmark evaluation set
    test_data = load_dataset(
        path="alexneakameni/eval-zero-shot-classification",
        split="test",
        min_label_length=min_label_length,
    )
    # Validation: ZSHOT-HARDSET-v2 test split
    val_data = load_dataset(
        path="alexneakameni/ZSHOT-HARDSET-v2",
        name=model_args.dataset_name,
        split="test",
        min_label_length=min_label_length,
    )
    # Training: train + train_fixed splits + optional additional datasets
    train_data = datasets.concatenate_datasets(
        [
            load_dataset(
                path=model_args.dataset_path,
                name=model_args.dataset_name,
                split=split,
                min_label_length=min_label_length,
            )
            for split in ("train", "train_fixed")
        ]
    )
    # shuffle() returns a new dataset; the result must be kept.
    train_data = train_data.shuffle(
        seed=training_args.data_seed, writer_batch_size=50000
    )
    if 0 < model_args.max_train_samples < len(train_data):
        train_data = train_data.select(range(model_args.max_train_samples))
    if 0 < model_args.max_eval_samples < len(val_data):
        val_data = val_data.shuffle(seed=training_args.data_seed).select(
            range(model_args.max_eval_samples)
        )
    size_before = len(train_data)
    if model_args.use_additional_datasets and model_args.max_extended_ds_size > 0:
        train_data = add_additional_ds(
            train_data, model_args.max_extended_ds_size, training_args.data_seed
        )
    logger.info(
        f"Dataset loaded - Train: {len(train_data)} with "
        f"{len(train_data) - size_before} added, Val: {len(val_data)}, "
        f"Test: {len(test_data)}"
    )
    return train_data, val_data, test_data


def label_reconstruction_enabled(model_args: ModelArgs, tokenizer) -> bool:
    """Whether the legacy label-corruption reconstruction loss is active."""
    enabled = (
        "reconstruction" in model_args.losses
        and model_args.label_reconstruction_weight > 0
    )
    if enabled and tokenizer.mask_token_id is None:
        raise ValueError("Label reconstruction requires a tokenizer with a mask token.")
    if enabled and model_args.reconstruction_corruption_rate <= 0:
        raise ValueError(
            "Set reconstruction_corruption_rate > 0 to enable label "
            "reconstruction masking."
        )
    return enabled


def build_datasets(
    model_args: ModelArgs,
    training_args: TrainingArguments,
    tokenizer,
    data_config: GliZNetDataConfig,
    predictive_config,
):
    """Tokenize the splits; augmentation and JEPA fields apply to train only."""
    train_data, val_data, test_data = load_splits(
        model_args, training_args, data_config.min_label_length
    )
    logger.info("Tokenizing datasets...")
    reconstruction = label_reconstruction_enabled(model_args, tokenizer)

    aug_pipeline = None
    if model_args.text_augmentation:
        aug_pipeline = load_augmentation_pipeline(model_args.augmentation_config)
        logger.info(f"Text augmentation enabled: {aug_pipeline!r}")
    train_label_pipeline = load_label_augmentation_pipeline(
        config_path=model_args.augmentation_config,
        max_labels=data_config.max_labels,
    )
    logger.info(f"Train label augmentation: {train_label_pipeline!r}")

    train_dataset = add_tokenized_function(
        hf_dataset=train_data,
        tokenizer=tokenizer,
        max_labels=data_config.max_labels,
        shuffle_labels=data_config.shuffle_labels,
        as_transform=True,
        augmentation_pipeline=aug_pipeline,
        label_augmentation_pipeline=train_label_pipeline,
        mask_token_id=(tokenizer.mask_token_id if reconstruction else None),
        reconstruction_corruption_rate=model_args.reconstruction_corruption_rate,
        vocab_size=len(tokenizer.tokenizer),
        text_feature_builders=(
            [PredictiveTextTransform(tokenizer, predictive_config)]
            if predictive_config is not None
            else []
        ),
    )
    # Validation and test: no augmentation, labels kept in order.
    val_dataset, test_dataset = (
        add_tokenized_function(
            hf_dataset=data,
            tokenizer=tokenizer,
            shuffle_labels=False,
            max_labels=data_config.max_labels,
            as_transform=True,
        )
        for data in (val_data, test_data)
    )
    logger.info("Datasets tokenized successfully")
    return train_dataset, val_dataset, test_dataset


def build_trainer(
    model,
    tokenizer,
    model_args: ModelArgs,
    training_args: TrainingArguments,
    predictive_config,
    window_args: WindowArgs,
    train_dataset,
    val_dataset,
) -> GliZNetTrainer:
    """Assemble the loss, training-only branches, collator and trainer."""
    hidden_size = model.config.backbone_config.hidden_size
    callbacks = []
    if model_args.early_stopping_patience > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=model_args.early_stopping_patience
            )
        )
        logger.info(
            f"Early stopping enabled with patience={model_args.early_stopping_patience}"
        )

    loss_config = GliZNetLossConfig.from_args(model_args, hidden_size=hidden_size)
    logger.info(f"Loss config: {loss_config}")

    predictive_module = None
    if predictive_config is not None:
        predictive_module = PredictiveModule(
            online_backbone=model.backbone, config=predictive_config
        )
        logger.info("Predictive JEPA branch enabled (training-only).")

    window_module = window_args.build(
        model,
        special_token_ids=[
            *tokenizer.tokenizer.all_special_ids,
            tokenizer.lab_token_id,
        ],
    )
    if window_module is not None:
        logger.info(
            "Boundary-window reconstruction enabled (training-only, "
            f"lambda={window_args.window_loss_weight})."
        )

    # One collator for train and eval: JEPA fields only exist in the train split
    # and collate_predictive_fields returns {} when they are absent.
    data_collator = GliZNetCollator(
        [collate_predictive_fields] if predictive_config is not None else []
    )
    return GliZNetTrainer(
        model=model,
        loss_fn=GliZNetLoss.from_config(loss_config),
        predictive=predictive_module,
        window=window_module,
        processing_class=tokenizer.tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
        compute_metrics=compute_metrics,
    )


def train_evaluate_save(
    trainer: GliZNetTrainer, tokenizer, test_dataset, output_dir: str
) -> None:
    """Train, evaluate on the benchmark and export the inference model."""
    args = trainer.args
    logger.info("=" * 60)
    logger.info("Starting training...")
    logger.info(f"Total epochs: {args.num_train_epochs}")
    logger.info(f"Batch size per device: {args.per_device_train_batch_size}")
    logger.info(f"Learning rate: {args.learning_rate}")
    logger.info("=" * 60)
    try:
        trainer.train()
        logger.info("✓ Training completed successfully")
    except Exception as e:
        logger.error(f"✗ Training failed: {e}")
        raise

    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset, metric_key_prefix="test")
    logger.info(f"Test results: {test_results}")

    final_model_path = os.path.join(output_dir, "final_model")
    logger.info(f"Saving final model to {final_model_path}...")
    os.makedirs(final_model_path, exist_ok=True)
    trainer.save_inference_model(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    logger.info("✓ Model and tokenizer saved successfully")


def main():
    logger.info(f"Starting GliZNet training process (PID: {os.getpid()})")
    model_args, training_args, predictive_args, window_args = parse_args()
    seed_everything(training_args.data_seed)
    logger.info(
        f"Seed {training_args.data_seed} | device "
        f"{'cuda' if torch.cuda.is_available() else 'cpu'} | model "
        f"{model_args.model_name} | max length {model_args.model_max_length}"
    )

    model, tokenizer = create_model_tokenizer(model_args)
    logger.info(f"Tokenizer vocab size: {len(tokenizer)}")
    logger.info(f"Model parameters: {model.num_parameters():,}")

    predictive_config = predictive_args.to_config(
        hidden_size=model.config.backbone_config.hidden_size
    )
    resolve_predictive_loss_conflict(model_args, predictive_config is not None)
    if predictive_config is not None:
        logger.info(f"Predictive JEPA config: {predictive_config}")

    data_config = GliZNetDataConfig(
        max_labels=model_args.max_labels,
        shuffle_labels=model_args.shuffle_labels,
        min_label_length=model_args.min_label_length,
    )
    logger.info(f"Data config: {data_config}")
    train_dataset, val_dataset, test_dataset = build_datasets(
        model_args, training_args, tokenizer, data_config, predictive_config
    )

    os.makedirs(training_args.output_dir, exist_ok=True)
    logger.info(f"Output directory: {training_args.output_dir}")
    trainer = build_trainer(
        model,
        tokenizer,
        model_args,
        training_args,
        predictive_config,
        window_args,
        train_dataset,
        val_dataset,
    )
    train_evaluate_save(trainer, tokenizer, test_dataset, training_args.output_dir)


if __name__ == "__main__":
    main()
