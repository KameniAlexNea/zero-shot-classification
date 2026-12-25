"""Custom Trainer for GliZNet.

Owns the training loss (kept out of the ``gliznet`` model package) and uses
discriminative learning rates: the backbone (pretrained transformer) uses a
lower learning rate while the task-specific head (aggregator, scoring, label
enrichment, and training loss modules) uses a higher one. This follows ULMFiT
(Howard & Ruder, 2018) and GLiClass's practice of separating encoder vs
classifier learning rates.
"""

import torch
from transformers import Trainer
from transformers.utils import logging

logger = logging.get_logger(__name__)

from train_gliznet.predictive import PredictiveEMACallback, pop_predictive_inputs

TRAINING_ONLY_MODULES = ("predictive", "window")
"""Submodules attached for training and left out of the exported classifier."""

HEAD_LR_MULTIPLIER = 10.0
"""Head parameters get `lr * HEAD_LR_MULTIPLIER`."""


class GliZNetTrainer(Trainer):
    """Trainer that computes the GliZNet loss and uses discriminative learning rates.

    Pass ``loss_fn`` (e.g. ``GliZNetLoss.from_config(loss_config)``) to the
    constructor. It is attached to the model as a ``loss_fn`` submodule so its
    parameters are moved to the right device, optimized, synchronized in DDP,
    and saved alongside the model.
    """

    def __init__(
        self,
        *args,
        loss_fn: torch.nn.Module | None = None,
        predictive: torch.nn.Module | None = None,
        window: torch.nn.Module | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # The pure GliZNet model forward has no `labels` parameter, so Trainer's
        # signature inspection cannot discover it. Tell Trainer that batches carry
        # classification labels for evaluation loss/predictions.
        if not self.label_names:
            self.label_names = ["labels"]
        if loss_fn is not None:
            self.model.add_module("loss_fn", loss_fn)
        if predictive is not None:
            self.model.add_module("predictive", predictive)
            self.add_callback(PredictiveEMACallback(predictive))
        if window is not None:
            self.model.add_module("window", window)
        # Detached auxiliary metrics ("jepa/...", "window/...") summed over
        # micro-batches since the last log, with a micro-batch count per prefix.
        self._aux_log_sums: dict[str, torch.Tensor] = {}
        self._aux_log_counts: dict[str, int] = {}
        self._warned_missing_jepa = False

    @property
    def loss_fn(self) -> torch.nn.Module | None:
        return getattr(self.model, "loss_fn", None)

    @property
    def predictive(self) -> torch.nn.Module | None:
        return getattr(self.model, "predictive", None)

    @property
    def window(self) -> torch.nn.Module | None:
        return getattr(self.model, "window", None)

    def save_inference_model(self, output_dir: str) -> None:
        """Save the model without the training-only branches.

        Training checkpoints keep ``predictive`` (predictor + EMA target) and
        ``window`` (reconstruction head); the exported classifier carries neither.
        """
        model = self.accelerator.unwrap_model(self.model)
        detached = {
            name: model._modules.pop(name)
            for name in TRAINING_ONLY_MODULES
            if name in model._modules
        }
        try:
            self.save_model(output_dir)
        finally:
            for name, module in detached.items():
                model.add_module(name, module)

    def _record_aux(self, prefix: str, values: dict[str, torch.Tensor]) -> None:
        for key, value in values.items():
            name = f"{prefix}/{key}"
            value = value.detach().float()
            prev = self._aux_log_sums.get(name)
            self._aux_log_sums[name] = value if prev is None else prev + value
        self._aux_log_counts[prefix] = self._aux_log_counts.get(prefix, 0) + 1

    def _record_jepa(self, jepa: dict) -> None:
        self._record_aux(
            "jepa",
            {"pred": jepa["predictive"], "total": jepa["total"], **jepa["metrics"]},
        )

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        # Only training logs carry "loss"; eval logs are left untouched.
        if self._aux_log_counts and "loss" in logs:
            for name, value in self._aux_log_sums.items():
                count = self._aux_log_counts[name.split("/", 1)[0]]
                logs[name] = round((value / count).item(), 6)
            predictive = self.predictive
            if predictive is not None and "jepa" in self._aux_log_counts:
                logs["jepa/momentum"] = predictive.target_encoder.momentum
            self._aux_log_sums = {}
            self._aux_log_counts = {}
        super().log(logs, start_time)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels", None)
        reconstruction_targets = inputs.pop("reconstruction_targets", None)
        reconstruction_mask = inputs.pop("reconstruction_mask", None)
        predictive_inputs = pop_predictive_inputs(inputs)
        attention_mask = inputs["attention_mask"]

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=attention_mask,
            lmask=inputs["lmask"],
            return_stats=True,
        )

        unwrapped = self.accelerator.unwrap_model(model)
        loss_fn = getattr(unwrapped, "loss_fn", None)
        if loss_fn is None:
            raise RuntimeError(
                "GliZNetTrainer requires a loss_fn; pass loss_fn=GliZNetLoss(...) "
                "when constructing the trainer."
            )

        embeddings = unwrapped.backbone.get_input_embeddings()
        token_embedding_weight = embeddings.weight if embeddings is not None else None

        loss_dict = loss_fn(
            logits=outputs.logits,
            labels=labels,
            batch_indices=outputs.batch_indices,
            label_ids=outputs.label_ids,
            label_embeddings=outputs.label_embeddings,
            text_embeddings=outputs.text_embeddings,
            hidden_states=outputs.hidden_states,
            attention_mask=attention_mask,
            reconstruction_targets=reconstruction_targets,
            reconstruction_mask=reconstruction_mask,
            token_embedding_weight=token_embedding_weight,
        )
        loss = loss_dict["total"]

        predictive = getattr(unwrapped, "predictive", None)
        if (
            predictive is not None
            and predictive_inputs is None
            and model.training
            and not self._warned_missing_jepa
        ):
            logger.warning(
                "Predictive branch attached but the training batch has no JEPA "
                "fields; check text_feature_builders and the data collator."
            )
            self._warned_missing_jepa = True
        if predictive is not None and predictive_inputs is not None:
            jepa = predictive(unwrapped.backbone, **predictive_inputs)
            loss = loss + jepa["total"]
            if model.training:
                self._record_jepa(jepa)

        # Boundary-window reconstruction is a training signal only: eval loss
        # stays the classification loss.
        window = getattr(unwrapped, "window", None)
        if window is not None and model.training:
            win = window(
                hidden_states=outputs.hidden_states,
                input_ids=inputs["input_ids"],
                attention_mask=attention_mask,
                token_embedding_weight=token_embedding_weight,
            )
            loss = loss + win["total"]
            self._record_aux(
                "window",
                {"loss": win["window"], "total": win["total"], **win["metrics"]},
            )

        if not return_outputs:
            return loss

        dense_logits = _dense_logits(outputs, labels)
        return loss, {"loss": loss, "logits": dense_logits}

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        model = self.model
        lr = self.args.learning_rate
        wd = self.args.weight_decay

        # Split parameters: backbone vs everything else (aggregator, loss_fn)
        decay_backbone = []
        no_decay_backbone = []
        decay_head = []
        no_decay_head = []

        no_decay_names = {
            "bias",
            "LayerNorm.weight",
            "layernorm.weight",
            "layer_norm.weight",
        }

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_backbone = name.startswith("backbone.")
            is_no_decay = any(nd in name for nd in no_decay_names)

            if is_backbone:
                if is_no_decay:
                    no_decay_backbone.append(param)
                else:
                    decay_backbone.append(param)
            else:
                if is_no_decay:
                    no_decay_head.append(param)
                else:
                    decay_head.append(param)

        head_lr = lr * HEAD_LR_MULTIPLIER

        optimizer_grouped_parameters = [
            {"params": decay_backbone, "lr": lr, "weight_decay": wd},
            {"params": no_decay_backbone, "lr": lr, "weight_decay": 0.0},
            {"params": decay_head, "lr": head_lr, "weight_decay": wd},
            {"params": no_decay_head, "lr": head_lr, "weight_decay": 0.0},
        ]

        from torch.optim import AdamW

        self.optimizer = AdamW(
            optimizer_grouped_parameters,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer


def _dense_logits(outputs, labels: torch.Tensor | None) -> torch.Tensor:
    """Reconstruct dense (B, max_labels) logits from sparse span outputs.

    Unused positions are filled with -100.0 so the Trainer can all_gather
    fixed-shape tensors in DDP eval and ``compute_metrics`` can mask padding.
    """
    logits = outputs.logits
    if labels is None or logits is None or logits.numel() == 0:
        return logits
    batch_size, max_label_cols = labels.shape
    dense = logits.new_full((batch_size, max_label_cols), -100.0)
    col_idx = outputs.label_ids - 1  # 1-indexed → 0-indexed
    in_range = col_idx < max_label_cols
    dense[outputs.batch_indices[in_range], col_idx[in_range]] = logits.squeeze(-1)[
        in_range
    ]
    return dense
