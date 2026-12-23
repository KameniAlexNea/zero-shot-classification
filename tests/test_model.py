"""
Pytest tests for gliznet model: forward pass and GliZNetLoss.
"""

from collections import namedtuple

import pytest
import torch
from torch import nn
from transformers import AutoModel, BertConfig

from gliznet.model import GliZNetConfig, GliZNetForSequenceClassification
from gliznet.model.aggregator import LabelAggregator
from train_gliznet.losses import GliZNetLoss, GliZNetLossConfig

# ──────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ──────────────────────────────────────────────────────────────────────────────


class DummyEncoder(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.config = namedtuple("cfg", ("hidden_size",))(hidden_size)
        self.embedding = nn.Embedding(30522, hidden_size)

    def get_input_embeddings(self):
        return self.embedding

    def forward(
        self,
        input_ids,
        attention_mask=None,
        return_dict=True,
        output_attentions=False,
        *args,
        **kwargs,
    ):
        batch, seq_len = input_ids.shape
        last_hidden_state = (
            input_ids.unsqueeze(-1).repeat(1, 1, self.config.hidden_size).float()
            / 1000.0
        )
        num_heads = 12
        num_layers = 12
        attentions = None
        if output_attentions:
            dummy_attention = torch.ones(batch, num_heads, seq_len, seq_len) / seq_len
            if attention_mask is not None:
                mask = (
                    attention_mask.unsqueeze(1)
                    .unsqueeze(2)
                    .expand(batch, num_heads, seq_len, seq_len)
                )
                dummy_attention = dummy_attention * mask
                dummy_attention = dummy_attention / (
                    dummy_attention.sum(dim=-1, keepdim=True) + 1e-8
                )
            attentions = tuple([dummy_attention for _ in range(num_layers)])
        if return_dict:
            return namedtuple("out", ("last_hidden_state", "attentions"))(
                last_hidden_state, attentions
            )
        return last_hidden_state


HIDDEN = 8
INPUT_IDS = torch.tensor([[101, 1012, 1013, 1014], [101, 1016, 1013, 0]])
ATTN = torch.where(INPUT_IDS > 0, 1, 0)
LMASK = torch.tensor([[0, 0, 1, 0], [0, 0, 1, 0]])
LABELS = torch.tensor([[1.0, -100], [0.0, -100]])

# Use a lab_token_id that appears in INPUT_IDS for the [LAB] token mode
LAB_TOKEN_ID = 1013


def _tiny_backbone_cfg(**overrides) -> BertConfig:
    """Tiny BertConfig — no network I/O, near-instant model allocation."""
    defaults = {
        "hidden_size": HIDDEN,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "intermediate_size": 32,
        "vocab_size": 30522,
        "max_position_embeddings": 128,
    }
    defaults.update(overrides)
    return BertConfig(**defaults)


def _make_model(**overrides):
    cfg = GliZNetConfig(
        backbone_model="bert-base-uncased",
        backbone_config=_tiny_backbone_cfg(),
        lab_token_id=LAB_TOKEN_ID,
        **overrides,
    )
    model = GliZNetForSequenceClassification(cfg)
    model.backbone = DummyEncoder(HIDDEN)
    model.config.backbone_config = namedtuple("cfg", ("hidden_size",))(HIDDEN)
    model.aggregator = LabelAggregator(model.config)
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Core forward pass
# ──────────────────────────────────────────────────────────────────────────────


class TestForwardPass:
    def test_forward_returns_sparse_logits(self):
        model = _make_model()
        out = model(input_ids=INPUT_IDS, attention_mask=ATTN, lmask=LMASK)
        assert "logits" in out
        assert out.batch_indices is None
        assert out.hidden_states is None

    def test_return_stats_exposes_training_outputs(self):
        model = _make_model()
        out = model(
            input_ids=INPUT_IDS,
            attention_mask=ATTN,
            lmask=LMASK,
            return_stats=True,
        )
        n_spans = out.logits.shape[0]
        assert out.batch_indices.shape == (n_spans,)
        assert out.label_ids.shape == (n_spans,)
        assert out.label_embeddings.shape == (n_spans, HIDDEN)
        assert out.text_embeddings.shape == (n_spans, HIDDEN)
        assert out.hidden_states.shape == (*INPUT_IDS.shape, HIDDEN)

    def test_logits_shape(self):
        model = _make_model()
        out = model(input_ids=INPUT_IDS, attention_mask=ATTN, lmask=LMASK)
        assert out["logits"].shape == (2, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Custom tokens & embedding resize
# ──────────────────────────────────────────────────────────────────────────────


class TestCustomTokens:
    @pytest.fixture
    def tokenizer(self):
        from gliznet.tokenizer import GliZNETTokenizer

        return GliZNETTokenizer.from_pretrained("bert-base-uncased", lab_token="[LAB]")

    def _make(self, tokenizer, **kwargs):
        cfg = GliZNetConfig(
            backbone_model="bert-base-uncased",
            backbone_config=_tiny_backbone_cfg(),
            lab_token_id=tokenizer.lab_token_id,
            **kwargs,
        )
        model = GliZNetForSequenceClassification(cfg)
        model.resize_token_embeddings(len(tokenizer))
        return model

    def _swap(self, model):
        model.backbone = DummyEncoder(HIDDEN)
        model.config.backbone_config = namedtuple("cfg", ("hidden_size",))(HIDDEN)
        model.aggregator = LabelAggregator(model.config)
        return model

    def test_resize_token_embeddings(self):
        cfg = GliZNetConfig(
            backbone_model="bert-base-uncased",
            backbone_config=_tiny_backbone_cfg(vocab_size=100),
        )
        model = GliZNetForSequenceClassification(cfg)
        orig_size = model.config.backbone_config.vocab_size  # 100
        new_size = orig_size + 5
        model.resize_token_embeddings(new_size)
        assert model.config.backbone_config.vocab_size == new_size
        assert model.backbone.get_input_embeddings().num_embeddings == new_size

    def test_lab_token_id_set(self, tokenizer):
        cfg = GliZNetConfig(
            backbone_model="bert-base-uncased",
            backbone_config=_tiny_backbone_cfg(),
            lab_token_id=tokenizer.lab_token_id,
        )
        model = GliZNetForSequenceClassification(cfg)
        assert model.config.lab_token_id == tokenizer.lab_token_id

    def test_forward_lab_token_mode(self, tokenizer):
        model = self._swap(self._make(tokenizer))
        batch = tokenizer.tokenize("Test text", ["positive", "negative"])
        with torch.no_grad():
            out = model(
                input_ids=batch["input_ids"].unsqueeze(0),
                attention_mask=batch["attention_mask"].unsqueeze(0),
                lmask=batch["lmask"].unsqueeze(0),
            )
        assert out.logits is not None
        assert out.logits.numel() > 0

    def test_batch_inference_scores_bounded(self, tokenizer):
        model = self._swap(self._make(tokenizer))
        texts = ["Great movie!", "Terrible film."]
        labels = [["positive", "negative"], ["good", "bad"]]
        batch = tokenizer(list(zip(texts, labels)), return_tensors="pt")
        with torch.no_grad():
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                lmask=batch["lmask"],
            )
        scores = torch.sigmoid(out["logits"])
        assert scores.numel() > 0
        assert (scores >= 0.0).all()
        assert (scores <= 1.0).all()


# ──────────────────────────────────────────────────────────────────────────────
# Backbone weight integrity
# ──────────────────────────────────────────────────────────────────────────────


class TestBackboneWeightIntegrity:
    MODEL_NAME = "bert-base-uncased"

    @pytest.fixture(scope="class")
    @classmethod
    def models(cls):
        from gliznet.tokenizer import GliZNETTokenizer

        tokenizer = GliZNETTokenizer.from_pretrained(cls.MODEL_NAME)
        config = GliZNetConfig(backbone_model=cls.MODEL_NAME)
        gliznet = GliZNetForSequenceClassification.from_backbone_pretrained(
            config, tokenizer=tokenizer
        )
        gliznet.eval()
        automodel = AutoModel.from_pretrained(cls.MODEL_NAME)
        automodel.eval()
        return gliznet, automodel

    def test_backbone_matches_automodel(self, models):
        gliznet, automodel = models
        ids = torch.tensor([[101, 7592, 102]])
        mask = torch.ones_like(ids)
        with torch.no_grad():
            gout = gliznet.backbone(
                input_ids=ids, attention_mask=mask, return_dict=True
            )
            aout = automodel(input_ids=ids, attention_mask=mask, return_dict=True)
        assert torch.allclose(
            gout.last_hidden_state, aout.last_hidden_state, atol=1e-5
        ), "GliZNet backbone hidden states differ from standalone AutoModel"


# ──────────────────────────────────────────────────────────────────────────────
# GliZNetLoss
# ──────────────────────────────────────────────────────────────────────────────


def _default_config(**overrides):
    cfg = GliZNetLossConfig(
        hidden_size=HIDDEN,
        losses=["softmax", "repulsion", "focal", "alignment"],
        label_reconstruction_weight=0.0,
        focal_loss_weight=1.0,
        supcon_loss_weight=1.0,
        label_repulsion_weight=0.0,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _make_loss_inputs(batch=2, n_labels=3, n_pos_per_sample=1):
    """Build minimal tensors to call GliZNetLoss.forward()."""
    # Each sample has n_labels label slots; assign label_ids 1..n_labels
    n_spans = batch * n_labels
    logits = torch.randn(n_spans, 1)
    batch_indices = torch.repeat_interleave(torch.arange(batch), n_labels)
    label_ids = torch.tile(torch.arange(1, n_labels + 1), (batch,))
    label_embeddings = torch.randn(n_spans, 8)

    labels = torch.zeros(batch, n_labels)
    for i in range(batch):
        for j in range(n_pos_per_sample):
            labels[i, j % n_labels] = 1.0

    return logits, labels, batch_indices, label_ids, label_embeddings


class TestGliZNetLoss:
    def _total(self, out: dict, cfg=None) -> torch.Tensor:
        """Use the pre-computed weighted total from the loss dict."""
        return out["total"]

    def test_returns_dict(self):
        loss_fn = GliZNetLoss.from_config(_default_config())
        args = _make_loss_inputs()
        out = loss_fn(*args)
        assert isinstance(out, dict)
        assert {"softmax", "repulsion", "focal", "total"}.issubset(out.keys())
        for v in out.values():
            assert v.dim() == 0
        assert self._total(out).item() >= 0.0

    def test_non_negative(self):
        loss_fn = GliZNetLoss.from_config(_default_config())
        cfg = _default_config()
        for _ in range(5):
            out = loss_fn(*_make_loss_inputs())
            assert self._total(out, cfg).item() >= 0.0

    def test_finite(self):
        loss_fn = GliZNetLoss.from_config(_default_config())
        out = loss_fn(*_make_loss_inputs())
        assert torch.isfinite(self._total(out))

    def test_softmax_only(self):
        cfg = _default_config(focal_loss_weight=0.0, supcon_loss_weight=1.0)
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs())
        assert torch.isfinite(self._total(out, cfg))
        assert self._total(out, cfg).item() >= 0.0

    def test_focal_only(self):
        cfg = _default_config(focal_loss_weight=1.0, supcon_loss_weight=0.0)
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs())
        assert torch.isfinite(self._total(out, cfg))
        assert self._total(out, cfg).item() >= 0.0

    def test_repulsion_enabled(self):
        cfg = _default_config(label_repulsion_weight=0.1)
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs(batch=2, n_labels=3))
        assert torch.isfinite(self._total(out, cfg))
        assert self._total(out, cfg).item() >= 0.0

    def test_all_losses_disabled_returns_zero(self):
        cfg = _default_config(
            focal_loss_weight=0.0,
            supcon_loss_weight=0.0,
            label_repulsion_weight=0.0,
        )
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs())
        assert self._total(out, cfg).item() == pytest.approx(0.0)

    def test_no_positives_returns_zero_supcon(self):
        """Samples with no positive labels → softmax loss should be 0 (skipped)."""
        cfg = _default_config(focal_loss_weight=0.0, supcon_loss_weight=1.0)
        loss_fn = GliZNetLoss.from_config(cfg)
        logits, labels, batch_indices, label_ids, embs = _make_loss_inputs()
        labels_no_pos = torch.zeros_like(labels)
        out = loss_fn(logits, labels_no_pos, batch_indices, label_ids, embs)
        assert out["softmax"].item() == pytest.approx(0.0, abs=1e-6)

    def test_empty_logits_returns_zero(self):
        loss_fn = GliZNetLoss.from_config(_default_config())
        empty_logits = torch.zeros(0, 1)
        empty_labels = torch.zeros(2, 3)
        empty_batch = torch.zeros(0, dtype=torch.long)
        empty_ids = torch.zeros(0, dtype=torch.long)
        empty_embs = torch.zeros(0, 8)
        out = loss_fn(empty_logits, empty_labels, empty_batch, empty_ids, empty_embs)
        assert self._total(out).item() == pytest.approx(0.0, abs=1e-6)

    def test_perfect_scores_lower_loss_than_random(self):
        """Logits that perfectly separate positives from negatives should give lower loss."""
        cfg = _default_config()
        loss_fn = GliZNetLoss.from_config(cfg)
        _, labels, batch_indices, label_ids, embs = _make_loss_inputs(
            batch=4, n_labels=4
        )

        # Perfect scores: positives at +10, negatives at -10
        perfect_logits = torch.where(
            labels[batch_indices, label_ids - 1].unsqueeze(-1) > 0.5,
            torch.tensor(10.0),
            torch.tensor(-10.0),
        )
        random_logits = torch.randn_like(perfect_logits)

        loss_perfect = self._total(
            loss_fn(perfect_logits, labels, batch_indices, label_ids, embs), cfg
        )
        loss_random = self._total(
            loss_fn(random_logits, labels, batch_indices, label_ids, embs), cfg
        )

        assert loss_perfect.item() < loss_random.item()

    def test_gradients_flow(self):
        """Loss must provide gradients to logits."""
        cfg = _default_config()
        loss_fn = GliZNetLoss.from_config(cfg)
        logits, labels, batch_indices, label_ids, embs = _make_loss_inputs()
        logits = logits.requires_grad_(True)
        out = loss_fn(logits, labels, batch_indices, label_ids, embs)
        self._total(out, cfg).backward()
        assert logits.grad is not None
        assert logits.grad.isfinite().all()

    @pytest.mark.parametrize("n_labels", [1, 2, 5, 10])
    def test_various_label_counts(self, n_labels):
        cfg = _default_config()
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs(batch=2, n_labels=n_labels))
        assert torch.isfinite(self._total(out, cfg))

    @pytest.mark.parametrize("batch_size", [1, 4, 8])
    def test_various_batch_sizes(self, batch_size):
        cfg = _default_config()
        loss_fn = GliZNetLoss.from_config(cfg)
        out = loss_fn(*_make_loss_inputs(batch=batch_size, n_labels=3))
        assert torch.isfinite(self._total(out, cfg))
        assert self._total(out, cfg).item() >= 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Label reconstruction (decoder head + loss)
# ──────────────────────────────────────────────────────────────────────────────


def _reconstruction_config(**overrides):
    cfg = GliZNetLossConfig(
        hidden_size=HIDDEN,
        losses=["reconstruction"],
        label_reconstruction_weight=0.1,
        reconstruction_min_window=3,
        reconstruction_max_window=6,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def _reconstruction_batch(batch=1, seq_len=16, hidden=8):
    hidden_states = torch.randn(batch, seq_len, hidden, requires_grad=True)
    attention_mask = torch.ones(batch, seq_len, dtype=torch.long)
    reconstruction_mask = torch.zeros(batch, seq_len, dtype=torch.bool)
    reconstruction_targets = torch.full((batch, seq_len), -100, dtype=torch.long)
    # Place targets in the middle so every sampled window has valid boundaries.
    label_pos = torch.arange(4, 8)
    reconstruction_mask[:, label_pos] = True
    reconstruction_targets[:, label_pos] = torch.tensor([11, 12, 13, 14])
    return hidden_states, attention_mask, reconstruction_mask, reconstruction_targets


class TestLabelReconstruction:
    def test_reconstruction_enabled_by_default(self):
        cfg = GliZNetLossConfig(hidden_size=HIDDEN)
        assert "reconstruction" in cfg.losses
        assert cfg.label_reconstruction_weight == pytest.approx(0.003)

    def test_loss_is_finite_and_gradients_flow(self):
        loss_fn = GliZNetLoss.from_config(_reconstruction_config())
        hidden_states, attention_mask, recon_mask, recon_targets = (
            _reconstruction_batch()
        )
        out = loss_fn(
            torch.randn(4, 1),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.tensor([0, 0, 0, 0]),
            torch.tensor([1, 2, 3, 4]),
            torch.randn(4, 8),
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            reconstruction_mask=recon_mask,
            reconstruction_targets=recon_targets,
            token_embedding_weight=torch.randn(32, 8),
        )
        assert "reconstruction" in out
        assert torch.isfinite(out["reconstruction"])
        assert out["reconstruction"].item() > 0.0
        out["reconstruction"].backward()
        assert hidden_states.grad is not None
        assert hidden_states.grad.isfinite().all()

    def test_missing_reconstruction_inputs_returns_zero(self):
        loss_fn = GliZNetLoss.from_config(_reconstruction_config())
        out = loss_fn(
            torch.randn(4, 1),
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.tensor([0, 0, 0, 0]),
            torch.tensor([1, 2, 3, 4]),
            torch.randn(4, 8),
        )
        assert out["reconstruction"].item() == pytest.approx(0.0)

    def test_target_cap_bounds_work(self):
        """The vocabulary projection must only score the capped number of targets."""
        from train_gliznet.losses import LabelReconstructionLoss

        cfg = _reconstruction_config(reconstruction_max_targets=2)
        loss_fn = LabelReconstructionLoss(cfg)

        calls = []

        class _Spy(torch.nn.Module):
            def forward(self, x):
                calls.append(x.shape[0])
                return x

        loss_fn.head = _Spy()

        hidden_states = torch.randn(1, 16, 8)
        attention_mask = torch.ones(1, 16, dtype=torch.long)
        recon_mask = torch.zeros(1, 16, dtype=torch.bool)
        recon_mask[:, 4:12] = True
        recon_targets = torch.full((1, 16), -100, dtype=torch.long)
        recon_targets[:, 4:12] = torch.arange(11, 19)

        out = loss_fn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            reconstruction_mask=recon_mask,
            reconstruction_targets=recon_targets,
            token_embedding_weight=torch.randn(32, 8),
        )
        assert torch.isfinite(out)
        assert calls and max(calls) <= 2

    def test_model_outputs_feed_reconstruction_loss(self):
        model = _make_model()
        reconstruction_mask = LMASK > 0
        reconstruction_targets = torch.full_like(INPUT_IDS, -100)
        reconstruction_targets[reconstruction_mask] = INPUT_IDS[reconstruction_mask]
        out = model(
            input_ids=INPUT_IDS,
            attention_mask=ATTN,
            lmask=LMASK,
            return_stats=True,
        )
        loss_fn = GliZNetLoss.from_config(
            _reconstruction_config(reconstruction_max_window=3)
        )
        loss = loss_fn(
            logits=out.logits,
            labels=LABELS,
            batch_indices=out.batch_indices,
            label_ids=out.label_ids,
            label_embeddings=out.label_embeddings,
            text_embeddings=out.text_embeddings,
            hidden_states=out.hidden_states,
            attention_mask=ATTN,
            reconstruction_targets=reconstruction_targets,
            reconstruction_mask=reconstruction_mask,
            token_embedding_weight=torch.randn(30522, HIDDEN),
        )["total"]
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Trainer-owned loss (train_gliznet)
# ──────────────────────────────────────────────────────────────────────────────


class TestTrainerLoss:
    def _make_trainer(self, tmp_path, **loss_overrides):
        from transformers import TrainingArguments

        from train_gliznet.trainer import GliZNetTrainer

        model = _make_model()
        loss_fn = GliZNetLoss.from_config(_reconstruction_config(**loss_overrides))
        args = TrainingArguments(
            output_dir=str(tmp_path),
            report_to="none",
            save_strategy="no",
            use_cpu=True,
        )
        return GliZNetTrainer(model=model, loss_fn=loss_fn, args=args)

    def _inputs(self):
        reconstruction_mask = LMASK > 0
        reconstruction_targets = torch.full_like(INPUT_IDS, -100)
        reconstruction_targets[reconstruction_mask] = INPUT_IDS[reconstruction_mask]
        return {
            "input_ids": INPUT_IDS,
            "attention_mask": ATTN,
            "lmask": LMASK,
            "labels": LABELS,
            "reconstruction_targets": reconstruction_targets,
            "reconstruction_mask": reconstruction_mask,
        }

    def test_compute_loss_and_dense_logits(self, tmp_path):
        trainer = self._make_trainer(tmp_path, reconstruction_max_window=3)
        assert trainer.label_names == ["labels"]
        trainer.model.train()

        loss, outputs = trainer.compute_loss(
            trainer.model, dict(self._inputs()), return_outputs=True
        )
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0
        assert outputs["logits"].shape == LABELS.shape

        loss.backward()
        assert any(p.grad is not None for p in trainer.loss_fn.parameters())

        optimizer = trainer.create_optimizer()
        n_optimizer_params = sum(len(g["params"]) for g in optimizer.param_groups)
        assert n_optimizer_params == sum(
            1 for p in trainer.model.parameters() if p.requires_grad
        )

    def test_trainer_scales_loss_for_gradient_accumulation(self, tmp_path):
        # forward() takes **_, so without accepts_loss_kwargs=False the Trainer
        # assumes the loss is already normalised and skips dividing by the
        # gradient accumulation steps (losses and gradients get summed).
        trainer = self._make_trainer(tmp_path)
        assert trainer.model_accepts_loss_kwargs is False

    def test_compute_loss_requires_loss_fn(self, tmp_path):
        from transformers import TrainingArguments

        from train_gliznet.trainer import GliZNetTrainer

        model = _make_model()
        args = TrainingArguments(
            output_dir=str(tmp_path),
            report_to="none",
            save_strategy="no",
            use_cpu=True,
        )
        trainer = GliZNetTrainer(model=model, args=args)
        with pytest.raises(RuntimeError, match="requires a loss_fn"):
            trainer.compute_loss(trainer.model, dict(self._inputs()))
