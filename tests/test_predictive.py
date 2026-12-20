"""Tests for the training-only predictive (JEPA) branch."""

import random
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from train_gliznet.predictive import (
    EMATargetEncoder,
    LatentPredictionLoss,
    PredictiveConfig,
    PredictiveModule,
    PredictiveObjective,
    TargetLatentPredictor,
    VICRegRegularizer,
    build_predictive_example,
    collate_predictive,
    cosine_momentum,
    split_sentences,
)
from train_gliznet.predictive.collator import (
    add_predictive_tokenization,
)
from train_gliznet.predictive.masking import PREDICTIVE_KEYS


class FakeTokenizer:
    """Word-level tokenizer with character offsets and unique token IDs."""

    def __init__(self):
        self.vocab: dict[str, int] = {}

    def __call__(
        self,
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=512,
        return_offsets_mapping=False,
    ):
        ids, offsets = [], []
        for match in re.finditer(r"\S+", text):
            word = match.group()
            if word not in self.vocab:
                self.vocab[word] = len(self.vocab) + 10
            ids.append(self.vocab[word])
            offsets.append((match.start(), match.end()))
        ids = ids[:max_length]
        offsets = offsets[:max_length]
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class TinyBackbone(nn.Module):
    def __init__(self, hidden=8, vocab=128):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden)
        self.embedding = nn.Embedding(vocab, hidden)

    def forward(self, input_ids, attention_mask=None, return_dict=True, **kwargs):
        hidden = self.embedding(input_ids)
        if return_dict:
            return SimpleNamespace(last_hidden_state=hidden)
        return (hidden,)


def _config(**overrides):
    defaults = {
        "hidden_size": 8,
        "mask_ratio": 0.35,
        "mask_unit": "sentence",
        "min_context_tokens": 2,
        "min_target_tokens": 2,
        "max_target_spans": 2,
        "max_length": 128,
        "max_target_positions": 32,
        "predictor_layers": 1,
        "predictor_heads": 2,
        "predictor_hidden_size": 16,
        "predictor_dropout": 0.0,
        "projection_dim": None,
        "loss_weight": 0.5,
        "variance_weight": 0.1,
        "covariance_weight": 0.01,
        "batch_fraction": 1.0,
    }
    defaults.update(overrides)
    return PredictiveConfig(**defaults)


def _sample_batch(batch=2, hidden=8):
    context = torch.randint(0, 64, (batch, 4))
    context_mask = torch.ones_like(context)
    target = torch.randint(0, 64, (batch, 2, 3))
    target_mask_attn = torch.ones_like(target)
    positions = torch.tensor([[1, 2] for _ in range(batch)])
    valid = torch.ones((batch, 2), dtype=torch.bool)
    return {
        "jepa_context_input_ids": context,
        "jepa_context_attention_mask": context_mask,
        "jepa_target_input_ids": target,
        "jepa_target_attention_mask": target_mask_attn,
        "jepa_target_positions": positions,
        "jepa_target_mask": valid,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Masking and collation
# ──────────────────────────────────────────────────────────────────────────────


class TestMasking:
    TEXT = "Alpha beta gamma. Delta epsilon zeta. Eta theta iota."

    def test_split_sentences(self):
        spans = split_sentences(self.TEXT)
        assert len(spans) == 3
        assert [self.TEXT[s:e].strip() for s, e in spans] == [
            "Alpha beta gamma.",
            "Delta epsilon zeta.",
            "Eta theta iota.",
        ]

    def test_sentence_masking_hides_whole_sentences(self):
        tokenizer = FakeTokenizer()
        config = _config(mask_unit="sentence")
        sample = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(0)
        )
        assert sample["jepa_target_mask"].any()
        target_ids = sample["jepa_target_input_ids"]
        target_attn = sample["jepa_target_attention_mask"]
        masked_ids = target_ids[target_attn.bool()].tolist()
        context_ids = sample["jepa_context_input_ids"].tolist()
        assert set(masked_ids).isdisjoint(context_ids)
        assert len(context_ids) + len(masked_ids) == 9
        # Every hidden sentence has 3 tokens in this fixture.
        for row in range(target_ids.shape[0]):
            assert int(target_attn[row].sum()) == 3
        assert sample["jepa_target_positions"].tolist()[0] in {1, 4, 7}

    def test_token_masking_is_contiguous_and_keeps_context(self):
        tokenizer = FakeTokenizer()
        config = _config(mask_unit="token", mask_ratio=0.3)
        sample = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(1)
        )
        target_ids = sample["jepa_target_input_ids"]
        target_attn = sample["jepa_target_attention_mask"].bool()
        assert target_ids.shape[0] == 1
        masked = target_ids[0][target_attn[0]].tolist()
        assert len(masked) == 3
        assert len(sample["jepa_context_input_ids"]) == 6

    def test_short_text_returns_empty_target(self):
        tokenizer = FakeTokenizer()
        config = _config(min_context_tokens=4, min_target_tokens=2)
        sample = build_predictive_example("One two", tokenizer, config)
        assert sample["jepa_target_mask"].numel() == 0
        assert sample["jepa_target_input_ids"].shape == (0, 0)

    def test_masking_is_seeded(self):
        tokenizer = FakeTokenizer()
        config = _config(mask_unit="token")
        a = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(42)
        )
        b = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(42)
        )
        for key in sample_keys():
            assert torch.equal(a[key], b[key])

    def test_collate_predictive_pads_ragged_samples(self):
        tokenizer = FakeTokenizer()
        config = _config(min_context_tokens=2, min_target_tokens=2)
        first = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(0)
        )
        short = build_predictive_example(
            "One two three. Four five six.", tokenizer, config, rng=random.Random(0)
        )
        batch = collate_predictive([first, short])
        assert batch["jepa_context_input_ids"].shape == (2, 6)
        assert batch["jepa_target_input_ids"].shape == (2, 1, 3)
        assert batch["jepa_target_mask"].dtype == torch.bool

    def test_collate_predictive_handles_invalid_sample(self):
        tokenizer = FakeTokenizer()
        config = _config(min_context_tokens=4, min_target_tokens=2)
        valid = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(0)
        )
        invalid = build_predictive_example("Too short", tokenizer, config)
        batch = collate_predictive([valid, invalid])
        assert batch["jepa_target_mask"][1].sum().item() == 0
        assert batch["jepa_target_input_ids"].shape[0] == 2

    def test_add_predictive_tokenization(self):
        from datasets import Dataset

        hf_dataset = Dataset.from_dict(
            {"text": [self.TEXT, "One two three. Four five six."]}
        )
        config = _config()
        transformed = add_predictive_tokenization(hf_dataset, FakeTokenizer(), config)
        item = transformed[0]
        assert set(PREDICTIVE_KEYS) <= set(item.keys())
        assert item["jepa_target_mask"].any()


def sample_keys():
    return PREDICTIVE_KEYS


# ──────────────────────────────────────────────────────────────────────────────
# EMA target encoder
# ──────────────────────────────────────────────────────────────────────────────


class TestEMA:
    def test_initial_copy_and_no_grad(self):
        online = TinyBackbone()
        ema = EMATargetEncoder(online, momentum=0.9)
        assert not ema.target.training
        assert all(not p.requires_grad for p in ema.target.parameters())
        for target_param, online_param in zip(
            ema.target.parameters(), online.parameters()
        ):
            assert torch.equal(target_param, online_param)

        output = ema(input_ids=torch.tensor([[1, 2]]))
        assert not output.last_hidden_state.requires_grad

    def test_train_keeps_target_eval(self):
        ema = EMATargetEncoder(TinyBackbone(), momentum=0.9)
        ema.train()
        assert not ema.target.training

    def test_update_applies_momentum_and_copies_buffers(self):
        online = TinyBackbone()
        online.register_buffer("running", torch.tensor([1.0, 2.0]))
        ema = EMATargetEncoder(online, momentum=0.9)
        old = [p.detach().clone() for p in ema.target.parameters()]
        with torch.no_grad():
            for param in online.parameters():
                param.add_(1.0)
            online.running.add_(5.0)

        applied = ema.update(online, momentum=0.8)
        assert applied == pytest.approx(0.8)
        for target_param, old_param, online_param in zip(
            ema.target.parameters(), old, online.parameters()
        ):
            expected = 0.8 * old_param + 0.2 * online_param
            assert torch.allclose(target_param, expected)
        assert torch.equal(ema.target.running, online.running)

    def test_cosine_momentum_schedule(self):
        assert cosine_momentum(0, 10, 0.99, 0.9999) == pytest.approx(0.99)
        assert cosine_momentum(10, 10, 0.99, 0.9999) == pytest.approx(0.9999)
        values = [cosine_momentum(step, 10, 0.99, 0.9999) for step in range(11)]
        assert values == sorted(values)
        assert cosine_momentum(0, None, 0.99, 0.9999) == pytest.approx(0.9999)


# ──────────────────────────────────────────────────────────────────────────────
# Predictor
# ──────────────────────────────────────────────────────────────────────────────


class TestPredictor:
    def test_output_shape_and_ignored_padding(self):
        torch.manual_seed(0)
        config = _config(projection_dim=6, predictor_dropout=0.0)
        predictor = TargetLatentPredictor(config).eval()
        context = torch.randn(2, 4, 8)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])
        positions = torch.tensor([[0, 2], [1, 3]])

        out = predictor(context, mask, positions)
        assert out.shape == (2, 2, 6)

        changed = context.clone()
        changed[:, 3] = torch.randn(2, 8) * 100
        out_changed = predictor(changed, mask, positions)
        assert torch.allclose(out, out_changed, atol=1e-5)

    def test_empty_targets_and_gradients(self):
        config = _config(predictor_dropout=0.0)
        predictor = TargetLatentPredictor(config)
        context = torch.randn(2, 4, 8, requires_grad=True)
        mask = torch.ones(2, 4, dtype=torch.long)
        empty = predictor(context, mask, torch.zeros(2, 0, dtype=torch.long))
        assert empty.shape == (2, 0, config.hidden_size)

        out = predictor(context, mask, torch.tensor([[1], [2]]))
        out.sum().backward()
        assert context.grad is not None
        assert any(p.grad is not None for p in predictor.parameters())


# ──────────────────────────────────────────────────────────────────────────────
# Objectives
# ──────────────────────────────────────────────────────────────────────────────


class TestObjectives:
    def test_cosine_prediction_loss_and_stop_gradient(self):
        config = _config(loss_type="cosine")
        loss_fn = LatentPredictionLoss(config)
        predicted = torch.randn(2, 2, 8, requires_grad=True)
        target = predicted.detach().clone().requires_grad_(True)

        loss = loss_fn(predicted, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
        loss.backward()
        assert predicted.grad is not None
        assert target.grad is None

        opposite = -predicted.detach()
        assert loss_fn(predicted, opposite).item() == pytest.approx(2.0, abs=1e-5)

    def test_prediction_loss_respects_mask(self):
        config = _config(loss_type="cosine")
        loss_fn = LatentPredictionLoss(config)
        predicted = torch.randn(2, 2, 8, requires_grad=True)
        target = torch.randn(2, 2, 8)
        mask = torch.tensor([[True, False], [True, False]])

        loss = loss_fn(predicted, target, mask)
        changed = predicted.detach().clone()
        changed[:, 1] = torch.randn(2, 8) * 10
        loss_changed = loss_fn(changed, target, mask)
        assert torch.allclose(loss.detach(), loss_changed, atol=1e-6)

        empty_mask = torch.zeros(2, 2, dtype=torch.bool)
        zero = loss_fn(predicted, target, empty_mask)
        assert zero.item() == pytest.approx(0.0)
        zero.backward()

    def test_smooth_l1_prediction_loss(self):
        config = _config(loss_type="smooth_l1")
        loss_fn = LatentPredictionLoss(config)
        predicted = torch.randn(2, 2, 8, requires_grad=True)
        target = torch.randn(2, 2, 8)
        loss = loss_fn(predicted, target)
        assert torch.isfinite(loss)
        assert loss.item() > 0.0

    def test_vicreg_penalizes_collapse_and_correlation(self):
        config = _config(variance_gamma=1.0)
        reg = VICRegRegularizer(config)

        collapsed = torch.ones(16, 8)
        collapsed_terms = reg(collapsed)
        assert collapsed_terms["variance"].item() == pytest.approx(1.0)
        assert collapsed_terms["covariance"].item() == pytest.approx(0.0)

        torch.manual_seed(0)
        diverse = torch.randn(64, 8)
        diverse_terms = reg(diverse)
        assert diverse_terms["variance"].item() < collapsed_terms["variance"].item()

        base = torch.randn(64, 1)
        correlated = base.repeat(1, 8)
        correlated_terms = reg(correlated)
        assert (
            correlated_terms["covariance"].item() > diverse_terms["covariance"].item()
        )

    def test_combined_objective_weights(self):
        config = _config()
        objective = PredictiveObjective(config)
        predicted = torch.randn(4, 8, requires_grad=True)
        target = torch.randn(4, 8)
        terms = objective(predicted, target)
        expected = (
            config.loss_weight * terms["predictive"]
            + config.variance_weight * terms["variance"]
            + config.covariance_weight * terms["covariance"]
        )
        assert torch.allclose(terms["total"], expected)
        terms["total"].backward()
        assert predicted.grad is not None


# ──────────────────────────────────────────────────────────────────────────────
# Predictive module and trainer integration
# ──────────────────────────────────────────────────────────────────────────────


class TestPredictiveModule:
    def test_forward_backward_and_frozen_target(self):
        torch.manual_seed(0)
        backbone = TinyBackbone()
        module = PredictiveModule(
            backbone, _config(variance_weight=0.0, covariance_weight=0.0)
        )
        batch = _sample_batch()

        out = module(backbone, **batch)
        assert set(out) == {"predictive", "variance", "covariance", "total"}
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert backbone.embedding.weight.grad is not None
        assert any(p.grad is not None for p in module.predictor.parameters())
        assert all(p.grad is None for p in module.target_encoder.parameters())

    def test_no_valid_targets_returns_zero(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config())
        batch = _sample_batch()
        batch["jepa_target_mask"] = torch.zeros_like(batch["jepa_target_mask"])
        out = module(backbone, **batch)
        assert out["total"].item() == pytest.approx(0.0)

    def test_zero_loss_keeps_trainable_params_in_graph(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config())
        zero = module.zero_loss()
        assert zero.item() == pytest.approx(0.0)
        zero.backward()
        assert all(p.grad is not None for p in module.predictor.parameters())

    def test_update_target_encoder_tracks_online(self):
        online = TinyBackbone()
        module = PredictiveModule(
            online, _config(target_momentum_start=0.9, target_momentum_end=0.9)
        )
        old = [p.detach().clone() for p in module.target_encoder.target.parameters()]
        with torch.no_grad():
            online.embedding.weight.add_(1.0)
        module.update_target_encoder(online, step=0, total_steps=10)
        for target_param, old_param, online_param in zip(
            module.target_encoder.target.parameters(), old, online.parameters()
        ):
            expected = 0.9 * old_param + 0.1 * online_param
            assert torch.allclose(target_param, expected)


class TestObjectiveResolution:
    def test_predictive_disables_reconstruction(self):
        from train_gliznet.config.args import ModelArgs
        from train_gliznet.train import resolve_predictive_loss_conflict

        args = ModelArgs(
            losses=["softmax", "focal", "reconstruction"],
            label_reconstruction_weight=0.003,
        )
        resolve_predictive_loss_conflict(args, predictive_enabled=True)
        assert args.losses == ["softmax", "focal"]
        assert args.label_reconstruction_weight == 0.0

    def test_predictive_keeps_other_losses_and_baseline_keeps_reconstruction(self):
        from train_gliznet.config.args import ModelArgs
        from train_gliznet.train import resolve_predictive_loss_conflict

        baseline = ModelArgs(
            losses=["softmax", "reconstruction"],
            label_reconstruction_weight=0.003,
        )
        resolve_predictive_loss_conflict(baseline, predictive_enabled=False)
        assert baseline.losses == ["softmax", "reconstruction"]
        assert baseline.label_reconstruction_weight == pytest.approx(0.003)

        jepa = ModelArgs(losses=["softmax", "focal"])
        resolve_predictive_loss_conflict(jepa, predictive_enabled=True)
        assert jepa.losses == ["softmax", "focal"]


class TestTrainerIntegration:
    def _make_trainer(self, tmp_path):
        from transformers import TrainingArguments

        from tests.test_model import _make_model
        from train_gliznet.losses import GliZNetLoss, GliZNetLossConfig
        from train_gliznet.trainer import GliZNetTrainer

        model = _make_model()
        hidden = model.backbone.config.hidden_size
        predictive = PredictiveModule(model.backbone, _config(hidden_size=hidden))
        loss_fn = GliZNetLoss.from_config(
            GliZNetLossConfig(
                hidden_size=hidden,
                losses=["softmax"],
                label_reconstruction_weight=0.0,
                focal_loss_weight=0.0,
                supcon_loss_weight=1.0,
                label_repulsion_weight=0.0,
            )
        )
        args = TrainingArguments(
            output_dir=str(tmp_path),
            report_to="none",
            save_strategy="no",
            use_cpu=True,
        )
        return GliZNetTrainer(
            model=model, loss_fn=loss_fn, predictive=predictive, args=args
        )

    def test_compute_loss_and_optimizer_excludes_target(self, tmp_path):
        from tests.test_model import ATTN, INPUT_IDS, LABELS, LMASK

        trainer = self._make_trainer(tmp_path)
        trainer.model.train()
        inputs = {
            "input_ids": INPUT_IDS,
            "attention_mask": ATTN,
            "lmask": LMASK,
            "labels": LABELS,
            **_sample_batch(batch=INPUT_IDS.shape[0]),
        }
        loss, outputs = trainer.compute_loss(
            trainer.model, dict(inputs), return_outputs=True
        )
        assert torch.isfinite(loss)
        assert outputs["logits"].shape == LABELS.shape
        loss.backward()
        assert any(
            p.grad is not None for p in trainer.predictive.predictor.parameters()
        )
        assert all(
            p.grad is None for p in trainer.predictive.target_encoder.parameters()
        )

        optimizer = trainer.create_optimizer()
        optimizer_param_ids = {
            id(p) for group in optimizer.param_groups for p in group["params"]
        }
        target_ids = {id(p) for p in trainer.predictive.target_encoder.parameters()}
        assert optimizer_param_ids.isdisjoint(target_ids)
        assert any(
            id(p) in optimizer_param_ids
            for p in trainer.predictive.predictor.parameters()
        )

    def test_ema_callback_updates_target(self, tmp_path):
        from transformers import TrainerControl, TrainerState

        from train_gliznet.predictive.callback import PredictiveEMACallback

        trainer = self._make_trainer(tmp_path)
        callbacks = [
            cb
            for cb in trainer.callback_handler.callbacks
            if isinstance(cb, PredictiveEMACallback)
        ]
        assert callbacks
        old = [
            p.detach().clone()
            for p in trainer.predictive.target_encoder.target.parameters()
        ]
        with torch.no_grad():
            for param in trainer.model.backbone.parameters():
                param.add_(1.0)
        state = TrainerState(global_step=1, max_steps=10)
        callbacks[0].on_step_end(
            trainer.args, state, TrainerControl(), model=trainer.model
        )
        for target_param, old_param in zip(
            trainer.predictive.target_encoder.target.parameters(), old
        ):
            assert not torch.equal(target_param, old_param)
            assert not target_param.requires_grad
