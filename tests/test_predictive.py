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

    cls_token_id = 1
    sep_token_id = 2
    mask_token_id = 3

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
        "loss_weight": 0.5,
        "variance_weight": 0.1,
        "covariance_weight": 0.01,
        "batch_fraction": 1.0,
    }
    defaults.update(overrides)
    return PredictiveConfig(**defaults)


def _sample_batch(batch=2, hidden=8):
    # full: [CLS] t t t t t t [SEP]; spans [1,3) and [4,6) are hidden.
    full = torch.randint(10, 64, (batch, 8))
    context = torch.randint(10, 64, (batch, 6))
    context[:, 1] = 3  # [MASK] for span 0
    context[:, 3] = 3  # [MASK] for span 1
    target = torch.randint(10, 64, (batch, 2, 2))
    return {
        "jepa_context_input_ids": context,
        "jepa_context_attention_mask": torch.ones_like(context),
        "jepa_full_input_ids": full,
        "jepa_full_attention_mask": torch.ones_like(full),
        "jepa_target_spans": torch.tensor([[[1, 3], [4, 6]]] * batch),
        "jepa_target_input_ids": target,
        "jepa_target_attention_mask": torch.ones_like(target),
        "jepa_target_positions": torch.tensor([[1, 3]] * batch),
        "jepa_target_mask": torch.ones((batch, 2), dtype=torch.bool),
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
        # [CLS] + kept tokens + one [MASK] per span + [SEP]
        k = target_ids.shape[0]
        assert context_ids[0] == 1 and context_ids[-1] == 2
        assert len(context_ids) == 2 + (9 - len(masked_ids)) + k
        for row in range(k):
            assert int(target_attn[row].sum()) == 3
        # Every query index points at a [MASK] in the context.
        for pos in sample["jepa_target_positions"].tolist():
            assert context_ids[pos] == 3

    def test_full_text_and_spans_match_isolated_targets(self):
        tokenizer = FakeTokenizer()
        config = _config(mask_unit="sentence")
        sample = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(0)
        )
        full = sample["jepa_full_input_ids"].tolist()
        assert full[0] == 1 and full[-1] == 2 and len(full) == 11
        for row, (start, end) in enumerate(sample["jepa_target_spans"].tolist()):
            span = sample["jepa_target_input_ids"][row][: end - start].tolist()
            assert full[start:end] == span

    def test_position_mode_deletes_spans(self):
        tokenizer = FakeTokenizer()
        config = _config(mask_unit="token", mask_ratio=0.3, query_mode="position")
        sample = build_predictive_example(
            self.TEXT, tokenizer, config, rng=random.Random(1)
        )
        context = sample["jepa_context_input_ids"].tolist()
        assert 3 not in context
        assert len(context) == 2 + 6  # [CLS] + 6 kept tokens + [SEP]
        ((start, end),) = sample["jepa_target_spans"].tolist()
        # Legacy query: centre index in original-text coordinates (no [CLS]).
        assert sample["jepa_target_positions"].tolist() == [(start - 1 + end - 2) // 2]

    def test_sentencepiece_leading_space_offsets_stay_in_their_sentence(self):
        class SpaceOffsets(FakeTokenizer):
            # Mimic SentencePiece: each word's offset starts at its leading space.
            def __call__(self, text, return_offsets_mapping=False, **kwargs):
                out = super().__call__(
                    text, return_offsets_mapping=return_offsets_mapping, **kwargs
                )
                if return_offsets_mapping:
                    out["offset_mapping"] = [
                        (s - 1 if s > 0 else s, e) for s, e in out["offset_mapping"]
                    ]
                return out

        from train_gliznet.predictive.masking import (
            _sentence_token_spans,
            _tokenize_with_offsets,
        )

        ids, offsets = _tokenize_with_offsets(SpaceOffsets(), self.TEXT, 128)
        assert _sentence_token_spans(ids, offsets, self.TEXT) == [
            (0, 3),
            (3, 6),
            (6, 9),
        ]

    def test_mask_mode_requires_mask_token(self):
        class NoMask(FakeTokenizer):
            mask_token_id = None

        with pytest.raises(ValueError, match="mask token"):
            build_predictive_example(self.TEXT, NoMask(), _config())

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
        # [CLS] + 6 kept + [MASK] + [SEP]
        assert len(sample["jepa_context_input_ids"]) == 9

    def test_short_text_returns_empty_target(self):
        tokenizer = FakeTokenizer()
        config = _config(min_context_tokens=4, min_target_tokens=2)
        sample = build_predictive_example("One two", tokenizer, config)
        assert sample["jepa_target_mask"].numel() == 0
        assert sample["jepa_target_input_ids"].shape == (0, 0)
        assert sample["jepa_target_spans"].shape == (0, 2)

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
        # first: [CLS] + 6 kept + 1 [MASK] + [SEP]; full text is 9 + 2 tokens.
        assert batch["jepa_context_input_ids"].shape == (2, 9)
        assert batch["jepa_full_input_ids"].shape == (2, 11)
        assert batch["jepa_target_input_ids"].shape == (2, 1, 3)
        assert batch["jepa_target_spans"].shape == (2, 1, 2)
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
        config = _config(predictor_dropout=0.0)
        predictor = TargetLatentPredictor(config).eval()
        context = torch.randn(2, 4, 8)
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0]])
        # Queries always point at real [MASK] tokens, never at padding.
        positions = torch.tensor([[0, 2], [1, 2]])

        out = predictor(context, mask, positions)
        assert out.shape == (2, 2, 8)

        changed = context.clone()
        changed[:, 3] = torch.randn(2, 8) * 100
        out_changed = predictor(changed, mask, positions)
        assert torch.allclose(out, out_changed, atol=1e-5)

    def test_mask_token_query_uses_query_hidden_state(self):
        torch.manual_seed(0)
        predictor = TargetLatentPredictor(_config()).eval()
        assert predictor.position_embedding is None
        context = torch.randn(1, 4, 8)
        mask = torch.ones(1, 4, dtype=torch.long)
        a = predictor(context, mask, torch.tensor([[1]]))
        b = predictor(context, mask, torch.tensor([[2]]))
        assert not torch.allclose(a, b)

    def test_position_mode_keeps_position_table(self):
        predictor = TargetLatentPredictor(_config(query_mode="position"))
        assert isinstance(predictor.position_embedding, nn.Embedding)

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

    def test_vicreg_is_scale_invariant(self):
        # The predictor must not satisfy the hinge just by growing its outputs.
        reg = VICRegRegularizer(_config(variance_gamma=1.0))
        torch.manual_seed(0)
        x = torch.randn(32, 8)
        small, large = reg(x * 0.01), reg(x * 100.0)
        assert torch.allclose(small["variance"], large["variance"], atol=1e-5)
        assert torch.allclose(small["covariance"], large["covariance"], atol=1e-4)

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
        assert set(out) == {"predictive", "variance", "covariance", "total", "metrics"}
        assert set(out["metrics"]) == {"cos", "target_std", "num_targets"}
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert backbone.embedding.weight.grad is not None
        assert any(p.grad is not None for p in module.predictor.parameters())
        assert all(p.grad is None for p in module.target_encoder.parameters())

    @pytest.mark.parametrize("target_mode", ["full", "isolated"])
    def test_target_modes_run(self, target_mode):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config(target_mode=target_mode))
        out = module(backbone, **_sample_batch())
        assert torch.isfinite(out["total"])
        out["total"].backward()
        assert backbone.embedding.weight.grad is not None

    def test_full_targets_pool_full_text_spans(self):
        backbone = TinyBackbone()
        module = PredictiveModule(
            backbone, _config(target_layer_norm=False, target_center_momentum=0.0)
        )
        batch = _sample_batch(batch=1)
        valid = batch["jepa_target_mask"].bool()
        targets = module._encode_targets(valid, batch)
        hidden = backbone.embedding(batch["jepa_full_input_ids"])[0]
        expected = torch.stack([hidden[1:3].mean(0), hidden[4:6].mean(0)])
        assert torch.allclose(targets, expected, atol=1e-6)

    def test_target_centering_tracks_running_mean(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config(target_center_momentum=0.5))
        module.train()
        first = torch.ones(4, 8)
        centered = module._center(first)
        assert torch.allclose(centered, torch.zeros_like(first))
        module._center(torch.full((4, 8), 3.0))
        assert torch.allclose(module.target_center, torch.full((8,), 2.0))
        module.eval()
        module._center(torch.full((4, 8), 100.0))
        assert torch.allclose(module.target_center, torch.full((8,), 2.0))

    def test_compute_uses_leading_batch_fraction(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config(batch_fraction=0.25))
        batch = _sample_batch(batch=8)
        out = module.compute(backbone, batch)
        assert out["metrics"]["num_targets"].item() == 2 * 2  # ceil(8*0.25)=2 samples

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

    def test_jepa_metrics_are_logged_and_reset(self, tmp_path):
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
        trainer.compute_loss(trainer.model, dict(inputs))
        logs = {"loss": 1.0}
        trainer.log(logs)
        assert {"jepa/pred", "jepa/cos", "jepa/target_std", "jepa/momentum"} <= set(
            logs
        )
        assert trainer._jepa_log_count == 0
        eval_logs = {"eval_loss": 1.0}
        trainer.log(eval_logs)
        assert not any(key.startswith("jepa/") for key in eval_logs)

    def test_warns_once_when_jepa_fields_missing(self, tmp_path, caplog):
        import logging

        from tests.test_model import ATTN, INPUT_IDS, LABELS, LMASK

        trainer = self._make_trainer(tmp_path)
        trainer.model.train()
        inputs = {
            "input_ids": INPUT_IDS,
            "attention_mask": ATTN,
            "lmask": LMASK,
            "labels": LABELS,
        }
        import train_gliznet.trainer as trainer_module

        trainer_module.logger.propagate = True
        with caplog.at_level(logging.WARNING):
            trainer.compute_loss(trainer.model, dict(inputs))
            trainer.compute_loss(trainer.model, dict(inputs))
        assert sum("no JEPA fields" in r.message for r in caplog.records) == 1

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
