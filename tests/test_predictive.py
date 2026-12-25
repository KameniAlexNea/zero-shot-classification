"""Tests for the training-only I-JEPA branch."""

import random
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from train_gliznet.predictive import (
    EMATargetEncoder,
    PredictiveConfig,
    PredictiveModule,
    TargetLatentPredictor,
    build_predictive_example,
    collate_predictive,
    latent_prediction_loss,
    sample_blocks,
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
        "min_context_tokens": 2,
        "max_length": 128,
        "predictor_layers": 1,
        "predictor_heads": 2,
        "predictor_hidden_size": 16,
        "loss_weight": 0.5,
    }
    defaults.update(overrides)
    return PredictiveConfig(**defaults)


def _sample_batch(batch=2):
    # full: [CLS] t1 t2 t3 t4 t5 t6 [SEP]; block 0 hides t2 t3, block 1 hides t5.
    full = torch.randint(10, 64, (batch, 8))
    context = torch.randint(10, 64, (batch, 5))
    return {
        "jepa_context_input_ids": context,
        "jepa_context_attention_mask": torch.ones_like(context),
        "jepa_context_positions": torch.tensor([[0, 1, 4, 6, 7]] * batch),
        "jepa_full_input_ids": full,
        "jepa_full_attention_mask": torch.ones_like(full),
        "jepa_target_positions": torch.tensor([[[2, 3], [5, 0]]] * batch),
        "jepa_target_mask": torch.tensor([[[True, True], [True, False]]] * batch),
    }


TEXT = " ".join(f"w{i}" for i in range(40))


# ──────────────────────────────────────────────────────────────────────────────
# Masking and collation
# ──────────────────────────────────────────────────────────────────────────────


class TestMasking:
    def test_blocks_follow_paper_scales_and_context_excludes_targets(self):
        config = _config()
        rng = random.Random(0)
        for _ in range(50):
            context, blocks = sample_blocks(40, config, rng)
            assert len(blocks) == 4
            for block in blocks:
                assert 6 <= len(block) <= 8  # round(0.15..0.2 * 40)
                assert block == list(range(block[0], block[-1] + 1))
            hidden = {i for block in blocks for i in block}
            assert hidden.isdisjoint(context)
            assert len(context) >= config.min_context_tokens

    def test_example_positions_index_the_full_sequence(self):
        sample = build_predictive_example(
            TEXT, FakeTokenizer(), _config(), rng=random.Random(0)
        )
        full = sample["jepa_full_input_ids"].tolist()
        context = sample["jepa_context_input_ids"].tolist()
        positions = sample["jepa_context_positions"].tolist()
        assert full[0] == 1 and full[-1] == 2 and len(full) == 42
        # Context holds only visible tokens, each at its full-sequence position.
        assert 3 not in context  # no [MASK] token in the context
        assert [full[p] for p in positions] == context
        targets = sample["jepa_target_positions"]
        mask = sample["jepa_target_mask"]
        assert targets.shape[0] == 4
        hidden = set(targets[mask].tolist())
        assert hidden.isdisjoint(positions)
        assert 0 not in hidden and len(full) - 1 not in hidden

    def test_short_text_returns_no_blocks(self):
        sample = build_predictive_example(
            "One", FakeTokenizer(), _config(), rng=random.Random(0)
        )
        assert sample["jepa_target_positions"].shape == (0, 0)
        assert not sample["jepa_target_mask"].any()
        assert torch.equal(
            sample["jepa_context_input_ids"], sample["jepa_full_input_ids"]
        )

    def test_masking_is_seeded(self):
        a = build_predictive_example(
            TEXT, FakeTokenizer(), _config(), rng=random.Random(42)
        )
        b = build_predictive_example(
            TEXT, FakeTokenizer(), _config(), rng=random.Random(42)
        )
        for key in PREDICTIVE_KEYS:
            assert torch.equal(a[key], b[key])

    def test_collate_pads_ragged_samples(self):
        tokenizer = FakeTokenizer()
        long = build_predictive_example(
            TEXT, tokenizer, _config(), rng=random.Random(0)
        )
        short = build_predictive_example("One", tokenizer, _config())
        batch = collate_predictive([long, short])
        assert batch["jepa_full_input_ids"].shape == (2, 42)
        assert batch["jepa_target_positions"].shape[:2] == (2, 4)
        assert batch["jepa_target_mask"].dtype == torch.bool
        assert not batch["jepa_target_mask"][1].any()

    def test_add_predictive_tokenization(self):
        from datasets import Dataset

        hf_dataset = Dataset.from_dict({"text": [TEXT, "a b c d e f g h i j"]})
        transformed = add_predictive_tokenization(
            hf_dataset, FakeTokenizer(), _config()
        )
        item = transformed[0]
        assert set(PREDICTIVE_KEYS) <= set(item.keys())
        assert item["jepa_target_mask"].any()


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
        assert ema.update(online, momentum=0.8) == pytest.approx(0.8)
        for target_param, old_param, online_param in zip(
            ema.target.parameters(), old, online.parameters()
        ):
            assert torch.allclose(target_param, 0.8 * old_param + 0.2 * online_param)
        assert torch.equal(ema.target.running, online.running)


# ──────────────────────────────────────────────────────────────────────────────
# Predictor and loss
# ──────────────────────────────────────────────────────────────────────────────


class TestPredictor:
    def _inputs(self):
        context = torch.randn(2, 4, 8)
        return (
            context,
            torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]),
            torch.tensor([[0, 1, 5, 0], [0, 2, 3, 7]]),
            torch.tensor([[2, 3], [4, 0]]),
            torch.tensor([[True, True], [True, False]]),
        )

    def test_output_shape_and_padding_is_ignored(self):
        torch.manual_seed(0)
        predictor = TargetLatentPredictor(_config()).eval()
        inputs = self._inputs()
        out = predictor(*inputs)
        assert out.shape == (2, 2, 8)
        changed = list(inputs)
        changed[0] = inputs[0].clone()
        changed[0][0, 3] = 100.0  # padded context token of row 0
        assert torch.allclose(predictor(*changed)[0], out[0], atol=1e-5)

    def test_prediction_depends_on_target_position(self):
        torch.manual_seed(0)
        predictor = TargetLatentPredictor(_config()).eval()
        context, cmask, cpos, _, _ = self._inputs()
        mask = torch.ones(2, 1, dtype=torch.bool)
        a = predictor(context, cmask, cpos, torch.tensor([[2], [4]]), mask)
        b = predictor(context, cmask, cpos, torch.tensor([[6], [5]]), mask)
        assert not torch.allclose(a, b)

    def test_gradients_reach_context_and_parameters(self):
        predictor = TargetLatentPredictor(_config())
        inputs = list(self._inputs())
        inputs[0].requires_grad_(True)
        predictor(*inputs).sum().backward()
        assert inputs[0].grad is not None
        assert predictor.mask_token.grad is not None

    def test_l1_loss_masks_and_stops_target_gradient(self):
        predicted = torch.zeros(2, 3, requires_grad=True)
        target = torch.tensor([[1.0, -2.0, 3.0], [9.0, 9.0, 9.0]], requires_grad=True)
        mask = torch.tensor([True, False])
        loss = latent_prediction_loss(predicted, target, mask)
        assert loss.item() == pytest.approx(2.0)  # mean |0 - (1, -2, 3)|
        loss.backward()
        assert target.grad is None
        assert (
            latent_prediction_loss(
                predicted, target, torch.zeros(2, dtype=torch.bool)
            ).item()
            == 0.0
        )


# ──────────────────────────────────────────────────────────────────────────────
# Predictive module and trainer integration
# ──────────────────────────────────────────────────────────────────────────────


class TestPredictiveModule:
    def test_forward_backward_and_frozen_target(self):
        torch.manual_seed(0)
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config())
        out = module(backbone, **_sample_batch())
        assert set(out) == {"predictive", "total", "metrics"}
        assert set(out["metrics"]) == {"cos", "target_std", "num_targets"}
        assert out["metrics"]["num_targets"].item() == 2 * 3
        assert out["total"].item() == pytest.approx(0.5 * out["predictive"].item())
        out["total"].backward()
        assert backbone.embedding.weight.grad is not None
        assert all(p.grad is not None for p in module.predictor.parameters())
        assert all(p.grad is None for p in module.target_encoder.parameters())

    def test_targets_are_layer_normed_full_text_outputs(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config())
        batch = _sample_batch(batch=1)
        targets = module._encode_targets(
            batch["jepa_full_input_ids"], batch["jepa_full_attention_mask"]
        )
        hidden = backbone.embedding(batch["jepa_full_input_ids"])
        expected = torch.nn.functional.layer_norm(hidden, hidden.shape[-1:])
        assert torch.allclose(targets, expected, atol=1e-6)

    def test_no_valid_targets_returns_zero(self):
        backbone = TinyBackbone()
        module = PredictiveModule(backbone, _config())
        batch = _sample_batch()
        batch["jepa_target_mask"] = torch.zeros_like(batch["jepa_target_mask"])
        out = module(backbone, **batch)
        assert out["total"].item() == pytest.approx(0.0)

    def test_zero_loss_keeps_trainable_params_in_graph(self):
        module = PredictiveModule(TinyBackbone(), _config())
        zero = module.zero_loss()
        zero.backward()
        assert all(p.grad is not None for p in module.predictor.parameters())

    def test_update_target_encoder_tracks_online(self):
        online = TinyBackbone()
        module = PredictiveModule(online, _config(target_momentum=0.9))
        old = [p.detach().clone() for p in module.target_encoder.target.parameters()]
        with torch.no_grad():
            online.embedding.weight.add_(1.0)
        module.update_target_encoder(online)
        for target_param, old_param, online_param in zip(
            module.target_encoder.target.parameters(), old, online.parameters()
        ):
            assert torch.allclose(target_param, 0.9 * old_param + 0.1 * online_param)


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

    def test_inference_export_excludes_jepa_branch(self, tmp_path):
        from safetensors.torch import load_file

        from tests.test_model import _make_model

        trainer = self._make_trainer(tmp_path)
        export_dir = tmp_path / "final_model"
        trainer.save_inference_model(str(export_dir))

        exported = set(load_file(str(export_dir / "model.safetensors")))
        classifier = set(_make_model().state_dict())
        assert not any(k.startswith("predictive.") for k in exported)
        # Everything the plain classifier needs is there; the only extras are
        # the loss_fn parameters, which the trainer saves by design.
        assert classifier <= exported
        assert all(k.startswith("loss_fn.") for k in exported - classifier)
        # The branch stays attached for training checkpoints.
        assert trainer.predictive is not None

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
        assert trainer._aux_log_counts == {}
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
