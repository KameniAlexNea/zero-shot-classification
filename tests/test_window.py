"""Tests for boundary-window reconstruction (ModernELECTRA §3.4)."""

import pytest
import torch
import torch.nn.functional as F

from train_gliznet.window import (
    MAX_WIDTH,
    MIN_WIDTH,
    BoundaryWindowReconstruction,
    WindowArgs,
    eligible_positions,
    sample_windows,
)

CLS, SEP, PAD, LAB = 1, 2, 0, 3
SPECIAL = [CLS, SEP, PAD, LAB]
HIDDEN, VOCAB = 8, 32


def _batch(lengths, seq_len):
    """Rows of [CLS] tokens... [SEP] with right padding; tokens are >= 4."""
    input_ids = torch.full((len(lengths), seq_len), PAD)
    attention_mask = torch.zeros(len(lengths), seq_len, dtype=torch.long)
    for row, n in enumerate(lengths):
        input_ids[row, :n] = torch.randint(4, VOCAB, (n,))
        input_ids[row, 0] = CLS
        input_ids[row, n - 1] = SEP
        attention_mask[row, :n] = 1
    return input_ids, attention_mask


def _module(**kwargs):
    return BoundaryWindowReconstruction(
        hidden_size=HIDDEN, vocab_size=VOCAB, special_token_ids=SPECIAL, **kwargs
    )


class TestSampling:
    def test_eligible_excludes_padding_and_special_tokens(self):
        input_ids = torch.tensor([[CLS, 7, LAB, 8, SEP, PAD]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
        eligible = eligible_positions(input_ids, mask, torch.tensor(SPECIAL))
        assert eligible.tolist() == [[False, True, False, True, False, False]]

    def test_windows_are_valid(self):
        torch.manual_seed(0)
        lengths = [3, 5, 12, 40]
        input_ids, mask = _batch(lengths, seq_len=40)
        target = eligible_positions(input_ids, mask, torch.tensor(SPECIAL))
        w = sample_windows(target, mask)
        width = w.right - w.left + 1
        n = torch.tensor(lengths)[w.batch]
        assert ((width >= MIN_WIDTH) & (width <= MAX_WIDTH)).all()
        assert ((w.left < w.position) & (w.position < w.right)).all()
        assert ((w.left >= 0) & (w.right <= n - 1)).all()
        assert target[w.batch, w.position].all()
        # Every eligible position strictly inside a sequence of >= 3 tokens has a
        # feasible window (w = 3), so none is dropped.
        assert w.batch.numel() == int(target.sum())

    def test_last_token_without_feasible_window_is_skipped(self):
        input_ids = torch.tensor([[CLS, 7, 8]])  # 8 is eligible but at the end
        mask = torch.ones_like(input_ids)
        target = eligible_positions(input_ids, mask, torch.tensor(SPECIAL))
        w = sample_windows(target, mask)
        assert w.position.tolist() == [1]
        assert (w.left.tolist(), w.right.tolist()) == ([0], [2])

    def test_width_uniform_over_feasible_and_left_uniform(self):
        torch.manual_seed(0)
        n, i, draws = 64, 30, 20000
        mask = torch.ones(draws, n, dtype=torch.long)
        target = torch.zeros(draws, n, dtype=torch.bool)
        target[:, i] = True
        w = sample_windows(target, mask)
        width = w.right - w.left + 1
        freq = torch.bincount(width, minlength=MAX_WIDTH + 1)[MIN_WIDTH:].float()
        freq = freq / draws
        expected = 1.0 / (MAX_WIDTH - MIN_WIDTH + 1)
        assert torch.allclose(freq, torch.full_like(freq, expected), atol=0.01)
        # For w = 12, l is uniform over {i - 10, ..., i - 1}.
        lefts = w.left[width == 12] - (i - 10)
        counts = torch.bincount(lefts, minlength=10).float()
        assert counts.numel() == 10
        assert (counts / counts.sum() - 0.1).abs().max() < 0.03

    def test_near_sequence_start_only_feasible_windows(self):
        torch.manual_seed(0)
        mask = torch.ones(2000, 20, dtype=torch.long)
        target = torch.zeros(2000, 20, dtype=torch.bool)
        target[:, 1] = True
        w = sample_windows(target, mask)
        assert (w.left == 0).all()  # l must be <= i - 1 = 0
        assert set((w.right - w.left + 1).tolist()) == set(
            range(MIN_WIDTH, MAX_WIDTH + 1)
        )


class TestModule:
    def test_loss_matches_paper_equations(self):
        torch.manual_seed(1)
        module = _module()
        input_ids, mask = _batch([6, 10], seq_len=10)
        hidden = torch.randn(2, 10, HIDDEN)
        emb = torch.randn(VOCAB, HIDDEN)

        torch.manual_seed(5)
        out = module(hidden, input_ids, mask, emb)

        torch.manual_seed(5)
        w = sample_windows(
            eligible_positions(input_ids, mask, torch.tensor(SPECIAL)), mask
        )
        alpha = ((w.position - w.left) / (w.right - w.left)).unsqueeze(-1)
        b = module.norm(
            (1 - alpha) * hidden[w.batch, w.left] + alpha * hidden[w.batch, w.right]
        )
        logits = module.phi(b) @ emb.T + module.vocab_bias
        expected = F.cross_entropy(logits, input_ids[w.batch, w.position])

        torch.testing.assert_close(out["window"], expected)
        torch.testing.assert_close(out["total"], 0.003 * expected)
        assert out["metrics"]["num_targets"].item() == w.batch.numel()

    def test_chunking_does_not_change_the_loss(self):
        torch.manual_seed(2)
        module = _module()
        input_ids, mask = _batch([12, 12, 9], seq_len=12)
        hidden = torch.randn(3, 12, HIDDEN)
        emb = torch.randn(VOCAB, HIDDEN)
        torch.manual_seed(7)
        full = module(hidden, input_ids, mask, emb)["window"]
        module.chunk_size = 3
        torch.manual_seed(7)
        chunked = module(hidden, input_ids, mask, emb)["window"]
        torch.testing.assert_close(full, chunked)

    def test_gradients_reach_embeddings_head_and_boundaries_only(self):
        torch.manual_seed(3)
        module = _module()
        # One target (position 1) whose only window is (0, 2).
        input_ids = torch.tensor([[CLS, 7, 9]])
        mask = torch.ones_like(input_ids)
        hidden = torch.randn(1, 3, HIDDEN, requires_grad=True)
        emb = torch.randn(VOCAB, HIDDEN, requires_grad=True)
        module(hidden, input_ids, mask, emb)["total"].backward()

        assert emb.grad is not None and emb.grad.abs().sum() > 0  # tied, not detached
        assert module.vocab_bias.grad.abs().sum() > 0
        assert all(p.grad is not None for p in module.parameters())
        # The target's own hidden state is never used.
        assert hidden.grad[0, 1].abs().sum() == 0
        assert hidden.grad[0, 0].abs().sum() > 0 and hidden.grad[0, 2].abs().sum() > 0

    def test_no_targets_gives_zero_loss_touching_parameters(self):
        module = _module()
        input_ids = torch.tensor([[CLS, SEP, PAD]])
        mask = torch.tensor([[1, 1, 0]])
        out = module(torch.randn(1, 3, HIDDEN), input_ids, mask, torch.randn(VOCAB, 8))
        assert out["total"].item() == 0.0
        out["total"].backward()
        assert all(p.grad is not None for p in module.parameters())

    def test_rejects_untied_embedding_shape(self):
        module = _module()
        input_ids, mask = _batch([5], seq_len=5)
        with pytest.raises(ValueError, match="vocab_size, hidden_size"):
            module(torch.randn(1, 5, HIDDEN), input_ids, mask, torch.randn(VOCAB, 4))

    def test_args_build(self):
        from tests.test_model import _make_model

        model = _make_model()
        assert WindowArgs().build(model, SPECIAL) is None
        module = WindowArgs(window_enabled=True, window_loss_weight=0.01).build(
            model, SPECIAL
        )
        assert module.loss_weight == 0.01
        assert module.vocab_bias.numel() == 30522


class TestTrainerIntegration:
    def _make_trainer(self, tmp_path, window: bool):
        from transformers import TrainingArguments

        from tests.test_model import LAB_TOKEN_ID, _make_model
        from train_gliznet.losses import GliZNetLoss, GliZNetLossConfig
        from train_gliznet.trainer import GliZNetTrainer

        torch.manual_seed(0)
        model = _make_model()
        loss_fn = GliZNetLoss.from_config(
            GliZNetLossConfig(hidden_size=8, losses=["softmax"])
        )
        module = (
            WindowArgs(window_enabled=True).build(model, [0, 101, 102, LAB_TOKEN_ID])
            if window
            else None
        )
        args = TrainingArguments(
            output_dir=str(tmp_path), report_to="none", save_strategy="no", use_cpu=True
        )
        return GliZNetTrainer(model=model, loss_fn=loss_fn, window=module, args=args)

    def _inputs(self):
        from tests.test_model import ATTN, INPUT_IDS, LABELS, LMASK

        return {
            "input_ids": INPUT_IDS,
            "attention_mask": ATTN,
            "lmask": LMASK,
            "labels": LABELS,
        }

    def test_window_loss_only_in_training(self, tmp_path):
        trainer = self._make_trainer(tmp_path, window=True)
        plain = self._make_trainer(tmp_path, window=False)

        trainer.model.eval()
        plain.model.eval()
        with torch.no_grad():
            eval_loss = trainer.compute_loss(trainer.model, self._inputs())
            plain_loss = plain.compute_loss(plain.model, self._inputs())
        torch.testing.assert_close(eval_loss, plain_loss)
        assert trainer._aux_log_counts == {}

        trainer.model.train()
        loss = trainer.compute_loss(trainer.model, self._inputs())
        loss.backward()
        embedding = trainer.model.backbone.get_input_embeddings().weight
        assert embedding.grad is not None  # only the window loss reaches it here
        logs = {"loss": 1.0}
        trainer.log(logs)
        assert {"window/loss", "window/acc", "window/num_targets"} <= set(logs)
        assert trainer._aux_log_counts == {}

    def test_inference_export_excludes_window_head(self, tmp_path):
        from safetensors.torch import load_file

        trainer = self._make_trainer(tmp_path, window=True)
        trainer.save_inference_model(str(tmp_path / "final_model"))
        keys = set(load_file(str(tmp_path / "final_model" / "model.safetensors")))
        assert keys and not any(k.startswith("window.") for k in keys)
        assert trainer.window is not None
