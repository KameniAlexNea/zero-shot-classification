"""Boundary-window reconstruction head and loss (ModernELECTRA §3.4, Eq. 4-7).

Each eligible token ``x_i`` is reconstructed from only the two boundary states
of a sampled window that strictly contains it:

    alpha_i = (i - l) / (w - 1)
    b_i     = LN((1 - alpha_i) * h_l + alpha_i * h_r)
    p(. | b_i) = softmax(E · phi(b_i) + beta)
    L_win   = -(1/|W|) sum_{i in W} log p(x_i | b_i)

``h`` are the final-layer backbone states of the classification forward pass,
``phi`` is an FFN ``d -> 4d -> d`` with GELU, ``E`` is the backbone's own input
token embedding table (tied, gradients flow into it) and ``beta`` a trainable
vocabulary bias. The target's own hidden state is never used.

Differences from the paper that follow from having no ELECTRA generator:
there is no frozen generator LM transform between ``phi`` and ``E`` (here the
embedding dimension equals the hidden size) and ``beta`` starts at zero instead
of the generator's output bias. The head (``LN``, ``phi``, ``beta``) is
training-only and is not part of the exported classifier.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .sampling import eligible_positions, sample_windows

CHUNK_SIZE = 1024
"""Targets per vocabulary-projection chunk; each chunk is recomputed in backward
so only one ``(CHUNK_SIZE, V)`` logits block is alive at a time."""


def _chunk_loss(
    decoded: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(decoded, weight, bias).float()
    loss = F.cross_entropy(logits, targets, reduction="sum")
    correct = (logits.argmax(dim=-1) == targets).sum().detach()
    return loss, correct


class BoundaryWindowReconstruction(nn.Module):
    """Training-only boundary-window reconstruction objective."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        special_token_ids: list[int],
        loss_weight: float = 0.003,
    ):
        super().__init__()
        if loss_weight <= 0:
            raise ValueError("loss_weight must be positive")
        self.loss_weight = float(loss_weight)
        self.norm = nn.LayerNorm(hidden_size)
        self.phi = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
        )
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))
        self.register_buffer(
            "special_token_ids",
            torch.tensor(sorted(set(special_token_ids)), dtype=torch.long),
            persistent=False,
        )
        self.chunk_size = CHUNK_SIZE

    def zero_loss(self, reference: torch.Tensor) -> torch.Tensor:
        """Differentiable zero touching every head parameter (keeps DDP happy)."""
        zero = reference.new_zeros((), dtype=torch.float32)
        for param in self.parameters():
            zero = zero + param.sum().float() * 0.0
        return zero

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_embedding_weight: torch.Tensor,
    ) -> dict:
        if token_embedding_weight.shape != (
            self.vocab_bias.numel(),
            hidden_states.shape[-1],
        ):
            raise ValueError(
                "token embedding table must be (vocab_size, hidden_size); got "
                f"{tuple(token_embedding_weight.shape)}"
            )
        targets_mask = eligible_positions(
            input_ids, attention_mask, self.special_token_ids
        )
        windows = sample_windows(targets_mask, attention_mask)
        num_targets = windows.batch.numel()
        if num_targets == 0:
            zero = self.zero_loss(hidden_states)
            return {
                "window": zero,
                "total": zero,
                "metrics": {"acc": zero.detach(), "num_targets": zero.detach()},
            }

        h_left = hidden_states[windows.batch, windows.left]
        h_right = hidden_states[windows.batch, windows.right]
        alpha = windows.alpha.to(hidden_states.dtype).unsqueeze(-1)
        decoded = self.phi(self.norm((1.0 - alpha) * h_left + alpha * h_right))
        targets = input_ids[windows.batch, windows.position]

        total = decoded.new_zeros((), dtype=torch.float32)
        correct = torch.zeros((), dtype=torch.long, device=decoded.device)
        for start in range(0, num_targets, self.chunk_size):
            end = start + self.chunk_size
            chunk_loss, chunk_correct = checkpoint(
                _chunk_loss,
                decoded[start:end],
                token_embedding_weight,
                self.vocab_bias,
                targets[start:end],
                use_reentrant=False,
            )
            total = total + chunk_loss
            correct = correct + chunk_correct
        loss = total / num_targets
        return {
            "window": loss,
            "total": self.loss_weight * loss,
            "metrics": {
                "acc": correct.float() / num_targets,
                "num_targets": torch.tensor(float(num_targets), device=loss.device),
            },
        }
