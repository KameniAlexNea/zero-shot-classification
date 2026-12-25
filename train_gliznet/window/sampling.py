"""Window sampling for boundary-window reconstruction (ModernELECTRA §3.4).

For every eligible position ``i`` (neither padding nor a special token) a width
``w`` is drawn uniformly among the feasible widths in ``[MIN_WIDTH, MAX_WIDTH]``
and a left boundary ``l`` uniformly among ``{i - w + 2, ..., i - 1}``, with
``r = l + w - 1``. The target is strictly inside the window, and the window lies
entirely within the real (non-padding) tokens of the same sequence. Positions
without any feasible window are skipped.
"""

from dataclasses import dataclass

import torch

MIN_WIDTH = 3
MAX_WIDTH = 12


@dataclass
class Windows:
    """Sampled windows, one per reconstruction target (all tensors are ``(M,)``)."""

    batch: torch.Tensor
    position: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor

    @property
    def alpha(self) -> torch.Tensor:
        """Relative position of the target: ``(i - l) / (w - 1)``."""
        return (self.position - self.left).float() / (self.right - self.left).float()


def eligible_positions(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    special_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Boolean ``(B, L)`` mask of real, non-special tokens."""
    special = torch.isin(input_ids, special_token_ids.to(input_ids.device))
    return attention_mask.bool() & ~special


def sample_windows(
    target_mask: torch.Tensor,
    attention_mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> Windows:
    """Sample one window per target position.

    Args:
        target_mask: ``(B, L)`` bool, positions to reconstruct.
        attention_mask: ``(B, L)``, 1 for real tokens. Real tokens must be a
            contiguous prefix (right padding).
        generator: optional RNG (on the same device as the masks).
    """
    device = target_mask.device
    batch, position = torch.nonzero(target_mask, as_tuple=True)
    length = attention_mask.long().sum(dim=1)[batch]  # real tokens per target row

    widths = torch.arange(MIN_WIDTH, MAX_WIDTH + 1, device=device)  # (W,)
    pos = position.unsqueeze(1)  # (M, 1)
    # l in {i - w + 2, ..., i - 1} with 0 <= l and l + w - 1 <= n - 1.
    low = torch.clamp(pos - widths + 2, min=0)  # (M, W)
    high = torch.minimum(pos - 1, length.unsqueeze(1) - widths)  # (M, W)
    count = (high - low + 1).clamp(min=0)  # number of feasible left boundaries
    feasible = count > 0

    has_window = feasible.any(dim=1)
    batch, position = batch[has_window], position[has_window]
    low, count, feasible = low[has_window], count[has_window], feasible[has_window]
    if batch.numel() == 0:
        empty = position.new_empty(0)
        return Windows(batch, position, empty, empty)

    # w uniform over feasible widths, then l uniform over feasible left boundaries.
    choice = torch.multinomial(feasible.float(), 1, generator=generator).squeeze(1)
    rows = torch.arange(choice.numel(), device=device)
    width = widths[choice]
    u = torch.rand(choice.numel(), device=device, generator=generator)
    left = low[rows, choice] + torch.floor(u * count[rows, choice]).long()
    right = left + width - 1
    return Windows(batch, position, left, right)
