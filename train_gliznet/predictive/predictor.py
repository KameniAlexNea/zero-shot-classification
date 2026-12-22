"""Lightweight Transformer predictor for the predictive JEPA branch."""

import torch
from torch import nn

from .config import PredictiveConfig


class TargetLatentPredictor(nn.Module):
    """Predict target-span latent representations from text-only context.

    A small Transformer decoder cross-attends over the online context encoder
    hidden states. Each query is a learned slot embedding plus a locator:

    * ``query_mode="mask_token"``: the projected hidden state of the ``[MASK]``
      that replaced the span. The encoder places it in context, so no absolute
      position table is needed.
    * ``query_mode="position"``: a learned embedding of the span centre index in
      the original text (legacy).
    """

    def __init__(self, config: PredictiveConfig):
        super().__init__()
        self.config = config
        self.max_target_spans = config.max_target_spans
        self.max_target_positions = config.max_target_positions
        self.query_mode = config.query_mode
        hidden = config.predictor_hidden_size
        out_dim = config.hidden_size

        self.input_projection = nn.Linear(config.hidden_size, hidden)
        self.target_queries = nn.Embedding(config.max_target_spans, hidden)
        if self.query_mode == "position":
            self.position_embedding = nn.Embedding(config.max_target_positions, hidden)
        else:
            self.position_embedding = None
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden,
            nhead=config.predictor_heads,
            dim_feedforward=4 * hidden,
            dropout=config.predictor_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer, num_layers=config.predictor_layers
        )
        self.output_norm = nn.LayerNorm(hidden)
        self.output_projection = nn.Linear(hidden, out_dim)
        self.out_dim = out_dim

    def forward(
        self,
        context_hidden_states: torch.Tensor,
        context_attention_mask: torch.Tensor,
        target_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Return predicted target representations of shape (B, K, out_dim)."""
        batch_size = context_hidden_states.shape[0]
        num_targets = target_positions.shape[1]
        if num_targets == 0:
            return context_hidden_states.new_zeros((batch_size, 0, self.out_dim))

        memory = self.input_projection(context_hidden_states)
        context_mask = context_attention_mask.bool()
        memory_key_padding_mask = ~context_mask
        # A fully masked row would produce NaNs in cross-attention. Keep the
        # first position visible in that degenerate case; the loss will still
        # be zero when no target is valid.
        all_masked = memory_key_padding_mask.all(dim=1)
        if all_masked.any():
            memory_key_padding_mask = memory_key_padding_mask.clone()
            memory_key_padding_mask[all_masked, 0] = False

        slots = torch.arange(num_targets, device=target_positions.device)
        slots = slots % self.max_target_spans
        queries = self.target_queries(slots).unsqueeze(0)
        if self.position_embedding is None:
            index = target_positions.clamp(0, memory.shape[1] - 1)
            index = index.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
            queries = queries + memory.gather(1, index)
        else:
            position_ids = target_positions.clamp(0, self.max_target_positions - 1)
            queries = queries + self.position_embedding(position_ids)

        decoded = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return self.output_projection(self.output_norm(decoded))
