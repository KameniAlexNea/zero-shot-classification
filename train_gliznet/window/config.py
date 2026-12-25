"""CLI arguments for boundary-window reconstruction."""

from dataclasses import dataclass, field

from .module import BoundaryWindowReconstruction


@dataclass
class WindowArgs:
    """Training-only boundary-window reconstruction (ModernELECTRA §3.4)."""

    window_enabled: bool = field(
        default=False,
        metadata={"help": "Enable training-only boundary-window reconstruction."},
    )
    window_loss_weight: float = field(
        default=0.003,
        metadata={"help": "Weight lambda of the window loss (paper: 0.003)."},
    )

    def build(
        self, model, special_token_ids: list[int]
    ) -> BoundaryWindowReconstruction | None:
        """Create the objective for ``model`` when enabled, else ``None``."""
        if not self.window_enabled:
            return None
        embeddings = model.backbone.get_input_embeddings()
        return BoundaryWindowReconstruction(
            hidden_size=model.config.backbone_config.hidden_size,
            vocab_size=embeddings.weight.shape[0],
            special_token_ids=special_token_ids,
            loss_weight=self.window_loss_weight,
        )
