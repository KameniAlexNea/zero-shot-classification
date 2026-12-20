"""Trainer callback that updates the EMA target encoder after optimizer steps."""

from transformers import TrainerCallback

from .module import PredictiveModule


def _extract_backbone(model):
    while hasattr(model, "module"):
        model = model.module
    return getattr(model, "backbone", None)


class PredictiveEMACallback(TrainerCallback):
    """Update the predictive target encoder after every optimizer step."""

    def __init__(self, predictive: PredictiveModule):
        self.predictive = predictive

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if model is None or state.global_step <= 0:
            return control
        backbone = _extract_backbone(model)
        if backbone is None:
            return control
        total_steps = (
            state.max_steps if state.max_steps and state.max_steps > 0 else None
        )
        self.predictive.update_target_encoder(
            backbone,
            step=state.global_step,
            total_steps=total_steps,
        )
        return control
