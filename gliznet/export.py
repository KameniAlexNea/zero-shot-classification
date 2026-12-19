"""Inference-only packaging for the GliZNet classification head.

A trained checkpoint contains three things:

* ``backbone.*``          — the pretrained encoder (~539 MiB for DeBERTa-v3-small)
* ``aggregator.*``        — the GliZNet head: label enrichment + bilinear scoring (~16 MiB)
* ``loss_fn.*``           — training-only modules, e.g. the reconstruction decoder (~18 MiB)

Only the aggregator is GliZNet-specific and only it has to be shipped. The encoder
is a stock HuggingFace model that can be rebuilt from its own repo, and the loss
modules are dead weight at inference.

``save_head_package`` writes the head plus tokenizer and a small metadata file;
``load_head_package`` rebuilds a ready-to-use model from any pretrained encoder
of the same architecture.

Example:
    >>> from gliznet.export import save_head_package, load_head_package
    >>> save_head_package("results/run/checkpoint-21000", "gliznet-head")
    >>> model, tokenizer = load_head_package("gliznet-head", device="cuda")
"""

import json
import logging
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModel

from gliznet.model.config import GliZNetConfig
from gliznet.model.gliznet_modelling import GliZNetForSequenceClassification
from gliznet.tokenizer import GliZNETTokenizer

logger = logging.getLogger(__name__)

HEAD_WEIGHTS = "gliznet_head.safetensors"
HEAD_METADATA = "gliznet_head.json"
FORMAT_VERSION = 1

# Config fields the head depends on. Loss weights are deliberately excluded:
# they only affect training and would needlessly rebuild the loss modules.
_HEAD_CONFIG_KEYS = (
    "lab_token_id",
    "dropout_rate",
    "scoring_method",
    "enrich_labels",
    "max_labels",
)


def save_head_package(checkpoint: str | Path, output_dir: str | Path) -> Path:
    """Extract the inference-only head from a trained GliZNet checkpoint.

    Writes ``gliznet_head.safetensors`` (aggregator weights), ``gliznet_head.json``
    (metadata needed to rebuild the architecture) and the tokenizer files, which
    carry the ``[LAB]`` special token.

    Args:
        checkpoint: Directory of a saved ``GliZNetForSequenceClassification``
            (a Trainer checkpoint or a full model directory).
        output_dir: Destination directory, created if missing.

    Returns:
        Path to the created package directory.
    """
    checkpoint = Path(checkpoint)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = checkpoint / "model.safetensors"
    if weights_path.exists():
        state_dict = load_file(weights_path)
    else:
        # Some Trainer setups write a single pytorch_model.bin instead.
        bin_path = checkpoint / "pytorch_model.bin"
        if not bin_path.exists():
            raise FileNotFoundError(
                f"No model.safetensors or pytorch_model.bin in {checkpoint}"
            )
        state_dict = torch.load(bin_path, map_location="cpu", weights_only=True)

    head = {
        k.removeprefix("aggregator."): v
        for k, v in state_dict.items()
        if k.startswith("aggregator.")
    }
    if not head:
        raise ValueError(f"No aggregator.* tensors found in {checkpoint}")

    config = json.loads((checkpoint / "config.json").read_text())
    backbone_config = config.get("backbone_config") or {}
    dropped = sorted(
        {k.split(".")[0] for k in state_dict if not k.startswith("aggregator.")}
    )

    metadata = {
        "format_version": FORMAT_VERSION,
        "backbone_model": config["backbone_model"],
        "hidden_size": backbone_config.get("hidden_size"),
        "num_head_parameters": int(sum(v.numel() for v in head.values())),
        "dropped_prefixes": dropped,
        **{key: config.get(key) for key in _HEAD_CONFIG_KEYS},
    }

    save_file(head, str(output_dir / HEAD_WEIGHTS))
    (output_dir / HEAD_METADATA).write_text(json.dumps(metadata, indent=2) + "\n")
    GliZNETTokenizer.from_pretrained(checkpoint).save_pretrained(output_dir)

    logger.info(
        "Wrote head package to %s (%.1f MiB head, %.1f MiB dropped: %s)",
        output_dir,
        sum(v.numel() * v.element_size() for v in head.values()) / 2**20,
        sum(
            v.numel() * v.element_size()
            for k, v in state_dict.items()
            if not k.startswith("aggregator.")
        )
        / 2**20,
        ", ".join(dropped),
    )
    return output_dir


def load_head_package(
    package_dir: str | Path,
    backbone=None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> tuple[GliZNetForSequenceClassification, GliZNETTokenizer]:
    """Build an inference model from a head package and a pretrained encoder.

    The encoder is loaded from ``metadata["backbone_model"]`` (normal HuggingFace
    caching applies) unless an already-loaded module is passed via ``backbone``.

    Args:
        package_dir: Directory produced by :func:`save_head_package`.
        backbone: Optional encoder replacing the recorded backbone. Must have the
            same hidden size and tokenizer vocabulary.
        device: Device to move the model to. Left untouched when None.
        dtype: Optional dtype for the weights, e.g. ``torch.bfloat16``.

    Returns:
        ``(model, tokenizer)`` with the model in eval mode.
    """
    package_dir = Path(package_dir)
    metadata = json.loads((package_dir / HEAD_METADATA).read_text())
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported head format {metadata.get('format_version')!r}; "
            f"expected {FORMAT_VERSION}"
        )

    tokenizer = GliZNETTokenizer.from_pretrained(package_dir)
    lab_token_id = metadata["lab_token_id"]
    if tokenizer.lab_token_id != lab_token_id:
        raise ValueError(
            f"[LAB] token id mismatch: package expects {lab_token_id}, "
            f"tokenizer produces {tokenizer.lab_token_id}. The tokenizer files in "
            f"{package_dir} must be used with the head."
        )

    if backbone is None:
        backbone = AutoModel.from_pretrained(metadata["backbone_model"])
    hidden_size = getattr(backbone.config, "hidden_size", None)
    if hidden_size != metadata["hidden_size"]:
        raise ValueError(
            f"Backbone hidden size {hidden_size} does not match the head "
            f"({metadata['hidden_size']})."
        )

    config = GliZNetConfig(
        backbone_model=metadata["backbone_model"],
        backbone_config=AutoConfig.from_pretrained(metadata["backbone_model"]),
        lab_token_id=lab_token_id,
        dropout_rate=metadata["dropout_rate"],
        scoring_method=metadata["scoring_method"],
        enrich_labels=metadata["enrich_labels"],
        max_labels=metadata["max_labels"],
    )
    model = GliZNetForSequenceClassification(config)
    model.backbone.load_state_dict(backbone.state_dict())
    model.aggregator.load_state_dict(load_file(str(package_dir / HEAD_WEIGHTS)))

    if dtype is not None:
        model = model.to(dtype)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, tokenizer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Trained checkpoint directory")
    parser.add_argument("output_dir", help="Destination for the head package")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    save_head_package(args.checkpoint, args.output_dir)
