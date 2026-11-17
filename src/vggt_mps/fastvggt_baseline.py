"""Run FastVGGT (arXiv 2509.02560, github.com/mystorm16/FastVGGT) as a baseline.

FastVGGT ships its own copy of the ``vggt`` package with token merging inside
global attention.  Set ``FASTVGGT_ROOT=/path/to/FastVGGT`` before the scripts
start: ``evaluate_vggt`` then imports ``vggt`` from that folder and loads the
same ``models/model.pt`` weights into FastVGGT's ``VGGT`` class.  Merging is
switched off by default (so ``dense`` is plain VGGT through FastVGGT's code) and
switched on per configuration with the spec ``fastvggt`` (merge ratio 0.9, the
paper default) or ``fastvggt:<ratio>``.  Merging starts at global block 0.

FastVGGT's aggregator casts its input to bfloat16, so the whole FastVGGT model
runs in bfloat16 under bf16 autocast (as in the authors' eval scripts); compare it with the ``dense``
config of the same run, which is VGGT in bfloat16.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

FASTVGGT_PREFIX = "fastvggt"
DEFAULT_MERGE_RATIO = 0.9
PATCH_SIZE = 14


def fastvggt_root() -> Optional[Path]:
    root = os.environ.get("FASTVGGT_ROOT")
    return Path(root).expanduser().resolve() if root else None


def use_fastvggt_package() -> Optional[Path]:
    """Put ``$FASTVGGT_ROOT`` first on ``sys.path``; must run before ``vggt`` is imported."""
    root = fastvggt_root()
    if root is None:
        return None
    if not (root / "vggt" / "models" / "vggt.py").exists():
        raise SystemExit(f"FASTVGGT_ROOT={root} does not contain vggt/models/vggt.py")
    if not (root / "merging" / "merge.py").exists():
        raise SystemExit(f"{root}/merging/merge.py is missing; re-clone FastVGGT (the folder must not be empty)")
    loaded = sys.modules.get("vggt")
    if loaded is not None and root not in Path(loaded.__file__).resolve().parents:
        raise SystemExit(f"vggt was already imported from {loaded.__file__}; set FASTVGGT_ROOT earlier")
    if str(root) not in sys.path[:1]:
        sys.path.insert(0, str(root))
    return root


def is_fastvggt_spec(spec: Optional[str]) -> bool:
    return bool(spec) and spec.split(":")[0].strip() == FASTVGGT_PREFIX


def parse_fastvggt_spec(spec: str) -> float:
    """``"fastvggt"`` -> 0.9, ``"fastvggt:0.5"`` -> 0.5."""
    if not is_fastvggt_spec(spec):
        raise ValueError(f"not a FastVGGT spec: {spec!r}")
    _, _, value = spec.partition(":")
    ratio = float(value) if value else DEFAULT_MERGE_RATIO
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"merge ratio must be in (0, 1), got {ratio}")
    return ratio


def is_fastvggt_model(model: nn.Module) -> bool:
    return hasattr(model, "update_patch_dimensions") and hasattr(getattr(model, "aggregator", None), "merging")


def _update_patch_dimensions(model, args) -> None:
    images = args[0]
    model.update_patch_dimensions(images.shape[-1] // PATCH_SIZE, images.shape[-2] // PATCH_SIZE)


def prepare_fastvggt(model: nn.Module) -> nn.Module:
    """Keep FastVGGT's patch grid in sync with the input size and start with merging off."""
    if not getattr(model, "_fastvggt_prepared", False):
        model.register_forward_pre_hook(_update_patch_dimensions)
        original_forward = model.forward

        def forward_in_bf16_autocast(images, *args, **kwargs):
            # FastVGGT's eval runs the forward pass under bf16 autocast; its heads rely on it.
            with torch.autocast(device_type=images.device.type, dtype=torch.bfloat16):
                return original_forward(images, *args, **kwargs)

        model.forward = forward_in_bf16_autocast
        model._fastvggt_prepared = True
    set_fastvggt_merging(model, None)
    return model


def set_fastvggt_merging(model: nn.Module, merge_ratio: Optional[float]) -> None:
    """``None`` disables merging; otherwise merge from global block 0 at ``merge_ratio``."""
    model.aggregator.merging = None if merge_ratio is None else 0
    if merge_ratio is not None:
        for module in model.modules():
            if hasattr(module, "merge_ratio"):
                module.merge_ratio = float(merge_ratio)


def check_fastvggt_weights(missing_keys) -> None:
    """The aggregator, camera head and depth head must load; other heads are unused here."""
    needed = [k for k in missing_keys if k.split(".")[0] in ("aggregator", "camera_head", "depth_head")]
    if needed:
        raise SystemExit(f"FastVGGT is missing {len(needed)} weights, e.g. {needed[:3]}")


__all__ = [
    "DEFAULT_MERGE_RATIO",
    "check_fastvggt_weights",
    "is_fastvggt_model",
    "is_fastvggt_spec",
    "parse_fastvggt_spec",
    "prepare_fastvggt",
    "set_fastvggt_merging",
    "use_fastvggt_package",
]
