import sys
from pathlib import Path

import pytest
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from vggt_mps.fastvggt_baseline import (  # noqa: E402
    check_fastvggt_weights, is_fastvggt_model, is_fastvggt_spec, parse_fastvggt_spec, set_fastvggt_merging,
)


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.merge_ratio = 0.9


class _Agg(nn.Module):
    def __init__(self):
        super().__init__()
        self.merging = 0
        self.blocks = nn.ModuleList([_Attn(), _Attn()])


class _FastModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = _Agg()

    def update_patch_dimensions(self, w, h):
        self.dims = (w, h)


def test_specs():
    assert is_fastvggt_spec("fastvggt") and is_fastvggt_spec("fastvggt:0.5")
    assert not is_fastvggt_spec("uniform+anchor") and not is_fastvggt_spec(None)
    assert parse_fastvggt_spec("fastvggt") == 0.9 and parse_fastvggt_spec("fastvggt:0.5") == 0.5
    with pytest.raises(ValueError):
        parse_fastvggt_spec("fastvggt:1.5")


def test_set_merging_switches_every_ratio():
    model = _FastModel()
    assert is_fastvggt_model(model) and not is_fastvggt_model(nn.Linear(1, 1))
    set_fastvggt_merging(model, 0.5)
    assert model.aggregator.merging == 0 and all(b.merge_ratio == 0.5 for b in model.aggregator.blocks)
    set_fastvggt_merging(model, None)
    assert model.aggregator.merging is None


def test_weight_check_only_cares_about_used_parts():
    check_fastvggt_weights(["track_head.x", "point_head.y"])
    with pytest.raises(SystemExit):
        check_fastvggt_weights(["aggregator.patch_embed.w"])


def test_config_spec_normalisation():
    from run_ablations import normalize_config_spec

    assert normalize_config_spec("fastvggt:0.5") == "fastvggt:0.5"
    assert normalize_config_spec("covisibility+anchor") == "cosa+anchor"
    assert normalize_config_spec("blaze") == "blaze"


def test_prepare_runs_forward_under_autocast_and_sets_patch_grid():
    import torch

    from vggt_mps.fastvggt_baseline import prepare_fastvggt

    class _Net(_FastModel):
        def forward(self, images):
            return torch.is_autocast_enabled(images.device.type) if hasattr(torch, "is_autocast_enabled") else True

    model = prepare_fastvggt(_Net())
    assert model.aggregator.merging is None
    assert model(torch.zeros(1, 2, 3, 28, 42)) is True
    assert model.dims == (3, 2)
