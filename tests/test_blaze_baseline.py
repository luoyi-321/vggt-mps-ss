import copy

import torch

from tests.test_cosa_v2 import TinyVGGT
from vggt_mps.blaze_baseline import dpp_kernel, greedy_dpp_select
from vggt_mps.cosa_baselines import (
    last_graph_statistics,
    make_vggt_frame_graph_sparse,
    normalize_graph_spec,
    parse_graph_spec,
)
from vggt_mps.cosa_v2 import remove_vggt_cosa_v2


def test_greedy_dpp_starts_at_anchor_and_respects_threshold():
    assert sorted(greedy_dpp_select(torch.eye(5), epsilon=0.2)) == [0, 1, 2, 3, 4]
    assert greedy_dpp_select(torch.eye(5), epsilon=0.2)[0] == 0
    assert greedy_dpp_select(torch.ones(4, 4), epsilon=0.2) == [0]  # duplicates add nothing
    assert len(greedy_dpp_select(torch.eye(6), epsilon=0.0, max_views=3)) == 3
    assert greedy_dpp_select(torch.eye(6), start=3)[0] == 3


def test_greedy_dpp_prefers_the_view_unlike_the_anchor():
    tokens = torch.tensor([[1.0, 0.0], [0.99, 0.01], [0.0, 1.0], [-1.0, 0.2]])
    picked = greedy_dpp_select(dpp_kernel(tokens), epsilon=0.0, max_views=2)
    assert picked[0] == 0 and picked[1] != 1


def test_blaze_specs():
    assert parse_graph_spec("blaze") == ("blaze", {})
    assert parse_graph_spec("blaze:0.3") == ("blaze", {"epsilon": 0.3})
    assert parse_graph_spec("blaze:k6") == ("blaze", {"max_views": 6})
    assert normalize_graph_spec("blaze:k6") == "blaze:k6"
    assert normalize_graph_spec("blaze:0.3+anchor@mid") == "blaze:0.3+anchor@mid"


def test_blaze_patch_is_exact_when_every_view_is_kept_and_reversible():
    dense = TinyVGGT().eval()
    images = torch.randn(1, 5, 3, 4, 4)
    expected = dense(images)

    model = copy.deepcopy(dense).eval()
    make_vggt_frame_graph_sparse(model, graph="blaze:k5")
    torch.testing.assert_close(model(images), expected, rtol=1e-5, atol=1e-6)
    stats = last_graph_statistics(model)
    assert stats["graph"] == "blaze" and stats["kv_fraction"] == 1.0

    remove_vggt_cosa_v2(model)
    make_vggt_frame_graph_sparse(model, graph="blaze:k2")
    assert model(images).shape == expected.shape
    stats = last_graph_statistics(model)
    assert stats["kv_fraction"] == 2 / 5 and stats["blaze_views_per_layer"] == [2.0]
    remove_vggt_cosa_v2(model)
    assert last_graph_statistics(model) is None
    torch.testing.assert_close(model(images), expected)


def test_shared_views_are_evenly_spaced_and_fixed():
    from vggt_mps.blaze_baseline import uniform_shared_views

    assert uniform_shared_views(48, 6) == [0, 8, 16, 24, 32, 40]
    assert uniform_shared_views(48, 6, start=4) == [4, 12, 20, 28, 36, 44]
    assert uniform_shared_views(5, 9) == [0, 1, 2, 3, 4]
    assert parse_graph_spec("shared:k6") == ("shared", {"max_views": 6})
    assert normalize_graph_spec("shared:k6+anchor@4") == "shared:k6+anchor@4"


def test_shared_patch_is_exact_with_all_views_and_reversible():
    dense = TinyVGGT().eval()
    images = torch.randn(1, 5, 3, 4, 4)
    expected = dense(images)

    model = copy.deepcopy(dense).eval()
    make_vggt_frame_graph_sparse(model, graph="shared:k5")
    torch.testing.assert_close(model(images), expected, rtol=1e-5, atol=1e-6)

    remove_vggt_cosa_v2(model)
    make_vggt_frame_graph_sparse(model, graph="shared:k2+anchor@1")
    assert model(images).shape == expected.shape
    stats = last_graph_statistics(model)
    assert stats["graph"] == "shared" and stats["kv_fraction"] == 2 / 5
    controller = model._cosa_v2_controller
    assert controller.last_frame_mask[0, 0].nonzero().flatten().tolist() == [1, 3]
    remove_vggt_cosa_v2(model)
    torch.testing.assert_close(model(images), expected)
