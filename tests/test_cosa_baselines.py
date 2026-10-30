"""Unit tests for CoSA V2 frame-graph baselines and graph statistics."""

import copy

import pytest
import torch

from tests.test_cosa_v2 import TinyVGGT
from vggt_mps.cosa_baselines import (
    build_random_graph,
    build_temporal_graph,
    build_uniform_graph,
    graph_statistics,
    last_graph_statistics,
    make_vggt_frame_graph_sparse,
    normalize_graph_type,
)
from vggt_mps.cosa_v2 import remove_vggt_cosa_v2

BUILDERS = {
    "random": lambda b, s, k, sym: build_random_graph(b, s, k, sym, seed=3),
    "temporal": build_temporal_graph,
    "uniform": build_uniform_graph,
}


def _neighbours(graph, frame):
    row = graph[0, frame].clone()
    row[frame] = False
    return set(row.nonzero().flatten().tolist())


@pytest.mark.parametrize("name", sorted(BUILDERS))
def test_baselines_match_cosa_construction(name):
    build = BUILDERS[name]
    directed = build(2, 9, 3, False)
    assert directed.shape == (2, 9, 9)
    assert torch.all(torch.diagonal(directed, dim1=-2, dim2=-1))
    # Exactly k non-self neighbours per frame before the symmetric closure.
    assert torch.all(directed.sum(-1) == 4)

    closed = build(2, 9, 3, True)
    assert torch.all(closed == closed.transpose(-2, -1))
    assert torch.all(closed >= directed)

    assert torch.all(build(1, 5, 99, True))
    assert torch.equal(build(1, 4, 0, True)[0], torch.eye(4, dtype=torch.bool))


def test_temporal_graph_uses_index_neighbours():
    graph = build_temporal_graph(1, 6, 2, symmetric=False)
    assert _neighbours(graph, 0) == {1, 2}
    assert _neighbours(graph, 3) == {2, 4}
    assert _neighbours(graph, 5) == {3, 4}


def test_uniform_graph_uses_even_circular_offsets():
    graph = build_uniform_graph(1, 8, 3, symmetric=False)
    assert _neighbours(graph, 0) == {2, 4, 6}
    assert _neighbours(graph, 7) == {1, 3, 5}


def test_random_graph_is_seeded():
    first = build_random_graph(1, 12, 3, seed=0)
    assert torch.equal(first, build_random_graph(1, 12, 3, seed=0))
    assert not torch.equal(first, build_random_graph(1, 12, 3, seed=1))


def test_graph_statistics_are_measured_from_mask():
    mask = torch.eye(4, dtype=torch.bool)
    mask[0, 1] = mask[1, 0] = True
    mask[0, 2] = mask[2, 0] = True
    stats = graph_statistics(mask)
    # 4 directed off-diagonal edges out of 4 * 3 pairs.
    assert stats["density"] == pytest.approx(4 / 12)
    assert stats["sparsity"] == pytest.approx(8 / 12)
    assert stats["mean_degree"] == pytest.approx(1.0)
    assert stats["min_degree"] == 0
    assert stats["max_degree"] == 2
    assert stats["kv_fraction"] == pytest.approx(8 / 16)


def test_aliases_map_to_graph_types():
    assert normalize_graph_type("covisibility") == "cosa"
    assert normalize_graph_type("sliding_window") == "temporal"
    with pytest.raises(ValueError):
        normalize_graph_type("bogus")


@pytest.mark.parametrize("graph", ["cosa", "random", "temporal", "uniform"])
def test_frame_graph_patch_reports_used_graph_and_is_reversible(graph):
    dense = TinyVGGT().eval()
    images = torch.randn(1, 5, 3, 4, 4)
    expected = dense(images)

    sparse = copy.deepcopy(dense).eval()
    make_vggt_frame_graph_sparse(sparse, graph=graph, k_nearest=1)
    assert sparse(images).shape == expected.shape
    stats = last_graph_statistics(sparse)
    assert stats["graph"] == graph
    assert stats["frames"] == 5
    assert 1 <= stats["min_degree"] <= stats["max_degree"]
    assert stats["sparsity"] > 0

    remove_vggt_cosa_v2(sparse)
    assert last_graph_statistics(sparse) is None
    torch.testing.assert_close(sparse(images), expected)

    # A full graph is exact dense attention for every graph rule.
    make_vggt_frame_graph_sparse(sparse, graph=graph, k_nearest=10)
    torch.testing.assert_close(sparse(images), expected, rtol=1e-5, atol=1e-6)
