"""Unit tests for CoSA V2 frame-graph baselines and graph statistics."""

import copy

import pytest
import torch

from tests.test_cosa_v2 import TinyVGGT
from vggt_mps.cosa_baselines import (
    add_reference_anchor,
    build_bridge_graph,
    build_mmr_graph,
    build_random_graph,
    build_temporal_graph,
    build_uniform_graph,
    graph_statistics,
    last_graph_statistics,
    graph_connectivity,
    make_vggt_frame_graph_sparse,
    normalize_graph_spec,
    normalize_graph_type,
    parse_graph_spec,
)
from vggt_mps.cosa_v2 import build_covisibility_graph, remove_vggt_cosa_v2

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
    # Frame 3 is isolated.
    assert stats["components"] == 2
    assert stats["diameter"] == -1
    assert stats["algebraic_connectivity"] == 0.0


def test_aliases_map_to_graph_types():
    assert normalize_graph_type("covisibility") == "cosa"
    assert normalize_graph_type("sliding_window") == "temporal"
    with pytest.raises(ValueError):
        normalize_graph_type("bogus")


def test_connectivity_of_path_and_ring():
    path = torch.eye(6, dtype=torch.bool)
    for i in range(5):
        path[i, i + 1] = path[i + 1, i] = True
    stats = graph_connectivity(path)
    assert stats["components"] == 1
    assert stats["diameter"] == 5
    assert stats["mean_index_distance"] == pytest.approx(1 / 6)

    ring = path.clone()
    ring[0, 5] = ring[5, 0] = True
    ring_stats = graph_connectivity(ring)
    assert ring_stats["diameter"] == 3
    assert ring_stats["algebraic_connectivity"] > stats["algebraic_connectivity"] > 0


def _clustered_descriptors(frames=12, dim=16, seed=0):
    # Smoothly drifting descriptors: neighbours in index are most similar.
    generator = torch.Generator().manual_seed(seed)
    base = torch.randn(dim, generator=generator)
    drift = torch.randn(frames, dim, generator=generator).cumsum(0) * 0.3
    return (base + drift).unsqueeze(0)


def test_bridge_graph_keeps_budget_and_adds_long_range_edges():
    descriptors = _clustered_descriptors()
    directed = build_bridge_graph(descriptors, k_nearest=3, symmetric=False)
    assert torch.all(directed.sum(-1) == 4)
    # Default b = max(1, k // 3) = 1: two covisibility edges are kept.
    local = build_covisibility_graph(descriptors, k_nearest=2, symmetric=False)
    assert torch.all(directed >= local)
    stats = graph_connectivity(build_bridge_graph(descriptors, k_nearest=3))
    cosa_stats = graph_connectivity(build_covisibility_graph(descriptors, k_nearest=3))
    assert stats["mean_index_distance"] > cosa_stats["mean_index_distance"]
    assert stats["components"] == 1

    # b = 0 is plain CoSA; b = k is uniform-like and still exactly k edges.
    assert torch.equal(
        build_bridge_graph(descriptors, 3, n_bridge=0),
        build_covisibility_graph(descriptors, 3),
    )
    assert torch.all(build_bridge_graph(descriptors, 3, False, n_bridge=3).sum(-1) == 4)


def test_mmr_graph_reduces_to_cosa_and_diversifies():
    descriptors = _clustered_descriptors()
    assert torch.equal(
        build_mmr_graph(descriptors, 3, mmr_lambda=0.0),
        build_covisibility_graph(descriptors, 3),
    )
    directed = build_mmr_graph(descriptors, 3, symmetric=False, mmr_lambda=1.0)
    assert torch.all(directed.sum(-1) == 4)
    # The most similar frame is always the first pick.
    top1 = build_covisibility_graph(descriptors, 1, symmetric=False)
    assert torch.all(directed >= top1)
    assert not torch.equal(directed, build_covisibility_graph(descriptors, 3, False))


def test_graph_specs():
    assert parse_graph_spec("bridge:2") == ("bridge", {"n_bridge": 2})
    assert parse_graph_spec("mmr:0.3") == ("mmr", {"mmr_lambda": 0.3})
    assert normalize_graph_spec("covisibility") == "cosa"
    assert normalize_graph_spec("mmr:0.3") == "mmr:0.3"
    with pytest.raises(ValueError):
        parse_graph_spec("uniform:2")
    assert parse_graph_spec("bridge:2+anchor") == ("bridge", {"n_bridge": 2, "anchor": True})
    assert normalize_graph_spec("covisibility+anchor") == "cosa+anchor"
    assert normalize_graph_spec("bridge:2+anchor") == "bridge:2+anchor"
    assert parse_graph_spec("uniform+anchor@mid") == ("uniform", {"anchor": True, "anchor_frame": "mid"})
    assert normalize_graph_spec("bridge:2+anchor@5") == "bridge:2+anchor@5"
    with pytest.raises(ValueError):
        parse_graph_spec("uniform+anchorx")


def test_reference_hops_measure_distance_to_frame_zero():
    path = torch.zeros(1, 5, 5, dtype=torch.bool)
    for i in range(4):
        path[0, i, i + 1] = True
    stats = graph_connectivity(path)
    assert stats["ref_reach"] == 1.0
    assert stats["ref_hops"] == pytest.approx((1 + 2 + 3 + 4) / 4)

    split = path.clone()
    split[0, 1, 2] = False  # frames 2-4 lose their route to frame 0
    stats = graph_connectivity(split)
    assert stats["ref_reach"] == pytest.approx(1 / 4)
    assert stats["ref_hops"] == 1.0

    anchored = graph_connectivity(add_reference_anchor(split))
    assert anchored["ref_reach"] == 1.0 and anchored["ref_hops"] == 1.0


def test_reference_anchor_links_every_frame_to_frame_zero():
    graph = build_uniform_graph(1, 9, 1, True)
    anchored = add_reference_anchor(graph)
    assert anchored[0, 0].all() and anchored[0, :, 0].all()
    assert torch.all(anchored >= graph)
    assert not graph[0, 0].all()
    assert graph_statistics(anchored)["components"] == 1


@pytest.mark.parametrize(
    "graph",
    [
        "cosa", "random", "temporal", "uniform", "bridge", "mmr", "mmr:1.0",
        "cosa+anchor", "uniform+anchor", "uniform+anchor@mid",
    ],
)
def test_frame_graph_patch_reports_used_graph_and_is_reversible(graph):
    dense = TinyVGGT().eval()
    images = torch.randn(1, 5, 3, 4, 4)
    expected = dense(images)

    sparse = copy.deepcopy(dense).eval()
    make_vggt_frame_graph_sparse(sparse, graph=graph, k_nearest=1)
    assert sparse(images).shape == expected.shape
    stats = last_graph_statistics(sparse)
    assert stats["graph"] == graph.split(":")[0].split("+")[0]
    assert stats["anchor"] == ("+anchor" in graph)
    if stats["anchor"]:
        assert stats["components"] == 1 and stats["max_degree"] == 4  # the hub sees all others
        assert stats["anchor_frame"] == (2 if graph.endswith("@mid") else 0)
    assert stats["components"] >= 1
    assert stats["frames"] == 5
    assert 1 <= stats["min_degree"] <= stats["max_degree"]
    assert stats["sparsity"] > 0

    remove_vggt_cosa_v2(sparse)
    assert last_graph_statistics(sparse) is None
    torch.testing.assert_close(sparse(images), expected)

    # A full graph is exact dense attention for every graph rule.
    make_vggt_frame_graph_sparse(sparse, graph=graph, k_nearest=10)
    torch.testing.assert_close(sparse(images), expected, rtol=1e-5, atol=1e-6)
