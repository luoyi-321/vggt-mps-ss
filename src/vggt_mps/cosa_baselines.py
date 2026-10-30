"""Frame-graph baselines and measured graph statistics for CoSA V2.

Every baseline uses the same construction as CoSA (``k`` non-self neighbours
per frame, then the same symmetric closure) and the same block-sparse
attention patch from :mod:`vggt_mps.cosa_v2`.  Only the neighbour-selection
rule differs, so an ablation isolates the value of the covisibility signal:

* ``cosa``     -- top-k cosine similarity of DINOv2 CLS descriptors (the method)
* ``random``   -- k uniformly random frames (seeded)
* ``temporal`` -- k nearest frames by index (sliding window)
* ``uniform``  -- k frames at evenly spaced circular offsets (strided)

Sparsity must be reported from the graph that was actually used, so
:func:`graph_statistics` measures it from the boolean frame mask.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn

from .cosa_v2 import CoSAV2Config, _CoSAV2Controller, make_vggt_cosa_v2

GRAPH_TYPES = ("cosa", "random", "temporal", "uniform")

# Names used by older ablation scripts and configs.
GRAPH_ALIASES = {
    "covisibility": "cosa",
    "sliding_window": "temporal",
    "window": "temporal",
    "strided": "uniform",
}


def normalize_graph_type(graph_type: str) -> str:
    graph_type = GRAPH_ALIASES.get(graph_type, graph_type)
    if graph_type not in GRAPH_TYPES:
        raise ValueError(f"unknown graph type {graph_type!r}; expected one of {GRAPH_TYPES}")
    return graph_type


def _finalize(neighbours: Tensor, batch_size: int, frame_count: int, symmetric: bool) -> Tensor:
    """Scatter ``[S, k]`` neighbour indices into a self-inclusive ``[B, S, S]`` mask."""
    graph = torch.eye(frame_count, dtype=torch.bool, device=neighbours.device)
    graph = graph.expand(batch_size, -1, -1).clone()
    if neighbours.numel():
        graph.scatter_(-1, neighbours.expand(batch_size, -1, -1), True)
    if symmetric:
        graph = graph | graph.transpose(-2, -1)
    return graph


def build_random_graph(
    batch_size: int,
    frame_count: int,
    k_nearest: int,
    symmetric: bool = True,
    seed: int = 0,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Each frame keeps ``k`` distinct non-self frames chosen uniformly at random."""
    effective_k = min(k_nearest, max(frame_count - 1, 0))
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(frame_count, frame_count, generator=generator)
    scores.fill_diagonal_(-1.0)
    neighbours = scores.topk(effective_k, dim=-1).indices if effective_k else scores[:, :0].long()
    return _finalize(neighbours.to(device), batch_size, frame_count, symmetric)


def build_temporal_graph(
    batch_size: int,
    frame_count: int,
    k_nearest: int,
    symmetric: bool = True,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Each frame keeps its ``k`` nearest frames by index (+1, -1, +2, -2, ...).

    Frames near the sequence ends take extra neighbours from the open side, so
    every row has exactly ``min(k, S-1)`` non-self neighbours before closure.
    """
    effective_k = min(k_nearest, max(frame_count - 1, 0))
    index = torch.arange(frame_count)
    distance = (index[None, :] - index[:, None]).abs().float()
    # Tie-break toward the later frame so +1 precedes -1 at equal distance.
    distance = distance - 1e-3 * (index[None, :] > index[:, None]).float()
    distance.fill_diagonal_(float("inf"))
    neighbours = (-distance).topk(effective_k, dim=-1).indices if effective_k else index[:, None][:, :0]
    return _finalize(neighbours.to(device), batch_size, frame_count, symmetric)


def build_uniform_graph(
    batch_size: int,
    frame_count: int,
    k_nearest: int,
    symmetric: bool = True,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Each frame keeps ``k`` frames at evenly spaced circular offsets."""
    effective_k = min(k_nearest, max(frame_count - 1, 0))
    index = torch.arange(frame_count)
    # floor(j * S / (k + 1)) for j = 1..k is distinct and lies in [1, S-1].
    offsets = (torch.arange(1, effective_k + 1) * frame_count) // (effective_k + 1)
    neighbours = (index[:, None] + offsets[None, :]) % max(frame_count, 1)
    return _finalize(neighbours.to(device), batch_size, frame_count, symmetric)


def graph_statistics(frame_mask: Tensor) -> Dict[str, float]:
    """Measure the frame graph that was actually used.

    Returns:
        ``frames``: S.
        ``density``: fraction of off-diagonal frame pairs retained.
        ``sparsity``: ``1 - density``.
        ``mean_degree`` / ``min_degree`` / ``max_degree``: non-self neighbours per frame.
        ``kv_fraction``: fraction of key/value blocks each query attends to,
        including itself -- the ratio of global-attention FLOPs to dense.
    """
    if frame_mask.ndim == 2:
        frame_mask = frame_mask.unsqueeze(0)
    mask = frame_mask.bool()
    batch_size, frame_count, _ = mask.shape
    eye = torch.eye(frame_count, dtype=torch.bool, device=mask.device)
    degree = (mask & ~eye).sum(dim=-1).float()
    off_diagonal_pairs = batch_size * frame_count * max(frame_count - 1, 0)
    density = float(degree.sum() / off_diagonal_pairs) if off_diagonal_pairs else 1.0
    return {
        "frames": frame_count,
        "density": density,
        "sparsity": 1.0 - density,
        "mean_degree": float(degree.mean()),
        "min_degree": int(degree.min()),
        "max_degree": int(degree.max()),
        "kv_fraction": float(mask.float().mean()),
    }


class _FrameGraphController(_CoSAV2Controller):
    """CoSA V2 controller whose frame graph comes from a baseline rule."""

    def __init__(self, aggregator: nn.Module, config: CoSAV2Config, graph_type: str, seed: int):
        super().__init__(aggregator, config)
        self.graph_type = graph_type
        self.seed = seed

    def capture_descriptors(self, module, inputs, output) -> None:
        if isinstance(output, dict):
            reference = next(v for v in output.values() if torch.is_tensor(v))
        else:
            reference = output
        k, symmetric = self.config.k_nearest, self.config.symmetric
        args = (self.batch_size, self.frame_count, k, symmetric)
        if self.graph_type == "random":
            graph = build_random_graph(*args, seed=self.seed, device=reference.device)
        elif self.graph_type == "temporal":
            graph = build_temporal_graph(*args, device=reference.device)
        else:
            graph = build_uniform_graph(*args, device=reference.device)
        self.descriptor_source = self.graph_type
        self.frame_mask = graph
        self.last_frame_mask = graph


def make_vggt_frame_graph_sparse(
    vggt_model: nn.Module,
    graph: str = "cosa",
    k_nearest: int = 3,
    symmetric: bool = True,
    seed: int = 0,
) -> nn.Module:
    """Install CoSA V2 block-sparse global attention with a chosen frame graph.

    ``graph="cosa"`` is identical to :func:`make_vggt_cosa_v2`.  Remove with
    :func:`vggt_mps.cosa_v2.remove_vggt_cosa_v2`.
    """
    graph = normalize_graph_type(graph)
    if graph == "cosa":
        return make_vggt_cosa_v2(vggt_model, k_nearest=k_nearest, symmetric=symmetric)
    if getattr(vggt_model, "_cosa_v2_controller", None) is not None:
        return vggt_model
    aggregator = getattr(vggt_model, "aggregator", None)
    if aggregator is None:
        raise TypeError("model does not expose a VGGT aggregator")

    controller = _FrameGraphController(
        aggregator,
        CoSAV2Config(k_nearest=k_nearest, symmetric=symmetric),
        graph_type=graph,
        seed=seed,
    )
    controller.install()
    object.__setattr__(vggt_model, "_cosa_v2_controller", controller)
    return vggt_model


def last_graph_statistics(vggt_model: nn.Module) -> Optional[Dict[str, float]]:
    """Statistics of the frame graph used in the model's most recent forward."""
    controller = getattr(vggt_model, "_cosa_v2_controller", None)
    if controller is None or controller.last_frame_mask is None:
        return None
    stats = graph_statistics(controller.last_frame_mask)
    stats["graph"] = getattr(controller, "graph_type", "cosa")
    stats["descriptor_source"] = controller.descriptor_source
    return stats


__all__ = [
    "GRAPH_TYPES",
    "build_random_graph",
    "build_temporal_graph",
    "build_uniform_graph",
    "graph_statistics",
    "last_graph_statistics",
    "make_vggt_frame_graph_sparse",
    "normalize_graph_type",
]
