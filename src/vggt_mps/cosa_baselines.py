"""Frame-graph baselines and measured graph statistics for CoSA V2.

Every baseline uses the same construction as CoSA (``k`` non-self neighbours
per frame, then the same symmetric closure) and the same block-sparse
attention patch from :mod:`vggt_mps.cosa_v2`.  Only the neighbour-selection
rule differs, so an ablation isolates the value of the covisibility signal:

* ``cosa``     -- top-k cosine similarity of DINOv2 CLS descriptors (the method)
* ``random``   -- k uniformly random frames (seeded)
* ``temporal`` -- k nearest frames by index (sliding window)
* ``uniform``  -- k frames at evenly spaced circular offsets (strided)

Descriptor-driven variants that trade covisibility against coverage:

* ``bridge``   -- ``k - b`` most similar frames plus ``b`` long-range bridge
  edges at evenly spaced circular index offsets (``b = max(1, k // 3)``)
* ``mmr``      -- greedy maximal marginal relevance: each new neighbour
  maximizes ``sim(i, j) - lambda * max_n sim(j, n)`` over the neighbours
  ``n`` already chosen; ``lambda = 0`` is exactly ``cosa``

Options can be given inline as ``"bridge:2"`` (``b``) or ``"mmr:0.3"``
(``lambda``); see :func:`parse_graph_spec`.

Sparsity must be reported from the graph that was actually used, so
:func:`graph_statistics` measures it from the boolean frame mask, together
with connectivity (components, diameter, spectral gap) of that graph.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .cosa_v2 import CoSAV2Config, _CoSAV2Controller, make_vggt_cosa_v2

GRAPH_TYPES = ("cosa", "random", "temporal", "uniform", "bridge", "mmr", "blaze", "shared")
DESCRIPTOR_GRAPHS = ("bridge", "mmr")
DEFAULT_MMR_LAMBDA = 0.5
ANCHOR_SUFFIX = "+anchor"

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


def parse_graph_spec(spec: str) -> Tuple[str, Dict[str, Any]]:
    """Split ``"bridge:2"`` / ``"mmr:0.3"`` into a graph type and its options.

    A ``"+anchor"`` suffix (``"uniform+anchor"``, ``"bridge:2+anchor"``) sets
    ``options["anchor"] = True``: see :func:`add_reference_anchor`.  The hub
    frame defaults to 0 (VGGT's reference); ``"+anchor@mid"`` or
    ``"+anchor@<index>"`` also sets ``options["anchor_frame"]`` (a control).
    """
    spec = spec.strip()
    base, sep, anchor_spec = spec.partition(ANCHOR_SUFFIX)
    anchor = bool(sep)
    anchor_frame: Any = None
    if anchor:
        if anchor_spec.startswith("@"):
            anchor_frame = anchor_spec[1:]
            if anchor_frame != "mid":
                anchor_frame = int(anchor_frame)
        elif anchor_spec:
            raise ValueError(f"bad anchor suffix in {spec!r}; use +anchor or +anchor@<mid|index>")
        spec = base
    name, _, value = spec.partition(":")
    graph_type = normalize_graph_type(name.strip())
    options: Dict[str, Any] = {}
    if value:
        if graph_type == "bridge":
            options["n_bridge"] = int(value)
        elif graph_type == "mmr":
            options["mmr_lambda"] = float(value)
        elif graph_type == "blaze":
            # "blaze:0.3" sets the DPP threshold epsilon; "blaze:k6" picks exactly 6 views.
            if value.startswith("k"):
                options["max_views"] = int(value[1:])
            else:
                options["epsilon"] = float(value)
        elif graph_type == "shared":
            # "shared:k6": 6 evenly spaced frames (from frame 0, or the +anchor@ index) as one K/V set.
            if not value.startswith("k"):
                raise ValueError(f"shared takes k<views>, e.g. shared:k6 (got {spec!r})")
            options["max_views"] = int(value[1:])
        else:
            raise ValueError(f"graph {graph_type!r} takes no option (got {spec!r})")
    if anchor:
        options["anchor"] = True
        if anchor_frame is not None:
            options["anchor_frame"] = anchor_frame
    return graph_type, options


def normalize_graph_spec(spec: str) -> str:
    """Canonical spec string, e.g. ``"covisibility"`` -> ``"cosa"``."""
    graph_type, options = parse_graph_spec(spec)
    anchor = options.pop("anchor", False)
    anchor_frame = options.pop("anchor_frame", None)
    if "max_views" in options:
        graph_type = f"{graph_type}:k{options['max_views']}"
    elif options:
        graph_type = f"{graph_type}:{next(iter(options.values()))}"
    if anchor:
        graph_type += ANCHOR_SUFFIX + ("" if anchor_frame is None else f"@{anchor_frame}")
    return graph_type


def resolve_anchor_frame(anchor_frame: Any, frame_count: int) -> int:
    """Hub index for ``anchor_frame`` (None -> 0, ``"mid"`` -> ``S // 2``)."""
    if anchor_frame is None:
        return 0
    if anchor_frame == "mid":
        return frame_count // 2
    return int(anchor_frame) % frame_count


def add_reference_anchor(frame_mask: Tensor, reference: int = 0) -> Tensor:
    """Connect every frame to the reference frame in both directions.

    VGGT predicts all cameras in the coordinate frame of the first input frame,
    so a sparse graph in which most frames never attend to it can lose global
    pose consistency.  The anchor adds one dense row and column (about ``2/S``
    of the KV budget).
    """
    graph = frame_mask.clone()
    graph[..., reference, :] = True
    graph[..., :, reference] = True
    return graph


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


def _similarities(descriptors: Tensor) -> Tensor:
    if descriptors.ndim == 2:
        descriptors = descriptors.unsqueeze(0)
    features = F.normalize(descriptors.float(), p=2, dim=-1)
    return features @ features.transpose(-2, -1)


def build_bridge_graph(
    descriptors: Tensor,
    k_nearest: int = 3,
    symmetric: bool = True,
    n_bridge: Optional[int] = None,
) -> Tensor:
    """Top-(k - b) covisibility neighbours plus ``b`` long-range bridge edges.

    Bridge ``j`` (1..b) goes to the unused frame whose circular index offset is
    closest to ``j * S / (b + 1)``, so every row keeps exactly
    ``min(k, S-1)`` non-self neighbours before closure.  For ordered sequences
    (CO3D) bridges are long-range in time; for unordered collections they act
    as quasi-random shortcuts.
    """
    similarities = _similarities(descriptors)
    batch_size, frame_count, _ = similarities.shape
    device = similarities.device
    effective_k = min(k_nearest, max(frame_count - 1, 0))
    if n_bridge is None:
        n_bridge = max(1, effective_k // 3) if effective_k >= 2 else 0
    n_bridge = max(0, min(n_bridge, effective_k))
    n_local = effective_k - n_bridge

    eye = torch.eye(frame_count, dtype=torch.bool, device=device)
    used = eye.expand(batch_size, -1, -1).clone()
    if n_local:
        scores = similarities.masked_fill(eye, float("-inf"))
        used.scatter_(-1, scores.topk(n_local, dim=-1).indices, True)

    index = torch.arange(frame_count, device=device)
    offset = ((index[None, :] - index[:, None]) % frame_count).float()
    for j in range(1, n_bridge + 1):
        target = (j * frame_count) // (n_bridge + 1)
        cost = (offset - target).abs().expand(batch_size, -1, -1).masked_fill(used, float("inf"))
        used.scatter_(-1, cost.argmin(dim=-1, keepdim=True), True)

    if symmetric:
        used = used | used.transpose(-2, -1)
    return used


def build_mmr_graph(
    descriptors: Tensor,
    k_nearest: int = 3,
    symmetric: bool = True,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
) -> Tensor:
    """Greedy maximal-marginal-relevance neighbours (covisible but not redundant).

    Step ``t`` picks ``argmax_j sim(i, j) - lambda * max_{n in N_i} sim(j, n)``
    over frames not yet chosen; redundancy starts at 0, so the first neighbour
    is the most similar frame and ``lambda = 0`` reproduces CoSA top-k.
    """
    similarities = _similarities(descriptors)
    batch_size, frame_count, _ = similarities.shape
    device = similarities.device
    effective_k = min(k_nearest, max(frame_count - 1, 0))

    eye = torch.eye(frame_count, dtype=torch.bool, device=device)
    chosen = eye.expand(batch_size, -1, -1).clone()
    redundancy = torch.zeros_like(similarities)
    for _ in range(effective_k):
        scores = (similarities - mmr_lambda * redundancy).masked_fill(chosen, float("-inf"))
        pick = scores.argmax(dim=-1, keepdim=True)
        chosen.scatter_(-1, pick, True)
        # Row i of picked_rows is sim(pick_i, :).
        picked_rows = similarities.gather(1, pick.expand(-1, -1, frame_count))
        redundancy = torch.maximum(redundancy, picked_rows)

    if symmetric:
        chosen = chosen | chosen.transpose(-2, -1)
    return chosen


def graph_connectivity(frame_mask: Tensor) -> Dict[str, float]:
    """Topology of the undirected frame graph, averaged over the batch.

    Returns:
        ``components``: number of connected components.
        ``diameter``: longest shortest path in hops, ``-1`` if disconnected.
        ``algebraic_connectivity``: second-smallest eigenvalue of the
        normalized Laplacian (spectral gap; 0 iff disconnected).
        ``mean_index_distance``: mean ``|i - j| / S`` over edges, i.e. how far
        apart in the sequence linked frames are.
        ``ref_reach``: fraction of the other frames connected to frame 0
        (VGGT's reference frame).
        ``ref_hops``: mean shortest-path hops from those frames to frame 0.
    """
    if frame_mask.ndim == 2:
        frame_mask = frame_mask.unsqueeze(0)
    mask = frame_mask.bool().cpu()
    frame_count = mask.shape[-1]
    eye = torch.eye(frame_count, dtype=torch.bool)
    index = torch.arange(frame_count, dtype=torch.float64)
    distance = (index[None, :] - index[:, None]).abs() / max(frame_count, 1)

    totals = {"components": 0.0, "diameter": 0.0, "algebraic_connectivity": 0.0,
              "mean_index_distance": 0.0, "ref_reach": 0.0, "ref_hops": 0.0}
    for graph in mask:
        adjacency = (graph | graph.T) & ~eye
        step = (adjacency | eye).float()
        reach, hops = eye.clone(), 0
        while True:
            expanded = (reach.float() @ step) > 0
            if torch.equal(expanded, reach):
                break
            reach, hops = expanded, hops + 1
        components = len({tuple(row.nonzero().flatten().tolist()) for row in reach})

        # Breadth-first hop counts from the reference frame 0.
        ref_distance = torch.full((frame_count,), -1, dtype=torch.long)
        frontier = torch.zeros(frame_count, dtype=torch.bool)
        frontier[0] = True
        ref_distance[0], level = 0, 0
        while frontier.any():
            level += 1
            frontier = adjacency[frontier].any(0) & (ref_distance < 0)
            ref_distance[frontier] = level
        others = ref_distance[1:]
        reached = others[others > 0]

        degree = adjacency.sum(-1).double()
        inv_sqrt = torch.where(degree > 0, degree.rsqrt(), torch.zeros_like(degree))
        laplacian = torch.eye(frame_count, dtype=torch.float64) - (
            inv_sqrt[:, None] * adjacency.double() * inv_sqrt[None, :]
        )
        eigenvalues = torch.linalg.eigvalsh(laplacian)
        spectral_gap = float(eigenvalues[1]) if frame_count > 1 else 0.0

        edges = adjacency.sum()
        totals["components"] += components
        totals["diameter"] += hops if components == 1 else -1
        totals["algebraic_connectivity"] += max(spectral_gap, 0.0) if components == 1 else 0.0
        totals["mean_index_distance"] += (
            float((distance * adjacency).sum() / edges) if edges else 0.0
        )
        totals["ref_reach"] += reached.numel() / max(frame_count - 1, 1)
        totals["ref_hops"] += float(reached.double().mean()) if reached.numel() else 0.0
    return {key: value / mask.shape[0] for key, value in totals.items()}


def graph_statistics(frame_mask: Tensor) -> Dict[str, float]:
    """Measure the frame graph that was actually used.

    Returns:
        ``frames``: S.
        ``density``: fraction of off-diagonal frame pairs retained.
        ``sparsity``: ``1 - density``.
        ``mean_degree`` / ``min_degree`` / ``max_degree``: non-self neighbours per frame.
        ``kv_fraction``: fraction of key/value blocks each query attends to,
        including itself -- the ratio of global-attention FLOPs to dense.
        Plus the connectivity keys of :func:`graph_connectivity`.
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
        **graph_connectivity(mask),
    }


class _FrameGraphController(_CoSAV2Controller):
    """CoSA V2 controller whose frame graph comes from a baseline rule."""

    def __init__(
        self,
        aggregator: nn.Module,
        config: CoSAV2Config,
        graph_type: str,
        seed: int,
        n_bridge: Optional[int] = None,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
        anchor: bool = False,
        anchor_frame: Any = None,
    ):
        super().__init__(aggregator, config)
        self.graph_type = graph_type
        self.seed = seed
        self.n_bridge = n_bridge
        self.mmr_lambda = mmr_lambda
        self.anchor = anchor
        self.anchor_frame = anchor_frame

    def build_graph(self, descriptors: Tensor) -> Tensor:
        k, symmetric = self.config.k_nearest, self.config.symmetric
        if self.graph_type == "cosa":
            return super().build_graph(descriptors)
        if self.graph_type == "bridge":
            return build_bridge_graph(descriptors, k, symmetric, n_bridge=self.n_bridge)
        return build_mmr_graph(descriptors, k, symmetric, mmr_lambda=self.mmr_lambda)

    def capture_descriptors(self, module, inputs, output) -> None:
        self._capture_graph(module, inputs, output)
        if self.anchor:
            reference = resolve_anchor_frame(self.anchor_frame, self.frame_mask.shape[-1])
            self.frame_mask = add_reference_anchor(self.frame_mask, reference)
            self.last_frame_mask = self.frame_mask.detach()

    def _capture_graph(self, module, inputs, output) -> None:
        if self.graph_type == "cosa" or self.graph_type in DESCRIPTOR_GRAPHS:
            super().capture_descriptors(module, inputs, output)
            return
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
    n_bridge: Optional[int] = None,
    mmr_lambda: Optional[float] = None,
    anchor: Optional[bool] = None,
) -> nn.Module:
    """Install CoSA V2 block-sparse global attention with a chosen frame graph.

    ``graph`` may carry an inline option (``"bridge:2"``, ``"mmr:0.3"``);
    explicit ``n_bridge`` / ``mmr_lambda`` arguments take precedence.  A
    ``"+anchor"`` suffix or ``anchor=True`` links every frame to frame 0.
    ``graph="cosa"`` is identical to :func:`make_vggt_cosa_v2`.  Remove with
    :func:`vggt_mps.cosa_v2.remove_vggt_cosa_v2`.
    """
    graph, options = parse_graph_spec(graph)
    if n_bridge is not None:
        options["n_bridge"] = n_bridge
    if mmr_lambda is not None:
        options["mmr_lambda"] = mmr_lambda
    if anchor is not None:
        options["anchor"] = anchor
    if graph == "blaze":
        # BlazeVGGT always keeps a start view; "+anchor@mid" moves it (a control).
        from .blaze_baseline import DEFAULT_EPSILON, make_vggt_blaze

        if getattr(vggt_model, "_cosa_v2_controller", None) is not None:
            return vggt_model
        return make_vggt_blaze(
            vggt_model,
            epsilon=options.get("epsilon", 0.0 if "max_views" in options else DEFAULT_EPSILON),
            max_views=options.get("max_views"),
            start=options.get("anchor_frame"),
        )
    if graph == "shared":
        # Control for blaze: same shared K/V structure, evenly spaced views, no DPP.
        from .blaze_baseline import make_vggt_shared

        if "max_views" not in options:
            raise ValueError("shared needs a view count, e.g. shared:k6")
        return make_vggt_shared(vggt_model, options["max_views"], start=options.get("anchor_frame"))
    if graph == "cosa" and not options.get("anchor"):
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
        **options,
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
    if stats["graph"] == "bridge":
        stats["n_bridge"] = controller.n_bridge
    elif stats["graph"] == "mmr":
        stats["mmr_lambda"] = controller.mmr_lambda
    stats["anchor"] = bool(getattr(controller, "anchor", False))
    if stats["anchor"]:
        stats["anchor_frame"] = resolve_anchor_frame(controller.anchor_frame, stats["frames"])
    stats["descriptor_source"] = controller.descriptor_source
    if stats["graph"] in ("blaze", "shared"):
        # The selection can change per block; report the mean K/V share over blocks.
        stats["kv_fraction"] = controller.kv_fraction()
        stats["blaze_epsilon"] = controller.epsilon
        stats["blaze_views_per_layer"] = list(controller.layer_view_counts)
    return stats


__all__ = [
    "GRAPH_TYPES",
    "add_reference_anchor",
    "build_bridge_graph",
    "build_mmr_graph",
    "build_random_graph",
    "build_temporal_graph",
    "build_uniform_graph",
    "graph_connectivity",
    "graph_statistics",
    "last_graph_statistics",
    "make_vggt_frame_graph_sparse",
    "normalize_graph_spec",
    "normalize_graph_type",
    "parse_graph_spec",
]
