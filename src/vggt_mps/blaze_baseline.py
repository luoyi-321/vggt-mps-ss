"""Re-implementation of BlazeVGGT (arXiv 2610.29454) frame-level K/V selection for VGGT.

The official code was not public when this was written, so this follows the
paper's Algorithm 1:

* at the input of every global-attention block, take each frame's camera token,
  centre it over the sequence and L2-normalise it;
* build an RBF kernel ``L_ij = exp(-d_ij / s)`` on cosine distance ``d_ij``, with
  ``s`` the median off-diagonal distance (the paper's "adaptive" scale);
* greedy DPP MAP selection that starts from the anchor view (frame 0) and adds
  the view with the largest Schur-complement residual while it is ``>= epsilon``
  (default 0.20) and fewer than ``max_views`` views are selected;
* every frame stays a query; keys and values come only from the selected views,
  and the selection is shared by all queries of that block.

Known differences from the paper: the bandwidth estimator and the Top-K cap are
not fully specified there (median distance and no cap are used here), and the
selection runs in all 24 global blocks.  ``start="mid"`` starts from frame
``S // 2`` instead of frame 0 (a control, not part of BlazeVGGT).

``make_vggt_shared`` is a control with the same shared-K/V structure but no
DPP: the K/V set is ``k`` evenly spaced frames ``start + floor(j * S / k)``,
fixed for every block.  Comparing it with ``blaze:k<k>`` separates the effect
of the DPP choice from the effect of every query sharing one K/V set.
"""

from __future__ import annotations

from types import MethodType
from typing import Any, List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from .cosa_v2 import CoSAV2Config, _CoSAV2Controller, _scaled_dot_product_attention

DEFAULT_EPSILON = 0.20


def dpp_kernel(camera_tokens: Tensor) -> Tensor:
    """``[S, C]`` camera tokens -> ``[S, S]`` RBF kernel on centred cosine distance."""
    tokens = camera_tokens.float()
    tokens = tokens - tokens.mean(dim=0, keepdim=True)
    tokens = tokens / tokens.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    distance = (1.0 - tokens @ tokens.T).clamp_min(0.0)
    frame_count = distance.shape[0]
    off_diagonal = distance[~torch.eye(frame_count, dtype=torch.bool, device=distance.device)]
    scale = off_diagonal.median().clamp_min(1e-6) if off_diagonal.numel() else distance.new_tensor(1.0)
    return torch.exp(-distance / scale)


def greedy_dpp_select(
    kernel: Tensor,
    epsilon: float = DEFAULT_EPSILON,
    max_views: Optional[int] = None,
    start: int = 0,
) -> List[int]:
    """Greedy MAP for a DPP (Chen et al. 2018) seeded with ``start``.

    A view is added while its residual (conditional variance given the views
    already chosen) is at least ``epsilon``; ``epsilon=0`` with ``max_views``
    picks exactly ``max_views`` views.
    """
    kernel = kernel.double()
    frame_count = kernel.shape[0]
    limit = frame_count if max_views is None else max(1, min(int(max_views), frame_count))
    residual = kernel.diagonal().clone()
    basis = kernel.new_zeros((limit, frame_count))
    selected = [int(start)]
    while True:
        j = selected[-1]
        row = len(selected) - 1
        scale = residual[j].clamp_min(1e-12).sqrt()
        projection = (kernel[j] - basis[:row, j] @ basis[:row]) / scale
        basis[row] = projection
        residual = residual - projection**2
        residual[selected] = float("-inf")
        if len(selected) >= limit:
            break
        best = int(torch.argmax(residual))
        if epsilon > 0 and residual[best] < epsilon:
            break
        selected.append(best)
    return selected


def _shared_kv_forward(module: nn.Module, x: Tensor, selected: List[Tensor], frame_count: int,
                       pos: Optional[Tensor] = None) -> Tensor:
    """All queries attend to the K/V of the selected frames only (one set per batch item)."""
    batch_size, token_count, channels = x.shape
    if token_count % frame_count:
        raise ValueError(f"global token count {token_count} is not divisible by {frame_count} frames")
    tokens_per_frame = token_count // frame_count
    qkv = module.qkv(x).reshape(batch_size, token_count, 3, module.num_heads, module.head_dim)
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    query, key = module.q_norm(query), module.k_norm(key)
    if module.rope is not None:
        query = module.rope(query, pos)
        key = module.rope(key, pos)
    shape = (batch_size, module.num_heads, frame_count, tokens_per_frame, module.head_dim)
    key, value = key.reshape(shape), value.reshape(shape)
    output = torch.empty_like(query)
    for b in range(batch_size):
        keep = selected[b].to(key.device)
        output[b : b + 1] = _scaled_dot_product_attention(
            module, query[b : b + 1], key[b : b + 1, :, keep].flatten(2, 3), value[b : b + 1, :, keep].flatten(2, 3)
        )
    output = output.transpose(1, 2).reshape(batch_size, token_count, channels)
    return module.proj_drop(module.proj(output))


class _BlazeController(_CoSAV2Controller):
    """Per-block DPP view selection over camera tokens; queries are never pruned."""

    graph_type = "blaze"

    def __init__(self, aggregator: nn.Module, epsilon: float = DEFAULT_EPSILON,
                 max_views: Optional[int] = None, start: Any = None) -> None:
        super().__init__(aggregator, CoSAV2Config(k_nearest=1))
        self.epsilon = float(epsilon)
        self.max_views = max_views
        self.start = start
        self.anchor = True
        self.anchor_frame = 0 if start is None else start
        self.selected: Optional[List[Tensor]] = None
        self.layer_view_counts: List[float] = []
        self._union: Optional[Tensor] = None
        self._block_hooks = []

    def begin(self, images: Tensor) -> None:
        super().begin(images)
        self.selected = None
        self.layer_view_counts = []
        self._union = torch.zeros(self.batch_size, self.frame_count, dtype=torch.bool)
        self.descriptor_source = "camera_token"

    def start_index(self) -> int:
        if self.start is None:
            return 0
        if self.start == "mid":
            return self.frame_count // 2
        return int(self.start) % self.frame_count

    def select(self, _block, args) -> None:
        tokens = args[0]
        batch_size, token_count, channels = tokens.shape
        frame_count = self.frame_count
        camera = tokens.reshape(batch_size, frame_count, token_count // frame_count, channels)[:, :, 0]
        with torch.no_grad():
            chosen = [
                torch.tensor(
                    greedy_dpp_select(dpp_kernel(camera[b]), self.epsilon, self.max_views, self.start_index()),
                    dtype=torch.long,
                )
                for b in range(batch_size)
            ]
        self.selected = chosen
        self.layer_view_counts.append(float(sum(len(c) for c in chosen)) / batch_size)
        for b, c in enumerate(chosen):
            self._union[b, c] = True
        mask = self._union[:, None, :].expand(-1, frame_count, -1).clone()
        self.last_frame_mask = mask

    def install(self) -> None:
        global_blocks = getattr(self.aggregator, "global_blocks", None)
        if global_blocks is None:
            raise TypeError("BlazeVGGT baseline requires a VGGT aggregator with global_blocks")
        controller = self
        for block in global_blocks:
            self._block_hooks.append(block.register_forward_pre_hook(self.select))
            attention = block.attn
            original_forward = attention.forward

            def blaze_forward(attention_self, x, pos=None, _original=original_forward):
                if controller.selected is None:
                    return _original(x, pos=pos)
                return _shared_kv_forward(attention_self, x, controller.selected, controller.frame_count, pos=pos)

            attention.forward = MethodType(blaze_forward, attention)
            self._patched_attention.append((attention, original_forward))

        original_forward = self._original_aggregator_forward

        def aggregator_forward(_aggregator_self, images):
            controller.begin(images)
            try:
                return original_forward(images)
            finally:
                controller.selected = None

        self.aggregator.forward = MethodType(aggregator_forward, self.aggregator)

    def remove(self) -> None:
        for hook in self._block_hooks:
            hook.remove()
        self._block_hooks.clear()
        super().remove()

    def kv_fraction(self) -> Optional[float]:
        if not self.layer_view_counts or not self.frame_count:
            return None
        return sum(self.layer_view_counts) / len(self.layer_view_counts) / self.frame_count


def uniform_shared_views(frame_count: int, views: int, start: int = 0) -> List[int]:
    """``views`` evenly spaced frame indices starting at ``start`` (wrapping around)."""
    views = max(1, min(int(views), frame_count))
    return sorted({(start + (j * frame_count) // views) % frame_count for j in range(views)})


class _SharedController(_BlazeController):
    """Shared K/V set of evenly spaced frames, the same in every block (no DPP)."""

    graph_type = "shared"

    def select(self, _block, args) -> None:
        chosen = torch.tensor(
            uniform_shared_views(self.frame_count, self.max_views, self.start_index()), dtype=torch.long
        )
        self.selected = [chosen] * self.batch_size
        self.layer_view_counts.append(float(len(chosen)))
        self._union[:, chosen] = True
        self.last_frame_mask = self._union[:, None, :].expand(-1, self.frame_count, -1).clone()


def make_vggt_shared(vggt_model: nn.Module, views: int, start: Any = None) -> nn.Module:
    """Install the shared evenly-spaced K/V control; remove with ``remove_vggt_cosa_v2``."""
    if getattr(vggt_model, "_cosa_v2_controller", None) is not None:
        return vggt_model
    aggregator = getattr(vggt_model, "aggregator", None)
    if aggregator is None:
        raise TypeError("model does not expose a VGGT aggregator")
    controller = _SharedController(aggregator, epsilon=0.0, max_views=int(views), start=start)
    controller.install()
    object.__setattr__(vggt_model, "_cosa_v2_controller", controller)
    return vggt_model


def make_vggt_blaze(vggt_model: nn.Module, epsilon: float = DEFAULT_EPSILON,
                    max_views: Optional[int] = None, start: Any = None) -> nn.Module:
    """Install the BlazeVGGT-style selection; remove with ``remove_vggt_cosa_v2``."""
    if getattr(vggt_model, "_cosa_v2_controller", None) is not None:
        return vggt_model
    aggregator = getattr(vggt_model, "aggregator", None)
    if aggregator is None:
        raise TypeError("model does not expose a VGGT aggregator")
    controller = _BlazeController(aggregator, epsilon=epsilon, max_views=max_views, start=start)
    controller.install()
    object.__setattr__(vggt_model, "_cosa_v2_controller", controller)
    return vggt_model


__all__ = [
    "DEFAULT_EPSILON",
    "dpp_kernel",
    "greedy_dpp_select",
    "make_vggt_blaze",
    "make_vggt_shared",
    "uniform_shared_views",
]
