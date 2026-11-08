"""CoSA V2: covisibility-guided block-sparse attention for VGGT.

This module implements the inference pipeline described in the CoSA paper:

1. reuse the CLS descriptors produced by VGGT's existing DINOv2 encoder;
2. build a symmetric, self-inclusive top-k frame graph once per sequence; and
3. apply that graph only to VGGT's global (inter-frame) attention blocks.

The implementation patches ``forward`` methods in place.  It does not replace
modules, add parameters, or change state-dict keys, so an already-loaded VGGT
checkpoint remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MethodType
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class CoSAV2Config:
    """Configuration for the training-free CoSA V2 inference patch."""

    k_nearest: int = 3
    symmetric: bool = True

    def __post_init__(self) -> None:
        if self.k_nearest < 0:
            raise ValueError("k_nearest must be non-negative")


def build_covisibility_graph(
    descriptors: Tensor,
    k_nearest: int = 3,
    symmetric: bool = True,
) -> Tensor:
    """Build a batched CoSA frame graph from cosine similarity.

    Args:
        descriptors: Frame descriptors with shape ``[B, S, D]`` or ``[S, D]``.
        k_nearest: Number of non-self neighbours retained for each frame.
        symmetric: Add the reverse edge for every retained edge.

    Returns:
        A boolean mask with shape ``[B, S, S]``.  The diagonal is always true.
    """
    if descriptors.ndim == 2:
        descriptors = descriptors.unsqueeze(0)
    if descriptors.ndim != 3:
        raise ValueError("descriptors must have shape [S, D] or [B, S, D]")
    if k_nearest < 0:
        raise ValueError("k_nearest must be non-negative")

    batch_size, frame_count, _ = descriptors.shape
    graph = torch.eye(
        frame_count,
        dtype=torch.bool,
        device=descriptors.device,
    ).expand(batch_size, -1, -1).clone()
    if frame_count <= 1 or k_nearest == 0:
        return graph

    features = F.normalize(descriptors.float(), p=2, dim=-1)
    similarities = features @ features.transpose(-2, -1)
    diagonal = torch.eye(frame_count, dtype=torch.bool, device=features.device)
    similarities = similarities.masked_fill(diagonal.unsqueeze(0), float("-inf"))

    effective_k = min(k_nearest, frame_count - 1)
    neighbours = similarities.topk(effective_k, dim=-1).indices
    graph.scatter_(dim=-1, index=neighbours, value=True)
    if symmetric:
        graph = graph | graph.transpose(-2, -1)
    return graph


def _scaled_dot_product_attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
) -> Tensor:
    dropout = module.attn_drop.p if module.training else 0.0
    if getattr(module, "fused_attn", True):
        return F.scaled_dot_product_attention(query, key, value, dropout_p=dropout)

    scores = (query * module.scale) @ key.transpose(-2, -1)
    weights = module.attn_drop(scores.softmax(dim=-1))
    return weights @ value


def _block_sparse_forward(
    module: nn.Module,
    x: Tensor,
    frame_mask: Tensor,
    pos: Optional[Tensor] = None,
) -> Tensor:
    """Run exact block-sparse attention using only retained frame KV blocks."""
    batch_size, token_count, channels = x.shape
    mask_batch, frame_count, mask_width = frame_mask.shape
    if mask_batch != batch_size or frame_count != mask_width:
        raise ValueError("CoSA frame mask does not match the attention batch")
    if token_count % frame_count:
        raise ValueError(
            f"global token count {token_count} is not divisible by {frame_count} frames"
        )

    tokens_per_frame = token_count // frame_count
    qkv = module.qkv(x).reshape(
        batch_size,
        token_count,
        3,
        module.num_heads,
        module.head_dim,
    ).permute(2, 0, 3, 1, 4)
    query, key, value = qkv.unbind(0)
    query, key = module.q_norm(query), module.k_norm(key)

    if module.rope is not None:
        query = module.rope(query, pos)
        key = module.rope(key, pos)

    query = query.reshape(
        batch_size, module.num_heads, frame_count, tokens_per_frame, module.head_dim
    )
    key = key.reshape(
        batch_size, module.num_heads, frame_count, tokens_per_frame, module.head_dim
    )
    value = value.reshape_as(key)
    output = torch.empty_like(query)

    # Each call materializes at most one query frame and its actual retained
    # neighbours.  Peak temporary attention memory is O(P^2 * degree), not
    # O((S*P)^2), and no k_max-sized gather buffer is allocated.
    for batch_index in range(batch_size):
        for query_frame in range(frame_count):
            retained = frame_mask[batch_index, query_frame].nonzero(as_tuple=False).flatten()
            query_block = query[batch_index : batch_index + 1, :, query_frame]
            key_blocks = key[batch_index : batch_index + 1, :, retained]
            value_blocks = value[batch_index : batch_index + 1, :, retained]
            key_blocks = key_blocks.flatten(2, 3)
            value_blocks = value_blocks.flatten(2, 3)
            output[batch_index : batch_index + 1, :, query_frame] = (
                _scaled_dot_product_attention(module, query_block, key_blocks, value_blocks)
            )

    output = output.reshape(batch_size, module.num_heads, token_count, module.head_dim)
    output = output.transpose(1, 2).reshape(batch_size, token_count, channels)
    return module.proj_drop(module.proj(output))


class _CoSAV2Controller:
    """Own the transient graph and reversible in-place patches."""

    def __init__(self, aggregator: nn.Module, config: CoSAV2Config) -> None:
        self.aggregator = aggregator
        self.config = config
        self.batch_size = 0
        self.frame_count = 0
        self.frame_mask: Optional[Tensor] = None
        self.last_frame_mask: Optional[Tensor] = None
        self.descriptor_source: Optional[str] = None
        self._patch_embed_hook = None
        self._original_aggregator_forward = aggregator.forward
        self._patched_attention = []

    def begin(self, images: Tensor) -> None:
        if images.ndim != 5:
            raise ValueError("VGGT aggregator input must have shape [B, S, 3, H, W]")
        self.batch_size, self.frame_count = images.shape[:2]
        self.frame_mask = None
        self.descriptor_source = None

    def capture_descriptors(self, _module, _inputs, output) -> None:
        if isinstance(output, dict) and "x_norm_clstoken" in output:
            descriptors = output["x_norm_clstoken"]
            self.descriptor_source = "dinov2_cls"
        elif isinstance(output, dict) and "x_norm_patchtokens" in output:
            descriptors = output["x_norm_patchtokens"].mean(dim=1)
            self.descriptor_source = "mean_patch"
        elif torch.is_tensor(output) and output.ndim == 3:
            descriptors = output.mean(dim=1)
            self.descriptor_source = "mean_patch"
        else:
            raise RuntimeError("CoSA V2 could not obtain descriptors from VGGT patch_embed")

        expected = self.batch_size * self.frame_count
        if descriptors.shape[0] != expected:
            raise RuntimeError(
                f"encoder returned {descriptors.shape[0]} descriptors; expected {expected}"
            )
        descriptors = descriptors.reshape(self.batch_size, self.frame_count, -1)
        with torch.no_grad():
            self.frame_mask = self.build_graph(descriptors)
        self.last_frame_mask = self.frame_mask.detach()

    def build_graph(self, descriptors: Tensor) -> Tensor:
        """Frame graph from ``[B, S, D]`` descriptors; subclasses may override."""
        return build_covisibility_graph(
            descriptors,
            k_nearest=self.config.k_nearest,
            symmetric=self.config.symmetric,
        )

    def install(self) -> None:
        patch_embed = getattr(self.aggregator, "patch_embed", None)
        global_blocks = getattr(self.aggregator, "global_blocks", None)
        if patch_embed is None or global_blocks is None:
            raise TypeError("CoSA V2 requires a VGGT aggregator with patch_embed and global_blocks")

        self._patch_embed_hook = patch_embed.register_forward_hook(self.capture_descriptors)
        controller = self

        for block in global_blocks:
            attention = getattr(block, "attn", None)
            if attention is None:
                raise TypeError("VGGT global block is missing its attention module")
            original_forward = attention.forward

            def sparse_forward(attention_self, x, pos=None, _original=original_forward):
                if controller.frame_mask is None:
                    return _original(x, pos=pos)
                return _block_sparse_forward(
                    attention_self,
                    x,
                    controller.frame_mask,
                    pos=pos,
                )

            attention.forward = MethodType(sparse_forward, attention)
            self._patched_attention.append((attention, original_forward))

        original_forward = self._original_aggregator_forward

        def aggregator_forward(_aggregator_self, images):
            controller.begin(images)
            try:
                return original_forward(images)
            finally:
                controller.frame_mask = None

        self.aggregator.forward = MethodType(aggregator_forward, self.aggregator)

    def remove(self) -> None:
        self.aggregator.forward = self._original_aggregator_forward
        for attention, original_forward in self._patched_attention:
            attention.forward = original_forward
        self._patched_attention.clear()
        if self._patch_embed_hook is not None:
            self._patch_embed_hook.remove()
            self._patch_embed_hook = None


def make_vggt_cosa_v2(
    vggt_model: nn.Module,
    k_nearest: int = 3,
    symmetric: bool = True,
) -> nn.Module:
    """Enable CoSA V2 on a loaded VGGT model without changing its public API.

    The patch is idempotent.  Repeated calls return the same model and preserve
    the first configuration.  Use :func:`remove_vggt_cosa_v2` before applying a
    different configuration.
    """
    if getattr(vggt_model, "_cosa_v2_controller", None) is not None:
        return vggt_model
    aggregator = getattr(vggt_model, "aggregator", None)
    if aggregator is None:
        raise TypeError("model does not expose a VGGT aggregator")

    controller = _CoSAV2Controller(
        aggregator,
        CoSAV2Config(k_nearest=k_nearest, symmetric=symmetric),
    )
    controller.install()
    # object.__setattr__ avoids registering the controller as a torch submodule.
    object.__setattr__(vggt_model, "_cosa_v2_controller", controller)
    return vggt_model


def remove_vggt_cosa_v2(vggt_model: nn.Module) -> nn.Module:
    """Remove an installed CoSA V2 patch and restore dense VGGT attention."""
    controller = getattr(vggt_model, "_cosa_v2_controller", None)
    if controller is not None:
        controller.remove()
        object.__delattr__(vggt_model, "_cosa_v2_controller")
    return vggt_model


__all__ = [
    "CoSAV2Config",
    "build_covisibility_graph",
    "make_vggt_cosa_v2",
    "remove_vggt_cosa_v2",
]
