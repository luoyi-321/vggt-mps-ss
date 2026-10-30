"""Unit tests for the paper-aligned CoSA V2 implementation."""

import copy

import torch
import torch.nn as nn

from vggt_mps.cosa_v2 import (
    build_covisibility_graph,
    make_vggt_cosa_v2,
    remove_vggt_cosa_v2,
)


class TinyAttention(nn.Module):
    def __init__(self, dim=8, num_heads=2):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.fused_attn = True
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.attn_drop = nn.Dropout(0.0)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)
        self.rope = None

    def forward(self, x, pos=None):
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        output = torch.nn.functional.scaled_dot_product_attention(query, key, value)
        output = output.transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(output))


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = TinyAttention()

    def forward(self, x):
        return self.attn(x)


class TinyPatchEmbed(nn.Module):
    def forward(self, images):
        frame_value = images.mean(dim=(1, 2, 3))
        cls = torch.stack([frame_value, frame_value**2], dim=-1)
        patches = frame_value[:, None, None].expand(-1, 2, 8)
        return {"x_norm_clstoken": cls, "x_norm_patchtokens": patches}


class TinyAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = TinyPatchEmbed()
        self.frame_blocks = nn.ModuleList([TinyBlock()])
        self.global_blocks = nn.ModuleList([TinyBlock()])

    def forward(self, images):
        batch, frames = images.shape[:2]
        flat_images = images.reshape(batch * frames, *images.shape[2:])
        encoded = self.patch_embed(flat_images)["x_norm_patchtokens"]
        tokens = encoded.reshape(batch, frames * 2, 8)
        return self.global_blocks[0](tokens)


class TinyVGGT(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = TinyAggregator()

    def forward(self, images, query_points=None):
        return self.aggregator(images)


def test_graph_is_symmetric_self_inclusive_and_clamped():
    descriptors = torch.tensor(
        [[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]]]
    )
    graph = build_covisibility_graph(descriptors, k_nearest=1)
    assert graph.dtype == torch.bool
    assert torch.all(graph == graph.transpose(-2, -1))
    assert torch.all(torch.diagonal(graph, dim1=-2, dim2=-1))

    dense_graph = build_covisibility_graph(descriptors, k_nearest=99)
    assert torch.all(dense_graph)


def test_v2_reuses_cls_and_only_patches_global_attention():
    model = TinyVGGT().eval()
    frame_forward = model.aggregator.frame_blocks[0].attn.forward
    state_keys = tuple(model.state_dict())
    make_vggt_cosa_v2(model, k_nearest=1)

    images = torch.randn(1, 3, 3, 4, 4)
    result = model(images)
    controller = model._cosa_v2_controller

    assert result.shape == (1, 6, 8)
    assert controller.descriptor_source == "dinov2_cls"
    assert controller.last_frame_mask.shape == (1, 3, 3)
    assert model.aggregator.frame_blocks[0].attn.forward == frame_forward
    assert tuple(model.state_dict()) == state_keys


def test_full_graph_matches_dense_attention_and_patch_is_reversible():
    dense = TinyVGGT().eval()
    sparse = copy.deepcopy(dense).eval()
    images = torch.randn(2, 3, 3, 4, 4)

    expected = dense(images)
    make_vggt_cosa_v2(sparse, k_nearest=10)
    actual = sparse(images)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    remove_vggt_cosa_v2(sparse)
    restored = sparse(images)
    torch.testing.assert_close(restored, expected, rtol=1e-5, atol=1e-6)
