"""
Trimmed SAM2 (Hiera-B+) image encoder used by SAM2Act.

Only the pieces SAM2Act actually needs are kept:
  * Hiera trunk + FPN neck (multi-resolution features at strides 4 / 8 / 16)
  * the two 1x1 "high-res" projections that live in SAM2's mask decoder
    (conv_s0: 256->32 @ stride 4, conv_s1: 256->64 @ stride 8)
  * LoRA adapters on every attention qkv projection (SAM2Act fine-tunes SAM2
    with rank-16 LoRA instead of full fine-tuning).

Module/parameter names intentionally mirror the official implementation so that
the released SAM2Act checkpoints load without any key remapping.

Adapted from https://github.com/facebookresearch/sam2 (Apache-2.0) and
https://github.com/sam2act/sam2act.

Vendored into PartZoom (code/partzoom/third_party/sam2/) from ~/SAM2Act/sam2act/sam2_backbone.py
(sha256 9b1b524aac8b0b946d90035468db41996593626b06ea158b8ae06c67a7899761) on 2026-11-26.
Modified: F.scaled_dot_product_attention (torch >= 2.0) in MultiScaleAttention.forward is replaced
by the explicit softmax attention `_attention` below, so the encoder runs on torch 1.13.
See LICENSE (Apache-2.0, from facebookresearch/sam2) and README.md in this folder.
"""

from __future__ import annotations

import math
from functools import partial
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, activation=nn.ReLU):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.act = activation()

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def window_partition(x, window_size):
    B, H, W, C = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    Hp, Wp = H + pad_h, W + pad_w
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows, (Hp, Wp)


def window_unpartition(windows, window_size, pad_hw, hw):
    Hp, Wp = pad_hw
    H, W = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x


def do_pool(x, pool, norm=None):
    if pool is None:
        return x
    x = pool(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    return norm(x) if norm else x


class PositionEmbeddingSine(nn.Module):
    """Standard 2D sine/cosine positional encoding (DETR style)."""

    def __init__(self, num_pos_feats, temperature=10000):
        super().__init__()
        self.num_pos_feats = num_pos_feats // 2
        self.temperature = temperature
        self.scale = 2 * math.pi

    @torch.no_grad()
    def forward(self, x):
        B, _, H, W = x.shape
        y = torch.arange(1, H + 1, dtype=torch.float32, device=x.device).view(1, -1, 1).repeat(B, 1, W)
        xx = torch.arange(1, W + 1, dtype=torch.float32, device=x.device).view(1, 1, -1).repeat(B, H, 1)
        y = y / (y[:, -1:, :] + 1e-6) * self.scale
        xx = xx / (xx[:, :, -1:] + 1e-6) * self.scale
        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
        px, py = xx[..., None] / dim_t, y[..., None] / dim_t
        px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), dim=4).flatten(3)
        py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), dim=4).flatten(3)
        return torch.cat((py, px), dim=3).permute(0, 3, 1, 2)


# --------------------------------------------------------------------------- #
# LoRA
# --------------------------------------------------------------------------- #
class LoRAQKV(nn.Module):
    """qkv(x) + low-rank updates on the q and v slices (as in SAM2Act / SAMed)."""

    def __init__(self, qkv: nn.Linear, r: int):
        super().__init__()
        self.qkv = qkv
        self.dim = qkv.in_features
        self.linear_a_q = nn.Linear(self.dim, r, bias=False)
        self.linear_b_q = nn.Linear(r, self.dim, bias=False)
        self.linear_a_v = nn.Linear(self.dim, r, bias=False)
        self.linear_b_v = nn.Linear(r, self.dim, bias=False)
        nn.init.kaiming_uniform_(self.linear_a_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.linear_a_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.linear_b_q.weight)
        nn.init.zeros_(self.linear_b_v.weight)

    def forward(self, x):
        qkv = self.qkv(x)
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        # (functional, not in-place, so autograd is happy)
        return torch.cat(
            [qkv[..., : self.dim] + new_q, qkv[..., self.dim : -self.dim], qkv[..., -self.dim :] + new_v], dim=-1
        )


# --------------------------------------------------------------------------- #
# Hiera trunk
# --------------------------------------------------------------------------- #
def _attention(q, k, v):
    """softmax(q k^T / sqrt(d)) v over the last two dims: the default (no mask, no dropout,
    not causal) of F.scaled_dot_product_attention, which torch 1.13 does not have."""
    w = torch.matmul(q, k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
    return torch.matmul(w.softmax(dim=-1), v)


class MultiScaleAttention(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_pool=None):
        super().__init__()
        self.num_heads = num_heads
        self.q_pool = q_pool
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1)
        q, k, v = torch.unbind(qkv, 2)
        if self.q_pool:
            q = do_pool(q.reshape(B, H, W, -1), self.q_pool)
            H, W = q.shape[1:3]
            q = q.reshape(B, H * W, self.num_heads, -1)
        x = _attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x.transpose(1, 2).reshape(B, H, W, -1)
        return self.proj(x)


class MultiScaleBlock(nn.Module):
    def __init__(self, dim, dim_out, num_heads, q_stride=None, window_size=0, mlp_ratio=4.0):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.dim, self.dim_out = dim, dim_out
        self.norm1 = norm_layer(dim)
        self.window_size = window_size
        self.pool, self.q_stride = None, q_stride
        if q_stride:
            self.pool = nn.MaxPool2d(kernel_size=q_stride, stride=q_stride, ceil_mode=False)
        self.attn = MultiScaleAttention(dim, dim_out, num_heads=num_heads, q_pool=self.pool)
        self.norm2 = norm_layer(dim_out)
        self.mlp = MLP(dim_out, int(dim_out * mlp_ratio), dim_out, num_layers=2, activation=nn.GELU)
        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        if self.dim != self.dim_out:
            shortcut = do_pool(self.proj(x), self.pool)
        window_size = self.window_size
        if window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, window_size)
        x = self.attn(x)
        if self.q_stride:
            window_size = self.window_size // self.q_stride[0]
            H, W = shortcut.shape[1:3]
            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_hw = (H + pad_h, W + pad_w)
        if self.window_size > 0:
            x = window_unpartition(x, window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=7, stride=4, padding=3)

    def forward(self, x):
        return self.proj(x).permute(0, 2, 3, 1)


class Hiera(nn.Module):
    """Hierarchical ViT used by SAM2 (here: the B+ configuration)."""

    def __init__(
        self,
        embed_dim=112,
        num_heads=2,
        stages=(2, 3, 16, 3),
        window_spec=(8, 4, 14, 7),
        global_att_blocks=(12, 16, 20),
        window_pos_embed_bkg_spatial_size=(14, 14),
        q_pool=3,
        q_stride=(2, 2),
    ):
        super().__init__()
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        q_pool_blocks = [x + 1 for x in self.stage_ends[:-1]][:q_pool]
        self.patch_embed = PatchEmbed(embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *window_pos_embed_bkg_spatial_size))
        self.pos_embed_window = nn.Parameter(torch.zeros(1, embed_dim, window_spec[0], window_spec[0]))

        cur_stage = 1
        self.blocks = nn.ModuleList()
        for i in range(sum(stages)):
            dim_out = embed_dim
            window_size = 0 if i in global_att_blocks else window_spec[cur_stage - 1]
            if i - 1 in self.stage_ends:
                dim_out, num_heads, cur_stage = int(embed_dim * 2), int(num_heads * 2), cur_stage + 1
            self.blocks.append(
                MultiScaleBlock(
                    embed_dim,
                    dim_out,
                    num_heads,
                    q_stride=q_stride if i in q_pool_blocks else None,
                    window_size=window_size,
                )
            )
            embed_dim = dim_out
        self.channel_list = [self.blocks[i].dim_out for i in self.stage_ends[::-1]]

    def _get_pos_embed(self, hw):
        pos_embed = F.interpolate(self.pos_embed, size=hw, mode="bicubic")
        w = self.pos_embed_window
        pos_embed = pos_embed + w.tile([x // y for x, y in zip(pos_embed.shape, w.shape)])
        return pos_embed.permute(0, 2, 3, 1)

    def forward(self, x) -> List[torch.Tensor]:
        x = self.patch_embed(x)
        x = x + self._get_pos_embed(x.shape[1:3])
        outputs = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.stage_ends:
                outputs.append(x.permute(0, 3, 1, 2))
        return outputs  # strides 4, 8, 16, 32


class FpnNeck(nn.Module):
    def __init__(self, d_model=256, backbone_channel_list=(896, 448, 224, 112), fpn_top_down_levels=(2, 3)):
        super().__init__()
        self.position_encoding = PositionEmbeddingSine(d_model)
        self.convs = nn.ModuleList()
        for dim in backbone_channel_list:
            seq = nn.Sequential()
            seq.add_module("conv", nn.Conv2d(dim, d_model, kernel_size=1))
            self.convs.append(seq)
        self.fpn_top_down_levels = list(fpn_top_down_levels)

    def forward(self, xs):
        n = len(self.convs) - 1
        out, pos = [None] * len(self.convs), [None] * len(self.convs)
        prev = None
        for i in range(n, -1, -1):
            lateral = self.convs[n - i](xs[i])
            if i in self.fpn_top_down_levels and prev is not None:
                prev = lateral + F.interpolate(prev.float(), scale_factor=2.0, mode="nearest")
            else:
                prev = lateral
            out[i] = prev
            pos[i] = self.position_encoding(prev).to(prev.dtype)
        return out, pos


class ImageEncoder(nn.Module):
    def __init__(self, scalp=1):
        super().__init__()
        self.trunk = Hiera()
        self.neck = FpnNeck()
        self.scalp = scalp

    def forward(self, x):
        feats, pos = self.neck(self.trunk(x))
        if self.scalp > 0:  # drop the lowest-resolution level (stride 32)
            feats, pos = feats[: -self.scalp], pos[: -self.scalp]
        return feats, pos


class _HighResConvs(nn.Module):
    """Holds conv_s0 / conv_s1 under the same name as SAM2 ('sam_mask_decoder')."""

    def __init__(self, d_model=256):
        super().__init__()
        self.conv_s0 = nn.Conv2d(d_model, d_model // 8, kernel_size=1, stride=1)
        self.conv_s1 = nn.Conv2d(d_model, d_model // 4, kernel_size=1, stride=1)


class SAM2Backbone(nn.Module):
    """
    The part of SAM2 that SAM2Act uses: image -> multi-resolution feature maps.

    Returns, for an input of size (N, 3, 256, 256):
        feats[0]: (N,  32, 64, 64)  stride 4  (high-res, used by the upsampler)
        feats[1]: (N,  64, 32, 32)  stride 8  (high-res, used by the upsampler)
        feats[2]: (N, 256, 16, 16)  stride 16 (semantic embedding, fused with MVT tokens)
    """

    def __init__(self, image_size=256, lora_r=16, with_memory=False, num_maskmem=7, mem_in_dim=128, mem_dim=64):
        super().__init__()
        self.image_size = image_size
        self.image_encoder = ImageEncoder()
        self.sam_mask_decoder = _HighResConvs()
        if lora_r > 0:
            for blk in self.image_encoder.trunk.blocks:
                blk.attn.qkv = LoRAQKV(blk.attn.qkv, lora_r)
        if with_memory:  # SAM2Act+: SAM2's memory encoder / memory attention, operating on 128-d MVT tokens
            from sam2act.memory import MemoryAttention, MemoryEncoder

            self.memory_encoder = MemoryEncoder(mem_in_dim, mem_dim)
            self.memory_attention = MemoryAttention(mem_in_dim, mem_dim=mem_dim)
            self.maskmem_tpos_enc = nn.Parameter(torch.zeros(num_maskmem, 1, 1, mem_dim))
            nn.init.trunc_normal_(self.maskmem_tpos_enc, std=0.02)

    def forward(self, img):
        feats, pos = self.image_encoder(img)
        feats[0] = self.sam_mask_decoder.conv_s0(feats[0])
        feats[1] = self.sam_mask_decoder.conv_s1(feats[1])
        return feats, pos

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if "linear_a_" in n or "linear_b_" in n]
