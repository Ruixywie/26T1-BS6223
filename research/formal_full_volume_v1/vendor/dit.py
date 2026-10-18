"""DiT backbone with per-token adaLN-Zero and QK-Norm.

The only departure from a stock DiT: the six modulation vectors (γ,β,α for attention
and FFN) are computed *per token* from that token's conditioning vector c_i, instead
of once per sample. LayerNorm is per-token anyway, so this is a natural refinement.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.scale * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = RMSNorm(self.head_dim)   # QK-Norm: survival gear at tiny batch
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, attn_mask=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (B, T, self.heads, self.head_dim)
        q = self.q_norm(q.view(shape)).transpose(1, 2)
        k = self.k_norm(k.view(shape)).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        # attn_mask: [B, T] bool (True = valid token) → additive mask over keys
        bias = None
        if attn_mask is not None:
            bias = torch.zeros(B, 1, 1, T, device=x.device, dtype=q.dtype)
            bias = bias.masked_fill(~attn_mask.view(B, 1, 1, T), float("-inf"))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class DiTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float, cond_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # adaLN-Zero: per-token modulation, zero-initialized final projection
        self.ada = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, attn_mask=None):
        g1, b1, a1, g2, b2, a2 = self.ada(F.silu(c)).chunk(6, dim=-1)
        x = x + a1 * self.attn((1 + g1) * self.norm1(x) + b1, attn_mask)
        x = x + a2 * self.mlp((1 + g2) * self.norm2(x) + b2)
        return x


class DiT(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, mlp_ratio: float, cond_dim: int,
                 grad_checkpoint: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DiTBlock(dim, heads, mlp_ratio, cond_dim) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x, c, attn_mask=None, return_layers=()):
        features = []
        for index, blk in enumerate(self.blocks, 1):
            if self.grad_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, c, attn_mask, use_reentrant=False)
            else:
                x = blk(x, c, attn_mask)
            if index in return_layers:
                features.append(self.norm_out(x))
        output = self.norm_out(x)
        return (output, features) if return_layers else output
