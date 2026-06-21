import torch
from torch import nn
# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

from math import ceil

import torch
import torch.nn.functional as F

from torch import nn
from einops import rearrange, repeat
import math
from math import log
from functools import wraps
from packaging import version

import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch import nn, einsum
from einops import rearrange, repeat

try:
    import xformers.ops as xops
except ImportError as e:
    xops = None

class GEGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)


# 你原来的 FeedForward，加上可选 dropout
class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult * 2),
            GEGLU(),  # 你现有的激活
            nn.Dropout(dropout),
            nn.Linear(dim * mult, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


# 你原来的 Attention 保留，但不加 Norm
class Attention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0, use_fast=False):
        super().__init__()
        self.use_fast = use_fast
        inner_dim = dim_head * heads
        context_dim = context_dim if context_dim is not None else query_dim
        self.scale = dim_head**-0.5
        self.heads = heads

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(context_dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.dropout_p = dropout
        self.dropout = nn.Dropout(self.dropout_p)

        self.avail_xf = False
        if self.use_fast:
            if not xops is None:
                self.avail_xf = True
            else:
                self.use_fast = False

    def forward(self, x, context=None, mask=None):
        h = self.heads
        q = self.to_q(x)
        context = context if context is not None else x
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
        if self.use_fast and self.avail_xf:
            dropout_p = self.dropout_p if self.training else 0.0
            out = xops.memory_efficient_attention(query=q, key=k, value=v, p=dropout_p)
        else:
            sim = einsum("b i d, b j d -> b i j", q, k) * self.scale
            if mask is not None:
                mask = rearrange(mask, "b ... -> b (...)")
                max_neg_value = -torch.finfo(sim.dtype).max
                mask = repeat(mask, "b j -> (b h) () j", h=h)
                sim.masked_fill_(~mask, max_neg_value)
            attn = sim.softmax(dim=-1)
            attn = self.dropout(attn)
            out = einsum("b i j, b j d -> b i d", attn, v)

        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)
        out = self.to_out(out)
        return out


# Cross-Attention Block，包含 Attention + FFN + PreNorm + 残差
class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, context_dim=None, heads=8, dim_head=64, ffn_mult=4, dropout=0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(context_dim if context_dim is not None else dim)
        self.attn = Attention(query_dim=dim,
                              context_dim=context_dim,
                              heads=heads,
                              dim_head=dim_head,
                              dropout=dropout)
        self.ffn = FeedForward(dim=dim, mult=ffn_mult, dropout=dropout)
        self.norm_ffn = nn.LayerNorm(dim)

    def forward(self, x, context=None):
        # Pre-Norm Cross-Attention
        x = x + self.attn(self.norm_q(x), context=self.norm_kv(context) if context is not None else None)
        # Pre-Norm FeedForward
        x = x + self.ffn(self.norm_ffn(x))
        return x
