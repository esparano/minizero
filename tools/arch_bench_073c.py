#!/usr/bin/env python3
"""Hub-gated offline architecture benchmark on 0.7.3c's late-stage replay buffer.

Evaluates 11 Entity Transformer scaling, trunk, attention, and head variants on:
  - Fixed train split: exp_20p_katago_rr_expand_rb iters 2450..2649 (200 SGFs = 10,000 games)
  - Fixed held-out val split: iters 2660..2689 (30 unseen SGFs = 1,500 games, 64 fixed paired batches = 16,384 positions)
  - Exact 0.7.3c loss weights, paired simultaneous-tick sampling, 2-group AdamW (wd=0.01), BF16 autocast
  - CPU 1-thread FP32 latency (batch=1) + GPU BF16 SP latency (batch=96) + train ms/step
  - Strictly coordinates GPU access through Hub /api/op_gate/acquire + _GpuProcessLock + _OpGpuPacer
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "build" / "galcon"))
sys.path.insert(0, str(REPO_ROOT / "minizero" / "learner"))

import minizero_py as py
from minizero.learner import train as mz_train
mz_train.py = py
from minizero.network.py.entity_transformer_network import (
    FastBipartiteTrunk,
    GalconEntityTransformerNetwork,
    MultiselectMaskHead,
    MultiselectPctHead,
    MultiselectTargetHead,
    PrecomputedBiasAttention,
    PreLNFFN,
    UnifiedEntityTrunk,
    _make_alibi_slopes,
)


# ---------------------------------------------------------------------------
# Hub OP-gate helpers (prevents concurrent CUDA OP contexts on WSL2 RTX 5080)
# ---------------------------------------------------------------------------
def _http_json(url: str, payload: dict, timeout_s: float = 35.0) -> Optional[dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def acquire_op_gate(hub_url: Optional[str], exp_id: str) -> Optional[str]:
    if not hub_url:
        return None
    url = hub_url.rstrip("/") + "/api/op_gate/acquire"
    while True:
        res = _http_json(url, {"exp_id": exp_id, "timeout_s": 300.0}, timeout_s=315.0)
        if res is None:
            return None
        token = res.get("token")
        if token:
            return str(token)
        time.sleep(0.5)


def release_op_gate(hub_url: Optional[str], token: Optional[str]) -> None:
    if not hub_url or not token:
        return
    _http_json(hub_url.rstrip("/") + "/api/op_gate/release", {"token": token}, timeout_s=5.0)


# ---------------------------------------------------------------------------
# Experimental Architecture Building Blocks
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _make_norm(d: int, use_fused_rmsnorm: bool, use_rmsnorm: bool) -> nn.Module:
    if use_rmsnorm:
        return nn.RMSNorm(d, eps=1e-6) if use_fused_rmsnorm else RMSNorm(d, eps=1e-6)
    return nn.LayerNorm(d)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, use_rmsnorm: bool = True, use_fused_rmsnorm: bool = False):
        super().__init__()
        self.norm = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        nn.init.zeros_(self.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class QKNormPrecomputedAttention(nn.Module):
    """Fused SDPA with per-head QK-RMSNorm for stable high-LR / BF16 attention."""

    def __init__(self, d_model: int, num_heads: int, is_self: bool = False, use_fused_rmsnorm: bool = False):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.is_self = bool(is_self)

        if self.is_self:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.q_proj = nn.Identity()
            self.kv_proj = nn.Identity()
        else:
            self.qkv = nn.Identity()
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)

        self.q_norm = _make_norm(self.head_dim, use_fused_rmsnorm, use_rmsnorm=True)
        self.k_norm = _make_norm(self.head_dim, use_fused_rmsnorm, use_rmsnorm=True)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        attn_bias: torch.Tensor,
        has_any: torch.Tensor,
    ) -> torch.Tensor:
        bsz, nq, _ = q_in.shape
        nk = kv_in.shape[1]
        h = self.num_heads
        hd = self.head_dim

        if self.is_self:
            qkv = self.qkv(q_in).reshape(bsz, nq, 3, h, hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            q = self.q_proj(q_in).reshape(bsz, nq, h, hd).transpose(1, 2)
            kv = self.kv_proj(kv_in).reshape(bsz, nk, 2, h, hd).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]

        q = self.q_norm(q)
        k = self.k_norm(k)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
        ctx = (ctx * has_any.to(ctx.dtype)).transpose(1, 2).reshape(bsz, nq, self.d_model)
        return self.out_proj(ctx)


class ModernBipartiteLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        swiglu_hidden: int,
        use_swiglu: bool = True,
        use_qk_norm: bool = True,
        use_fused_rmsnorm: bool = False,
    ):
        super().__init__()
        use_rmsnorm = use_qk_norm
        self.norm_p_f2p = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.norm_f_f2p = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.attn_f2p = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=False, use_fused_rmsnorm=use_fused_rmsnorm)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=False)
        )

        self.norm_p_self = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.attn_p2p = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=True, use_fused_rmsnorm=use_fused_rmsnorm)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=True)
        )
        if use_swiglu:
            self.ffn_p = SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm, use_fused_rmsnorm=use_fused_rmsnorm)
        else:
            self.ffn_p = PreLNFFN(d_model, 2 * d_model)
            if use_rmsnorm:
                self.ffn_p.norm = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm=True)

        self.norm_f_p2f = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.norm_p_p2f = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm)
        self.attn_p2f = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=False, use_fused_rmsnorm=use_fused_rmsnorm)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=False)
        )
        if use_swiglu:
            self.ffn_f = SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm, use_fused_rmsnorm=use_fused_rmsnorm)
        else:
            self.ffn_f = PreLNFFN(d_model, 2 * d_model)
            if use_rmsnorm:
                self.ffn_f.norm = _make_norm(d_model, use_fused_rmsnorm, use_rmsnorm=True)

    def forward(self, h_p, h_f, b_pp, b_pf, b_fp, p_valid_f, f_valid_f, has_any_p, has_any_f, has_fleets: bool):
        if has_fleets:
            h_p = h_p + self.attn_f2p(self.norm_p_f2p(h_p), self.norm_f_f2p(h_f), b_pf, has_any_f)
            h_p = h_p * p_valid_f
        p_norm = self.norm_p_self(h_p)
        h_p = h_p + self.attn_p2p(p_norm, p_norm, b_pp, has_any_p)
        h_p = (h_p + self.ffn_p(h_p)) * p_valid_f
        if has_fleets:
            h_f = h_f + self.attn_p2f(self.norm_f_p2f(h_f), self.norm_p_p2f(h_p), b_fp, has_any_p)
            h_f = (h_f + self.ffn_f(h_f)) * f_valid_f
        return h_p, h_f


class ModernBipartiteTrunk(nn.Module):
    """FastBipartiteTrunk with optional SwiGLU, QK-Norm, fused RMSNorm, and Global Register tokens."""

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        num_heads: int,
        edge_hidden: int = 64,
        use_modern_block: bool = True,
        use_swiglu: Optional[bool] = None,
        use_qk_norm: Optional[bool] = None,
        use_fused_rmsnorm: bool = False,
        swiglu_hidden: int = 112,
        num_registers: int = 0,
    ):
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.num_registers = int(num_registers)
        lh = self.num_blocks * self.num_heads

        self.pp_bias_proj = nn.Linear(edge_hidden, lh, bias=False)
        self.fp_bias_proj = nn.Linear(edge_hidden, 2 * lh, bias=False)
        nn.init.zeros_(self.pp_bias_proj.weight)
        nn.init.zeros_(self.fp_bias_proj.weight)

        base_slopes = _make_alibi_slopes(self.num_heads).view(1, 1, self.num_heads, 1, 1)
        self.pp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.fp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.pf_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())

        if self.num_registers > 0:
            self.reg_tokens = nn.Parameter(torch.randn(1, self.num_registers, d_model) * 0.02)
            # Learned per-(layer, head) bias for register<->planet, register<->register, register<->fleet
            self.reg_p_row_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, self.num_registers, 1))
            self.reg_p_col_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, 1, self.num_registers))
            self.reg_r_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, self.num_registers, self.num_registers))
            self.reg_f_row_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, self.num_registers, 1))
            self.reg_f_col_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, 1, self.num_registers))
        else:
            self.reg_tokens = None

        eff_swiglu = use_modern_block if use_swiglu is None else bool(use_swiglu)
        eff_qknorm = use_modern_block if use_qk_norm is None else bool(use_qk_norm)
        if eff_swiglu or eff_qknorm:
            self.layers = nn.ModuleList([
                ModernBipartiteLayer(
                    d_model, self.num_heads, swiglu_hidden,
                    use_swiglu=eff_swiglu, use_qk_norm=eff_qknorm, use_fused_rmsnorm=use_fused_rmsnorm,
                )
                for _ in range(self.num_blocks)
            ])
        else:
            from minizero.network.py.entity_transformer_network import FastBipartiteEntityLayer
            self.layers = nn.ModuleList([
                FastBipartiteEntityLayer(d_model, self.num_heads, 2 * d_model)
                for _ in range(self.num_blocks)
            ])

    def forward(self, h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets: bool):
        bsz, p_act, _ = h_p.shape
        l = self.num_blocks
        h = self.num_heads
        r = self.num_registers

        b_pp = self.pp_bias_proj(e_pp_h).view(bsz, p_act, p_act, l, h).permute(0, 3, 4, 1, 2)
        b_pp = b_pp - F.softplus(self.pp_dist_slope) * d_pp.unsqueeze(1).unsqueeze(2)

        if r > 0:
            reg = self.reg_tokens.to(h_p.dtype).expand(bsz, -1, -1)
            h_p_ext = torch.cat([h_p, reg], dim=1)
            reg_valid = torch.ones((bsz, r), device=p_valid.device, dtype=torch.bool)
            p_valid_ext = torch.cat([p_valid, reg_valid], dim=1)
            p_valid_f = p_valid_ext.to(h_p.dtype).unsqueeze(-1)
            has_any_p = p_valid_ext.any(dim=1).to(h_p.dtype).view(bsz, 1, 1, 1)

            top_right = self.reg_p_col_bias.expand(bsz, -1, -1, p_act, -1)
            bot_left = self.reg_p_row_bias.expand(bsz, -1, -1, -1, p_act)
            bot_right = self.reg_r_bias.expand(bsz, -1, -1, -1, -1)
            b_pp = torch.cat([torch.cat([b_pp, top_right], dim=-1), torch.cat([bot_left, bot_right], dim=-1)], dim=-2)
            b_pp = b_pp.masked_fill(~p_valid_ext.view(bsz, 1, 1, 1, p_act + r), -1.0e4).to(h_p.dtype)
        else:
            h_p_ext = h_p
            p_valid_ext = p_valid
            p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
            has_any_p = p_valid.any(dim=1).to(h_p.dtype).view(bsz, 1, 1, 1)
            b_pp = b_pp.masked_fill(~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4).to(h_p.dtype)

        if has_fleets:
            f_act = h_f.shape[1]
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            has_any_f = f_valid.any(dim=1).to(h_f.dtype).view(bsz, 1, 1, 1)

            fp_all = self.fp_bias_proj(e_fp_h).view(bsz, f_act, p_act, 2, l, h)
            b_fp = fp_all[:, :, :, 0].permute(0, 3, 4, 1, 2) - F.softplus(self.fp_dist_slope) * d_fp.unsqueeze(1).unsqueeze(2)
            b_pf = fp_all[:, :, :, 1].permute(0, 3, 4, 2, 1) - F.softplus(self.pf_dist_slope) * d_pf.unsqueeze(1).unsqueeze(2)
            if r > 0:
                b_fp = torch.cat([b_fp, self.reg_f_col_bias.expand(bsz, -1, -1, f_act, -1)], dim=-1)
                b_pf = torch.cat([b_pf, self.reg_f_row_bias.expand(bsz, -1, -1, -1, f_act)], dim=-2)
            b_fp = b_fp.masked_fill(~p_valid_ext.view(bsz, 1, 1, 1, p_act + r), -1.0e4).to(h_p.dtype)
            b_pf = b_pf.masked_fill(~f_valid.view(bsz, 1, 1, 1, f_act), -1.0e4).to(h_p.dtype)
        else:
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            has_any_f = torch.zeros((bsz, 1, 1, 1), device=h_p.device, dtype=h_p.dtype)
            b_fp = torch.zeros((bsz, l, h, 1, p_act + r), device=h_p.device, dtype=h_p.dtype)
            b_pf = torch.zeros((bsz, l, h, p_act + r, 1), device=h_p.device, dtype=h_p.dtype)

        for idx, layer in enumerate(self.layers):
            h_p_ext, h_f = layer(
                h_p_ext, h_f, b_pp[:, idx], b_pf[:, idx], b_fp[:, idx],
                p_valid_f, f_valid_f, has_any_p, has_any_f, has_fleets,
            )

        if r > 0:
            return h_p_ext[:, :p_act, :], h_f, h_p_ext[:, p_act:, :]
        return h_p_ext, h_f, None


class EdgeValueAttention(nn.Module):
    """Edge-in-Values Graph Attention: attn_weights aggregate both node values V_j AND projected edge features E_ij."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        edge_hidden: int,
        is_self: bool = False,
        use_qk_norm: bool = False,
        use_fused_rmsnorm: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.is_self = bool(is_self)
        self.use_qk_norm = bool(use_qk_norm)
        if self.is_self:
            self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
            self.q_proj = nn.Identity()
            self.kv_proj = nn.Identity()
        else:
            self.qkv = nn.Identity()
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        if self.use_qk_norm:
            self.q_norm = _make_norm(self.head_dim, use_fused_rmsnorm, use_rmsnorm=True)
            self.k_norm = _make_norm(self.head_dim, use_fused_rmsnorm, use_rmsnorm=True)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()
        # Edge value projection shared across heads (d_model = H * head_dim)
        self.edge_v = nn.Linear(edge_hidden, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.edge_v.weight)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, q_in, kv_in, attn_bias, edge_h, has_any):
        bsz, nq, _ = q_in.shape
        nk = kv_in.shape[1]
        h = self.num_heads
        hd = self.head_dim
        if self.is_self:
            qkv = self.qkv(q_in).reshape(bsz, nq, 3, h, hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            q = self.q_proj(q_in).reshape(bsz, nq, h, hd).transpose(1, 2)
            kv = self.kv_proj(kv_in).reshape(bsz, nk, 2, h, hd).permute(2, 0, 3, 1, 4)
            k, v = kv[0], kv[1]

        q = self.q_norm(q)
        k = self.k_norm(k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias.to(q.dtype)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # (B, H, nq, nk)
        node_ctx = torch.matmul(probs, v)  # (B, H, nq, hd)
        # Edge value message: edge_h is (B, nq, nk, edge_hidden) -> (B, nq, nk, H, hd)
        ev = self.edge_v(edge_h).reshape(bsz, nq, nk, h, hd)
        # Weighted sum over nk: (B, H, nq, nk) x (B, nq, nk, H, hd) -> (B, H, nq, hd)
        edge_ctx = torch.einsum("bhij,bijhd->bhid", probs, ev)
        ctx = ((node_ctx + edge_ctx) * has_any.to(q.dtype)).transpose(1, 2).reshape(bsz, nq, self.d_model)
        return self.out_proj(ctx)


class EdgeValueBipartiteTrunk(nn.Module):
    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        edge_hidden: int = 32,
        use_swiglu: bool = False,
        swiglu_hidden: int = 128,
        use_qk_norm: bool = False,
        use_fused_rmsnorm: bool = False,
    ):
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        lh = self.num_blocks * self.num_heads
        self.pp_bias_proj = nn.Linear(edge_hidden, lh, bias=False)
        self.fp_bias_proj = nn.Linear(edge_hidden, 2 * lh, bias=False)
        nn.init.zeros_(self.pp_bias_proj.weight)
        nn.init.zeros_(self.fp_bias_proj.weight)
        base_slopes = _make_alibi_slopes(self.num_heads).view(1, 1, self.num_heads, 1, 1)
        self.pp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.fp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.pf_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())

        use_rmsnorm = use_qk_norm
        self.norm_p_f2p = nn.ModuleList([_make_norm(d_model, use_fused_rmsnorm, use_rmsnorm) for _ in range(num_blocks)])
        self.norm_f_f2p = nn.ModuleList([_make_norm(d_model, use_fused_rmsnorm, use_rmsnorm) for _ in range(num_blocks)])
        self.attn_f2p = nn.ModuleList([EdgeValueAttention(d_model, num_heads, edge_hidden, is_self=False, use_qk_norm=use_qk_norm, use_fused_rmsnorm=use_fused_rmsnorm) for _ in range(num_blocks)])
        self.norm_p_self = nn.ModuleList([_make_norm(d_model, use_fused_rmsnorm, use_rmsnorm) for _ in range(num_blocks)])
        self.attn_p2p = nn.ModuleList([EdgeValueAttention(d_model, num_heads, edge_hidden, is_self=True, use_qk_norm=use_qk_norm, use_fused_rmsnorm=use_fused_rmsnorm) for _ in range(num_blocks)])
        self.ffn_p = nn.ModuleList([
            SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm, use_fused_rmsnorm=use_fused_rmsnorm)
            if use_swiglu else PreLNFFN(d_model, ffn_dim)
            for _ in range(num_blocks)
        ])
        self.norm_f_p2f = nn.ModuleList([_make_norm(d_model, use_fused_rmsnorm, use_rmsnorm) for _ in range(num_blocks)])
        self.norm_p_p2f = nn.ModuleList([_make_norm(d_model, use_fused_rmsnorm, use_rmsnorm) for _ in range(num_blocks)])
        self.attn_p2f = nn.ModuleList([EdgeValueAttention(d_model, num_heads, edge_hidden, is_self=False, use_qk_norm=use_qk_norm, use_fused_rmsnorm=use_fused_rmsnorm) for _ in range(num_blocks)])
        self.ffn_f = nn.ModuleList([
            SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm, use_fused_rmsnorm=use_fused_rmsnorm)
            if use_swiglu else PreLNFFN(d_model, ffn_dim)
            for _ in range(num_blocks)
        ])

    def forward(self, h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets: bool):
        bsz, p_act, _ = h_p.shape
        l, h = self.num_blocks, self.num_heads
        p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
        has_any_p = p_valid.any(dim=1).to(h_p.dtype).view(bsz, 1, 1, 1)

        b_pp = self.pp_bias_proj(e_pp_h).view(bsz, p_act, p_act, l, h).permute(0, 3, 4, 1, 2)
        b_pp = (b_pp - F.softplus(self.pp_dist_slope) * d_pp.unsqueeze(1).unsqueeze(2)).masked_fill(
            ~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4
        ).to(h_p.dtype)

        if has_fleets:
            f_act = h_f.shape[1]
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            has_any_f = f_valid.any(dim=1).to(h_f.dtype).view(bsz, 1, 1, 1)
            fp_all = self.fp_bias_proj(e_fp_h).view(bsz, f_act, p_act, 2, l, h)
            b_fp = (fp_all[:, :, :, 0].permute(0, 3, 4, 1, 2) - F.softplus(self.fp_dist_slope) * d_fp.unsqueeze(1).unsqueeze(2)).masked_fill(
                ~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4
            ).to(h_p.dtype)
            b_pf = (fp_all[:, :, :, 1].permute(0, 3, 4, 2, 1) - F.softplus(self.pf_dist_slope) * d_pf.unsqueeze(1).unsqueeze(2)).masked_fill(
                ~f_valid.view(bsz, 1, 1, 1, f_act), -1.0e4
            ).to(h_p.dtype)
            e_pf_h = e_fp_h.transpose(1, 2).contiguous()
        else:
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            has_any_f = torch.zeros((bsz, 1, 1, 1), device=h_p.device, dtype=h_p.dtype)
            b_fp = b_pf = e_pf_h = None

        for i in range(l):
            if has_fleets:
                h_p = (h_p + self.attn_f2p[i](self.norm_p_f2p[i](h_p), self.norm_f_f2p[i](h_f), b_pf[:, i], e_pf_h, has_any_f)) * p_valid_f
            pn = self.norm_p_self[i](h_p)
            h_p = (h_p + self.attn_p2p[i](pn, pn, b_pp[:, i], e_pp_h, has_any_p)) * p_valid_f
            h_p = (h_p + self.ffn_p[i](h_p)) * p_valid_f
            if has_fleets:
                h_f = (h_f + self.attn_p2f[i](self.norm_f_p2f[i](h_f), self.norm_p_p2f[i](h_p), b_fp[:, i], e_fp_h, has_any_p)) * f_valid_f
                h_f = (h_f + self.ffn_f[i](h_f)) * f_valid_f
        return h_p, h_f


class AttentionPool(nn.Module):
    """Multi-query learned attention pooling over variable-length entities (returns 2*d_model)."""

    def __init__(self, d_model: int, num_queries: int = 4):
        super().__init__()
        self.num_queries = int(num_queries)
        self.q_proj = nn.Linear(d_model, self.num_queries)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(self.num_queries * d_model, 2 * d_model)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        bsz, n, d = x.shape
        scores = self.q_proj(x).transpose(1, 2)  # (B, Q, N)
        scores = scores.masked_fill(~valid.unsqueeze(1), -1.0e4)
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        has_any = valid.any(dim=1).to(x.dtype).view(bsz, 1, 1)
        w = w * has_any
        v = self.v_proj(x)  # (B, N, D)
        pooled = torch.bmm(w, v).reshape(bsz, self.num_queries * d)
        return self.out_proj(pooled)


class CoordinatedMultiselectMaskHead(MultiselectMaskHead):
    """MultiselectMaskHead with a lightweight O(E) target-conditioned cross-entity context step."""

    def __init__(self, d_model: int, hidden_dim: int, max_planets: int, max_fleets_per_side: int):
        super().__init__(d_model, hidden_dim, max_planets, max_fleets_per_side)
        self.ctx_fc = nn.Linear(2 * self.hidden_dim, self.hidden_dim, bias=False)
        self.ctx_norm = nn.LayerNorm(self.hidden_dim)
        nn.init.zeros_(self.ctx_fc.weight)

    def forward(self, ms_feat: torch.Tensor, tgt_idx: torch.Tensor, p_act: int, f_own_act: int) -> torch.Tensor:
        bsz = ms_feat.shape[0]
        k_cands = tgt_idx.shape[1]
        d = self.d_model
        p_max = self.max_planets

        p_slice = ms_feat[:, 1:1 + p_act, :]
        if f_own_act > 0:
            f_slice = ms_feat[:, 1 + p_max:1 + p_max + f_own_act, :]
            ent_slice = torch.cat([p_slice, f_slice], dim=1)
            is_fleet_1d = torch.cat([
                torch.zeros((p_act,), device=ms_feat.device, dtype=ms_feat.dtype),
                torch.ones((f_own_act,), device=ms_feat.device, dtype=ms_feat.dtype),
            ], dim=0)
        else:
            ent_slice = p_slice
            is_fleet_1d = torch.zeros((p_act,), device=ms_feat.device, dtype=ms_feat.dtype)

        e_act = ent_slice.shape[1]
        h_ent = ent_slice[:, :, :d]
        e_valid = ent_slice[:, :, d] > 0.5
        ex_x = ent_slice[:, :, d + 1]
        ex_y = ent_slice[:, :, d + 2]
        ex_r = ent_slice[:, :, d + 3]

        tgt_safe = tgt_idx.to(torch.long).clamp(min=0, max=p_max - 1)
        p_full = ms_feat[:, 1:1 + p_max, :]
        h_tgt = torch.gather(p_full[:, :, :d], 1, tgt_safe.unsqueeze(-1).expand(-1, -1, d))
        tx = torch.gather(p_full[:, :, d + 1], 1, tgt_safe)
        ty = torch.gather(p_full[:, :, d + 2], 1, tgt_safe)
        tr = torch.gather(p_full[:, :, d + 3], 1, tgt_safe)

        dx = ex_x.unsqueeze(1) - tx.unsqueeze(2)
        dy = ex_y.unsqueeze(1) - ty.unsqueeze(2)
        dist = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
        flight = torch.clamp(4.0 * dist - ex_r.unsqueeze(1) - tr.unsqueeze(2), min=0.0)
        log_eta = torch.log1p(flight) / 3.0
        inv_eta = 1.0 / (1.0 + 0.5 * flight)
        is_fleet = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        extra = torch.stack([dist, log_eta, inv_eta, is_fleet], dim=-1)

        h = F.relu(
            self.own_fc(h_ent).unsqueeze(1)
            + self.tgt_fc(h_tgt).unsqueeze(2)
            + self.prod_fc(h_ent.unsqueeze(1) * h_tgt.unsqueeze(2))
            + self.extra_fc(extra)
        )  # (B, K, E, H)
        vf = e_valid.to(h.dtype).view(bsz, 1, e_act, 1)
        cnt = vf.sum(dim=2, keepdim=True).clamp_min(1.0)
        h_mean = (h * vf).sum(dim=2, keepdim=True) / cnt
        h_max = torch.where(e_valid.view(bsz, 1, e_act, 1), h, torch.full_like(h, -1e4)).amax(dim=2, keepdim=True)
        ctx = self.ctx_fc(torch.cat([h_mean, h_max], dim=-1))
        h = F.relu(self.ctx_norm(h + ctx))
        logits = self.out_fc(h).squeeze(-1).float()
        return logits + self.fleet_bias.float() * is_fleet.float()


class BenchEntityTransformer(GalconEntityTransformerNetwork):
    """Extends GalconEntityTransformerNetwork with swappable experimental trunks & heads."""

    def __init__(
        self,
        *,
        num_blocks: int = 4,
        d_model: int = 80,
        val_hidden: int = 64,
        ms_hidden: int = 80,
        variant: str = "fast",
        edge_hidden: int = 32,
        edge_layers: int = 1,
        use_modern_block: bool = False,
        use_swiglu: Optional[bool] = None,
        use_qk_norm: Optional[bool] = None,
        use_fused_rmsnorm: bool = False,
        swiglu_hidden: int = 112,
        num_registers: int = 0,
        use_edge_val: bool = False,
        use_attn_pool: bool = False,
        use_coord_mask: bool = False,
        pct_hidden: Optional[int] = None,
    ):
        super().__init__(
            game_name=py.get_game_name(),
            num_input_channels=py.get_nn_num_input_channels(),
            input_channel_height=py.get_nn_input_channel_height(),
            input_channel_width=py.get_nn_input_channel_width(),
            num_hidden_channels=d_model,
            hidden_channel_height=py.get_nn_hidden_channel_height(),
            hidden_channel_width=py.get_nn_hidden_channel_width(),
            num_blocks=num_blocks,
            action_size=py.get_nn_action_size(),
            num_value_hidden_channels=val_hidden,
            discrete_value_size=py.get_nn_discrete_value_size(),
            max_planets=py.get_env_galcon_max_planets(),
            max_fleets_per_side=py.get_env_galcon_max_fleets_per_side(),
            policy_head_embed_dim=64,
            num_send_pcts=py.get_nn_num_send_pcts(),
            pair_action_size=py.get_nn_pair_action_size(),
            pct_head_hidden_dim=64,
            variant=variant,
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=ms_hidden,
        )
        eff_swiglu = use_modern_block if use_swiglu is None else bool(use_swiglu)
        eff_qknorm = use_modern_block if use_qk_norm is None else bool(use_qk_norm)
        self.custom_mode = eff_swiglu or eff_qknorm or (num_registers > 0) or use_edge_val or use_attn_pool or use_coord_mask or (edge_layers > 1) or (edge_hidden != 32) or (pct_hidden is not None)
        self.use_attn_pool = bool(use_attn_pool)
        self.num_registers = int(num_registers)
        self.custom_modern_trunk = None
        self.custom_edge_val_trunk = None

        num_heads = 4 if (d_model % 4 == 0) else 2
        pp_edge_dim = 9 if self.use_obs_edge else 8
        if edge_layers > 1 or edge_hidden != 32:
            self.pp_edge_enc = nn.Sequential(
                nn.Linear(pp_edge_dim, edge_hidden), nn.SiLU(),
                nn.Linear(edge_hidden, edge_hidden), nn.SiLU(),
            )
            self.fp_edge_enc = nn.Sequential(
                nn.Linear(9, edge_hidden), nn.SiLU(),
                nn.Linear(edge_hidden, edge_hidden), nn.SiLU(),
            )

        if use_edge_val:
            self.fast_trunk = None
            self.unified_trunk = None
            self.custom_edge_val_trunk = EdgeValueBipartiteTrunk(
                num_blocks, d_model, num_heads, 2 * d_model, edge_hidden=edge_hidden,
                use_swiglu=eff_swiglu, swiglu_hidden=swiglu_hidden,
                use_qk_norm=eff_qknorm, use_fused_rmsnorm=use_fused_rmsnorm,
            )
        elif eff_swiglu or eff_qknorm or num_registers > 0 or edge_hidden != 32:
            self.fast_trunk = None
            self.unified_trunk = None
            self.custom_modern_trunk = ModernBipartiteTrunk(
                num_blocks, d_model, num_heads,
                edge_hidden=edge_hidden,
                use_modern_block=use_modern_block,
                use_swiglu=eff_swiglu,
                use_qk_norm=eff_qknorm,
                use_fused_rmsnorm=use_fused_rmsnorm,
                swiglu_hidden=swiglu_hidden,
                num_registers=num_registers,
            )

        if use_attn_pool:
            self.p_attn_pool = AttentionPool(d_model, num_queries=4)
            self.f_attn_pool = AttentionPool(d_model, num_queries=4)
        else:
            self.p_attn_pool = None
            self.f_attn_pool = None

        val_in_dim = 4 * d_model + (num_registers * d_model)
        if val_in_dim != 4 * d_model:
            self.val_fc1 = nn.Linear(val_in_dim, val_hidden)
            self.val_norm = nn.LayerNorm(val_hidden)
            self.val_fc2 = nn.Linear(val_hidden, 1)
            self.aux_prod_head = nn.Linear(val_in_dim, 3)
            self.ms_target_head = MultiselectTargetHead(d_model, ms_hidden, self.max_planets)
            self.ms_target_head.glob_proj = nn.Linear(val_in_dim, d_model)

        if use_coord_mask:
            self.ms_sel_head = CoordinatedMultiselectMaskHead(d_model, ms_hidden, self.max_planets, self.max_fleets_per_side)
        if pct_hidden is not None:
            self.ms_pct_head = MultiselectPctHead(d_model, pct_hidden, self.num_send_pcts, self.max_planets)

    def _forward_core(self, state, p_act: int, f_own_act: int, f_ene_act: int, include_aux: bool = False):
        if not self.custom_mode:
            return super()._forward_core(state, p_act, f_own_act, f_ene_act, include_aux=include_aux)

        bsz = state.shape[0]
        device = state.device
        dtype = state.dtype
        p_max = self.max_planets
        f_side = self.max_fleets_per_side
        p_act = max(1, min(p_act, p_max))
        f_own_act = max(0, min(f_own_act, f_side))
        f_ene_act = max(0, min(f_ene_act, f_side))
        f_act = f_own_act + f_ene_act
        has_fleets = f_act > 0

        turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
        ent = state[:, :self.ent_channels, :, 0].transpose(1, 2)

        p_raw = ent[:, :p_act, :]
        p_valid = p_raw[:, :, 0] > 0.5
        p_valid_f = p_valid.to(dtype)

        px = p_raw[:, :, 1]
        py_c = p_raw[:, :, 2]
        pr = p_raw[:, :, 8]
        dx_pp = px.unsqueeze(1) - px.unsqueeze(2)
        dy_pp = py_c.unsqueeze(1) - py_c.unsqueeze(2)
        dist_pp = torch.sqrt(dx_pp * dx_pp + dy_pp * dy_pp + 1.0e-8)
        flight_pp = torch.clamp(4.0 * dist_pp - pr.unsqueeze(2) - pr.unsqueeze(1), min=0.0)
        log_eta_pp = torch.log1p(flight_pp) / 3.0
        inv_eta_pp = 1.0 / (1.0 + 0.5 * flight_pp)
        pp_valid = p_valid.unsqueeze(2) & p_valid.unsqueeze(1)
        pp_valid_f = pp_valid.to(dtype)
        map_diam = (dist_pp * pp_valid_f).amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-3)
        dist_rel_pp = dist_pp / map_diam
        eye_p = torch.eye(p_act, device=device, dtype=dtype).unsqueeze(0).expand(bsz, -1, -1)
        if self.use_obs_edge:
            vx_ij = dx_pp.unsqueeze(3)
            vy_ij = dy_pp.unsqueeze(3)
            len_ij = dist_pp.unsqueeze(3).clamp_min(1.0e-5)
            kx_i = px.unsqueeze(1).unsqueeze(2) - px.unsqueeze(2).unsqueeze(3)
            ky_i = py_c.unsqueeze(1).unsqueeze(2) - py_c.unsqueeze(2).unsqueeze(3)
            proj = (kx_i * vx_ij + ky_i * vy_ij) / len_ij
            perp_sec = 4.0 * torch.abs(kx_i * vy_ij - ky_i * vx_ij) / len_ij
            clearance_sec = pr.unsqueeze(1).unsqueeze(2) + 0.25
            in_seg = (proj > 0.0) & (proj < len_ij)
            idx_k = torch.arange(p_act, device=device)
            not_ij = (idx_k.view(1, 1, 1, p_act) != idx_k.view(1, p_act, 1, 1)) & (
                idx_k.view(1, 1, 1, p_act) != idx_k.view(1, 1, p_act, 1)
            )
            k_val = p_valid.view(bsz, 1, 1, p_act) & in_seg & not_ij
            detour_sec = (0.6 * torch.clamp(clearance_sec - perp_sec, min=0.0) * k_val.to(dtype)).sum(dim=-1)
            k_obs_pp = (self.obs_edge_scale * torch.log1p(detour_sec)) * pp_valid_f
            e_pp = torch.stack(
                [dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f, k_obs_pp],
                dim=-1,
            )
        else:
            e_pp = torch.stack(
                [dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f],
                dim=-1,
            )
        e_pp_h = self.pp_edge_enc(e_pp)
        d_pp = 0.25 * flight_pp

        h_p = self.planet_in(p_raw[:, :, 3:self.ent_channels]) * p_valid.to(dtype).unsqueeze(-1)

        if has_fleets:
            f_own_full = ent[:, p_max:p_max + f_side, :]
            f_ene_full = ent[:, p_max + f_side:p_max + 2 * f_side, :]
            if f_own_act > 0 and f_ene_act > 0:
                f_raw = torch.cat([f_own_full[:, :f_own_act, :], f_ene_full[:, :f_ene_act, :]], dim=1)
            elif f_own_act > 0:
                f_raw = f_own_full[:, :f_own_act, :]
            else:
                f_raw = f_ene_full[:, :f_ene_act, :]
            f_valid = f_raw[:, :, 0] > 0.5
            f_valid_f = f_valid.to(dtype)
            fx, fy = f_raw[:, :, 1], f_raw[:, :, 2]
            fvx, fvy = f_raw[:, :, 10], f_raw[:, :, 11]
            ftgt = f_raw[:, :, 13].round().to(torch.long)
            dx_fp = px.unsqueeze(1) - fx.unsqueeze(2)
            dy_fp = py_c.unsqueeze(1) - fy.unsqueeze(2)
            dist_fp = torch.sqrt(dx_fp * dx_fp + dy_fp * dy_fp + 1.0e-8)
            ux_fp, uy_fp = dx_fp / dist_fp, dy_fp / dist_fp
            flight_fp = torch.clamp(4.0 * dist_fp - pr.unsqueeze(1) - 0.15, min=0.0)
            log_eta_fp = torch.log1p(flight_fp) / 3.0
            inv_eta_fp = 1.0 / (1.0 + 0.5 * flight_fp)
            dist_rel_fp = dist_fp / map_diam
            cos_align = fvx.unsqueeze(2) * ux_fp + fvy.unsqueeze(2) * uy_fp
            sin_align = fvx.unsqueeze(2) * uy_fp - fvy.unsqueeze(2) * ux_fp
            p_idx = torch.arange(p_act, device=device, dtype=torch.long).view(1, 1, p_act)
            is_tgt = (ftgt.unsqueeze(2) == p_idx).to(dtype) * f_valid_f.unsqueeze(2)
            e_fp = torch.stack(
                [dx_fp, dy_fp, dist_fp, log_eta_fp, inv_eta_fp, dist_rel_fp, cos_align, sin_align, is_tgt],
                dim=-1,
            )
            e_fp_h = self.fp_edge_enc(e_fp)
            d_fp = 0.25 * flight_fp
            d_pf = d_fp.transpose(1, 2)
            f_node_feat = torch.cat([f_raw[:, :, 3:10], f_raw[:, :, 12:13], f_raw[:, :, 14:20]], dim=-1)
            h_f = self.fleet_in(f_node_feat) * f_valid.to(dtype).unsqueeze(-1)
        else:
            f_valid = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            fx = torch.zeros((bsz, 1), device=device, dtype=dtype)
            fy = torch.zeros((bsz, 1), device=device, dtype=dtype)
            h_f = torch.zeros((bsz, 1, self.num_hidden_channels), device=device, dtype=h_p.dtype)
            e_fp_h = torch.zeros((bsz, 1, p_act, e_pp_h.shape[-1]), device=device, dtype=e_pp_h.dtype)
            d_fp = torch.zeros((bsz, 1, p_act), device=device, dtype=dtype)
            d_pf = torch.zeros((bsz, p_act, 1), device=device, dtype=dtype)

        reg_out = None
        if self.custom_edge_val_trunk is not None:
            h_p, h_f = self.custom_edge_val_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets)
        elif self.custom_modern_trunk is not None:
            h_p, h_f, reg_out = self.custom_modern_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets)
        elif self.fast_trunk is not None:
            h_p, h_f = self.fast_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets)
        elif self.unified_trunk is not None:
            h_p, h_f = self.unified_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, fx, fy, p_valid, f_valid, has_fleets)

        h_p = self.final_norm_p(h_p) * p_valid.to(h_p.dtype).unsqueeze(-1)
        if has_fleets:
            h_f = self.final_norm_f(h_f) * f_valid.to(h_f.dtype).unsqueeze(-1)

        if self.p_attn_pool is not None:
            p_pool = self.p_attn_pool(h_p, p_valid)
            f_pool = self.f_attn_pool(h_f, f_valid) if has_fleets else torch.zeros((bsz, 2 * self.num_hidden_channels), device=device, dtype=h_p.dtype)
            val_in = torch.cat([p_pool, f_pool], dim=-1)
        else:
            hp_mean, hp_max = self._masked_mean_max(h_p, p_valid)
            if has_fleets:
                hf_mean, hf_max = self._masked_mean_max(h_f, f_valid)
            else:
                hf_mean = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=h_p.dtype)
                hf_max = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=h_p.dtype)
            val_in = torch.cat([hp_mean, hp_max, hf_mean, hf_max], dim=-1)

        if reg_out is not None:
            val_in = torch.cat([val_in, reg_out.reshape(bsz, -1)], dim=-1)

        val_h = F.relu(self.val_norm(self.val_fc1(val_in)))
        value = torch.tanh(self.val_fc2(val_h).float()) * turn_sign.float()

        policy_logit, h_global = self.ms_target_head(val_in, h_p, p_valid)
        policy = torch.softmax(policy_logit, dim=1)

        d = self.num_hidden_channels
        ms_feat = torch.zeros((bsz, 1 + p_max + f_side, d + 4), device=device, dtype=torch.float32)
        ms_feat[:, 0, :d] = h_global.float()
        ms_feat[:, 1:1 + p_act, :d] = h_p.float()
        ms_feat[:, 1:1 + p_act, d] = p_valid_f.float()
        ms_feat[:, 1:1 + p_act, d + 1] = px.float()
        ms_feat[:, 1:1 + p_act, d + 2] = py_c.float()
        ms_feat[:, 1:1 + p_act, d + 3] = pr.float()
        if f_own_act > 0:
            ms_feat[:, 1 + p_max:1 + p_max + f_own_act, :d] = h_f[:, :f_own_act, :].float()
            ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d] = f_valid[:, :f_own_act].float()
            ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 1] = fx[:, :f_own_act].float()
            ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 2] = fy[:, :f_own_act].float()
            ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 3] = 0.15

        out: Dict[str, torch.Tensor] = {
            "policy_logit": policy_logit,
            "policy": policy,
            "value": value,
            "ms_feat": ms_feat,
        }
        if include_aux and self.aux_own_head is not None and self.aux_prod_head is not None:
            out["aux_own_logit"] = self.aux_own_head(h_p).float().reshape(bsz, p_act, 3, 3)
            out["aux_prod_logit"] = self.aux_prod_head(val_in).float()
        return out


def build_model(kwargs: dict) -> Tuple[nn.Module, bool]:
    """Instantiate native GalconEntityTransformerNetwork for standard configs (TorchScript-ready)
    or BenchEntityTransformer for custom experimental configs."""
    is_custom = any(
        kwargs.get(k)
        for k in ("use_modern_block", "use_swiglu", "use_qk_norm", "num_registers", "use_edge_val", "use_attn_pool", "use_coord_mask", "pct_hidden")
    ) or kwargs.get("edge_layers", 1) > 1 or kwargs.get("edge_hidden", 32) != 32
    if not is_custom:
        net = GalconEntityTransformerNetwork(
            game_name=py.get_game_name(),
            num_input_channels=py.get_nn_num_input_channels(),
            input_channel_height=py.get_nn_input_channel_height(),
            input_channel_width=py.get_nn_input_channel_width(),
            num_hidden_channels=kwargs.get("d_model", 80),
            hidden_channel_height=py.get_nn_hidden_channel_height(),
            hidden_channel_width=py.get_nn_hidden_channel_width(),
            num_blocks=kwargs.get("num_blocks", 4),
            action_size=py.get_nn_action_size(),
            num_value_hidden_channels=kwargs.get("val_hidden", 64),
            discrete_value_size=py.get_nn_discrete_value_size(),
            max_planets=py.get_env_galcon_max_planets(),
            max_fleets_per_side=py.get_env_galcon_max_fleets_per_side(),
            policy_head_embed_dim=64,
            num_send_pcts=py.get_nn_num_send_pcts(),
            pair_action_size=py.get_nn_pair_action_size(),
            pct_head_hidden_dim=64,
            variant=kwargs.get("variant", "fast"),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=kwargs.get("ms_hidden", 80),
        )
        return net, False
    return BenchEntityTransformer(**kwargs), True


ARCHITECTURES: List[Tuple[str, dict, str]] = [
    ("baseline_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, variant="fast"), "Exact 0.7.3c baseline (4L x 80d fast bipartite)"),
    ("unified_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, variant="unified"), "4L x 80d unified [P,F] self-attn (F<->F + 4d FFN)"),
    ("deep_6l80", dict(num_blocks=6, d_model=80, val_hidden=64, ms_hidden=80, variant="fast"), "6L x 80d fast bipartite (depth scaling)"),
    ("wide_4l112", dict(num_blocks=4, d_model=112, val_hidden=96, ms_hidden=112, variant="fast"), "4L x 112d fast bipartite (width scaling)"),
    ("scale_6l96", dict(num_blocks=6, d_model=96, val_hidden=96, ms_hidden=96, variant="fast"), "6L x 96d fast bipartite (balanced scale)"),
    ("scale_6l128", dict(num_blocks=6, d_model=128, val_hidden=128, ms_hidden=128, variant="fast"), "6L x 128d fast bipartite (large scale)"),
    ("swiglu_qknorm_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, edge_hidden=64, edge_layers=2, use_modern_block=True, swiglu_hidden=128), "4L x 80d SwiGLU + QK-Norm + 2L EdgeMLP(64)"),
    ("global_reg_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, num_registers=2), "4L x 80d + 2 Global Register tokens in every layer"),
    ("edge_val_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, use_edge_val=True), "4L x 80d Edge-in-Values Graph Attention"),
    ("heads_upgrade_4l80", dict(num_blocks=4, d_model=80, val_hidden=128, ms_hidden=80, use_attn_pool=True, use_coord_mask=True, pct_hidden=128), "4L x 80d + AttnPool Value + Coord MaskHead + 128d PctHead"),
    ("modern_6l96", dict(num_blocks=6, d_model=96, val_hidden=128, ms_hidden=96, edge_hidden=64, edge_layers=2, use_modern_block=True, swiglu_hidden=160, num_registers=2, use_attn_pool=True, use_coord_mask=True, pct_hidden=128), "6L x 96d SwiGLU + QK-Norm + 2 Regs + AttnPool + CoordMask"),
    # Phase 2: Component isolation + fused nn.RMSNorm + flagship 6L x 128d modern trunk
    ("only_edge2l64_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, edge_hidden=64, edge_layers=2), "Isolation: 4L x 80d + ONLY 2L EdgeMLP(64)"),
    ("only_swiglu_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, use_swiglu=True, use_qk_norm=False, swiglu_hidden=128), "Isolation: 4L x 80d + ONLY SwiGLU(128) FFN (LN)"),
    ("only_qknorm_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, use_swiglu=False, use_qk_norm=True, use_fused_rmsnorm=True), "Isolation: 4L x 80d + ONLY Fused RMSNorm + QK-Norm (GELU)"),
    ("modern_fused_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, edge_hidden=64, edge_layers=2, use_swiglu=True, use_qk_norm=True, use_fused_rmsnorm=True, swiglu_hidden=128), "4L x 80d SwiGLU + Fused QK-RMSNorm + 2L EdgeMLP(64)"),
    ("modern_edgeval_4l80", dict(num_blocks=4, d_model=80, val_hidden=64, ms_hidden=80, edge_hidden=64, edge_layers=2, use_swiglu=True, use_qk_norm=True, use_fused_rmsnorm=True, swiglu_hidden=128, use_edge_val=True), "4L x 80d SwiGLU + Fused QK-RMSNorm + 2L Edge(64) + EdgeVal"),
    ("modern_fused_6l128", dict(num_blocks=6, d_model=128, val_hidden=128, ms_hidden=128, edge_hidden=64, edge_layers=2, use_swiglu=True, use_qk_norm=True, use_fused_rmsnorm=True, swiglu_hidden=208), "Flagship 6L x 128d SwiGLU(208) + Fused QK-RMSNorm + 2L Edge(64)"),
]


def _move_batch(batch, device):
    features, action_features, label_policy, label_value, label_reward, loss_scale, sampled_index, pct_batch, entity_counts, aux_batch, ms_batch = batch
    features = features.to(device, non_blocking=True)
    label_policy = label_policy.to(device, non_blocking=True)
    label_value = label_value.to(device, non_blocking=True)
    loss_scale = loss_scale.to(device, non_blocking=True)
    if aux_batch is not None:
        aux_batch = tuple(t.to(device, non_blocking=True) for t in aux_batch)
    if ms_batch is not None:
        ms_batch = tuple(t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t for t in ms_batch)
    return (features, action_features, label_policy, label_value, label_reward, loss_scale, sampled_index, pct_batch, entity_counts, aux_batch, ms_batch)


def compute_full_loss(net, batch, use_bf16: bool):
    features, _, label_policy, label_value, _, loss_scale, _, _, entity_counts, aux_batch, ms_batch = batch
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = net.forward_with_counts(features, entity_counts[0], entity_counts[1], entity_counts[2])

    loss_tgt, loss_val, _ = mz_train.calculate_loss(out, label_policy[:, 0], label_value[:, 0], None, loss_scale)
    policy_mask = (label_policy[:, 0].sum(dim=1) > 1e-6).to(dtype=loss_scale.dtype)
    loss_sel, loss_pct, ms_diag = mz_train.calculate_ms_loss_and_diagnostics(
        net, out["ms_feat"], ms_batch, loss_scale, policy_mask=policy_mask
    )
    loss_pol = loss_tgt + 1.0 * loss_sel + 0.5 * loss_pct
    loss = loss_pol + 0.1 * loss_val

    aux_own_t, aux_prod_t = aux_batch
    aux_own_logit = out["aux_own_logit"]
    p_act = aux_own_logit.shape[1]
    own_target = aux_own_t[:, :p_act, :].to(torch.long)
    ce_own = F.cross_entropy(
        aux_own_logit.reshape(-1, 3), own_target.reshape(-1), ignore_index=-1, reduction="none"
    ).view(aux_own_logit.shape[0], p_act, 3)
    own_valid = own_target >= 0
    own_valid_f = own_valid.to(ce_own.dtype)
    loss_aux_own = (((ce_own * own_valid_f).sum(dim=(1, 2)) / own_valid_f.sum(dim=(1, 2)).clamp_min(1.0)) * loss_scale).mean()
    loss_aux_prod = (F.binary_cross_entropy_with_logits(out["aux_prod_logit"], aux_prod_t, reduction="none").mean(dim=1) * loss_scale).mean()
    loss = loss + 0.2 * loss_aux_own + 0.05 * loss_aux_prod

    with torch.no_grad():
        val_pred = out["value"].detach().float().squeeze(1)
        # Network outputs P1-perspective value (* turn_sign), so paired (P1, P2) plies of the
        # same simultaneous tick should predict identical P1-perspective values: |v(P1) - v(P2)|.
        v_even = val_pred[0::2]
        v_odd = val_pred[1::2]
        antisym_mae = (v_even - v_odd).abs().mean()
        tgt_acc = mz_train.calculate_accuracy(out["policy_logit"], label_policy[:, 0], features.shape[0])

    metrics = {
        "total": float(loss.detach().item()),
        "tgt": float(loss_tgt.detach().item()),
        "sel": float(loss_sel.detach().item()),
        "pct": float(loss_pct.detach().item()),
        "val": float(loss_val.detach().item()),
        "antisym": float(antisym_mae.item()),
        "aux_own": float(loss_aux_own.detach().item()),
        "aux_prod": float(loss_aux_prod.detach().item()),
        "tgt_acc": float(tgt_acc.item()),
        "sel_acc": float(ms_diag["ms_sel_accuracy"].item()),
        "pct_acc": float(ms_diag["accuracy_policy_pct"].item()),
    }
    return loss, metrics


@torch.no_grad()
def eval_val_set(net, val_batches_cpu, device, use_bf16: bool) -> Dict[str, float]:
    net.eval()
    acc: Dict[str, float] = {}
    for b_cpu in val_batches_cpu:
        b_gpu = _move_batch(b_cpu, device)
        _, m = compute_full_loss(net, b_gpu, use_bf16=use_bf16)
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + v
    n = max(1, len(val_batches_cpu))
    net.train()
    return {k: v / n for k, v in acc.items()}


@torch.no_grad()
def bench_latency(net, sample_feat_cpu: torch.Tensor, device: torch.device) -> Tuple[float, float]:
    # 1. GPU BF16 batch=96 latency (realistic Colab L4 / RTX5080 SP batch)
    net.eval()
    x_gpu = sample_feat_cpu[:96].to(device)
    for _ in range(12):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = net._forward_core(x_gpu, 20, 16, 16, include_aux=False)
    torch.cuda.synchronize()
    times_gpu = []
    for _ in range(40):
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = net._forward_core(x_gpu, 20, 16, 16, include_aux=False)
        torch.cuda.synchronize()
        times_gpu.append((time.perf_counter() - t0) * 1000.0)
    gpu_ms_b96 = float(np.median(times_gpu))

    # 2. CPU 1-thread FP32 batch=1 latency (realistic 50ms real-time / VEX eval)
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    net_cpu = net.to("cpu").float().eval()
    x_cpu = sample_feat_cpu[:1].float().contiguous()
    for _ in range(15):
        _ = net_cpu._forward_core(x_cpu, 20, 8, 8, include_aux=False)
    times_cpu = []
    for _ in range(80):
        t0 = time.perf_counter()
        _ = net_cpu._forward_core(x_cpu, 20, 8, 8, include_aux=False)
        times_cpu.append((time.perf_counter() - t0) * 1000.0)
    cpu_ms_b1 = float(np.median(times_cpu))
    torch.set_num_threads(prev_threads)
    net.to(device)
    return cpu_ms_b1, gpu_ms_b96


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run-dir", default="/home/evan/minizero_runs/exp_20p_katago_rr_expand_rb")
    ap.add_argument("--out-dir", default="/home/evan/minizero_runs/arch_bench_073c")
    ap.add_argument("--train-start", type=int, default=2450)
    ap.add_argument("--train-end", type=int, default=2649)
    ap.add_argument("--val-start", type=int, default=2660)
    ap.add_argument("--val-end", type=int, default=2689)
    ap.add_argument("--val-batches", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--chunk-steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--hub-url", default="http://127.0.0.1:8788")
    ap.add_argument("--yield-s", type=float, default=1.0)
    ap.add_argument("--only", default="", help="Comma-separated architecture names to run")
    ap.add_argument("--save-ts", action="store_true", help="Save TorchScript .pt for compatible models")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "models").mkdir(exist_ok=True)

    # Create a benchmark config with rb=200 + paired ticks + v6 schema matching 0.7.3c
    base_cfg_txt = (REPO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text(encoding="utf-8")
    bench_cfg = out_dir / "bench.cfg"
    lines = []
    for line in base_cfg_txt.splitlines():
        if line.startswith("zero_replay_buffer="):
            lines.append("zero_replay_buffer=200")
        elif line.startswith("zero_replay_buffer_max="):
            lines.append("zero_replay_buffer_max=200")
        elif line.startswith("learner_num_thread="):
            lines.append("learner_num_thread=6")
        else:
            lines.append(line)
    bench_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    py.load_config_file(str(bench_cfg))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"[arch_bench] Loading held-out VAL SGFs {args.val_start}..{args.val_end} from {args.src_run_dir}...", flush=True)
    val_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    val_loader.load_data(args.src_run_dir, args.val_start, args.val_end)
    val_batches_cpu = []
    for batch in val_loader.iter_batches(args.val_batches, torch.device("cpu"), prefetch=False):
        # Clone tensors so double-buffered arrays aren't overwritten
        features, af, lp, lv, lr_t, ls, si, pb, ec, aux_b, ms_b = batch
        val_batches_cpu.append((
            features.clone(),
            af,
            lp.clone(),
            lv.clone(),
            lr_t,
            ls.clone(),
            si,
            pb,
            ec,
            tuple(t.clone() for t in aux_b) if aux_b is not None else None,
            tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in ms_b) if ms_b is not None else None,
        ))
    sample_feat_cpu = val_batches_cpu[0][0].clone()
    del val_loader
    gc.collect()
    print(f"[arch_bench] Cached {len(val_batches_cpu)} fixed held-out val batches ({len(val_batches_cpu) * py.get_batch_size()} positions).", flush=True)

    print(f"[arch_bench] Loading TRAIN SGFs {args.train_start}..{args.train_end} ({args.train_end - args.train_start + 1} iters)...", flush=True)
    train_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    train_loader.load_data(args.src_run_dir, args.train_start, args.train_end)
    print(f"[arch_bench] Train replay buffer loaded.", flush=True)

    selected = [s.strip() for s in args.only.split(",") if s.strip()]
    arches = [a for a in ARCHITECTURES if (not selected or a[0] in selected)]
    results_path = out_dir / "results.jsonl"

    all_results = []
    done_names = set()
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                all_results.append(rec)
                done_names.add(rec["name"])

    for name, kwargs, desc in arches:
        if name in done_names:
            print(f"[arch_bench] Skipping already-completed {name}", flush=True)
            continue
        print(f"\n==================== {name}: {desc} ====================", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        net, is_custom = build_model(kwargs)
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        net.to(device)
        param_groups = mz_train._build_optimizer_param_groups(net, 0.01)
        opt = torch.optim.AdamW(param_groups, lr=args.lr, fused=(device.type == "cuda"))

        history = []
        step = 0
        train_step_times = []
        t_arch_start = time.perf_counter()

        while step < args.steps:
            chunk = min(args.chunk_steps, args.steps - step)
            token = acquire_op_gate(args.hub_url, f"arch_bench_{name}")
            try:
                with mz_train._GpuProcessLock.hold(device):
                    net.train()
                    for batch in train_loader.iter_batches(chunk, device, prefetch=True):
                        step += 1
                        if step <= args.warmup_steps:
                            cur_lr = args.lr * (0.1 + 0.9 * (step / float(args.warmup_steps)))
                        else:
                            prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
                            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                        for pg in opt.param_groups:
                            pg["lr"] = cur_lr

                        t0 = time.perf_counter()
                        opt.zero_grad(set_to_none=True)
                        loss, _ = compute_full_loss(net, batch, use_bf16=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        train_step_times.append(dt * 1000.0)
                        mz_train._OP_GPU_PACER.after_step(device, dt, already_synced=True)

                        if step % args.eval_every == 0 or step == args.steps:
                            val_m = eval_val_set(net, val_batches_cpu, device, use_bf16=True)
                            val_m["step"] = step
                            history.append(val_m)
                            print(
                                f"  [{name}] step={step:4d} | val_tot={val_m['total']:.4f} "
                                f"tgt={val_m['tgt']:.4f} sel={val_m['sel']:.4f} pct={val_m['pct']:.4f} "
                                f"val={val_m['val']:.4f} asym={val_m['antisym']:.4f} "
                                f"own={val_m['aux_own']:.4f} prod={val_m['aux_prod']:.4f} | "
                                f"acc(t/s/p)={val_m['tgt_acc']:.3f}/{val_m['sel_acc']:.3f}/{val_m['pct_acc']:.3f}",
                                flush=True,
                            )
            finally:
                release_op_gate(args.hub_url, token)
            if args.yield_s > 0 and step < args.steps:
                time.sleep(args.yield_s)

        # Measure inference latency inside OP gate (brief <1s GPU burst)
        token = acquire_op_gate(args.hub_url, f"arch_bench_lat_{name}")
        try:
            with mz_train._GpuProcessLock.hold(device):
                cpu_ms_b1, gpu_ms_b96 = bench_latency(net, sample_feat_cpu, device)
        finally:
            release_op_gate(args.hub_url, token)

        ts_path = ""
        if args.save_ts and not is_custom:
            pt_file = out_dir / "models" / f"{name}_step{args.steps}.pt"
            torch.jit.script(net.to("cpu").eval()).save(str(pt_file))
            ts_path = str(pt_file)

        wall_s = time.perf_counter() - t_arch_start
        train_ms = float(np.median(train_step_times[50:] if len(train_step_times) > 50 else train_step_times))
        final_m = history[-1]
        rec = {
            "name": name,
            "desc": desc,
            "params": n_params,
            "train_ms_step": round(train_ms, 2),
            "cpu_ms_b1": round(cpu_ms_b1, 3),
            "gpu_ms_b96": round(gpu_ms_b96, 3),
            "wall_s": round(wall_s, 1),
            "final": final_m,
            "history": history,
            "ts_path": ts_path,
        }
        all_results.append(rec)
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(
            f"  ==> DONE {name}: params={n_params/1e3:.1f}k | cpu_b1={cpu_ms_b1:.2f}ms gpu_b96={gpu_ms_b96:.2f}ms "
            f"train={train_ms:.1f}ms/step ({wall_s:.0f}s) | val_tot={final_m['total']:.4f}",
            flush=True,
        )

        del net, opt
        gc.collect()
        torch.cuda.empty_cache()

    print("\n==================== SUMMARY TABLE ====================", flush=True)
    base_tot = next((r["final"]["total"] for r in all_results if r["name"] == "baseline_4l80"), None)
    hdr = f"{'Name':20s} {'Params':>7s} {'CPU1ms':>7s} {'GPU96':>6s} {'TrMS':>6s} | {'ValTot':>7s} {'dTot':>7s} {'Tgt':>6s} {'Sel':>6s} {'Pct':>6s} {'Val':>6s} {'Asym':>6s} {'Own':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in sorted(all_results, key=lambda x: x["final"]["total"]):
        m = r["final"]
        dtot = (m["total"] - base_tot) if base_tot is not None else 0.0
        print(
            f"{r['name']:20s} {r['params']/1e3:6.1f}k {r['cpu_ms_b1']:7.2f} {r['gpu_ms_b96']:6.2f} {r['train_ms_step']:6.1f} | "
            f"{m['total']:7.4f} {dtot:+7.4f} {m['tgt']:6.4f} {m['sel']:6.4f} {m['pct']:6.4f} {m['val']:6.4f} {m['antisym']:6.4f} {m['aux_own']:6.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
