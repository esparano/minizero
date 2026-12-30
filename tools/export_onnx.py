#!/usr/bin/env python3
"""Export trained MiniZero Galcon Entity Transformer checkpoints (.pt or .pkl + .cfg)
to portable ONNX Runtime CPU graphs (<stem>.onnx and <stem>.nofleet.onnx).

Architecture:
  - Keeps <stem>.pt alongside <stem>.onnx so C++ AlphaZeroNetwork still loads
    all model metadata and multiselect/pct head weights unchanged.
  - Exports two flat, zero-control-flow opset-17 graphs with dynamic axes (B, P_act, F_act):
      1. <stem>.onnx         (has_fleets=True):  inputs (p_raw[B,P,C_ent], f_raw[B,F,20], turn_sign[B,1])
      2. <stem>.nofleet.onnx (has_fleets=False): inputs (p_raw[B,P,C_ent], turn_sign[B,1])
    Splitting has_fleets avoids running fleet layers on 0-fleet positions (~2.5x faster
    on opening turns) AND preserves exact parity with entity_transformer_network.py
    (where attn_f2p.out_proj.bias is skipped when has_fleets=False).
  - Works with PyTorch 2.12+ even when the Python `onnx` package is not installed,
    using PyTorch's built-in C++ ONNX protobuf exporter (opset 17, pure standard ops).

Usage:
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 tools/export_onnx.py \
      --model /path/to/weight_iter_9800.pt --output /tmp/out/weight_iter_9800.onnx

  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python3 tools/export_onnx.py \
      --model /path/to/weight_iter_9800.pkl --cfg /path/to/exp.cfg \
      --output /tmp/out/weight_iter_9800.onnx [--use-ema] [--also-save-pt]
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import math
import os
import re
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from minizero.network.py.create_network import create_network
from minizero.network.py.entity_transformer_network import GalconEntityTransformerNetwork

# Fleet inputs in GalconEntityTransformerNetwork only read channels 0..19
# (valid=0, x=1, y=2, 3..9, vx=10, vy=11, 12, tgt=13, 14..19).
FLEET_INPUT_CHANNELS = 20


class OnnxRMSNorm(nn.Module):
    """Exact algebraic equivalent of nn.RMSNorm using pure opset-17 ONNX ops.

    ONNX Runtime >= 1.16 fuses x * rsqrt(mean(x*x) + eps) * weight into
    SimplifiedLayerNormalization on CPU.
    """

    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().float().clone())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def _clone_linear(src: nn.Linear) -> nn.Linear:
    dst = nn.Linear(src.in_features, src.out_features, bias=(src.bias is not None))
    with torch.no_grad():
        dst.weight.copy_(src.weight.detach().float())
        if src.bias is not None and dst.bias is not None:
            dst.bias.copy_(src.bias.detach().float())
    return dst


def _clone_norm(src: nn.Module) -> nn.Module:
    if isinstance(src, nn.RMSNorm):
        weight = src.weight if src.weight is not None else torch.ones(src.normalized_shape, dtype=torch.float32)
        eps = float(src.eps) if src.eps is not None else float(torch.finfo(weight.dtype).eps)
        return OnnxRMSNorm(weight, eps=eps)
    if isinstance(src, nn.LayerNorm):
        dst = nn.LayerNorm(src.normalized_shape, eps=float(src.eps), elementwise_affine=src.elementwise_affine)
        with torch.no_grad():
            if src.weight is not None and dst.weight is not None:
                dst.weight.copy_(src.weight.detach().float())
            if src.bias is not None and dst.bias is not None:
                dst.bias.copy_(src.bias.detach().float())
        return dst
    raise TypeError(f"Unsupported norm module: {type(src)}")


class _OnnxAttention(nn.Module):
    """ONNX-clean equivalent of PrecomputedBiasAttention, QKNormPrecomputedAttention,
    and EdgeBiasedAttention (consuming precomputed attn_bias)."""

    def __init__(self, src: nn.Module):
        super().__init__()
        self.d_model = int(src.d_model)
        self.num_heads = int(src.num_heads)
        self.head_dim = int(src.head_dim)
        self.is_self = bool(src.is_self)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))

        if self.is_self:
            self.qkv = _clone_linear(src.qkv)
            self.q_proj = None
            self.kv_proj = None
        else:
            self.qkv = None
            self.q_proj = _clone_linear(src.q_proj)
            self.kv_proj = _clone_linear(src.kv_proj)

        if hasattr(src, "q_norm") and hasattr(src, "k_norm"):
            self.q_norm: Optional[nn.Module] = _clone_norm(src.q_norm)
            self.k_norm: Optional[nn.Module] = _clone_norm(src.k_norm)
            # Fold attention 1/sqrt(head_dim) directly into q_norm.weight (eliminates per-layer scores*scale Mul)
            with torch.no_grad():
                assert isinstance(self.q_norm, OnnxRMSNorm)
                self.q_norm.weight.mul_(self.scale)
            self.folded_scale = True
        else:
            self.q_norm = None
            self.k_norm = None
            # Fold 1/sqrt(head_dim) into Q linear projection weights (and bias if present)
            with torch.no_grad():
                if self.is_self:
                    assert self.qkv is not None
                    self.qkv.weight[: self.d_model].mul_(self.scale)
                    if self.qkv.bias is not None:
                        self.qkv.bias[: self.d_model].mul_(self.scale)
                else:
                    assert self.q_proj is not None
                    self.q_proj.weight.mul_(self.scale)
                    if self.q_proj.bias is not None:
                        self.q_proj.bias.mul_(self.scale)
            self.folded_scale = True

        self.out_proj = _clone_linear(src.out_proj)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        attn_bias: torch.Tensor,
        has_any: torch.Tensor,
        bsz: int,
        nq: int,
        nk: int,
    ) -> torch.Tensor:
        h = self.num_heads
        hd = self.head_dim

        if self.is_self:
            assert self.qkv is not None
            q, k, v = self.qkv(q_in).chunk(3, dim=-1)
            q = q.reshape(bsz, nq, h, hd).transpose(1, 2)
            k = k.reshape(bsz, nq, h, hd).transpose(1, 2)
            v = v.reshape(bsz, nq, h, hd).transpose(1, 2)
        else:
            assert self.q_proj is not None and self.kv_proj is not None
            q = self.q_proj(q_in).reshape(bsz, nq, h, hd).transpose(1, 2)
            k, v = self.kv_proj(kv_in).chunk(2, dim=-1)
            k = k.reshape(bsz, nk, h, hd).transpose(1, 2)
            v = v.reshape(bsz, nk, h, hd).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        scores = torch.matmul(q, k.transpose(-2, -1)) + attn_bias
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v)
        ctx = (ctx * has_any).transpose(1, 2).reshape(bsz, nq, self.d_model)
        return self.out_proj(ctx)


class _OnnxFFN(nn.Module):
    """ONNX-clean equivalent of PreLNFFN (GELU) and SwiGLUFFN."""

    def __init__(self, src: nn.Module):
        super().__init__()
        self.norm = _clone_norm(src.norm)
        self.is_swiglu = hasattr(src, "w12")
        if self.is_swiglu:
            self.w12 = _clone_linear(src.w12)
            self.w3 = _clone_linear(src.w3)
            self.fc1 = None
            self.fc2 = None
        else:
            self.w12 = None
            self.w3 = None
            self.fc1 = _clone_linear(src.fc1)
            self.fc2 = _clone_linear(src.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        if self.is_swiglu:
            assert self.w12 is not None and self.w3 is not None
            a, b = self.w12(h).chunk(2, dim=-1)
            return self.w3((a * torch.sigmoid(a)) * b)
        assert self.fc1 is not None and self.fc2 is not None
        return self.fc2(F.gelu(self.fc1(h)))


class _OnnxBipartiteLayer(nn.Module):
    """ONNX-clean equivalent of ModernBipartiteLayer / FastBipartiteEntityLayer / BipartiteEntityLayer."""

    def __init__(self, src: nn.Module, with_fleets: bool):
        super().__init__()
        self.with_fleets = bool(with_fleets)
        self.norm_p_self = _clone_norm(src.norm_p_self)
        self.attn_p2p = _OnnxAttention(src.attn_p2p)
        self.ffn_p = _OnnxFFN(src.ffn_p)

        if self.with_fleets:
            self.norm_p_f2p: Optional[nn.Module] = _clone_norm(src.norm_p_f2p)
            self.norm_f_f2p: Optional[nn.Module] = _clone_norm(src.norm_f_f2p)
            self.attn_f2p: Optional[_OnnxAttention] = _OnnxAttention(src.attn_f2p)
            self.norm_f_p2f: Optional[nn.Module] = _clone_norm(src.norm_f_p2f)
            self.norm_p_p2f: Optional[nn.Module] = _clone_norm(src.norm_p_p2f)
            self.attn_p2f: Optional[_OnnxAttention] = _OnnxAttention(src.attn_p2f)
            self.ffn_f: Optional[_OnnxFFN] = _OnnxFFN(src.ffn_f)
        else:
            self.norm_p_f2p = None
            self.norm_f_f2p = None
            self.attn_f2p = None
            self.norm_f_p2f = None
            self.norm_p_p2f = None
            self.attn_p2f = None
            self.ffn_f = None

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: Optional[torch.Tensor],
        b_pp: torch.Tensor,
        b_pf: Optional[torch.Tensor],
        b_fp: Optional[torch.Tensor],
        p_valid_f: torch.Tensor,
        f_valid_f: Optional[torch.Tensor],
        has_any_p: torch.Tensor,
        has_any_f: Optional[torch.Tensor],
        bsz: int,
        p_act: int,
        f_act: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.with_fleets:
            assert (
                h_f is not None
                and b_pf is not None
                and has_any_f is not None
                and self.norm_p_f2p is not None
                and self.norm_f_f2p is not None
                and self.attn_f2p is not None
            )
            h_p = h_p + self.attn_f2p(self.norm_p_f2p(h_p), self.norm_f_f2p(h_f), b_pf, has_any_f, bsz, p_act, f_act)
            h_p = h_p * p_valid_f

        p_norm = self.norm_p_self(h_p)
        h_p = h_p + self.attn_p2p(p_norm, p_norm, b_pp, has_any_p, bsz, p_act, p_act)
        h_p = (h_p + self.ffn_p(h_p)) * p_valid_f

        if self.with_fleets:
            assert (
                h_f is not None
                and b_fp is not None
                and f_valid_f is not None
                and self.norm_f_p2f is not None
                and self.norm_p_p2f is not None
                and self.attn_p2f is not None
                and self.ffn_f is not None
            )
            h_f = h_f + self.attn_p2f(self.norm_f_p2f(h_f), self.norm_p_p2f(h_p), b_fp, has_any_p, bsz, f_act, p_act)
            h_f = (h_f + self.ffn_f(h_f)) * f_valid_f

        return h_p, h_f


class _OnnxUnifiedLayer(nn.Module):
    """ONNX-clean equivalent of UnifiedEntityLayer."""

    def __init__(self, src: nn.Module):
        super().__init__()
        self.d_model = int(src.d_model)
        self.num_heads = int(src.num_heads)
        self.head_dim = int(src.head_dim)
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.norm_attn = _clone_norm(src.norm_attn)
        self.qkv = _clone_linear(src.qkv)
        with torch.no_grad():
            self.qkv.weight[: self.d_model].mul_(self.scale)
            if self.qkv.bias is not None:
                self.qkv.bias[: self.d_model].mul_(self.scale)
        self.out_proj = _clone_linear(src.out_proj)
        self.ffn = _OnnxFFN(src.ffn)

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor, valid_f: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        n = h.shape[1]
        h_n = self.norm_attn(h)
        q, k, v = self.qkv(h_n).chunk(3, dim=-1)
        q = q.reshape(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, n, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) + attn_bias
        ctx = torch.matmul(torch.softmax(scores, dim=-1), v)
        ctx = ctx.transpose(1, 2).reshape(bsz, n, self.d_model)
        h = h + self.out_proj(ctx)
        return (h + self.ffn(h)) * valid_f


class _OnnxEdgeMLP(nn.Module):
    """Clone of nn.Sequential(Linear, SiLU[, Linear, SiLU]) using explicit x * sigmoid(x)."""

    def __init__(self, seq: nn.Sequential):
        super().__init__()
        self.linears = nn.ModuleList([_clone_linear(m) for m in seq if isinstance(m, nn.Linear)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lin in self.linears:
            x = lin(x)
            x = x * torch.sigmoid(x)
        return x


class _OnnxNodeEncoder(nn.Module):
    """Clone of nn.Sequential(Linear, LayerNorm, GELU, Linear)."""

    def __init__(self, seq: nn.Sequential):
        super().__init__()
        self.fc1 = _clone_linear(seq[0])
        self.norm = _clone_norm(seq[1])
        self.fc2 = _clone_linear(seq[3])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.norm(self.fc1(x))))


class EntityTransformerOnnxExport(nn.Module):
    """Flat, dynamic-shape ONNX export wrapper for GalconEntityTransformerNetwork.

    Supports all variants: modern, fast, swiglu, bipartite, unified;
    both multiselect (compact outputs) and non-multiselect (send/redirect/pct).
    """

    def __init__(self, net: GalconEntityTransformerNetwork, with_fleets: bool):
        super().__init__()
        self.with_fleets = bool(with_fleets)
        self.variant = str(net.variant).lower()
        self.ent_channels = int(net.ent_channels)
        self.d_model = int(net.num_hidden_channels)
        self.num_blocks = int(net.num_blocks)
        self.max_planets = int(net.max_planets)
        self.max_fleets_per_side = int(net.max_fleets_per_side)
        self.use_obs_edge = bool(net.use_obs_edge)
        self.obs_edge_scale = float(net.obs_edge_scale)
        self.enable_multiselect = bool(net.enable_multiselect)
        self.has_redirect = bool(net.has_redirect)
        self.has_pct_head = bool(net.has_pct_head)
        self.policy_ch = int(net.policy_ch)
        self.pair_scale = float(net.pair_scale)
        self.use_categorical_value_head = bool(net.use_categorical_value_head)
        self.use_wdl_value_head = bool(net.use_wdl_value_head)
        self.margin_utility_weight = float(net.margin_utility_weight)

        self.planet_in = _OnnxNodeEncoder(net.planet_in)
        self.pp_edge_enc = _OnnxEdgeMLP(net.pp_edge_enc)

        if self.with_fleets:
            self.fleet_in: Optional[_OnnxNodeEncoder] = _OnnxNodeEncoder(net.fleet_in)
            self.fp_edge_enc: Optional[_OnnxEdgeMLP] = _OnnxEdgeMLP(net.fp_edge_enc)
        else:
            self.fleet_in = None
            self.fp_edge_enc = None

        # Trunk setup
        if self.variant in ("modern", "swiglu"):
            trunk = net.fast_trunk
            assert trunk is not None
            self.num_heads = int(trunk.num_heads)
            lh = self.num_blocks * self.num_heads
            self.pp_bias_proj = _clone_linear(trunk.pp_bias_proj)
            # Flatten (nb, 1, h, 1, 1) -> (1, nb*h, 1, 1) for fast 3D/4D bias path
            self.register_buffer("pp_dist_slope", trunk.pp_dist_slope.detach().float().reshape(1, lh, 1, 1).clone())
            if self.with_fleets:
                self.pf_bias_proj: Optional[nn.Linear] = _clone_linear(trunk.pf_bias_proj)
                self.fp_bias_proj: Optional[nn.Linear] = _clone_linear(trunk.fp_bias_proj)
                self.register_buffer("pf_dist_slope", trunk.pf_dist_slope.detach().float().reshape(1, lh, 1, 1).clone())
                self.register_buffer("fp_dist_slope", trunk.fp_dist_slope.detach().float().reshape(1, lh, 1, 1).clone())
            else:
                self.pf_bias_proj = None
                self.fp_bias_proj = None
            self.bipartite_layers = nn.ModuleList([_OnnxBipartiteLayer(l, self.with_fleets) for l in trunk.layers])
            self.unified_layers = nn.ModuleList()
        elif self.variant == "fast":
            trunk = net.fast_trunk
            assert trunk is not None
            self.num_heads = int(trunk.num_heads)
            lh = self.num_blocks * self.num_heads
            self.pp_bias_proj = _clone_linear(trunk.pp_bias_proj)
            # Precompute -softplus(slope) once at export time in flat (1, nb*h, 1, 1) layout!
            self.register_buffer("pp_dist_neg_slope", (-F.softplus(trunk.pp_dist_slope.detach().float())).reshape(1, lh, 1, 1).clone())
            if self.with_fleets:
                # Split interleaved [2, nb, h] fp_bias_proj into two clean (nb*h) projections
                w_all = trunk.fp_bias_proj.weight.detach().float().reshape(2, lh, -1)
                self.fp_bias_proj = nn.Linear(w_all.shape[2], lh, bias=False)
                self.pf_bias_proj = nn.Linear(w_all.shape[2], lh, bias=False)
                with torch.no_grad():
                    self.fp_bias_proj.weight.copy_(w_all[0])
                    self.pf_bias_proj.weight.copy_(w_all[1])
                self.register_buffer("fp_dist_neg_slope", (-F.softplus(trunk.fp_dist_slope.detach().float())).reshape(1, lh, 1, 1).clone())
                self.register_buffer("pf_dist_neg_slope", (-F.softplus(trunk.pf_dist_slope.detach().float())).reshape(1, lh, 1, 1).clone())
            else:
                self.fp_bias_proj = None
                self.pf_bias_proj = None
            self.bipartite_layers = nn.ModuleList([_OnnxBipartiteLayer(l, self.with_fleets) for l in trunk.layers])
            self.unified_layers = nn.ModuleList()
        elif self.variant == "bipartite":
            assert len(net.layers) == self.num_blocks
            self.num_heads = int(net.layers[0].attn_p2p.num_heads)
            edge_h = int(net.layers[0].attn_p2p.edge_bias.in_features)
            lh = self.num_blocks * self.num_heads
            self.pp_bias_proj = nn.Linear(edge_h, lh, bias=False)
            with torch.no_grad():
                w_pp = torch.cat([l.attn_p2p.edge_bias.weight.detach().float() for l in net.layers], dim=0)
                self.pp_bias_proj.weight.copy_(w_pp)
            slopes_pp = torch.cat(
                [-F.softplus(l.attn_p2p.dist_slope.detach().float()).reshape(1, self.num_heads, 1, 1) for l in net.layers], dim=1
            )
            self.register_buffer("pp_dist_neg_slope", slopes_pp)
            if self.with_fleets:
                self.fp_bias_proj = nn.Linear(edge_h, lh, bias=False)
                self.pf_bias_proj = nn.Linear(edge_h, lh, bias=False)
                with torch.no_grad():
                    self.fp_bias_proj.weight.copy_(torch.cat([l.attn_p2f.edge_bias.weight.detach().float() for l in net.layers], dim=0))
                    self.pf_bias_proj.weight.copy_(torch.cat([l.attn_f2p.edge_bias.weight.detach().float() for l in net.layers], dim=0))
                slopes_fp = torch.cat(
                    [-F.softplus(l.attn_p2f.dist_slope.detach().float()).reshape(1, self.num_heads, 1, 1) for l in net.layers], dim=1
                )
                slopes_pf = torch.cat(
                    [-F.softplus(l.attn_f2p.dist_slope.detach().float()).reshape(1, self.num_heads, 1, 1) for l in net.layers], dim=1
                )
                self.register_buffer("fp_dist_neg_slope", slopes_fp)
                self.register_buffer("pf_dist_neg_slope", slopes_pf)
            else:
                self.fp_bias_proj = None
                self.pf_bias_proj = None
            self.bipartite_layers = nn.ModuleList([_OnnxBipartiteLayer(l, self.with_fleets) for l in net.layers])
            self.unified_layers = nn.ModuleList()
        elif self.variant == "unified":
            trunk = net.unified_trunk
            assert trunk is not None
            self.num_heads = int(trunk.num_heads)
            self.register_buffer("type_emb_p", trunk.type_emb_p.detach().float().clone())
            self.register_buffer("rel_bias", trunk.rel_bias.detach().float().clone())
            self.pp_bias_proj = _clone_linear(trunk.pp_bias_proj)
            self.register_buffer("pp_dist_neg_slope", (-F.softplus(trunk.pp_dist_slope.detach().float())).clone())
            if self.with_fleets:
                self.register_buffer("type_emb_f", trunk.type_emb_f.detach().float().clone())
                self.fp_bias_proj = _clone_linear(trunk.fp_bias_proj)
                self.register_buffer("fp_dist_neg_slope", (-F.softplus(trunk.fp_dist_slope.detach().float())).clone())
                self.register_buffer("pf_dist_neg_slope", (-F.softplus(trunk.pf_dist_slope.detach().float())).clone())
                self.register_buffer("ff_dist_neg_slope", (-F.softplus(trunk.ff_dist_slope.detach().float())).clone())
            else:
                self.fp_bias_proj = None
            self.pf_bias_proj = None
            self.bipartite_layers = nn.ModuleList()
            self.unified_layers = nn.ModuleList([_OnnxUnifiedLayer(l) for l in trunk.layers])
        else:
            raise ValueError(f"Unsupported entity transformer variant: {self.variant}")

        self.final_norm_p = _clone_norm(net.final_norm_p)
        self.final_norm_f: Optional[nn.Module] = _clone_norm(net.final_norm_f) if self.with_fleets else None

        # Value head
        self.val_fc1 = _clone_linear(net.val_fc1)
        self.val_norm = _clone_norm(net.val_norm)
        self.val_fc2 = _clone_linear(net.val_fc2)
        self.register_buffer("value_bin_centers", net.value_bin_centers.detach().float().clone())
        if self.margin_utility_weight > 0.0 and net.aux_prod_head is not None:
            self.aux_prod_head: Optional[nn.Linear] = _clone_linear(net.aux_prod_head)
        else:
            self.aux_prod_head = None

        # Policy heads
        if self.enable_multiselect:
            assert net.ms_target_head is not None
            th = net.ms_target_head
            self.ms_glob_proj: Optional[nn.Linear] = _clone_linear(th.glob_proj)
            self.ms_glob_norm: Optional[nn.Module] = _clone_norm(th.glob_norm)
            self.ms_pass_fc1: Optional[nn.Linear] = _clone_linear(th.pass_fc1)
            self.ms_pass_fc2: Optional[nn.Linear] = _clone_linear(th.pass_fc2)
            self.ms_tgt_p_fc: Optional[nn.Linear] = _clone_linear(th.tgt_p_fc)
            self.ms_tgt_g_fc: Optional[nn.Linear] = _clone_linear(th.tgt_g_fc)
            self.ms_tgt_out: Optional[nn.Linear] = _clone_linear(th.tgt_out)
        else:
            self.ms_glob_proj = None
            self.ms_glob_norm = None
            self.ms_pass_fc1 = None
            self.ms_pass_fc2 = None
            self.ms_tgt_p_fc = None
            self.ms_tgt_g_fc = None
            self.ms_tgt_out = None
            self.p_policy_proj = _clone_linear(net.p_policy_proj)
            self.p_policy_norm = _clone_norm(net.p_policy_norm)
            self.send_src_proj = _clone_linear(net.send_src_proj)
            self.send_dst_proj = _clone_linear(net.send_dst_proj)
            self.send_src_bias = _clone_linear(net.send_src_bias)
            self.send_dst_bias = _clone_linear(net.send_dst_bias)
            self.send_edge_out = _clone_linear(net.send_edge_out)
            self.pass_fc1 = _clone_linear(net.pass_fc1)
            self.pass_norm = _clone_norm(net.pass_norm)
            self.pass_fc2 = _clone_linear(net.pass_fc2)
            if self.with_fleets:
                self.f_policy_proj = _clone_linear(net.f_policy_proj)
                self.f_policy_norm = _clone_norm(net.f_policy_norm)
                if self.has_redirect:
                    self.redir_src_proj = _clone_linear(net.redir_src_proj)
                    self.redir_dst_proj = _clone_linear(net.redir_dst_proj)
                    self.redir_src_bias = _clone_linear(net.redir_src_bias)
                    self.redir_dst_bias = _clone_linear(net.redir_dst_bias)
                    self.redir_edge_out = _clone_linear(net.redir_edge_out)

    @staticmethod
    def _masked_mean_max(x: torch.Tensor, valid: torch.Tensor, valid_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cnt = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_v = (x * valid_f.unsqueeze(-1)).sum(dim=1) / cnt
        neg_inf = torch.tensor(-1.0e9, dtype=x.dtype, device=x.device)
        max_raw = torch.where(valid.unsqueeze(-1), x, neg_inf).amax(dim=1)
        has_any = (valid_f.sum(dim=1, keepdim=True) > 0.5).to(x.dtype)
        return mean_v, max_raw * has_any

    def _run_common(
        self,
        p_raw: torch.Tensor,
        f_raw: Optional[torch.Tensor],
        turn_sign: torch.Tensor,
    ) -> Tuple[torch.Tensor, ...]:
        bsz = p_raw.shape[0]
        p_act = p_raw.shape[1]
        dtype = p_raw.dtype
        device = p_raw.device

        p_valid = p_raw[:, :, 0] > 0.5
        p_valid_f = p_valid.to(dtype)

        # Planet pairwise geometry (B, P_act, P_act)
        px = p_raw[:, :, 1]
        py = p_raw[:, :, 2]
        pr = p_raw[:, :, 8]
        dx_pp = px.unsqueeze(1) - px.unsqueeze(2)
        dy_pp = py.unsqueeze(1) - py.unsqueeze(2)
        dist_pp = torch.sqrt(dx_pp * dx_pp + dy_pp * dy_pp + 1.0e-8)
        flight_pp = torch.clamp(4.0 * dist_pp - pr.unsqueeze(2) - pr.unsqueeze(1), min=0.0)
        log_eta_pp = torch.log1p(flight_pp) / 3.0
        inv_eta_pp = 1.0 / (1.0 + 0.5 * flight_pp)
        pp_valid = p_valid.unsqueeze(2) & p_valid.unsqueeze(1)
        pp_valid_f = pp_valid.to(dtype)
        map_diam = (dist_pp * pp_valid_f).amax(dim=(-2, -1), keepdim=True).clamp_min(1.0e-3)
        dist_rel_pp = dist_pp / map_diam

        idx = torch.arange(p_act, device=device, dtype=torch.long)
        eye_p = (idx.unsqueeze(1) == idx.unsqueeze(0)).to(dtype).unsqueeze(0).expand(bsz, -1, -1)

        if self.use_obs_edge:
            vx_ij = dx_pp.unsqueeze(3)
            vy_ij = dy_pp.unsqueeze(3)
            len_ij = dist_pp.unsqueeze(3).clamp_min(1.0e-5)
            kx_i = px.unsqueeze(1).unsqueeze(2) - px.unsqueeze(2).unsqueeze(3)
            ky_i = py.unsqueeze(1).unsqueeze(2) - py.unsqueeze(2).unsqueeze(3)
            proj = (kx_i * vx_ij + ky_i * vy_ij) / len_ij
            perp_sec = 4.0 * torch.abs(kx_i * vy_ij - ky_i * vx_ij) / len_ij
            clearance_sec = pr.unsqueeze(1).unsqueeze(2) + 0.25
            in_seg = (proj > 0.0) & (proj < len_ij)
            idx_k = idx.reshape(1, 1, 1, -1)
            idx_i = idx.reshape(1, -1, 1, 1)
            idx_j = idx.reshape(1, 1, -1, 1)
            not_ij = (idx_k != idx_i) & (idx_k != idx_j)
            k_val = p_valid.unsqueeze(1).unsqueeze(2) & in_seg & not_ij
            detour_sec = (0.6 * torch.clamp(clearance_sec - perp_sec, min=0.0) * k_val.to(dtype)).sum(dim=-1)
            obs_feat = (self.obs_edge_scale * torch.log1p(detour_sec)) * pp_valid_f
            e_pp = torch.stack(
                [dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f, obs_feat],
                dim=-1,
            )
        else:
            e_pp = torch.stack(
                [dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f],
                dim=-1,
            )
        e_pp_h = self.pp_edge_enc(e_pp)
        d_pp = 0.25 * flight_pp

        p_valid_3d = p_valid_f.unsqueeze(-1)
        h_p = self.planet_in(p_raw[:, :, 3:self.ent_channels]) * p_valid_3d

        # Fleet inputs + edges
        h_f: Optional[torch.Tensor] = None
        f_valid: Optional[torch.Tensor] = None
        f_valid_f: Optional[torch.Tensor] = None
        f_valid_3d: Optional[torch.Tensor] = None
        e_fp_h: Optional[torch.Tensor] = None
        d_fp: Optional[torch.Tensor] = None
        d_pf: Optional[torch.Tensor] = None
        fx: Optional[torch.Tensor] = None
        fy: Optional[torch.Tensor] = None
        is_tgt: Optional[torch.Tensor] = None

        if self.with_fleets:
            assert f_raw is not None and self.fleet_in is not None and self.fp_edge_enc is not None
            f_valid = f_raw[:, :, 0] > 0.5
            f_valid_f = f_valid.to(dtype)
            f_valid_3d = f_valid_f.unsqueeze(-1)

            fx = f_raw[:, :, 1]
            fy = f_raw[:, :, 2]
            fvx = f_raw[:, :, 10]
            fvy = f_raw[:, :, 11]
            ftgt = torch.round(f_raw[:, :, 13]).to(torch.long)

            dx_fp = px.unsqueeze(1) - fx.unsqueeze(2)
            dy_fp = py.unsqueeze(1) - fy.unsqueeze(2)
            dist_fp = torch.sqrt(dx_fp * dx_fp + dy_fp * dy_fp + 1.0e-8)
            ux_fp = dx_fp / dist_fp
            uy_fp = dy_fp / dist_fp
            flight_fp = torch.clamp(4.0 * dist_fp - pr.unsqueeze(1) - 0.15, min=0.0)
            log_eta_fp = torch.log1p(flight_fp) / 3.0
            inv_eta_fp = 1.0 / (1.0 + 0.5 * flight_fp)
            dist_rel_fp = dist_fp / map_diam
            cos_align = fvx.unsqueeze(2) * ux_fp + fvy.unsqueeze(2) * uy_fp
            sin_align = fvx.unsqueeze(2) * uy_fp - fvy.unsqueeze(2) * ux_fp
            is_tgt = (ftgt.unsqueeze(2) == idx.reshape(1, 1, -1)).to(dtype) * f_valid_f.unsqueeze(2)

            e_fp = torch.stack(
                [dx_fp, dy_fp, dist_fp, log_eta_fp, inv_eta_fp, dist_rel_fp, cos_align, sin_align, is_tgt],
                dim=-1,
            )
            e_fp_h = self.fp_edge_enc(e_fp)
            d_fp = 0.25 * flight_fp
            d_pf = d_fp.transpose(1, 2)

            f_node_feat = torch.cat(
                [f_raw[:, :, 3:10], f_raw[:, :, 12:13], f_raw[:, :, 14:20]],
                dim=-1,
            )
            h_f = self.fleet_in(f_node_feat) * f_valid_3d

        # Transformer trunk
        nb = self.num_blocks
        h = self.num_heads
        has_any_p = (p_valid_f.sum(dim=1) > 0.5).to(dtype).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        has_any_f: Optional[torch.Tensor] = None
        if self.with_fleets:
            assert f_valid_f is not None
            has_any_f = (f_valid_f.sum(dim=1) > 0.5).to(dtype).unsqueeze(1).unsqueeze(2).unsqueeze(3)

        if self.variant in ("modern", "swiglu", "fast", "bipartite"):
            lh = nb * h
            pp_slope = self.pp_dist_slope if self.variant in ("modern", "swiglu") else self.pp_dist_neg_slope
            p_key_mask = (1.0 - p_valid_f).unsqueeze(1).unsqueeze(2) * (-1.0e4)
            # Fast 3D transpose (B, P*P, L*H) -> (B, L*H, P*P) -> (B, L*H, P, P) (avoids 5D permute!)
            b_pp_all = self.pp_bias_proj(e_pp_h).reshape(bsz, -1, lh).transpose(1, 2).reshape(bsz, lh, p_act, p_act)
            b_pp_all = b_pp_all + pp_slope * d_pp.unsqueeze(1)
            if self.variant in ("modern", "swiglu"):
                b_pp_all = b_pp_all + p_key_mask
            else:
                b_pp_all = torch.where(p_valid.unsqueeze(1).unsqueeze(2), b_pp_all, torch.tensor(-1.0e4, dtype=dtype, device=device))
            b_pp_list = torch.split(b_pp_all, h, dim=1)

            b_fp_list: Optional[Tuple[torch.Tensor, ...]] = None
            b_pf_list: Optional[Tuple[torch.Tensor, ...]] = None
            f_act = 0
            if self.with_fleets:
                assert (
                    f_raw is not None
                    and f_valid is not None
                    and f_valid_f is not None
                    and e_fp_h is not None
                    and d_fp is not None
                    and d_pf is not None
                    and self.fp_bias_proj is not None
                    and self.pf_bias_proj is not None
                )
                f_act = f_raw.shape[1]
                fp_slope = self.fp_dist_slope if self.variant in ("modern", "swiglu") else self.fp_dist_neg_slope
                pf_slope = self.pf_dist_slope if self.variant in ("modern", "swiglu") else self.pf_dist_neg_slope
                f_key_mask = (1.0 - f_valid_f).unsqueeze(1).unsqueeze(2) * (-1.0e4)
                b_fp_all = self.fp_bias_proj(e_fp_h).reshape(bsz, -1, lh).transpose(1, 2).reshape(bsz, lh, f_act, p_act)
                b_fp_all = b_fp_all + fp_slope * d_fp.unsqueeze(1)
                b_pf_all = self.pf_bias_proj(e_fp_h).permute(0, 3, 2, 1)
                b_pf_all = b_pf_all + pf_slope * d_pf.unsqueeze(1)
                if self.variant in ("modern", "swiglu"):
                    b_fp_all = b_fp_all + p_key_mask
                    b_pf_all = b_pf_all + f_key_mask
                else:
                    neg_inf = torch.tensor(-1.0e4, dtype=dtype, device=device)
                    b_fp_all = torch.where(p_valid.unsqueeze(1).unsqueeze(2), b_fp_all, neg_inf)
                    b_pf_all = torch.where(f_valid.unsqueeze(1).unsqueeze(2), b_pf_all, neg_inf)
                b_fp_list = torch.split(b_fp_all, h, dim=1)
                b_pf_list = torch.split(b_pf_all, h, dim=1)

            for i, layer in enumerate(self.bipartite_layers):
                b_pf_i = b_pf_list[i] if b_pf_list is not None else None
                b_fp_i = b_fp_list[i] if b_fp_list is not None else None
                h_p, h_f = layer(h_p, h_f, b_pp_list[i], b_pf_i, b_fp_i, p_valid_3d, f_valid_3d, has_any_p, has_any_f, bsz, p_act, f_act)

        elif self.variant == "unified":
            neg_inf = torch.tensor(-1.0e4, dtype=dtype, device=device)
            h_p = (h_p + self.type_emb_p) * p_valid_3d
            b_pp = self.pp_bias_proj(e_pp_h).reshape(bsz, p_act, p_act, nb, h).permute(0, 3, 4, 1, 2)
            b_pp = b_pp + self.pp_dist_neg_slope * d_pp.unsqueeze(1).unsqueeze(2)
            b_pp = b_pp + self.rel_bias[:, :, :, 0].unsqueeze(-1).unsqueeze(-1)

            if self.with_fleets:
                assert (
                    f_raw is not None
                    and h_f is not None
                    and f_valid is not None
                    and f_valid_3d is not None
                    and e_fp_h is not None
                    and d_fp is not None
                    and d_pf is not None
                    and fx is not None
                    and fy is not None
                    and self.fp_bias_proj is not None
                )
                f_act = f_raw.shape[1]
                h_f = (h_f + self.type_emb_f) * f_valid_3d
                fp_all = self.fp_bias_proj(e_fp_h).reshape(bsz, f_act, p_act, 2, nb, h)
                b_fp = fp_all[:, :, :, 0].permute(0, 3, 4, 1, 2) + self.fp_dist_neg_slope * d_fp.unsqueeze(1).unsqueeze(2)
                b_fp = b_fp + self.rel_bias[:, :, :, 2].unsqueeze(-1).unsqueeze(-1)
                b_pf = fp_all[:, :, :, 1].permute(0, 3, 4, 2, 1) + self.pf_dist_neg_slope * d_pf.unsqueeze(1).unsqueeze(2)
                b_pf = b_pf + self.rel_bias[:, :, :, 1].unsqueeze(-1).unsqueeze(-1)

                dx_ff = fx.unsqueeze(1) - fx.unsqueeze(2)
                dy_ff = fy.unsqueeze(1) - fy.unsqueeze(2)
                d_ff = torch.sqrt(dx_ff * dx_ff + dy_ff * dy_ff + 1.0e-8)
                b_ff = self.ff_dist_neg_slope * d_ff.unsqueeze(1).unsqueeze(2)
                b_ff = b_ff + self.rel_bias[:, :, :, 3].unsqueeze(-1).unsqueeze(-1)

                b_all = torch.cat([torch.cat([b_pp, b_pf], dim=-1), torch.cat([b_fp, b_ff], dim=-1)], dim=-2)
                valid_all = torch.cat([p_valid, f_valid], dim=1)
                b_all = torch.where(valid_all.unsqueeze(1).unsqueeze(2).unsqueeze(3), b_all, neg_inf)

                h_all = torch.cat([h_p, h_f], dim=1)
                valid_all_3d = valid_all.to(dtype).unsqueeze(-1)
                for i, layer in enumerate(self.unified_layers):
                    h_all = layer(h_all, b_all[:, i], valid_all_3d)
                h_p = h_all[:, :p_act, :]
                h_f = h_all[:, p_act:, :]
            else:
                b_all = torch.where(p_valid.unsqueeze(1).unsqueeze(2).unsqueeze(3), b_pp, neg_inf)
                for i, layer in enumerate(self.unified_layers):
                    h_p = layer(h_p, b_all[:, i], p_valid_3d)

        # Final norms
        h_p = self.final_norm_p(h_p) * p_valid_3d
        if self.with_fleets:
            assert h_f is not None and f_valid is not None and f_valid_f is not None and f_valid_3d is not None and self.final_norm_f is not None
            h_f = self.final_norm_f(h_f) * f_valid_3d

        # Global pooling & Value head
        hp_mean, hp_max = self._masked_mean_max(h_p, p_valid, p_valid_f)
        if self.with_fleets:
            assert h_f is not None and f_valid is not None and f_valid_f is not None
            hf_mean, hf_max = self._masked_mean_max(h_f, f_valid, f_valid_f)
        else:
            hf_mean = torch.zeros_like(hp_mean)
            hf_max = torch.zeros_like(hp_max)
        val_in = torch.cat([hp_mean, hp_max, hf_mean, hf_max], dim=-1)

        val_h = F.relu(self.val_norm(self.val_fc1(val_in)))
        val_raw = self.val_fc2(val_h)
        if self.use_categorical_value_head:
            cat_prob = torch.softmax(val_raw, dim=-1)
            v_own = (cat_prob * self.value_bin_centers).sum(dim=-1, keepdim=True)
        elif self.use_wdl_value_head:
            wdl_prob = torch.softmax(val_raw, dim=-1)
            v_own = (wdl_prob[:, 2] - wdl_prob[:, 0]).unsqueeze(-1)
        else:
            v_own = torch.tanh(val_raw)

        if self.margin_utility_weight > 0.0 and self.aux_prod_head is not None:
            aux_prod_logit = self.aux_prod_head(val_in)
            p_prod_12s = torch.sigmoid(aux_prod_logit[:, 2:3])
            u_margin = torch.tanh(2.0 * (2.0 * p_prod_12s - 1.0))
            v_own = (1.0 - self.margin_utility_weight) * v_own + self.margin_utility_weight * u_margin
        value = v_own * turn_sign

        # Multiselect compact outputs
        if self.enable_multiselect:
            assert (
                self.ms_glob_proj is not None
                and self.ms_glob_norm is not None
                and self.ms_pass_fc1 is not None
                and self.ms_pass_fc2 is not None
                and self.ms_tgt_p_fc is not None
                and self.ms_tgt_g_fc is not None
                and self.ms_tgt_out is not None
            )
            h_global = self.ms_glob_norm(self.ms_glob_proj(val_in))
            pass_logit = self.ms_pass_fc2(F.relu(self.ms_pass_fc1(h_global)))
            tgt_h = F.relu(self.ms_tgt_p_fc(h_p) + self.ms_tgt_g_fc(h_global).unsqueeze(1))
            tgt_act = self.ms_tgt_out(tgt_h).squeeze(-1)
            neg_inf = torch.tensor(-1.0e4, dtype=dtype, device=device)
            tgt_act = torch.where(p_valid, tgt_act, neg_inf)
            policy_logit_act = torch.cat([pass_logit, tgt_act], dim=-1)
            if self.with_fleets:
                assert h_f is not None
                return (policy_logit_act, value, h_global, h_p, h_f)
            return (policy_logit_act, value, h_global, h_p)

        # Non-multiselect outputs
        p_pol = F.relu(self.p_policy_norm(self.p_policy_proj(h_p))) * p_valid_3d
        p_pol_mean, p_pol_max = self._masked_mean_max(p_pol, p_valid, p_valid_f)
        if self.with_fleets:
            assert h_f is not None and f_valid is not None and f_valid_f is not None and f_valid_3d is not None
            f_pol = F.relu(self.f_policy_norm(self.f_policy_proj(h_f))) * f_valid_3d
            f_pol_mean, f_pol_max = self._masked_mean_max(f_pol, f_valid, f_valid_f)
        else:
            f_pol = None
            f_pol_mean = torch.zeros_like(p_pol_mean)
            f_pol_max = torch.zeros_like(p_pol_max)

        pass_in = torch.cat([p_pol_mean, p_pol_max, f_pol_mean, f_pol_max], dim=-1)
        pass_logit = self.pass_fc2(F.relu(self.pass_norm(self.pass_fc1(pass_in))))

        u_send = self.send_src_proj(p_pol)
        v_send = self.send_dst_proj(p_pol)
        send_act = (
            torch.matmul(u_send, v_send.transpose(-2, -1)) * self.pair_scale
            + self.send_src_bias(p_pol)
            + self.send_dst_bias(p_pol).transpose(-2, -1)
            + self.send_edge_out(e_pp_h).squeeze(-1)
        )
        p_own_mine = p_valid & (p_raw[:, :, 3] > 0.5)
        send_valid = p_own_mine.unsqueeze(2) & p_valid.unsqueeze(1) & (eye_p < 0.5)
        neg_inf = torch.tensor(-1.0e4, dtype=dtype, device=device)
        send_act = torch.where(send_valid, send_act, neg_inf)

        outs: List[torch.Tensor] = [pass_logit, send_act, value]
        if self.with_fleets and self.has_redirect:
            assert f_pol is not None and e_fp_h is not None and f_valid is not None and is_tgt is not None
            u_red = self.redir_src_proj(f_pol)
            v_red = self.redir_dst_proj(p_pol)
            redir_act = (
                torch.matmul(u_red, v_red.transpose(-2, -1)) * self.pair_scale
                + self.redir_src_bias(f_pol)
                + self.redir_dst_bias(p_pol).transpose(-2, -1)
                + self.redir_edge_out(e_fp_h).squeeze(-1)
            )
            redir_valid = f_valid.unsqueeze(2) & p_valid.unsqueeze(1) & (is_tgt <= 0.5)
            redir_act = torch.where(redir_valid, redir_act, neg_inf)
            outs.append(redir_act)
        if self.has_pct_head:
            outs.append(p_pol)
        return tuple(outs)

    def forward(self, *args: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.with_fleets:
            p_raw, f_raw, turn_sign = args
            return self._run_common(p_raw, f_raw, turn_sign)
        p_raw, turn_sign = args
        return self._run_common(p_raw, None, turn_sign)


def load_entity_network_from_pt(pt_path: Path) -> Tuple[GalconEntityTransformerNetwork, torch.jit.ScriptModule]:
    """Reconstruct an eager FP32 GalconEntityTransformerNetwork from a TorchScript .pt checkpoint."""
    jm = torch.jit.load(str(pt_path), map_location="cpu").eval()
    sd = jm.state_dict()
    if "planet_in.0.weight" not in sd or not hasattr(jm, "get_entity_dims"):
        raise ValueError(f"{pt_path} does not appear to be a GalconEntityTransformerNetwork TorchScript checkpoint.")

    game_name = str(jm.get_game_name())
    num_input_channels = int(jm.get_num_input_channels())
    input_channel_height = int(jm.get_input_channel_height())
    input_channel_width = int(jm.get_input_channel_width())
    num_hidden_channels = int(jm.get_num_hidden_channels())
    hidden_channel_height = int(jm.get_hidden_channel_height())
    hidden_channel_width = int(jm.get_hidden_channel_width())
    num_blocks = int(jm.get_num_blocks())
    action_size = int(jm.get_action_size())
    num_value_hidden_channels = int(jm.get_num_value_hidden_channels())
    discrete_value_size = int(jm.get_discrete_value_size())
    max_planets, max_fleets_per_side = [int(x) for x in jm.get_entity_dims()]
    num_send_pcts = int(jm.get_num_send_pcts()) if hasattr(jm, "get_num_send_pcts") else 1
    pair_action_size = int(jm.get_pair_action_size()) if hasattr(jm, "get_pair_action_size") else action_size
    enable_multiselect = bool(jm.is_multiselect()) if hasattr(jm, "is_multiselect") else ("ms_target_head.glob_proj.weight" in sd)

    if hasattr(jm, "variant"):
        variant = str(jm.variant).lower()
    elif "unified_trunk.type_emb_p" in sd:
        variant = "unified"
    elif "fast_trunk.pf_bias_proj.weight" in sd:
        variant = "modern" if "fast_trunk.layers.0.attn_p2p.q_norm.weight" in sd else "swiglu"
    elif "fast_trunk.pp_bias_proj.weight" in sd:
        variant = "fast"
    else:
        variant = "bipartite"

    policy_head_embed_dim = int(sd["send_src_proj.weight"].shape[0]) if "send_src_proj.weight" in sd else 64
    pct_head_hidden_dim = int(sd["pct_head.src_fc.weight"].shape[0]) if "pct_head.src_fc.weight" in sd else 64
    multiselect_hidden_dim = int(sd["ms_sel_head.own_fc.weight"].shape[0]) if "ms_sel_head.own_fc.weight" in sd else num_hidden_channels
    multiselect_mix_components = int(sd["ms_sel_head.out_fc.bias"].shape[0]) if "ms_sel_head.out_fc.bias" in sd else 1
    use_aux_heads = "aux_own_head.weight" in sd
    margin_utility_weight = float(jm.margin_utility_weight) if hasattr(jm, "margin_utility_weight") else 0.0

    val_out_dim = int(sd["val_fc2.weight"].shape[0])
    if hasattr(jm, "use_categorical_value_head") and bool(jm.use_categorical_value_head):
        num_value_bins = int(getattr(jm, "num_value_bins", val_out_dim))
        use_wdl_value_head = False
    elif hasattr(jm, "use_wdl_value_head") and bool(jm.use_wdl_value_head):
        num_value_bins = 1
        use_wdl_value_head = True
    elif val_out_dim == 3:
        num_value_bins = 1
        use_wdl_value_head = True
    elif val_out_dim >= 2:
        num_value_bins = val_out_dim
        use_wdl_value_head = False
    else:
        num_value_bins = 1
        use_wdl_value_head = False

    if hasattr(jm, "get_feature_version"):
        feature_version = int(jm.get_feature_version())
    elif hasattr(jm, "feature_version"):
        feature_version = int(jm.feature_version)
    else:
        feature_version = 0

    net = GalconEntityTransformerNetwork(
        game_name=game_name,
        num_input_channels=num_input_channels,
        input_channel_height=input_channel_height,
        input_channel_width=input_channel_width,
        num_hidden_channels=num_hidden_channels,
        hidden_channel_height=hidden_channel_height,
        hidden_channel_width=hidden_channel_width,
        num_blocks=num_blocks,
        action_size=action_size,
        num_value_hidden_channels=num_value_hidden_channels,
        discrete_value_size=discrete_value_size,
        max_planets=max_planets,
        max_fleets_per_side=max_fleets_per_side,
        policy_head_embed_dim=policy_head_embed_dim,
        num_send_pcts=num_send_pcts,
        pair_action_size=pair_action_size,
        pct_head_hidden_dim=pct_head_hidden_dim,
        variant=variant,
        use_aux_heads=use_aux_heads,
        enable_multiselect=enable_multiselect,
        multiselect_hidden_dim=multiselect_hidden_dim,
        multiselect_mix_components=multiselect_mix_components,
        use_wdl_value_head=use_wdl_value_head,
        num_value_bins=num_value_bins,
        margin_utility_weight=margin_utility_weight,
        feature_version=feature_version,
    ).float().eval()

    # Handle legacy checkpoints that may override obs_edge_scale or use_obs_edge
    if hasattr(jm, "use_obs_edge"):
        assert bool(net.use_obs_edge) == bool(jm.use_obs_edge)
    if hasattr(jm, "obs_edge_scale"):
        net.obs_edge_scale = float(jm.obs_edge_scale)

    sd_load = dict(sd)
    vbc = sd_load.pop("value_bin_centers", None)
    net.load_state_dict(sd_load, strict=True)
    if vbc is not None:
        with torch.no_grad():
            net.value_bin_centers.copy_(vbc.detach().float())
    net.eval()
    return net, jm


def _parse_cfg(cfg_path: Path) -> Dict[str, str]:
    cfg: Dict[str, str] = {}
    for raw in cfg_path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        cfg[k.strip()] = v.strip()
    return cfg


def _infer_num_blocks_from_sd(sd: Dict[str, torch.Tensor]) -> int:
    layer_ids = set()
    pat = re.compile(r"^(?:fast_trunk\.layers|unified_trunk\.layers|layers)\.(\d+)\.")
    for k in sd.keys():
        m = pat.match(k)
        if m:
            layer_ids.add(int(m.group(1)))
    if not layer_ids:
        raise ValueError("Could not infer num_blocks from state_dict layer keys.")
    return max(layer_ids) + 1


def load_entity_network_from_pkl(
    pkl_path: Path, cfg_path: Path, use_ema: bool = False
) -> GalconEntityTransformerNetwork:
    """Reconstruct an eager FP32 GalconEntityTransformerNetwork from a .pkl snapshot + .cfg."""
    cfg = _parse_cfg(cfg_path)
    snapshot = torch.load(str(pkl_path), map_location="cpu", weights_only=False)
    if use_ema:
        if not isinstance(snapshot, dict) or "ema_network" not in snapshot:
            raise ValueError(f"--use-ema requested but {pkl_path} has no 'ema_network' key.")
        sd = snapshot["ema_network"]
    else:
        sd = snapshot["network"] if isinstance(snapshot, dict) and "network" in snapshot else snapshot

    # Strip any stacked DataParallel / torch.compile prefixes in either order
    clean_sd: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        while True:
            if nk.startswith("module."):
                nk = nk[len("module."):]
            elif nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod."):]
            else:
                break
        clean_sd[nk] = v
    sd = clean_sd

    if "planet_in.0.weight" not in sd:
        raise ValueError(f"{pkl_path} does not appear to be a GalconEntityTransformerNetwork checkpoint.")

    def _bool(key: str, default: bool) -> bool:
        return cfg.get(key, str(default)).lower() in ("1", "true", "yes", "on")

    # Non-weight environment config parameters (matching minizero/config/configuration.cpp defaults)
    max_planets = int(cfg.get("env_galcon_max_planets", "64"))
    max_fleets_per_side = int(cfg.get("env_galcon_max_fleets_per_side", "50"))
    num_planets = int(cfg.get("env_galcon_num_planets", "20"))
    min_planets = int(cfg.get("env_galcon_min_planets", "0"))
    max_planets_gen = int(cfg.get("env_galcon_max_planets_gen", "0"))
    enable_redir = _bool("env_galcon_enable_fleet_redirection", False)
    fv = int(cfg.get("env_galcon_feature_version", "0"))

    # Infer architecture authoritatively from checkpoint weights
    ent_channels = int(sd["planet_in.0.weight"].shape[1]) + 3
    num_input_channels = ent_channels + 2
    num_hidden_channels = int(sd["final_norm_p.weight"].shape[0])
    num_value_hidden_channels = int(sd["val_fc1.weight"].shape[0])
    num_blocks = _infer_num_blocks_from_sd(sd)
    policy_head_embed_dim = int(sd["send_src_proj.weight"].shape[0]) if "send_src_proj.weight" in sd else int(cfg.get("nn_policy_head_embed_dim", "64"))
    pct_head_hidden_dim = int(sd["pct_head.src_fc.weight"].shape[0]) if "pct_head.src_fc.weight" in sd else int(cfg.get("nn_pct_head_hidden_dim", "64"))

    if "unified_trunk.type_emb_p" in sd:
        block_type = "entity_transformer_unified"
    elif "fast_trunk.pf_bias_proj.weight" in sd:
        block_type = "entity_transformer_modern" if "fast_trunk.layers.0.attn_p2p.q_norm.weight" in sd else "entity_transformer_swiglu"
    elif "fast_trunk.pp_bias_proj.weight" in sd:
        block_type = "entity_transformer_fast"
    else:
        block_type = "entity_transformer"

    enable_multiselect = "ms_target_head.glob_proj.weight" in sd
    multiselect_hidden_dim = int(sd["ms_sel_head.own_fc.weight"].shape[0]) if "ms_sel_head.own_fc.weight" in sd else num_hidden_channels
    multiselect_mix_components = int(sd["ms_sel_head.out_fc.bias"].shape[0]) if "ms_sel_head.out_fc.bias" in sd else 1
    if enable_multiselect and "ms_pct_head.out_fc.bias" in sd:
        num_send_pcts = int(sd["ms_pct_head.out_fc.bias"].shape[0])
    elif (not enable_multiselect) and "pct_head.out_fc.bias" in sd:
        num_send_pcts = int(sd["pct_head.out_fc.bias"].shape[0])
    else:
        num_send_pcts = int(cfg.get("env_galcon_num_send_pcts", "1"))

    val_out_dim = int(sd["val_fc2.weight"].shape[0])
    if val_out_dim == 1:
        num_value_bins = 1
        use_wdl_value_head = False
    elif val_out_dim == 3 and (_bool("nn_use_wdl_value_head", False) or int(cfg.get("nn_num_value_bins", "1")) < 2):
        num_value_bins = 1
        use_wdl_value_head = True
    else:
        num_value_bins = val_out_dim
        use_wdl_value_head = False

    use_aux_heads = "aux_own_head.weight" in sd
    margin_utility_weight = float(cfg.get("nn_margin_utility_weight", "0.0")) if "aux_prod_head.weight" in sd else 0.0

    input_h = max_planets + 2 * max_fleets_per_side
    pair_action_size = (
        1 + max_planets
        if enable_multiselect
        else (1 + max_planets * max_planets + (max_fleets_per_side * max_planets if enable_redir else 0))
    )
    action_size = pair_action_size if enable_multiselect else (1 + (pair_action_size - 1) * num_send_pcts)

    # Match GalconEnv::name() exactly (minizero/environment/galcon/galcon.h)
    ms_suffix = "_ms" if enable_multiselect else ""
    if min_planets > 0 and max_planets_gen > min_planets:
        game_name = f"galcon_entity_{min_planets}to{max_planets_gen}p_p{max_planets}_f{max_fleets_per_side}{ms_suffix}"
    else:
        game_name = f"galcon_entity_{num_planets}p_p{max_planets}_f{max_fleets_per_side}{ms_suffix}"

    net = create_network(
        game_name=game_name,
        num_input_channels=num_input_channels,
        input_channel_height=input_h,
        input_channel_width=1,
        num_hidden_channels=num_hidden_channels,
        hidden_channel_height=max_planets,
        hidden_channel_width=1,
        num_blocks=num_blocks,
        action_size=action_size,
        num_value_hidden_channels=num_value_hidden_channels,
        discrete_value_size=1,
        network_type_name=cfg.get("nn_type_name", "alphazero"),
        norm_type=cfg.get("nn_norm_type", "LN"),
        policy_head_type=cfg.get("nn_policy_head_type", "factored_spatial"),
        policy_head_embed_dim=policy_head_embed_dim,
        block_type=block_type,
        num_send_pcts=num_send_pcts,
        pair_action_size=pair_action_size,
        pct_head_hidden_dim=pct_head_hidden_dim,
        max_planets=max_planets,
        max_fleets_per_side=max_fleets_per_side,
        use_aux_heads=use_aux_heads,
        enable_multiselect=enable_multiselect,
        multiselect_hidden_dim=multiselect_hidden_dim,
        multiselect_mix_components=multiselect_mix_components,
        use_wdl_value_head=use_wdl_value_head,
        num_value_bins=num_value_bins,
        margin_utility_weight=margin_utility_weight,
        feature_version=fv,
    )
    if not isinstance(net, GalconEntityTransformerNetwork):
        raise ValueError(f"Expected GalconEntityTransformerNetwork, got {type(net)}")
    sd_load = dict(sd)
    vbc = sd_load.pop("value_bin_centers", None)
    net.load_state_dict(sd_load, strict=True)
    if vbc is not None:
        with torch.no_grad():
            net.value_bin_centers.copy_(vbc.detach().float())
    net.float().eval()
    return net


_ONNX_EXPORT_PATCH_LOCK = threading.Lock()


@contextlib.contextmanager
def _no_onnx_pkg_workaround():
    """Allow PyTorch's built-in C++ ONNX protobuf exporter to run without the Python `onnx` package.

    PyTorch 2.x's legacy exporter calls `_add_onnxscript_fn` solely to scan for custom
    onnxscript functions (which we never emit — all exported ops are standard opset-17).
    If `onnx` IS installed, we leave PyTorch completely untouched.
    """
    if importlib.util.find_spec("onnx") is not None:
        yield
        return

    opu = None
    for mod_name in (
        "torch.onnx._internal.torchscript_exporter.onnx_proto_utils",
        "torch.onnx._internal.onnx_proto_utils",
    ):
        try:
            cand = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(cand, "_add_onnxscript_fn"):
            opu = cand
            break

    if opu is None:
        raise ImportError(
            "Python package 'onnx' is required for ONNX export on this PyTorch version "
            "(could not locate internal onnx_proto_utils._add_onnxscript_fn)."
        )

    def _passthrough(model_bytes: bytes, custom_opsets: Any) -> bytes:
        if custom_opsets:
            raise RuntimeError(
                f"Export produced custom_opsets={custom_opsets}, which requires the Python `onnx` package."
            )
        return model_bytes

    with _ONNX_EXPORT_PATCH_LOCK:
        orig = opu._add_onnxscript_fn
        opu._add_onnxscript_fn = _passthrough
        try:
            yield
        finally:
            opu._add_onnxscript_fn = orig


def _make_synthetic_state(
    net: GalconEntityTransformerNetwork,
    bsz: int,
    p_act: int,
    f_own_act: int,
    f_ene_act: int,
    seed: int = 0,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    c_in = net.num_input_channels
    h_in = net.input_channel_height
    p_max = net.max_planets
    f_side = net.max_fleets_per_side
    state = torch.zeros((bsz, c_in, h_in, 1), dtype=torch.float32)

    # Planets
    state[:, 0, :p_act, 0] = 1.0
    state[:, 1, :p_act, 0] = torch.empty((bsz, p_act)).uniform_(-1.0, 1.0, generator=g)
    state[:, 2, :p_act, 0] = torch.empty((bsz, p_act)).uniform_(-1.0, 1.0, generator=g)
    state[:, 3:net.ent_channels, :p_act, 0] = torch.randn((bsz, net.ent_channels - 3, p_act), generator=g) * 0.3
    state[:, 3, : max(1, p_act // 4), 0] = 1.0  # owned by current player
    state[:, 8, :p_act, 0] = torch.empty((bsz, p_act)).uniform_(0.05, 0.25, generator=g)  # radius

    # Own & enemy fleets
    for base_off, count in ((p_max, f_own_act), (p_max + f_side, f_ene_act)):
        if count <= 0:
            continue
        state[:, 0, base_off : base_off + count, 0] = 1.0
        state[:, 1, base_off : base_off + count, 0] = torch.empty((bsz, count)).uniform_(-1.0, 1.0, generator=g)
        state[:, 2, base_off : base_off + count, 0] = torch.empty((bsz, count)).uniform_(-1.0, 1.0, generator=g)
        state[:, 3:10, base_off : base_off + count, 0] = torch.randn((bsz, 7, count), generator=g) * 0.3
        state[:, 8, base_off : base_off + count, 0] = torch.empty((bsz, count)).uniform_(0.02, 0.12, generator=g)
        ang = torch.empty((bsz, count)).uniform_(0.0, 2.0 * math.pi, generator=g)
        state[:, 10, base_off : base_off + count, 0] = torch.cos(ang)
        state[:, 11, base_off : base_off + count, 0] = torch.sin(ang)
        state[:, 12, base_off : base_off + count, 0] = torch.randn((bsz, count), generator=g) * 0.3
        state[:, 13, base_off : base_off + count, 0] = torch.randint(0, p_act, (bsz, count), generator=g).float()
        state[:, 14:20, base_off : base_off + count, 0] = torch.randn((bsz, 6, count), generator=g) * 0.3

    # Alternate P1 / P2 turn planes across batch
    for b in range(bsz):
        if b % 2 == 0:
            state[b, -2, :, 0] = 1.0
        else:
            state[b, -1, :, 0] = 1.0
    return state


def _slice_wrapper_inputs(
    net: GalconEntityTransformerNetwork,
    state: torch.Tensor,
    p_act: int,
    f_own_act: int,
    f_ene_act: int,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    p_max = net.max_planets
    f_side = net.max_fleets_per_side
    turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
    ent = state[:, : net.ent_channels, :, 0].transpose(1, 2)
    p_raw = ent[:, :p_act, :].contiguous()
    if f_own_act + f_ene_act == 0:
        return p_raw, None, turn_sign.contiguous()
    parts = []
    if f_own_act > 0:
        parts.append(ent[:, p_max : p_max + f_own_act, :FLEET_INPUT_CHANNELS])
    if f_ene_act > 0:
        parts.append(ent[:, p_max + f_side : p_max + f_side + f_ene_act, :FLEET_INPUT_CHANNELS])
    f_raw = torch.cat(parts, dim=1).contiguous()
    return p_raw, f_raw, turn_sign.contiguous()


def _verify_wrapper_parity(
    net: GalconEntityTransformerNetwork,
    wrap_fleet: EntityTransformerOnnxExport,
    wrap_nofleet: EntityTransformerOnnxExport,
    ref_module: nn.Module,
    atol: float = 1e-5,
) -> Dict[str, float]:
    """Verify ONNX export wrappers match reference (eager or TorchScript) across 0f and active-fleet cases."""
    max_diffs: Dict[str, float] = {}
    p_max = max(1, int(net.max_planets))
    f_side = max(0, int(net.max_fleets_per_side))
    raw_cases = [
        (2, min(20, p_max), 0, 0),
        (2, min(20, p_max), min(6, f_side), min(6, f_side)),
        (2, min(20, p_max), min(16, f_side), min(16, f_side)),
        (2, min(20, p_max), 0, min(5, f_side)),
        (3, min(12, p_max), min(4, f_side), 0),
    ]
    cases: List[Tuple[str, int, int, int, int]] = []
    seen = set()
    for bsz, p_act, f_own, f_ene in raw_cases:
        key = (bsz, p_act, f_own, f_ene)
        if key in seen:
            continue
        seen.add(key)
        if f_own == 0 and f_ene > 0:
            cname = f"{p_act}p+0own_{f_ene}ene"
        else:
            cname = f"{p_act}p+{f_own + f_ene}f"
        cases.append((cname, bsz, p_act, f_own, f_ene))
    with torch.no_grad():
        for name, bsz, p_act, f_own, f_ene in cases:
            state = _make_synthetic_state(net, bsz, p_act, f_own, f_ene, seed=hash(name) & 0xFFFF)
            ref = ref_module.forward_with_counts(state, p_act, f_own, f_ene)
            p_raw, f_raw, turn_sign = _slice_wrapper_inputs(net, state, p_act, f_own, f_ene)
            if f_raw is None:
                outs = wrap_nofleet(p_raw, turn_sign)
            else:
                outs = wrap_fleet(p_raw, f_raw, turn_sign)

            case_max = 0.0
            if net.enable_multiselect:
                policy_logit_act, value, h_global, h_p = outs[0], outs[1], outs[2], outs[3]
                case_max = max(case_max, float((policy_logit_act - ref["policy_logit"][:, : 1 + p_act]).abs().max()))
                case_max = max(case_max, float((value - ref["value"]).abs().max()))
                ms_ref = ref["ms_feat"]
                d = net.num_hidden_channels
                case_max = max(case_max, float((h_global - ms_ref[:, 0, :d]).abs().max()))
                case_max = max(case_max, float((h_p - ms_ref[:, 1 : 1 + p_act, :d]).abs().max()))
                if f_raw is not None and f_own > 0:
                    h_f = outs[4]
                    p_max = net.max_planets
                    case_max = max(case_max, float((h_f[:, :f_own, :] - ms_ref[:, 1 + p_max : 1 + p_max + f_own, :d]).abs().max()))
            else:
                pass_logit, send_act, value = outs[0], outs[1], outs[2]
                case_max = max(case_max, float((value - ref["value"]).abs().max()))
                case_max = max(case_max, float((pass_logit - ref["policy_logit"][:, :1]).abs().max()))
                p_max = net.max_planets
                send_ref = ref["policy_logit"][:, 1 : 1 + p_max * p_max].reshape(bsz, p_max, p_max)[:, :p_act, :p_act]
                case_max = max(case_max, float((send_act - send_ref).abs().max()))
                idx_out = 3
                if f_raw is not None and net.has_redirect:
                    redir_act = outs[idx_out]
                    idx_out += 1
                    if f_own > 0:
                        f_side = net.max_fleets_per_side
                        redir_ref = ref["policy_logit"][:, 1 + p_max * p_max :].reshape(bsz, f_side, p_max)[:, :f_own, :p_act]
                        case_max = max(case_max, float((redir_act[:, :f_own, :] - redir_ref).abs().max()))
                if net.has_pct_head:
                    p_pol = outs[idx_out]
                    pct_ref = ref["pct_feat"][:, : net.policy_ch, :p_act, 0].transpose(1, 2)
                    case_max = max(case_max, float((p_pol - pct_ref).abs().max()))

            max_diffs[name] = case_max
            if case_max > atol:
                raise RuntimeError(f"Wrapper parity check FAILED on {name}: max_abs_diff={case_max:.3e} > {atol:.1e}")
    return max_diffs


def _nofleet_path_for(onnx_path: Path) -> Path:
    if onnx_path.suffix == ".onnx":
        return onnx_path.with_suffix(".nofleet.onnx")
    return Path(f"{onnx_path}.nofleet.onnx")


def export_entity_network_to_onnx(
    net: GalconEntityTransformerNetwork,
    onnx_path: Path,
    opset_version: int = 17,
    ref_module: Optional[nn.Module] = None,
    verify: bool = True,
) -> Tuple[Path, Path, Dict[str, float]]:
    """Export eager GalconEntityTransformerNetwork to <stem>.onnx and <stem>.nofleet.onnx."""
    net = net.cpu().float().eval()
    wrap_fleet = EntityTransformerOnnxExport(net, with_fleets=True).cpu().float().eval()
    wrap_nofleet = EntityTransformerOnnxExport(net, with_fleets=False).cpu().float().eval()

    max_diffs: Dict[str, float] = {}
    if verify:
        max_diffs = _verify_wrapper_parity(net, wrap_fleet, wrap_nofleet, ref_module or net)

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    nofleet_path = _nofleet_path_for(onnx_path)

    # Use distinct dummy dimensions clamped to (max_planets, max_fleets_per_side) so no two dynamic axes alias.
    dummy_p = min(13, max(1, int(net.max_planets)))
    dummy_f_own = min(4, max(0, int(net.max_fleets_per_side)))
    dummy_f_ene = min(3, max(0, int(net.max_fleets_per_side)))
    dummy_f = dummy_f_own + dummy_f_ene
    if dummy_f == 0:
        raise ValueError("Cannot export fleet ONNX graph when max_fleets_per_side == 0.")
    dummy_bsz = next(b for b in (2, 3, 5, 7) if b != dummy_p and b != dummy_f)
    dummy_state = _make_synthetic_state(net, bsz=dummy_bsz, p_act=dummy_p, f_own_act=dummy_f_own, f_ene_act=dummy_f_ene, seed=1337)
    p_raw, f_raw, turn_sign = _slice_wrapper_inputs(net, dummy_state, dummy_p, dummy_f_own, dummy_f_ene)
    assert f_raw is not None

    if net.enable_multiselect:
        fleet_out_names = ["policy_logit_act", "value", "h_global", "h_p", "h_f"]
        fleet_dyn_out = {
            "policy_logit_act": {0: "B", 1: "P_plus_1"},
            "value": {0: "B"},
            "h_global": {0: "B"},
            "h_p": {0: "B", 1: "P"},
            "h_f": {0: "B", 1: "F"},
        }
        nofleet_out_names = ["policy_logit_act", "value", "h_global", "h_p"]
        nofleet_dyn_out = {
            "policy_logit_act": {0: "B", 1: "P_plus_1"},
            "value": {0: "B"},
            "h_global": {0: "B"},
            "h_p": {0: "B", 1: "P"},
        }
    else:
        fleet_out_names = ["pass_logit", "send_act", "value"]
        fleet_dyn_out = {
            "pass_logit": {0: "B"},
            "send_act": {0: "B", 1: "P", 2: "P"},
            "value": {0: "B"},
        }
        nofleet_out_names = ["pass_logit", "send_act", "value"]
        nofleet_dyn_out = dict(fleet_dyn_out)
        if net.has_redirect:
            fleet_out_names.append("redir_act")
            fleet_dyn_out["redir_act"] = {0: "B", 1: "F", 2: "P"}
        if net.has_pct_head:
            fleet_out_names.append("p_pol")
            fleet_dyn_out["p_pol"] = {0: "B", 1: "P"}
            nofleet_out_names.append("p_pol")
            nofleet_dyn_out["p_pol"] = {0: "B", 1: "P"}

    fleet_dyn = {
        "p_raw": {0: "B", 1: "P"},
        "f_raw": {0: "B", 1: "F"},
        "turn_sign": {0: "B"},
        **fleet_dyn_out,
    }
    nofleet_dyn = {
        "p_raw": {0: "B", 1: "P"},
        "turn_sign": {0: "B"},
        **nofleet_dyn_out,
    }

    tmp_fleet = onnx_path.with_name(f"{onnx_path.name}.tmp.{os.getpid()}")
    tmp_nofleet = nofleet_path.with_name(f"{nofleet_path.name}.tmp.{os.getpid()}")
    try:
        with _no_onnx_pkg_workaround(), warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            warnings.filterwarnings("ignore", category=torch.jit.TracerWarning)
            torch.onnx.export(
                wrap_fleet,
                (p_raw, f_raw, turn_sign),
                str(tmp_fleet),
                dynamo=False,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["p_raw", "f_raw", "turn_sign"],
                output_names=fleet_out_names,
                dynamic_axes=fleet_dyn,
            )
            torch.onnx.export(
                wrap_nofleet,
                (p_raw, turn_sign),
                str(tmp_nofleet),
                dynamo=False,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=["p_raw", "turn_sign"],
                output_names=nofleet_out_names,
                dynamic_axes=nofleet_dyn,
            )
        os.replace(tmp_fleet, onnx_path)
        os.replace(tmp_nofleet, nofleet_path)
    finally:
        for p in (tmp_fleet, tmp_nofleet):
            if p.exists():
                p.unlink(missing_ok=True)

    return onnx_path, nofleet_path, max_diffs


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MiniZero Entity Transformer (.pt or .pkl+.cfg) to ONNX.")
    parser.add_argument("--model", required=True, help="Path to input .pt TorchScript or .pkl training snapshot.")
    parser.add_argument("--cfg", default="", help="Path to MiniZero .cfg (required when --model is .pkl).")
    parser.add_argument("--output", default="", help="Output .onnx path (default: sibling <stem>.onnx next to --model).")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17).")
    parser.add_argument("--use-ema", action="store_true", help="Load ema_network from .pkl checkpoint.")
    parser.add_argument("--also-save-pt", action="store_true", help="Also write TorchScript <stem>.pt alongside .onnx.")
    parser.add_argument("--no-verify", action="store_true", help="Skip PyTorch wrapper parity verification.")
    args = parser.parse_args()

    torch.set_num_threads(1)
    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    out_path = Path(args.output).resolve() if args.output else model_path.with_suffix(".onnx")
    ref_mod: Optional[nn.Module] = None

    if model_path.suffix == ".pt":
        net, jm = load_entity_network_from_pt(model_path)
        ref_mod = jm
    elif model_path.suffix == ".pkl":
        if not args.cfg:
            raise ValueError("--cfg is required when exporting from a .pkl checkpoint.")
        net = load_entity_network_from_pkl(model_path, Path(args.cfg).resolve(), use_ema=args.use_ema)
    else:
        raise ValueError(f"Unsupported model extension: {model_path.suffix} (expected .pt or .pkl)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.also_save_pt:
        pt_out = out_path.with_suffix(".pt")
        pt_tmp = pt_out.with_name(f"{pt_out.name}.tmp.{os.getpid()}")
        try:
            torch.jit.script(net).save(str(pt_tmp))
            os.replace(pt_tmp, pt_out)
        finally:
            if pt_tmp.exists():
                pt_tmp.unlink(missing_ok=True)
        print(f"Saved TorchScript: {pt_out} ({pt_out.stat().st_size / 1e6:.2f} MB)")

    onnx_out, nofleet_out, diffs = export_entity_network_to_onnx(
        net,
        out_path,
        opset_version=args.opset,
        ref_module=ref_mod,
        verify=(not args.no_verify),
    )
    print(
        f"Exported {net.variant} {net.num_blocks}L x {net.num_hidden_channels}d "
        f"(multiselect={net.enable_multiselect}, mix={net.multiselect_mix_components}, "
        f"val_bins={net.num_value_bins}, margin_w={net.margin_utility_weight:.3g}):"
    )
    print(f"  fleet:   {onnx_out} ({onnx_out.stat().st_size / 1e6:.2f} MB)")
    print(f"  nofleet: {nofleet_out} ({nofleet_out.stat().st_size / 1e6:.2f} MB)")
    if diffs:
        summary = ", ".join(f"{k}={v:.2e}" for k, v in diffs.items())
        print(f"  PyTorch wrapper max_abs_diff vs ref: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
