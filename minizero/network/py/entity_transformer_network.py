import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_alibi_slopes(num_heads: int, alibi_slopes: Tuple[float, ...] = (2.0, 0.5, -1.0, -4.0)) -> torch.Tensor:
    slopes = list(alibi_slopes)
    while len(slopes) < num_heads:
        slopes.append(-4.0)
    return torch.tensor(slopes[:num_heads], dtype=torch.float32)


class EdgeBiasedAttention(nn.Module):
    """Fused SDPA multi-head self/cross-attention with ALiBi distance-decay init
    and learned pairwise geometric bias from pre-encoded edge embeddings.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        edge_hidden: int = 32,
        is_self: bool = False,
        alibi_slopes: Tuple[float, ...] = (2.0, 0.5, -1.0, -4.0),
    ):
        super(EdgeBiasedAttention, self).__init__()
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

        self.edge_bias = nn.Linear(edge_hidden, num_heads, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        # Learnable per-head ALiBi distance-decay slopes initialized from local -> global
        init_slopes = _make_alibi_slopes(num_heads, alibi_slopes).view(1, num_heads, 1, 1)
        self.dist_slope = nn.Parameter(init_slopes)

        nn.init.zeros_(self.edge_bias.weight)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        e_hid: torch.Tensor,
        edge_dist: torch.Tensor,
        key_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz = q_in.shape[0]
        nq = q_in.shape[1]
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

        bias = self.edge_bias(e_hid).permute(0, 3, 1, 2) - F.softplus(self.dist_slope) * edge_dist.unsqueeze(1)
        kv_mask = key_valid.unsqueeze(1).unsqueeze(2)
        bias = bias.masked_fill(~kv_mask, -1.0e4).to(q.dtype)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        has_any = key_valid.any(dim=1).to(ctx.dtype).view(bsz, 1, 1, 1)
        ctx = (ctx * has_any).transpose(1, 2).reshape(bsz, nq, self.d_model)
        return self.out_proj(ctx)


class PrecomputedBiasAttention(nn.Module):
    """Fused SDPA attention consuming precomputed per-layer edge biases."""

    def __init__(self, d_model: int, num_heads: int, is_self: bool = False):
        super(PrecomputedBiasAttention, self).__init__()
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
        bsz = q_in.shape[0]
        nq = q_in.shape[1]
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

        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype))
        ctx = (ctx * has_any.to(ctx.dtype)).transpose(1, 2).reshape(bsz, nq, self.d_model)
        return self.out_proj(ctx)


class PreLNFFN(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int):
        super(PreLNFFN, self).__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(self.norm(x))))


class BipartiteEntityLayer(nn.Module):
    """One Bipartite Galcon Transformer layer:
      1. Fleets -> Planets cross-attention (P x F)
      2. Planets <-> Planets self-attention (P x P)
      3. Planet FFN
      4. Planets -> Fleets cross-attention (F x P)
      5. Fleet FFN
    """

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int, edge_hidden: int = 32):
        super(BipartiteEntityLayer, self).__init__()
        self.norm_p_f2p = nn.LayerNorm(d_model)
        self.norm_f_f2p = nn.LayerNorm(d_model)
        self.attn_f2p = EdgeBiasedAttention(d_model, num_heads, edge_hidden=edge_hidden, is_self=False)

        self.norm_p_self = nn.LayerNorm(d_model)
        self.attn_p2p = EdgeBiasedAttention(d_model, num_heads, edge_hidden=edge_hidden, is_self=True)
        self.ffn_p = PreLNFFN(d_model, ffn_dim)

        self.norm_f_p2f = nn.LayerNorm(d_model)
        self.norm_p_p2f = nn.LayerNorm(d_model)
        self.attn_p2f = EdgeBiasedAttention(d_model, num_heads, edge_hidden=edge_hidden, is_self=False)
        self.ffn_f = PreLNFFN(d_model, ffn_dim)

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        e_pp_h: torch.Tensor,
        d_pp: torch.Tensor,
        e_fp_h: torch.Tensor,
        e_pf_h: torch.Tensor,
        d_fp: torch.Tensor,
        d_pf: torch.Tensor,
        p_valid: torch.Tensor,
        f_valid: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
        if has_fleets:
            h_p = h_p + self.attn_f2p(self.norm_p_f2p(h_p), self.norm_f_f2p(h_f), e_pf_h, d_pf, f_valid)
            h_p = h_p * p_valid_f

        p_norm = self.norm_p_self(h_p)
        h_p = h_p + self.attn_p2p(p_norm, p_norm, e_pp_h, d_pp, p_valid)
        h_p = (h_p + self.ffn_p(h_p)) * p_valid_f

        if has_fleets:
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            h_f = h_f + self.attn_p2f(self.norm_f_p2f(h_f), self.norm_p_p2f(h_p), e_fp_h, d_fp, p_valid)
            h_f = (h_f + self.ffn_f(h_f)) * f_valid_f

        return h_p, h_f


class FastBipartiteEntityLayer(nn.Module):
    """Mathematically identical to BipartiteEntityLayer, consuming precomputed edge biases."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int):
        super(FastBipartiteEntityLayer, self).__init__()
        self.norm_p_f2p = nn.LayerNorm(d_model)
        self.norm_f_f2p = nn.LayerNorm(d_model)
        self.attn_f2p = PrecomputedBiasAttention(d_model, num_heads, is_self=False)

        self.norm_p_self = nn.LayerNorm(d_model)
        self.attn_p2p = PrecomputedBiasAttention(d_model, num_heads, is_self=True)
        self.ffn_p = PreLNFFN(d_model, ffn_dim)

        self.norm_f_p2f = nn.LayerNorm(d_model)
        self.norm_p_p2f = nn.LayerNorm(d_model)
        self.attn_p2f = PrecomputedBiasAttention(d_model, num_heads, is_self=False)
        self.ffn_f = PreLNFFN(d_model, ffn_dim)

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        b_pp: torch.Tensor,
        b_pf: torch.Tensor,
        b_fp: torch.Tensor,
        p_valid_f: torch.Tensor,
        f_valid_f: torch.Tensor,
        has_any_p: torch.Tensor,
        has_any_f: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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


class FastBipartiteTrunk(nn.Module):
    """Precomputes all L x H edge attention biases in two batched matmuls before running layers."""

    def __init__(self, num_blocks: int, d_model: int, num_heads: int, ffn_dim: int, edge_hidden: int = 32):
        super(FastBipartiteTrunk, self).__init__()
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

        self.layers = nn.ModuleList([
            FastBipartiteEntityLayer(d_model, self.num_heads, ffn_dim)
            for _ in range(self.num_blocks)
        ])

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        e_pp_h: torch.Tensor,
        d_pp: torch.Tensor,
        e_fp_h: torch.Tensor,
        d_fp: torch.Tensor,
        d_pf: torch.Tensor,
        p_valid: torch.Tensor,
        f_valid: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = h_p.shape[0]
        p_act = h_p.shape[1]
        l = self.num_blocks
        h = self.num_heads

        p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
        has_any_p = p_valid.any(dim=1).to(h_p.dtype).view(bsz, 1, 1, 1)

        b_pp = self.pp_bias_proj(e_pp_h).view(bsz, p_act, p_act, l, h).permute(0, 3, 4, 1, 2)
        b_pp = b_pp - F.softplus(self.pp_dist_slope) * d_pp.unsqueeze(1).unsqueeze(2)
        b_pp = b_pp.masked_fill(~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4).to(h_p.dtype)

        if has_fleets:
            f_act = h_f.shape[1]
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            has_any_f = f_valid.any(dim=1).to(h_f.dtype).view(bsz, 1, 1, 1)

            fp_all = self.fp_bias_proj(e_fp_h).view(bsz, f_act, p_act, 2, l, h)
            b_fp = fp_all[:, :, :, 0].permute(0, 3, 4, 1, 2) - F.softplus(self.fp_dist_slope) * d_fp.unsqueeze(1).unsqueeze(2)
            b_fp = b_fp.masked_fill(~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4).to(h_p.dtype)

            b_pf = fp_all[:, :, :, 1].permute(0, 3, 4, 2, 1) - F.softplus(self.pf_dist_slope) * d_pf.unsqueeze(1).unsqueeze(2)
            b_pf = b_pf.masked_fill(~f_valid.view(bsz, 1, 1, 1, f_act), -1.0e4).to(h_p.dtype)
        else:
            f_valid_f = torch.zeros((bsz, 1, 1), device=h_p.device, dtype=h_p.dtype)
            has_any_f = torch.zeros((bsz, 1, 1, 1), device=h_p.device, dtype=h_p.dtype)
            b_fp = torch.zeros((bsz, l, h, 1, p_act), device=h_p.device, dtype=h_p.dtype)
            b_pf = torch.zeros((bsz, l, h, p_act, 1), device=h_p.device, dtype=h_p.dtype)

        for idx, layer in enumerate(self.layers):
            h_p, h_f = layer(
                h_p, h_f,
                b_pp[:, idx], b_pf[:, idx], b_fp[:, idx],
                p_valid_f, f_valid_f, has_any_p, has_any_f, has_fleets,
            )
        return h_p, h_f


class UnifiedEntityLayer(nn.Module):
    """Single unified [planets, fleets] Pre-LN self-attention + FFN block (2 LayerNorms total)."""

    def __init__(self, d_model: int, num_heads: int, ffn_dim: int):
        super(UnifiedEntityLayer, self).__init__()
        assert d_model % num_heads == 0
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads

        self.norm_attn = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ffn = PreLNFFN(d_model, ffn_dim)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, h: torch.Tensor, attn_bias: torch.Tensor, valid_f: torch.Tensor) -> torch.Tensor:
        bsz = h.shape[0]
        n = h.shape[1]
        h_n = self.norm_attn(h)
        qkv = self.qkv(h_n).reshape(bsz, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        ctx = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_bias.to(qkv.dtype))
        ctx = ctx.transpose(1, 2).reshape(bsz, n, self.d_model)
        h = h + self.out_proj(ctx)
        h = (h + self.ffn(h)) * valid_f
        return h


class UnifiedEntityTrunk(nn.Module):
    """Unified [planets, fleets] Transformer trunk with precomputed pairwise edge + ALiBi biases."""

    def __init__(self, num_blocks: int, d_model: int, num_heads: int, ffn_dim: int, edge_hidden: int = 32):
        super(UnifiedEntityTrunk, self).__init__()
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        lh = self.num_blocks * self.num_heads

        self.type_emb_p = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.type_emb_f = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.pp_bias_proj = nn.Linear(edge_hidden, lh, bias=False)
        self.fp_bias_proj = nn.Linear(edge_hidden, 2 * lh, bias=False)
        nn.init.zeros_(self.pp_bias_proj.weight)
        nn.init.zeros_(self.fp_bias_proj.weight)

        base_slopes = _make_alibi_slopes(self.num_heads).view(1, 1, self.num_heads, 1, 1)
        self.pp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.fp_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.pf_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())
        self.ff_dist_slope = nn.Parameter(base_slopes.repeat(1, self.num_blocks, 1, 1, 1).clone())

        # Learned per-layer, per-head relation bias: [P->P, P->F, F->P, F->F]
        self.rel_bias = nn.Parameter(torch.zeros(1, self.num_blocks, self.num_heads, 4))

        self.layers = nn.ModuleList([
            UnifiedEntityLayer(d_model, self.num_heads, ffn_dim)
            for _ in range(self.num_blocks)
        ])

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        e_pp_h: torch.Tensor,
        d_pp: torch.Tensor,
        e_fp_h: torch.Tensor,
        d_fp: torch.Tensor,
        d_pf: torch.Tensor,
        fx: torch.Tensor,
        fy: torch.Tensor,
        p_valid: torch.Tensor,
        f_valid: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = h_p.shape[0]
        p_act = h_p.shape[1]
        l = self.num_blocks
        h = self.num_heads

        p_valid_f = p_valid.to(h_p.dtype).unsqueeze(-1)
        h_p = (h_p + self.type_emb_p.to(h_p.dtype)) * p_valid_f

        b_pp = self.pp_bias_proj(e_pp_h).view(bsz, p_act, p_act, l, h).permute(0, 3, 4, 1, 2)
        b_pp = b_pp - F.softplus(self.pp_dist_slope) * d_pp.unsqueeze(1).unsqueeze(2)
        b_pp = b_pp + self.rel_bias[:, :, :, 0].unsqueeze(-1).unsqueeze(-1)

        if has_fleets:
            f_act = h_f.shape[1]
            f_valid_f = f_valid.to(h_f.dtype).unsqueeze(-1)
            h_f = (h_f + self.type_emb_f.to(h_f.dtype)) * f_valid_f

            fp_all = self.fp_bias_proj(e_fp_h).view(bsz, f_act, p_act, 2, l, h)
            b_fp = fp_all[:, :, :, 0].permute(0, 3, 4, 1, 2) - F.softplus(self.fp_dist_slope) * d_fp.unsqueeze(1).unsqueeze(2)
            b_fp = b_fp + self.rel_bias[:, :, :, 2].unsqueeze(-1).unsqueeze(-1)

            b_pf = fp_all[:, :, :, 1].permute(0, 3, 4, 2, 1) - F.softplus(self.pf_dist_slope) * d_pf.unsqueeze(1).unsqueeze(2)
            b_pf = b_pf + self.rel_bias[:, :, :, 1].unsqueeze(-1).unsqueeze(-1)

            dx_ff = fx.unsqueeze(1) - fx.unsqueeze(2)
            dy_ff = fy.unsqueeze(1) - fy.unsqueeze(2)
            d_ff = torch.sqrt(dx_ff * dx_ff + dy_ff * dy_ff + 1.0e-8)
            b_ff = -F.softplus(self.ff_dist_slope) * d_ff.unsqueeze(1).unsqueeze(2)
            b_ff = b_ff + self.rel_bias[:, :, :, 3].unsqueeze(-1).unsqueeze(-1)

            b_top = torch.cat([b_pp, b_pf], dim=-1)
            b_bot = torch.cat([b_fp, b_ff], dim=-1)
            b_all = torch.cat([b_top, b_bot], dim=-2)

            valid_all = torch.cat([p_valid, f_valid], dim=1)
            n_all = p_act + f_act
            b_all = b_all.masked_fill(~valid_all.view(bsz, 1, 1, 1, n_all), -1.0e4).to(h_p.dtype)

            h_all = torch.cat([h_p, h_f], dim=1)
            valid_all_f = valid_all.to(h_all.dtype).unsqueeze(-1)
            for idx, layer in enumerate(self.layers):
                h_all = layer(h_all, b_all[:, idx], valid_all_f)
            return h_all[:, :p_act, :], h_all[:, p_act:, :]
        else:
            b_all = b_pp.masked_fill(~p_valid.view(bsz, 1, 1, 1, p_act), -1.0e4).to(h_p.dtype)
            h_all = h_p
            for idx, layer in enumerate(self.layers):
                h_all = layer(h_all, b_all[:, idx], p_valid_f)
            return h_all, h_f


class EntityConditionalPercentageHead(nn.Module):
    """Size-agnostic conditional send-percentage head P(pct | state, src_planet, dst_planet).

    Given pct_feat of shape (B, C_p + 4, P_max, 1), where channels:
      [0 .. C_p-1]: planet policy features (zeroed on padded slots)
      [C_p]:        valid mask (1.0 valid, 0.0 padded)
      [C_p+1]:      x_norm
      [C_p+2]:      y_norm
      [C_p+3]:      radius_sec
    computes exact bit-for-bit parity with C++ AlphaZeroNetwork::evalPctLogits().
    """

    def __init__(self, policy_head_channels: int, num_send_pcts: int, hidden_dim: int = 64):
        super(EntityConditionalPercentageHead, self).__init__()
        self.policy_head_channels = int(policy_head_channels)
        self.num_send_pcts = int(num_send_pcts)
        self.hidden_dim = int(hidden_dim)

        self.src_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.dst_fc = nn.Linear(self.policy_head_channels, self.hidden_dim, bias=False)
        self.glob_fc = nn.Linear(2 * self.policy_head_channels, self.hidden_dim, bias=True)
        self.edge_fc = nn.Linear(2, self.hidden_dim, bias=False)
        self.out_fc = nn.Linear(self.hidden_dim, self.num_send_pcts)

        nn.init.zeros_(self.edge_fc.weight)
        nn.init.zeros_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

    def forward(self, pct_feat: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        c_p = self.policy_head_channels
        bsz = pct_feat.shape[0]
        p_max = pct_feat.shape[2]
        feat_3d = pct_feat.reshape(bsz, c_p + 4, p_max)  # (B, C_p+4, P_max)

        p_ch = feat_3d[:, :c_p, :].transpose(1, 2)       # (B, P_max, C_p)
        valid = feat_3d[:, c_p, :] > 0.5                 # (B, P_max)
        px = feat_3d[:, c_p + 1, :]                      # (B, P_max)
        py = feat_3d[:, c_p + 2, :]                      # (B, P_max)
        pr = feat_3d[:, c_p + 3, :]                      # (B, P_max)

        valid_f = valid.to(p_ch.dtype)
        valid_cnt = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_pool = (p_ch * valid_f.unsqueeze(-1)).sum(dim=1) / valid_cnt
        neg_inf = torch.full_like(p_ch, -1.0e9)
        max_raw = torch.where(valid.unsqueeze(-1), p_ch, neg_inf).amax(dim=1)
        has_valid = (valid.sum(dim=1, keepdim=True) > 0).to(p_ch.dtype)
        max_pool = max_raw * has_valid
        glob_h = self.glob_fc(torch.cat([mean_pool, max_pool], dim=-1)).unsqueeze(1)

        src_l = src_idx.to(torch.long)
        dst_l = dst_idx.to(torch.long)
        src_g = src_l.unsqueeze(-1).expand(-1, -1, c_p)
        dst_g = dst_l.unsqueeze(-1).expand(-1, -1, c_p)
        p_src = torch.gather(p_ch, 1, src_g)
        p_dst = torch.gather(p_ch, 1, dst_g)

        x_src = torch.gather(px, 1, src_l)
        y_src = torch.gather(py, 1, src_l)
        r_src = torch.gather(pr, 1, src_l)
        x_dst = torch.gather(px, 1, dst_l)
        y_dst = torch.gather(py, 1, dst_l)
        r_dst = torch.gather(pr, 1, dst_l)

        dx = x_dst - x_src
        dy = y_dst - y_src
        dist = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
        flight_sec = torch.clamp(4.0 * dist - r_src - r_dst, min=0.0)
        e0 = torch.log1p(flight_sec) / 3.0
        e1 = 1.0 / (1.0 + 0.5 * flight_sec)
        edge_vec = torch.stack([e0, e1], dim=-1)

        h = F.relu(self.src_fc(p_src) + self.dst_fc(p_dst) + glob_h + self.edge_fc(edge_vec))
        return self.out_fc(h).to(pct_feat.dtype)

    @torch.jit.export
    def get_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "src_w": self.src_fc.weight.detach(),
            "dst_w": self.dst_fc.weight.detach(),
            "glob_w": self.glob_fc.weight.detach(),
            "glob_b": self.glob_fc.bias.detach(),
            "edge_w": self.edge_fc.weight.detach(),
            "out_w": self.out_fc.weight.detach(),
            "out_b": self.out_fc.bias.detach(),
        }


class MultiselectTargetHead(nn.Module):
    """Target-first multi-select target & PASS head: outputs (B, 1 + P_max) logits and h_global (B, D)."""

    def __init__(self, d_model: int, hidden_dim: int, max_planets: int):
        super(MultiselectTargetHead, self).__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.max_planets = int(max_planets)

        self.glob_proj = nn.Linear(4 * self.d_model, self.d_model)
        self.glob_norm = nn.LayerNorm(self.d_model)

        self.pass_fc1 = nn.Linear(self.d_model, self.hidden_dim)
        self.pass_fc2 = nn.Linear(self.hidden_dim, 1)

        self.tgt_p_fc = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.tgt_g_fc = nn.Linear(self.d_model, self.hidden_dim, bias=True)
        self.tgt_out = nn.Linear(self.hidden_dim, 1)

        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)
        nn.init.zeros_(self.tgt_out.weight)
        nn.init.zeros_(self.tgt_out.bias)

    def forward(
        self,
        val_in: torch.Tensor,
        h_p: torch.Tensor,
        p_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = h_p.shape[0]
        p_act = h_p.shape[1]
        h_global = self.glob_norm(self.glob_proj(val_in))
        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        tgt_h = F.relu(self.tgt_p_fc(h_p) + self.tgt_g_fc(h_global).unsqueeze(1))
        tgt_act = self.tgt_out(tgt_h).squeeze(-1).float()
        tgt_act = tgt_act.masked_fill(~p_valid, -1.0e4)
        tgt_full = torch.full((bsz, self.max_planets), -1.0e4, device=h_p.device, dtype=torch.float32)
        tgt_full[:, :p_act] = tgt_act
        policy_logit = torch.cat([pass_logit, tgt_full], dim=-1)
        return policy_logit, h_global


class MultiselectMaskHead(nn.Module):
    """Per-entity Bernoulli (or M-component Bernoulli mixture) selection head conditioned on target planet t."""

    def __init__(self, d_model: int, hidden_dim: int, max_planets: int, max_fleets_per_side: int, num_components: int = 1):
        super(MultiselectMaskHead, self).__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.max_planets = int(max_planets)
        self.max_fleets_per_side = int(max_fleets_per_side)
        self.num_components = max(1, int(num_components))

        self.own_fc = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.tgt_fc = nn.Linear(self.d_model, self.hidden_dim, bias=True)
        self.prod_fc = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.extra_fc = nn.Linear(4, self.hidden_dim, bias=False)
        self.out_fc = nn.Linear(self.hidden_dim, self.num_components, bias=True)

        if self.num_components > 1:
            self.fleet_bias = nn.Parameter(torch.linspace(-2.2, -0.6, self.num_components))
            nn.init.normal_(self.out_fc.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.out_fc.bias.copy_(torch.linspace(-2.4, -0.4, self.num_components))
            self.mix_p_fc: Optional[nn.Linear] = nn.Linear(self.d_model, self.hidden_dim, bias=False)
            self.mix_g_fc: Optional[nn.Linear] = nn.Linear(self.d_model, self.hidden_dim, bias=True)
            self.mix_out: Optional[nn.Linear] = nn.Linear(self.hidden_dim, self.num_components, bias=True)
            nn.init.zeros_(self.mix_out.weight)
            nn.init.zeros_(self.mix_out.bias)
        else:
            # Sparse negative init: planets start at -1.2 (p~0.23, ~0.31 at temp=1.5),
            # fleets start at -2.7 (p~0.06, ~0.14 at temp=1.5) to prevent early 50%-fleet redirect storms.
            self.fleet_bias = nn.Parameter(torch.full((1,), -1.5))
            nn.init.zeros_(self.out_fc.weight)
            nn.init.constant_(self.out_fc.bias, -1.2)
            self.mix_p_fc = None
            self.mix_g_fc = None
            self.mix_out = None

    def forward_mix(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        p_act: int,
        f_own_act: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        )
        sel_logits = self.out_fc(h).float() + is_fleet.float().unsqueeze(-1) * self.fleet_bias.float().view(1, 1, 1, self.num_components)

        if self.mix_p_fc is not None and self.mix_g_fc is not None and self.mix_out is not None:
            h_glob = ms_feat[:, 0, :d]
            mix_h = F.relu(self.mix_p_fc(h_tgt) + self.mix_g_fc(h_glob).unsqueeze(1))
            mix_logits = self.mix_out(mix_h).float()
        else:
            mix_logits = torch.zeros((bsz, k_cands, self.num_components), dtype=torch.float32, device=ms_feat.device)
        return sel_logits, mix_logits

    def forward(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        p_act: int,
        f_own_act: int,
    ) -> torch.Tensor:
        sel_logits, mix_logits = self.forward_mix(ms_feat, tgt_idx, p_act, f_own_act)
        if self.num_components == 1:
            return sel_logits.squeeze(-1)
        best_m = mix_logits.argmax(dim=-1, keepdim=True).unsqueeze(-2).expand(-1, -1, sel_logits.shape[2], 1)
        return torch.gather(sel_logits, -1, best_m).squeeze(-1)

    @torch.jit.export
    def get_weights(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "sel_own_w": self.own_fc.weight.detach(),
            "sel_tgt_w": self.tgt_fc.weight.detach(),
            "sel_tgt_b": self.tgt_fc.bias.detach(),
            "sel_prod_w": self.prod_fc.weight.detach(),
            "sel_extra_w": self.extra_fc.weight.detach(),
            "sel_out_w": self.out_fc.weight.detach(),
            "sel_out_b": self.out_fc.bias.detach(),
            "sel_fleet_bias": self.fleet_bias.detach(),
        }
        if self.mix_p_fc is not None and self.mix_g_fc is not None and self.mix_out is not None:
            out["mix_p_w"] = self.mix_p_fc.weight.detach()
            out["mix_g_w"] = self.mix_g_fc.weight.detach()
            out["mix_g_b"] = self.mix_g_fc.bias.detach()
            out["mix_out_w"] = self.mix_out.weight.detach()
            out["mix_out_b"] = self.mix_out.bias.detach()
        return out


class MultiselectPctHead(nn.Module):
    """Conditional send-percentage head conditioned on [h_global, h_target, mean(h_selected_planets)]."""

    def __init__(self, d_model: int, hidden_dim: int, num_send_pcts: int, max_planets: int):
        super(MultiselectPctHead, self).__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        self.num_send_pcts = max(1, int(num_send_pcts))
        self.max_planets = int(max_planets)

        self.glob_fc = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.tgt_fc = nn.Linear(self.d_model, self.hidden_dim, bias=True)
        self.sel_fc = nn.Linear(self.d_model, self.hidden_dim, bias=False)
        self.out_fc = nn.Linear(self.hidden_dim, self.num_send_pcts, bias=True)

        nn.init.zeros_(self.out_fc.weight)
        nn.init.zeros_(self.out_fc.bias)

    def forward(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        pmask_bits: torch.Tensor,
    ) -> torch.Tensor:
        d = self.d_model
        p_max = self.max_planets
        p_act = pmask_bits.shape[2]

        h_glob = ms_feat[:, 0, :d]
        tgt_safe = tgt_idx.to(torch.long).clamp(min=0, max=p_max - 1)
        h_tgt = torch.gather(ms_feat[:, 1:1 + p_max, :d], 1, tgt_safe.unsqueeze(-1).expand(-1, -1, d))
        h_p = ms_feat[:, 1:1 + p_act, :d]

        pm_f = pmask_bits.to(h_p.dtype)
        sel_cnt = pm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_sel = torch.bmm(pm_f, h_p) / sel_cnt

        h = F.relu(self.glob_fc(h_glob).unsqueeze(1) + self.tgt_fc(h_tgt) + self.sel_fc(h_sel))
        return self.out_fc(h).float()

    @torch.jit.export
    def get_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "pct_glob_w": self.glob_fc.weight.detach(),
            "pct_tgt_w": self.tgt_fc.weight.detach(),
            "pct_tgt_b": self.tgt_fc.bias.detach(),
            "pct_sel_w": self.sel_fc.weight.detach(),
            "pct_out_w": self.out_fc.weight.detach(),
            "pct_out_b": self.out_fc.bias.detach(),
        }


def _make_modern_norm(d: int, use_rmsnorm: bool) -> nn.Module:
    return nn.RMSNorm(d, eps=1e-6) if use_rmsnorm else nn.LayerNorm(d)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, use_rmsnorm: bool = True):
        super().__init__()
        self.norm = _make_modern_norm(d_model, use_rmsnorm)
        self.w12 = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)
        nn.init.zeros_(self.w3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class QKNormPrecomputedAttention(nn.Module):
    """Fused SDPA with per-head QK-RMSNorm for stable high-LR / BF16 attention."""

    def __init__(self, d_model: int, num_heads: int, is_self: bool = False):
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

        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6)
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
    ):
        super().__init__()
        use_rmsnorm = use_qk_norm
        self.norm_p_f2p = _make_modern_norm(d_model, use_rmsnorm)
        self.norm_f_f2p = _make_modern_norm(d_model, use_rmsnorm)
        self.attn_f2p = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=False)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=False)
        )

        self.norm_p_self = _make_modern_norm(d_model, use_rmsnorm)
        self.attn_p2p = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=True)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=True)
        )
        self.ffn_p = (
            SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm)
            if use_swiglu else PreLNFFN(d_model, 2 * d_model)
        )

        self.norm_f_p2f = _make_modern_norm(d_model, use_rmsnorm)
        self.norm_p_p2f = _make_modern_norm(d_model, use_rmsnorm)
        self.attn_p2f = (
            QKNormPrecomputedAttention(d_model, num_heads, is_self=False)
            if use_qk_norm else PrecomputedBiasAttention(d_model, num_heads, is_self=False)
        )
        self.ffn_f = (
            SwiGLUFFN(d_model, swiglu_hidden, use_rmsnorm=use_rmsnorm)
            if use_swiglu else PreLNFFN(d_model, 2 * d_model)
        )

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        b_pp: torch.Tensor,
        b_pf: torch.Tensor,
        b_fp: torch.Tensor,
        p_valid_f: torch.Tensor,
        f_valid_f: torch.Tensor,
        has_any_p: torch.Tensor,
        has_any_f: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
    """FastBipartiteTrunk with SwiGLU and optional fused QK-RMSNorm (TorchScript-safe)."""

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        num_heads: int,
        edge_hidden: int = 64,
        swiglu_hidden: int = 128,
        use_swiglu: bool = True,
        use_qk_norm: bool = True,
    ):
        super().__init__()
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.pp_bias_proj = nn.Linear(edge_hidden, self.num_blocks * self.num_heads)
        self.pf_bias_proj = nn.Linear(edge_hidden, self.num_blocks * self.num_heads)
        self.fp_bias_proj = nn.Linear(edge_hidden, self.num_blocks * self.num_heads)
        self.pp_dist_slope = nn.Parameter(torch.full((self.num_blocks, 1, self.num_heads, 1, 1), -0.5))
        self.pf_dist_slope = nn.Parameter(torch.full((self.num_blocks, 1, self.num_heads, 1, 1), -0.5))
        self.fp_dist_slope = nn.Parameter(torch.full((self.num_blocks, 1, self.num_heads, 1, 1), -0.5))
        self.layers = nn.ModuleList([
            ModernBipartiteLayer(
                d_model, self.num_heads, swiglu_hidden,
                use_swiglu=use_swiglu, use_qk_norm=use_qk_norm,
            )
            for _ in range(self.num_blocks)
        ])

    def forward(
        self,
        h_p: torch.Tensor,
        h_f: torch.Tensor,
        e_pp_h: torch.Tensor,
        d_pp: torch.Tensor,
        e_fp_h: torch.Tensor,
        d_fp: torch.Tensor,
        d_pf: torch.Tensor,
        p_valid: torch.Tensor,
        f_valid: torch.Tensor,
        has_fleets: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = h_p.shape[0]
        p_act = h_p.shape[1]
        f_act = h_f.shape[1]
        dtype = h_p.dtype
        neg_inf = -1.0e4
        h = self.num_heads
        nb = self.num_blocks

        p_valid_f = p_valid.to(dtype).unsqueeze(-1)
        f_valid_f = f_valid.to(dtype).unsqueeze(-1)
        has_any_p = p_valid.any(dim=1).view(bsz, 1, 1, 1)
        has_any_f = f_valid.any(dim=1).view(bsz, 1, 1, 1)
        p_key_mask = (~p_valid).view(bsz, 1, 1, p_act).to(dtype) * neg_inf

        b_pp_all = self.pp_bias_proj(e_pp_h).view(bsz, p_act, p_act, nb, h).permute(3, 0, 4, 1, 2)
        b_pp_all = b_pp_all + self.pp_dist_slope * d_pp.view(1, bsz, 1, p_act, p_act) + p_key_mask.unsqueeze(0)

        if has_fleets:
            f_key_mask = (~f_valid).view(bsz, 1, 1, f_act).to(dtype) * neg_inf
            b_fp_all = self.fp_bias_proj(e_fp_h).view(bsz, f_act, p_act, nb, h).permute(3, 0, 4, 1, 2)
            b_fp_all = b_fp_all + self.fp_dist_slope * d_fp.view(1, bsz, 1, f_act, p_act) + p_key_mask.unsqueeze(0)
            b_pf_all = self.pf_bias_proj(e_fp_h).view(bsz, f_act, p_act, nb, h).permute(3, 0, 4, 2, 1)
            b_pf_all = b_pf_all + self.pf_dist_slope * d_pf.view(1, bsz, 1, p_act, f_act) + f_key_mask.unsqueeze(0)
        else:
            b_fp_all = torch.zeros((nb, bsz, h, 1, p_act), device=h_p.device, dtype=dtype)
            b_pf_all = torch.zeros((nb, bsz, h, p_act, 1), device=h_p.device, dtype=dtype)

        for i, layer in enumerate(self.layers):
            h_p, h_f = layer(
                h_p, h_f,
                b_pp_all[i], b_pf_all[i], b_fp_all[i],
                p_valid_f, f_valid_f, has_any_p, has_any_f, has_fleets,
            )
        return h_p, h_f


class GalconEntityTransformerNetwork(nn.Module):
    """Size- & shape-agnostic Planet/Fleet Entity Transformer for AlphaZero Galcon.

    Variants:
      - "bipartite": original BipartiteEntityLayer trunk (baseline)
      - "fast":      bipartite trunk with precomputed batched edge biases (lossless #1)
      - "unified":   unified [planets, fleets] self-attention trunk with precomputed biases (#3)
      - "modern":    fast bipartite trunk with SwiGLU + fused QK-RMSNorm + 2L EdgeMLP(64)
      - "swiglu":    fast bipartite trunk with SwiGLU FFN + 1L EdgeMLP(32) (low-latency CPU)

    Supports both forward(state) (legacy dynamic GPU->CPU sync) and
    forward_with_counts(state, p_act, f_own_act, f_ene_act) (zero-sync CPU-computed / bucketed #2).
    """

    def __init__(
        self,
        game_name: str,
        num_input_channels: int,
        input_channel_height: int,
        input_channel_width: int,
        num_hidden_channels: int,
        hidden_channel_height: int,
        hidden_channel_width: int,
        num_blocks: int,
        action_size: int,
        num_value_hidden_channels: int,
        discrete_value_size: int,
        max_planets: int = 64,
        max_fleets_per_side: int = 50,
        policy_head_embed_dim: int = 64,
        num_send_pcts: int = 1,
        pair_action_size: int = 0,
        pct_head_hidden_dim: int = 64,
        variant: str = "bipartite",
        use_aux_heads: bool = False,
        enable_multiselect: bool = False,
        multiselect_hidden_dim: int = 80,
        multiselect_mix_components: int = 1,
        use_wdl_value_head: bool = False,
        num_value_bins: int = 1,
        margin_utility_weight: float = 0.0,
        feature_version: int = 0,
    ):
        super(GalconEntityTransformerNetwork, self).__init__()
        self.game_name = game_name
        self.num_input_channels = int(num_input_channels)
        self.input_channel_height = int(input_channel_height)
        self.input_channel_width = int(input_channel_width)
        self.num_hidden_channels = int(num_hidden_channels)
        self.hidden_channel_height = int(hidden_channel_height)
        self.hidden_channel_width = int(hidden_channel_width)
        self.num_blocks = int(num_blocks)
        self.action_size = int(action_size)
        self.num_value_hidden_channels = int(num_value_hidden_channels)
        self.discrete_value_size = int(discrete_value_size)

        self.max_planets = int(max_planets)
        self.max_fleets_per_side = int(max_fleets_per_side)
        self.num_send_pcts = max(1, int(num_send_pcts))
        self.pair_action_size = int(pair_action_size) if int(pair_action_size) > 0 else int(action_size)
        self.enable_multiselect = bool(enable_multiselect)
        self.multiselect_hidden_dim = int(multiselect_hidden_dim) if int(multiselect_hidden_dim) > 0 else int(num_hidden_channels)
        self.multiselect_mix_components = max(1, int(multiselect_mix_components))
        self.has_pct_head = (self.num_send_pcts > 1) and (not self.enable_multiselect)
        self.has_redirect = (not self.enable_multiselect) and (self.pair_action_size > 1 + self.max_planets * self.max_planets)
        self.is_entity_transformer = True
        self.variant = str(variant).lower()
        assert self.variant in ("bipartite", "fast", "unified", "modern", "swiglu"), f"Unknown entity transformer variant: {variant}"

        d_model = self.num_hidden_channels
        num_heads = 4
        if d_model % num_heads != 0:
            num_heads = 2 if (d_model % 2 == 0) else 1
        ffn_dim = 2 * d_model
        edge_hidden = 64 if self.variant == "modern" else 32
        swiglu_hidden = max(16, int(round(d_model * 1.625 / 8.0)) * 8)
        embed_dim = int(policy_head_embed_dim)
        self.embed_dim = embed_dim
        self.pair_scale = 1.0 / math.sqrt(float(embed_dim))

        # Node encoders: strictly exclude raw (x, y), raw (vx, vy), valid flag, and target_idx.
        self.ent_channels = self.num_input_channels - 2
        if int(feature_version) > 0:
            self.feature_version = int(feature_version)
        else:
            self.feature_version = {63: 2, 65: 3, 78: 4, 88: 5, 74: 6}.get(self.ent_channels, 1)
        planet_feat_dim = self.ent_channels - 3
        assert planet_feat_dim >= 13, f"Expected >= 13 planet features, got {planet_feat_dim}"
        self.planet_in = nn.Sequential(
            nn.Linear(planet_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.fleet_in = nn.Sequential(
            nn.Linear(14, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Shared pairwise edge encoders (computed once per forward pass for speed).
        # v4/v5/v6 schemas (ent_channels >= 74) add a 9th planet-planet edge feature:
        # corridor obstacle detour estimate (K) in seconds.
        # v6 (ent_channels == 74) uses log1p(detour_sec) (std ~ 0.20, matching log_eta_pp);
        # v4/v5 retain legacy (0.25 / 3.0) scaling for checkpoint compatibility.
        self.use_obs_edge = self.ent_channels >= 74
        self.obs_edge_scale: float = 1.0 if self.ent_channels == 74 else (0.25 / 3.0)
        pp_edge_dim = 9 if self.use_obs_edge else 8
        if self.variant == "modern":
            self.pp_edge_enc = nn.Sequential(
                nn.Linear(pp_edge_dim, edge_hidden), nn.SiLU(),
                nn.Linear(edge_hidden, edge_hidden), nn.SiLU(),
            )
            self.fp_edge_enc = nn.Sequential(
                nn.Linear(9, edge_hidden), nn.SiLU(),
                nn.Linear(edge_hidden, edge_hidden), nn.SiLU(),
            )
        else:
            self.pp_edge_enc = nn.Sequential(nn.Linear(pp_edge_dim, edge_hidden), nn.SiLU())
            self.fp_edge_enc = nn.Sequential(nn.Linear(9, edge_hidden), nn.SiLU())

        if self.variant == "fast":
            self.layers = nn.ModuleList()
            self.fast_trunk = FastBipartiteTrunk(
                self.num_blocks, d_model, num_heads, ffn_dim, edge_hidden=edge_hidden
            )
            self.unified_trunk = None
        elif self.variant in ("modern", "swiglu"):
            self.layers = nn.ModuleList()
            self.fast_trunk = ModernBipartiteTrunk(
                self.num_blocks,
                d_model,
                num_heads,
                edge_hidden=edge_hidden,
                swiglu_hidden=swiglu_hidden,
                use_swiglu=True,
                use_qk_norm=(self.variant == "modern"),
            )
            self.unified_trunk = None
        elif self.variant == "unified":
            self.layers = nn.ModuleList()
            self.fast_trunk = None
            # Unified layer replaces two 2*d_model FFNs with one 4*d_model FFN for matched capacity
            self.unified_trunk = UnifiedEntityTrunk(
                self.num_blocks, d_model, num_heads, 4 * d_model, edge_hidden=edge_hidden
            )
        else:
            self.layers = nn.ModuleList([
                BipartiteEntityLayer(d_model, num_heads, ffn_dim, edge_hidden=edge_hidden)
                for _ in range(self.num_blocks)
            ])
            self.fast_trunk = None
            self.unified_trunk = None

        self.final_norm_p = nn.LayerNorm(d_model)
        self.final_norm_f = nn.LayerNorm(d_model)

        # Policy head: planet send (u_i . v_j + s_i + t_j + edge_logit)
        policy_ch = min(32, max(16, d_model))
        self.policy_ch = policy_ch
        self.p_policy_proj = nn.Linear(d_model, policy_ch)
        self.p_policy_norm = nn.LayerNorm(policy_ch)

        self.send_src_proj = nn.Linear(policy_ch, embed_dim)
        self.send_dst_proj = nn.Linear(policy_ch, embed_dim)
        self.send_src_bias = nn.Linear(policy_ch, 1)
        self.send_dst_bias = nn.Linear(policy_ch, 1)
        self.send_edge_out = nn.Linear(edge_hidden, 1)

        # Redirect policy head: friendly fleet -> planet
        self.f_policy_proj = nn.Linear(d_model, policy_ch)
        self.f_policy_norm = nn.LayerNorm(policy_ch)
        self.redir_src_proj = nn.Linear(policy_ch, embed_dim)
        self.redir_dst_proj = nn.Linear(policy_ch, embed_dim)
        self.redir_src_bias = nn.Linear(policy_ch, 1)
        self.redir_dst_bias = nn.Linear(policy_ch, 1)
        self.redir_edge_out = nn.Linear(edge_hidden, 1)

        # PASS logit from masked [mean_p, max_p, mean_f, max_f]
        pass_hidden = max(64, 2 * policy_ch)
        self.pass_fc1 = nn.Linear(4 * policy_ch, pass_hidden)
        self.pass_norm = nn.LayerNorm(pass_hidden)
        self.pass_fc2 = nn.Linear(pass_hidden, 1)

        # Conditional send-percentage head
        if self.has_pct_head:
            self.pct_head: Optional[EntityConditionalPercentageHead] = EntityConditionalPercentageHead(
                policy_head_channels=policy_ch,
                num_send_pcts=self.num_send_pcts,
                hidden_dim=int(pct_head_hidden_dim),
            )
        else:
            self.pct_head = None

        # Size-agnostic global-pool Value head from masked [mean_p, max_p, mean_f, max_f]
        self.num_value_bins = max(1, int(num_value_bins))
        self.use_categorical_value_head = self.num_value_bins >= 2
        self.use_wdl_value_head = bool(use_wdl_value_head) and (not self.use_categorical_value_head)
        self.margin_utility_weight = max(0.0, min(1.0, float(margin_utility_weight)))
        self.val_fc1 = nn.Linear(4 * d_model, self.num_value_hidden_channels)
        self.val_norm = nn.LayerNorm(self.num_value_hidden_channels)
        if self.use_categorical_value_head:
            val_out_dim = self.num_value_bins
            self.register_buffer("value_bin_centers", torch.linspace(-1.0, 1.0, self.num_value_bins), persistent=False)
        elif self.use_wdl_value_head:
            val_out_dim = 3
            self.register_buffer("value_bin_centers", torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32), persistent=False)
        else:
            val_out_dim = 1
            self.register_buffer("value_bin_centers", torch.zeros(1, dtype=torch.float32), persistent=False)
        self.val_fc2 = nn.Linear(self.num_value_hidden_channels, val_out_dim)

        # Optional training-only KataGo-style dense auxiliary heads (3s/7s/12s):
        # - aux_own_head: per-planet 3-class ownership {mine, enemy, neutral} x 3 horizons = 9 logits
        # - aux_prod_head: global future production share logits x 3 horizons = 3 logits
        # Never invoked in forward() unless margin_utility_weight > 0 (zero SP overhead when disabled).
        self.use_aux_heads = bool(use_aux_heads)
        if self.use_aux_heads:
            self.aux_own_head: Optional[nn.Linear] = nn.Linear(d_model, 9)
        else:
            self.aux_own_head = None
        if self.use_aux_heads or self.margin_utility_weight > 0.0:
            self.aux_prod_head: Optional[nn.Linear] = nn.Linear(4 * d_model, 3)
        else:
            self.aux_prod_head = None

        # Optional Target-First Multi-Select heads (target -> joint planet+fleet mask -> send%)
        if self.enable_multiselect:
            self.ms_target_head: Optional[MultiselectTargetHead] = MultiselectTargetHead(
                d_model=d_model,
                hidden_dim=self.multiselect_hidden_dim,
                max_planets=self.max_planets,
            )
            self.ms_sel_head: Optional[MultiselectMaskHead] = MultiselectMaskHead(
                d_model=d_model,
                hidden_dim=self.multiselect_hidden_dim,
                max_planets=self.max_planets,
                max_fleets_per_side=self.max_fleets_per_side,
                num_components=self.multiselect_mix_components,
            )
            self.ms_pct_head: Optional[MultiselectPctHead] = MultiselectPctHead(
                d_model=d_model,
                hidden_dim=self.multiselect_hidden_dim,
                num_send_pcts=self.num_send_pcts,
                max_planets=self.max_planets,
            )
            for mod in (
                self.p_policy_proj, self.p_policy_norm,
                self.send_src_proj, self.send_dst_proj, self.send_src_bias, self.send_dst_bias, self.send_edge_out,
                self.f_policy_proj, self.f_policy_norm,
                self.redir_src_proj, self.redir_dst_proj, self.redir_src_bias, self.redir_dst_bias, self.redir_edge_out,
                self.pass_fc1, self.pass_norm, self.pass_fc2,
            ):
                for p in mod.parameters():
                    p.requires_grad_(False)
        else:
            self.ms_target_head = None
            self.ms_sel_head = None
            self.ms_pct_head = None

        # Zero-init dst projections, unary biases, edge logit projections, and pass output for uniform init
        nn.init.zeros_(self.send_dst_proj.weight)
        nn.init.zeros_(self.send_dst_proj.bias)
        nn.init.zeros_(self.send_src_bias.weight)
        nn.init.zeros_(self.send_src_bias.bias)
        nn.init.zeros_(self.send_dst_bias.weight)
        nn.init.zeros_(self.send_dst_bias.bias)
        nn.init.zeros_(self.send_edge_out.weight)
        nn.init.zeros_(self.send_edge_out.bias)

        nn.init.zeros_(self.redir_dst_proj.weight)
        nn.init.zeros_(self.redir_dst_proj.bias)
        nn.init.zeros_(self.redir_src_bias.weight)
        nn.init.zeros_(self.redir_src_bias.bias)
        nn.init.zeros_(self.redir_dst_bias.weight)
        nn.init.zeros_(self.redir_dst_bias.bias)
        nn.init.zeros_(self.redir_edge_out.weight)
        nn.init.zeros_(self.redir_edge_out.bias)

        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)

    @torch.jit.export
    def get_type_name(self) -> str:
        return "alphazero"

    @torch.jit.export
    def get_game_name(self) -> str:
        return self.game_name

    @torch.jit.export
    def get_num_input_channels(self) -> int:
        return self.num_input_channels

    @torch.jit.export
    def get_feature_version(self) -> int:
        return self.feature_version

    @torch.jit.export
    def get_input_channel_height(self) -> int:
        return self.input_channel_height

    @torch.jit.export
    def get_input_channel_width(self) -> int:
        return self.input_channel_width

    @torch.jit.export
    def get_num_hidden_channels(self) -> int:
        return self.num_hidden_channels

    @torch.jit.export
    def get_hidden_channel_height(self) -> int:
        return self.hidden_channel_height

    @torch.jit.export
    def get_hidden_channel_width(self) -> int:
        return self.hidden_channel_width

    @torch.jit.export
    def get_num_blocks(self) -> int:
        return self.num_blocks

    @torch.jit.export
    def get_action_size(self) -> int:
        return self.action_size

    @torch.jit.export
    def get_num_value_hidden_channels(self) -> int:
        return self.num_value_hidden_channels

    @torch.jit.export
    def get_discrete_value_size(self) -> int:
        return self.discrete_value_size

    @torch.jit.export
    def get_num_send_pcts(self) -> int:
        return self.num_send_pcts

    @torch.jit.export
    def get_pair_action_size(self) -> int:
        return self.pair_action_size

    @torch.jit.export
    def get_entity_dims(self) -> Tuple[int, int]:
        return (self.max_planets, self.max_fleets_per_side)

    @torch.jit.export
    def score_pct(self, pct_feat: torch.Tensor, src_idx: torch.Tensor, dst_idx: torch.Tensor) -> torch.Tensor:
        if self.pct_head is not None:
            return self.pct_head(pct_feat, src_idx, dst_idx)
        return torch.zeros((pct_feat.shape[0], src_idx.shape[1], 1), dtype=pct_feat.dtype, device=pct_feat.device)

    @torch.jit.export
    def get_pct_head_weights(self) -> Dict[str, torch.Tensor]:
        if self.pct_head is not None:
            return self.pct_head.get_weights()
        empty: Dict[str, torch.Tensor] = {}
        return empty

    @torch.jit.export
    def is_multiselect(self) -> bool:
        return self.enable_multiselect

    @torch.jit.export
    def get_multiselect_mix_components(self) -> int:
        return self.multiselect_mix_components

    @torch.jit.export
    def get_multiselect_head_weights(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        if self.ms_sel_head is not None:
            for k, v in self.ms_sel_head.get_weights().items():
                out[k] = v
        if self.ms_pct_head is not None:
            for k, v in self.ms_pct_head.get_weights().items():
                out[k] = v
        return out

    @torch.jit.export
    def score_multiselect_sel(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        p_act: int,
        f_own_act: int,
    ) -> torch.Tensor:
        if self.ms_sel_head is not None:
            return self.ms_sel_head(ms_feat, tgt_idx, p_act, f_own_act)
        return torch.zeros((ms_feat.shape[0], tgt_idx.shape[1], max(1, p_act + f_own_act)), dtype=torch.float32, device=ms_feat.device)

    @torch.jit.export
    def score_multiselect_mix(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        p_act: int,
        f_own_act: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.ms_sel_head is not None:
            return self.ms_sel_head.forward_mix(ms_feat, tgt_idx, p_act, f_own_act)
        z_sel = torch.zeros((ms_feat.shape[0], tgt_idx.shape[1], max(1, p_act + f_own_act), 1), dtype=torch.float32, device=ms_feat.device)
        z_mix = torch.zeros((ms_feat.shape[0], tgt_idx.shape[1], 1), dtype=torch.float32, device=ms_feat.device)
        return z_sel, z_mix

    @torch.jit.export
    def score_multiselect_pct(
        self,
        ms_feat: torch.Tensor,
        tgt_idx: torch.Tensor,
        pmask_bits: torch.Tensor,
    ) -> torch.Tensor:
        if self.ms_pct_head is not None:
            return self.ms_pct_head(ms_feat, tgt_idx, pmask_bits)
        return torch.zeros((ms_feat.shape[0], tgt_idx.shape[1], self.num_send_pcts), dtype=torch.float32, device=ms_feat.device)

    def _masked_mean_max(self, x: torch.Tensor, valid: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        vf = valid.to(x.dtype)
        cnt = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_v = (x * vf.unsqueeze(-1)).sum(dim=1) / cnt
        neg_inf = torch.full_like(x, -1.0e9)
        max_raw = torch.where(valid.unsqueeze(-1), x, neg_inf).amax(dim=1)
        has_any = (valid.sum(dim=1, keepdim=True) > 0).to(x.dtype)
        return mean_v, max_raw * has_any

    def _forward_core(
        self,
        state: torch.Tensor,
        p_act: int,
        f_own_act: int,
        f_ene_act: int,
        include_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        bsz = state.shape[0]
        device = state.device
        dtype = state.dtype
        p_max = self.max_planets
        f_side = self.max_fleets_per_side

        if p_act < 1:
            p_act = 1
        elif p_act > p_max:
            p_act = p_max
        if f_own_act < 0:
            f_own_act = 0
        elif f_own_act > f_side:
            f_own_act = f_side
        if f_ene_act < 0:
            f_ene_act = 0
        elif f_ene_act > f_side:
            f_ene_act = f_side

        f_act = f_own_act + f_ene_act
        has_fleets = f_act > 0

        turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
        ent = state[:, :self.ent_channels, :, 0].transpose(1, 2)  # (B, P_max + 2*F_side, ent_channels)

        p_raw = ent[:, :p_act, :]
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
        eye_p = torch.eye(p_act, device=device, dtype=dtype).unsqueeze(0).expand(bsz, -1, -1)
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
            idx = torch.arange(p_act, device=device)
            not_ij = (idx.view(1, 1, 1, p_act) != idx.view(1, p_act, 1, 1)) & (
                idx.view(1, 1, 1, p_act) != idx.view(1, 1, p_act, 1)
            )
            k_val = p_valid.view(bsz, 1, 1, p_act) & in_seg & not_ij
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

        h_p = self.planet_in(p_raw[:, :, 3:self.ent_channels])
        h_p = h_p * p_valid.to(h_p.dtype).unsqueeze(-1)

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

            fx = f_raw[:, :, 1]
            fy = f_raw[:, :, 2]
            fr = f_raw[:, :, 8]
            fvx = f_raw[:, :, 10]
            fvy = f_raw[:, :, 11]
            ftgt = f_raw[:, :, 13].round().to(torch.long)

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
            p_idx = torch.arange(p_act, device=device, dtype=torch.long).view(1, 1, p_act)
            is_tgt = (ftgt.unsqueeze(2) == p_idx).to(dtype) * f_valid_f.unsqueeze(2)

            e_fp = torch.stack(
                [dx_fp, dy_fp, dist_fp, log_eta_fp, inv_eta_fp, dist_rel_fp, cos_align, sin_align, is_tgt],
                dim=-1,
            )
            e_fp_h = self.fp_edge_enc(e_fp)
            e_pf_h = e_fp_h.transpose(1, 2)
            d_fp = 0.25 * flight_fp
            d_pf = d_fp.transpose(1, 2)

            f_node_feat = torch.cat(
                [f_raw[:, :, 3:10], f_raw[:, :, 12:13], f_raw[:, :, 14:20]],
                dim=-1,
            )
            h_f = self.fleet_in(f_node_feat)
            h_f = h_f * f_valid.to(h_f.dtype).unsqueeze(-1)
        else:
            f_valid = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            f_valid_f = torch.zeros((bsz, 1), device=device, dtype=dtype)
            fx = torch.zeros((bsz, 1), device=device, dtype=dtype)
            fy = torch.zeros((bsz, 1), device=device, dtype=dtype)
            fr = torch.zeros((bsz, 1), device=device, dtype=dtype)
            h_f = torch.zeros((bsz, 1, self.num_hidden_channels), device=device, dtype=h_p.dtype)
            e_fp = torch.zeros((bsz, 1, p_act, 9), device=device, dtype=dtype)
            e_fp_h = torch.zeros((bsz, 1, p_act, 32), device=device, dtype=e_pp_h.dtype)
            e_pf_h = torch.zeros((bsz, p_act, 1, 32), device=device, dtype=e_pp_h.dtype)
            d_fp = torch.zeros((bsz, 1, p_act), device=device, dtype=dtype)
            d_pf = torch.zeros((bsz, p_act, 1), device=device, dtype=dtype)

        # Transformer trunk
        if self.fast_trunk is not None:
            h_p, h_f = self.fast_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets)
        elif self.unified_trunk is not None:
            h_p, h_f = self.unified_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, fx, fy, p_valid, f_valid, has_fleets)
        else:
            for layer in self.layers:
                h_p, h_f = layer(h_p, h_f, e_pp_h, d_pp, e_fp_h, e_pf_h, d_fp, d_pf, p_valid, f_valid, has_fleets)

        h_p = self.final_norm_p(h_p) * p_valid.to(h_p.dtype).unsqueeze(-1)
        if has_fleets:
            h_f = self.final_norm_f(h_f) * f_valid.to(h_f.dtype).unsqueeze(-1)

        # Shared size-agnostic global pooling (used by Value head, Aux prod head, and Multi-Select head)
        hp_mean, hp_max = self._masked_mean_max(h_p, p_valid)
        if has_fleets:
            hf_mean, hf_max = self._masked_mean_max(h_f, f_valid)
        else:
            hf_mean = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=h_p.dtype)
            hf_max = torch.zeros((bsz, self.num_hidden_channels), device=device, dtype=h_p.dtype)
        val_in = torch.cat([hp_mean, hp_max, hf_mean, hf_max], dim=-1)
        val_h = F.relu(self.val_norm(self.val_fc1(val_in)))
        val_raw = self.val_fc2(val_h).float()
        wdl_logit: Optional[torch.Tensor] = None
        value_cat_logit: Optional[torch.Tensor] = None
        if self.use_categorical_value_head:
            value_cat_logit = val_raw
            cat_prob = torch.softmax(value_cat_logit, dim=-1)
            v_own = (cat_prob * self.value_bin_centers.to(cat_prob.dtype)).sum(dim=-1, keepdim=True)
        elif self.use_wdl_value_head:
            wdl_logit = val_raw
            wdl_prob = torch.softmax(wdl_logit, dim=-1)
            v_own = (wdl_prob[:, 2] - wdl_prob[:, 0]).unsqueeze(-1)
        else:
            v_own = torch.tanh(val_raw)

        aux_prod_logit: Optional[torch.Tensor] = None
        if self.aux_prod_head is not None and (include_aux or self.margin_utility_weight > 0.0):
            aux_prod_logit = self.aux_prod_head(val_in).float()
            if self.margin_utility_weight > 0.0:
                # KataGo-style auxiliary margin utility from 12s future prod share (index 2, own-player perspective).
                # Detached so value loss never distorts aux_prod_head's calibrated probability prediction.
                p_prod_12s = torch.sigmoid(aux_prod_logit[:, 2:3])
                u_margin = torch.tanh(2.0 * (2.0 * p_prod_12s - 1.0)).detach()
                v_own = (1.0 - self.margin_utility_weight) * v_own + self.margin_utility_weight * u_margin
        value = v_own * turn_sign.float()

        if self.ms_target_head is not None:
            policy_logit, h_global = self.ms_target_head(val_in, h_p, p_valid)
            policy = torch.softmax(policy_logit, dim=1)

            d = self.num_hidden_channels
            ms_feat = torch.zeros((bsz, 1 + p_max + f_side, d + 4), device=device, dtype=dtype)
            ms_feat[:, 0, :d] = h_global.to(dtype)
            ms_feat[:, 1:1 + p_act, :d] = h_p.to(dtype)
            ms_feat[:, 1:1 + p_act, d] = p_valid_f
            ms_feat[:, 1:1 + p_act, d + 1] = px
            ms_feat[:, 1:1 + p_act, d + 2] = py
            ms_feat[:, 1:1 + p_act, d + 3] = pr
            if f_own_act > 0:
                ms_feat[:, 1 + p_max:1 + p_max + f_own_act, :d] = h_f[:, :f_own_act, :].to(dtype)
                ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d] = f_valid_f[:, :f_own_act]
                ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 1] = fx[:, :f_own_act]
                ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 2] = fy[:, :f_own_act]
                ms_feat[:, 1 + p_max:1 + p_max + f_own_act, d + 3] = fr[:, :f_own_act]

            out: Dict[str, torch.Tensor] = {
                "policy_logit": policy_logit,
                "policy": policy,
                "value": value,
                "ms_feat": ms_feat,
            }
            if value_cat_logit is not None:
                out["value_cat_logit"] = value_cat_logit
            if wdl_logit is not None:
                out["wdl_logit"] = wdl_logit
            if include_aux and self.aux_own_head is not None and aux_prod_logit is not None:
                out["aux_own_logit"] = self.aux_own_head(h_p).float().reshape(bsz, p_act, 3, 3)
                out["aux_prod_logit"] = aux_prod_logit
            return out

        # Single-order policy features
        p_pol = F.relu(self.p_policy_norm(self.p_policy_proj(h_p)))
        p_pol = p_pol * p_valid.to(p_pol.dtype).unsqueeze(-1)
        p_pol_mean, p_pol_max = self._masked_mean_max(p_pol, p_valid)

        if has_fleets:
            f_pol = F.relu(self.f_policy_norm(self.f_policy_proj(h_f)))
            f_pol = f_pol * f_valid.to(f_pol.dtype).unsqueeze(-1)
            f_pol_mean, f_pol_max = self._masked_mean_max(f_pol, f_valid)
        else:
            f_pol = torch.zeros((bsz, 1, self.policy_ch), device=device, dtype=p_pol.dtype)
            f_pol_mean = torch.zeros((bsz, self.policy_ch), device=device, dtype=p_pol.dtype)
            f_pol_max = torch.zeros((bsz, self.policy_ch), device=device, dtype=p_pol.dtype)

        # PASS logit
        pass_in = torch.cat([p_pol_mean, p_pol_max, f_pol_mean, f_pol_max], dim=-1)
        pass_logit = self.pass_fc2(F.relu(self.pass_norm(self.pass_fc1(pass_in)))).to(dtype)

        # Planet send pair logits (B, P_act, P_act) -> scatter into (B, P_max, P_max)
        u_send = self.send_src_proj(p_pol)
        v_send = self.send_dst_proj(p_pol)
        send_act = (
            torch.matmul(u_send, v_send.transpose(-2, -1)) * self.pair_scale
            + self.send_src_bias(p_pol)
            + self.send_dst_bias(p_pol).transpose(-2, -1)
            + self.send_edge_out(e_pp_h).squeeze(-1)
        ).to(dtype)
        p_own_mine = p_valid & (p_raw[:, :, 3] > 0.5)
        send_valid = p_own_mine.unsqueeze(2) & p_valid.unsqueeze(1) & (eye_p < 0.5)
        send_act = send_act.masked_fill(~send_valid, -1.0e4)

        send_full = torch.full((bsz, p_max, p_max), -1.0e4, device=device, dtype=dtype)
        send_full[:, :p_act, :p_act] = send_act
        send_flat = send_full.reshape(bsz, p_max * p_max)

        if self.has_redirect:
            redir_full = torch.full((bsz, f_side, p_max), -1.0e4, device=device, dtype=dtype)
            if f_own_act > 0:
                f_own_pol = f_pol[:, :f_own_act, :]
                e_fp_h_own = e_fp_h[:, :f_own_act, :, :]
                u_red = self.redir_src_proj(f_own_pol)
                v_red = self.redir_dst_proj(p_pol)
                redir_act = (
                    torch.matmul(u_red, v_red.transpose(-2, -1)) * self.pair_scale
                    + self.redir_src_bias(f_own_pol)
                    + self.redir_dst_bias(p_pol).transpose(-2, -1)
                    + self.redir_edge_out(e_fp_h_own).squeeze(-1)
                ).to(dtype)
                f_own_v = f_valid[:, :f_own_act]
                is_tgt_own = e_fp[:, :f_own_act, :, 8] > 0.5
                redir_valid = f_own_v.unsqueeze(2) & p_valid.unsqueeze(1) & (~is_tgt_own)
                redir_act = redir_act.masked_fill(~redir_valid, -1.0e4)
                redir_full[:, :f_own_act, :p_act] = redir_act
            policy_logit = torch.cat([pass_logit, send_flat, redir_full.reshape(bsz, f_side * p_max)], dim=-1)
        else:
            policy_logit = torch.cat([pass_logit, send_flat], dim=-1)

        policy_logit = policy_logit.float()
        policy = torch.softmax(policy_logit, dim=1)

        out = {
            "policy_logit": policy_logit,
            "policy": policy,
            "value": value,
        }
        if self.has_pct_head:
            pct_feat = torch.zeros((bsz, self.policy_ch + 4, p_max, 1), device=device, dtype=dtype)
            pct_feat[:, :self.policy_ch, :p_act, 0] = p_pol.transpose(1, 2).to(dtype)
            pct_feat[:, self.policy_ch, :p_act, 0] = p_valid_f
            pct_feat[:, self.policy_ch + 1, :p_act, 0] = px
            pct_feat[:, self.policy_ch + 2, :p_act, 0] = py
            pct_feat[:, self.policy_ch + 3, :p_act, 0] = pr
            out["pct_feat"] = pct_feat
        if value_cat_logit is not None:
            out["value_cat_logit"] = value_cat_logit
        if wdl_logit is not None:
            out["wdl_logit"] = wdl_logit
        if include_aux and self.aux_own_head is not None and aux_prod_logit is not None:
            out["aux_own_logit"] = self.aux_own_head(h_p).float().reshape(bsz, p_act, 3, 3)
            out["aux_prod_logit"] = aux_prod_logit
        return out

    @torch.jit.export
    def forward_with_counts(
        self,
        state: torch.Tensor,
        p_act: int,
        f_own_act: int,
        f_ene_act: int,
    ) -> Dict[str, torch.Tensor]:
        return self._forward_core(state, p_act, f_own_act, f_ene_act, include_aux=self.use_aux_heads)

    def forward(self, state: torch.Tensor) -> Dict[str, torch.Tensor]:
        p_max = self.max_planets
        f_side = self.max_fleets_per_side
        valid_ch = state[:, 0, :, 0] > 0.5
        p_valid_full = valid_ch[:, :p_max]
        f_own_valid_full = valid_ch[:, p_max:p_max + f_side]
        f_ene_valid_full = valid_ch[:, p_max + f_side:p_max + 2 * f_side]

        counts_cpu = torch.stack([
            p_valid_full.sum(dim=1).max(),
            f_own_valid_full.sum(dim=1).max(),
            f_ene_valid_full.sum(dim=1).max(),
        ]).to(torch.device("cpu"))
        p_act = int(counts_cpu[0].item())
        f_own_act = int(counts_cpu[1].item())
        f_ene_act = int(counts_cpu[2].item())
        return self._forward_core(state, p_act, f_own_act, f_ene_act, include_aux=False)
