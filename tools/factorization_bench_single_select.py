#!/usr/bin/env python3
"""Offline apples-to-apples comparison of Action Factorizations for NO-MULTISELECT (single-select)
on exp_20p_etf_4l80_sim025_vs010_aux's late-stage replay buffer (~1,900-1,966 Elo):

  1. joint_pair     : Production bilinear + edge joint softmax over PASS + all legal (s, d)
  2. joint_pair_mlp : Pairwise-MLP joint softmax over PASS + all legal (s, d) [matched scorer]
  3. tgt_first      : Target-First P(PASS or d) * P_Cat(s | d)                [Arm 2]
  4. src_first      : Source-First P(PASS or s) * P_Cat(d | s)
  5. hybrid_tf_sf   : State-gated mixture alpha(x)*P_TF(s,d) + (1-alpha(x))*P_SF(s,d)
  6. tf_mix2        : Per-target 2-mix P(PASS or d) * sum_2 pi_m(d,x)*P_Cat^(m)(s | d)

Every factorization defines an EXACT normalized probability distribution over PASS + all legal
single-select (s, d) actions (sum_a P(a) = 1.000000), trained & evaluated on the exact same
joint NLL (-log P(a)) with tactical slice breakdowns:
  - PASS, Planet Send (Friendly Shuttle vs. Hostile/Neutral Attack), Fleet Redirect (Friendly vs. Hostile)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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

from minizero.network.py.entity_transformer_network import GalconEntityTransformerNetwork


def _http_json(url: str, payload: dict, timeout_s: float = 35.0) -> Optional[dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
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


class JointPairMLPHead(nn.Module):
    """Joint softmax over PASS + all legal (e, d) pairs scored by a pairwise MLP."""

    def __init__(self, d_model: int, hidden_dim: int, edge_hidden: int = 32):
        super().__init__()
        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        self.src_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.edge_fc = nn.Linear(edge_hidden, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, 1)
        self.fleet_bias = nn.Parameter(torch.zeros(1))

        for m in (self.pass_fc2, self.out_fc):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def log_probs(self, val_in, h_p, h_ent, e_ep_h, is_fleet_1d, pair_legal) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, e_act, p_act = pair_legal.shape
        h_global = self.glob_norm(self.glob_proj(val_in))
        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()  # (B, 1)

        h = F.relu(
            self.src_fc(h_ent).unsqueeze(2)
            + self.dst_fc(h_p).unsqueeze(1)
            + self.prod_fc(h_ent.unsqueeze(2) * h_p.unsqueeze(1))
            + self.edge_fc(e_ep_h)
        )
        pair_logits = self.out_fc(h).squeeze(-1).float() + self.fleet_bias.float() * is_fleet_1d.view(1, e_act, 1)
        pair_logits = pair_logits.masked_fill(~pair_legal, -1.0e4)
        all_lp = F.log_softmax(torch.cat([pass_logit, pair_logits.reshape(bsz, e_act * p_act)], dim=-1), dim=-1)
        return all_lp[:, 0], all_lp[:, 1:].reshape(bsz, e_act, p_act)


class TargetFirstSingleHead(nn.Module):
    """Exact normalized Target-First single-select: P(PASS or d) * P_Cat(s | d)."""

    def __init__(self, d_model: int, hidden_dim: int, edge_hidden: int = 32):
        super().__init__()
        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        self.tgt_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.tgt_out = nn.Linear(hidden_dim, 1)

        self.src_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.edge_fc = nn.Linear(edge_hidden, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, 1)
        self.fleet_bias = nn.Parameter(torch.zeros(1))

        for m in (self.pass_fc2, self.tgt_out, self.out_fc):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def log_probs(self, val_in, h_p, h_ent, e_ep_h, is_fleet_1d, pair_legal) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, e_act, p_act = pair_legal.shape
        h_global = self.glob_norm(self.glob_proj(val_in))
        legal_tgt = pair_legal.any(dim=1)  # (B, P)

        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        tgt_h = F.relu(self.tgt_p_fc(h_p) + self.tgt_g_fc(h_global).unsqueeze(1))
        tgt_logit = self.tgt_out(tgt_h).squeeze(-1).float().masked_fill(~legal_tgt, -1.0e4)
        all_tgt_lp = F.log_softmax(torch.cat([pass_logit, tgt_logit], dim=-1), dim=-1)
        lp_pass = all_tgt_lp[:, 0]
        lp_tgt = all_tgt_lp[:, 1:]  # (B, P)

        h = F.relu(
            self.src_fc(h_ent).unsqueeze(2)
            + self.dst_fc(h_p).unsqueeze(1)
            + self.prod_fc(h_ent.unsqueeze(2) * h_p.unsqueeze(1))
            + self.edge_fc(e_ep_h)
        )
        src_logits = self.out_fc(h).squeeze(-1).float() + self.fleet_bias.float() * is_fleet_1d.view(1, e_act, 1)
        src_logits = src_logits.masked_fill(~pair_legal, -1.0e4)
        lp_src_given_tgt = F.log_softmax(src_logits, dim=1)  # (B, E, P)
        lp_pair = (lp_tgt.unsqueeze(1) + lp_src_given_tgt).masked_fill(~pair_legal, -1.0e4)
        return lp_pass, lp_pair


class TargetFirstSingleMixHead(nn.Module):
    """Exact normalized Per-Target M-Mix single-select: P(PASS or d) * sum_m pi_m(d, x) * P_Cat^(m)(s | d)."""

    def __init__(self, d_model: int, hidden_dim: int, num_components: int = 2, edge_hidden: int = 32):
        super().__init__()
        self.m = num_components
        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        self.tgt_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.tgt_out = nn.Linear(hidden_dim, 1)

        self.mix_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.mix_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.mix_out = nn.Linear(hidden_dim, num_components)

        self.src_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.edge_fc = nn.Linear(edge_hidden, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, num_components)
        self.fleet_bias = nn.Parameter(torch.linspace(-1.0, 1.0, num_components))

        for m in (self.pass_fc2, self.tgt_out, self.mix_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.out_fc.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.out_fc.bias)

    def log_probs(self, val_in, h_p, h_ent, e_ep_h, is_fleet_1d, pair_legal) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, e_act, p_act = pair_legal.shape
        h_global = self.glob_norm(self.glob_proj(val_in))
        legal_tgt = pair_legal.any(dim=1)

        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        tgt_h = F.relu(self.tgt_p_fc(h_p) + self.tgt_g_fc(h_global).unsqueeze(1))
        tgt_logit = self.tgt_out(tgt_h).squeeze(-1).float().masked_fill(~legal_tgt, -1.0e4)
        all_tgt_lp = F.log_softmax(torch.cat([pass_logit, tgt_logit], dim=-1), dim=-1)
        lp_pass = all_tgt_lp[:, 0]
        lp_tgt = all_tgt_lp[:, 1:]  # (B, P)

        mix_h = F.relu(self.mix_p_fc(h_p) + self.mix_g_fc(h_global).unsqueeze(1))
        log_pi = F.log_softmax(self.mix_out(mix_h).float(), dim=-1)  # (B, P, M)

        h = F.relu(
            self.src_fc(h_ent).unsqueeze(2)
            + self.dst_fc(h_p).unsqueeze(1)
            + self.prod_fc(h_ent.unsqueeze(2) * h_p.unsqueeze(1))
            + self.edge_fc(e_ep_h)
        )
        # (B, E, P, M)
        src_logits = self.out_fc(h).float() + self.fleet_bias.float().view(1, 1, 1, self.m) * is_fleet_1d.view(1, e_act, 1, 1)
        src_logits = src_logits.masked_fill(~pair_legal.unsqueeze(-1), -1.0e4)
        lp_src_comp = F.log_softmax(src_logits, dim=1)  # (B, E, P, M)
        lp_src_given_tgt = torch.logsumexp(log_pi.unsqueeze(1) + lp_src_comp, dim=-1)  # (B, E, P)
        lp_pair = (lp_tgt.unsqueeze(1) + lp_src_given_tgt).masked_fill(~pair_legal, -1.0e4)
        return lp_pass, lp_pair


class SourceFirstSingleHead(nn.Module):
    """Exact normalized Source-First single-select: P(PASS or s) * P_Cat(d | s)."""

    def __init__(self, d_model: int, hidden_dim: int, edge_hidden: int = 32):
        super().__init__()
        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        self.src_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.src_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.src_out = nn.Linear(hidden_dim, 1)
        self.src_fleet_bias = nn.Parameter(torch.zeros(1))

        self.src_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.edge_fc = nn.Linear(edge_hidden, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, 1)

        for m in (self.pass_fc2, self.src_out, self.out_fc):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def log_probs(self, val_in, h_p, h_ent, e_ep_h, is_fleet_1d, pair_legal) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, e_act, p_act = pair_legal.shape
        h_global = self.glob_norm(self.glob_proj(val_in))
        legal_src = pair_legal.any(dim=2)  # (B, E)

        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        src_h = F.relu(self.src_e_fc(h_ent) + self.src_g_fc(h_global).unsqueeze(1))
        src_logit = self.src_out(src_h).squeeze(-1).float() + self.src_fleet_bias.float() * is_fleet_1d.view(1, e_act)
        src_logit = src_logit.masked_fill(~legal_src, -1.0e4)
        all_src_lp = F.log_softmax(torch.cat([pass_logit, src_logit], dim=-1), dim=-1)
        lp_pass = all_src_lp[:, 0]
        lp_src = all_src_lp[:, 1:]  # (B, E)

        h = F.relu(
            self.src_fc(h_ent).unsqueeze(2)
            + self.dst_fc(h_p).unsqueeze(1)
            + self.prod_fc(h_ent.unsqueeze(2) * h_p.unsqueeze(1))
            + self.edge_fc(e_ep_h)
        )
        dst_logits = self.out_fc(h).squeeze(-1).float().masked_fill(~pair_legal, -1.0e4)
        lp_dst_given_src = F.log_softmax(dst_logits, dim=2)  # (B, E, P)
        lp_pair = (lp_src.unsqueeze(2) + lp_dst_given_src).masked_fill(~pair_legal, -1.0e4)
        return lp_pass, lp_pair


class SingleSelectFactorizationModel(nn.Module):
    """Shared 4L x 80d fast bipartite Entity Transformer trunk + swappable single-select policy head."""

    def __init__(self, mode: str, d_model: int = 80, num_blocks: int = 4):
        super().__init__()
        self.mode = mode
        self.d_model = d_model
        self.base = GalconEntityTransformerNetwork(
            game_name=py.get_game_name(),
            num_input_channels=py.get_nn_num_input_channels(),
            input_channel_height=py.get_nn_input_channel_height(),
            input_channel_width=py.get_nn_input_channel_width(),
            num_hidden_channels=d_model,
            hidden_channel_height=py.get_nn_hidden_channel_height(),
            hidden_channel_width=py.get_nn_hidden_channel_width(),
            num_blocks=num_blocks,
            action_size=py.get_nn_action_size(),
            num_value_hidden_channels=64,
            discrete_value_size=py.get_nn_discrete_value_size(),
            max_planets=py.get_env_galcon_max_planets(),
            max_fleets_per_side=py.get_env_galcon_max_fleets_per_side(),
            policy_head_embed_dim=64,
            num_send_pcts=py.get_nn_num_send_pcts(),
            pair_action_size=py.get_nn_pair_action_size(),
            pct_head_hidden_dim=64,
            variant="fast",
            use_aux_heads=True,
            enable_multiselect=False,
        )
        # Drop unused production joint-pair params on non-joint_pair modes for fair parameter counting
        if mode != "joint_pair":
            for attr in (
                "send_src_proj", "send_dst_proj", "send_src_bias", "send_dst_bias", "send_edge_out",
                "redir_src_proj", "redir_dst_proj", "redir_src_bias", "redir_dst_bias", "redir_edge_out",
                "pass_fc1", "pass_norm", "pass_fc2", "f_policy_proj", "f_policy_norm",
            ):
                if hasattr(self.base, attr):
                    setattr(self.base, attr, None)

        self.head_main = None
        self.head_tf = None
        self.head_sf = None
        self.mix_gate = None
        if mode == "joint_pair":
            pass
        elif mode == "joint_pair_mlp":
            self.head_main = JointPairMLPHead(d_model, d_model, edge_hidden=32)
        elif mode == "tgt_first":
            self.head_main = TargetFirstSingleHead(d_model, d_model, edge_hidden=32)
        elif mode == "src_first":
            self.head_main = SourceFirstSingleHead(d_model, d_model, edge_hidden=32)
        elif mode == "tf_mix2":
            self.head_main = TargetFirstSingleMixHead(d_model, d_model, num_components=2, edge_hidden=32)
        elif mode == "hybrid_tf_sf":
            self.head_tf = TargetFirstSingleHead(d_model, d_model, edge_hidden=32)
            self.head_sf = SourceFirstSingleHead(d_model, d_model, edge_hidden=32)
            self.mix_gate = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            nn.init.zeros_(self.mix_gate[-1].weight)
            nn.init.zeros_(self.mix_gate[-1].bias)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward_trunk(self, state: torch.Tensor, p_act: int, f_own_act: int, f_ene_act: int):
        b = self.base
        bsz = state.shape[0]
        device = state.device
        dtype = state.dtype
        p_max = b.max_planets
        f_side = b.max_fleets_per_side
        f_act = f_own_act + f_ene_act
        has_fleets = f_act > 0

        turn_sign = (state[:, -2, 0, 0] - state[:, -1, 0, 0]).unsqueeze(1)
        ent = state[:, :b.ent_channels, :, 0].transpose(1, 2)
        p_raw = ent[:, :p_act, :]
        p_valid = p_raw[:, :, 0] > 0.5
        p_valid_f = p_valid.to(dtype)

        px, py_c, pr = p_raw[:, :, 1], p_raw[:, :, 2], p_raw[:, :, 8]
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
        if b.use_obs_edge:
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
            obs_feat = (b.obs_edge_scale * torch.log1p(detour_sec)) * pp_valid_f
            e_pp = torch.stack([dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f, obs_feat], dim=-1)
        else:
            e_pp = torch.stack([dx_pp, dy_pp, dist_pp, log_eta_pp, inv_eta_pp, dist_rel_pp, eye_p, pp_valid_f], dim=-1)
        e_pp_h = b.pp_edge_enc(e_pp)
        d_pp = 0.25 * flight_pp
        h_p = b.planet_in(p_raw[:, :, 3:b.ent_channels]) * p_valid.to(dtype).unsqueeze(-1)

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
            e_fp = torch.stack([dx_fp, dy_fp, dist_fp, log_eta_fp, inv_eta_fp, dist_rel_fp, cos_align, sin_align, is_tgt], dim=-1)
            e_fp_h = b.fp_edge_enc(e_fp)
            d_fp = 0.25 * flight_fp
            d_pf = d_fp.transpose(1, 2)
            f_node_feat = torch.cat([f_raw[:, :, 3:10], f_raw[:, :, 12:13], f_raw[:, :, 14:20]], dim=-1)
            h_f = b.fleet_in(f_node_feat) * f_valid.to(dtype).unsqueeze(-1)
        else:
            f_valid = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            ftgt = torch.full((bsz, 1), -1, device=device, dtype=torch.long)
            h_f = torch.zeros((bsz, 1, b.num_hidden_channels), device=device, dtype=h_p.dtype)
            e_fp_h = torch.zeros((bsz, 1, p_act, 32), device=device, dtype=e_pp_h.dtype)
            d_fp = torch.zeros((bsz, 1, p_act), device=device, dtype=dtype)
            d_pf = torch.zeros((bsz, p_act, 1), device=device, dtype=dtype)

        h_p, h_f = b.fast_trunk(h_p, h_f, e_pp_h, d_pp, e_fp_h, d_fp, d_pf, p_valid, f_valid, has_fleets)
        h_p = b.final_norm_p(h_p) * p_valid.to(h_p.dtype).unsqueeze(-1)
        if has_fleets:
            h_f = b.final_norm_f(h_f) * f_valid.to(h_f.dtype).unsqueeze(-1)

        hp_mean, hp_max = b._masked_mean_max(h_p, p_valid)
        if has_fleets:
            hf_mean, hf_max = b._masked_mean_max(h_f, f_valid)
        else:
            hf_mean = torch.zeros((bsz, b.num_hidden_channels), device=device, dtype=h_p.dtype)
            hf_max = torch.zeros((bsz, b.num_hidden_channels), device=device, dtype=h_p.dtype)
        val_in = torch.cat([hp_mean, hp_max, hf_mean, hf_max], dim=-1)
        val_h = F.relu(b.val_norm(b.val_fc1(val_in)))
        value = torch.tanh(b.val_fc2(val_h).float()) * turn_sign.float()
        aux_own_logit = b.aux_own_head(h_p).float().reshape(bsz, p_act, 3, 3)
        aux_prod_logit = b.aux_prod_head(val_in).float()

        # Shared pct_feat for conditional send-percentage head
        p_pol = F.relu(b.p_policy_norm(b.p_policy_proj(h_p))) * p_valid.to(h_p.dtype).unsqueeze(-1)
        pct_feat = torch.zeros((bsz, b.policy_ch + 4, p_max, 1), device=device, dtype=p_pol.dtype)
        pct_feat[:, :b.policy_ch, :p_act, 0] = p_pol.transpose(1, 2)
        pct_feat[:, b.policy_ch, :p_act, 0] = p_valid_f.to(p_pol.dtype)
        pct_feat[:, b.policy_ch + 1, :p_act, 0] = px.to(p_pol.dtype)
        pct_feat[:, b.policy_ch + 2, :p_act, 0] = py_c.to(p_pol.dtype)
        pct_feat[:, b.policy_ch + 3, :p_act, 0] = pr.to(p_pol.dtype)

        if f_own_act > 0:
            h_ent = torch.cat([h_p, h_f[:, :f_own_act, :]], dim=1)
            e_ep_h = torch.cat([e_pp_h, e_fp_h[:, :f_own_act, :, :]], dim=1)
            is_fleet_1d = torch.cat([
                torch.zeros((p_act,), device=device, dtype=torch.float32),
                torch.ones((f_own_act,), device=device, dtype=torch.float32),
            ], dim=0)
            f_own_valid = f_valid[:, :f_own_act]
            fleet_tgt_own = ftgt[:, :f_own_act]
        else:
            h_ent = h_p
            e_ep_h = e_pp_h
            is_fleet_1d = torch.zeros((p_act,), device=device, dtype=torch.float32)
            f_own_valid = None
            fleet_tgt_own = None

        p_is_mine = p_valid & (p_raw[:, :, 3] > 0.5)
        # In galcon.cpp: ch6 = log1p(ships / 25.0) / 3.0 -> ships >= 1.0 <=> ch6 >= 0.01307
        p_can_send = p_is_mine & (p_raw[:, :, 6] >= 0.0130)

        return {
            "val_in": val_in,
            "h_p": h_p,
            "h_f": h_f,
            "p_pol": p_pol,
            "p_valid": p_valid,
            "f_valid": f_valid,
            "has_fleets": has_fleets,
            "p_is_mine": p_is_mine,
            "p_can_send": p_can_send,
            "f_own_valid": f_own_valid,
            "fleet_tgt_own": fleet_tgt_own,
            "h_ent": h_ent,
            "e_pp_h": e_pp_h,
            "e_fp_h": e_fp_h,
            "e_ep_h": e_ep_h,
            "is_fleet_1d": is_fleet_1d,
            "pct_feat": pct_feat,
            "value": value,
            "aux_own_logit": aux_own_logit,
            "aux_prod_logit": aux_prod_logit,
        }

    def joint_pair_log_probs(self, tr: dict, p_act: int, f_own_act: int, pair_legal: torch.Tensor):
        b = self.base
        bsz = tr["h_p"].shape[0]
        device = tr["h_p"].device
        p_pol = tr["p_pol"]
        p_pol_mean, p_pol_max = b._masked_mean_max(p_pol, tr["p_valid"])
        if tr["has_fleets"]:
            f_pol = F.relu(b.f_policy_norm(b.f_policy_proj(tr["h_f"]))) * tr["f_valid"].to(tr["h_f"].dtype).unsqueeze(-1)
            f_pol_mean, f_pol_max = b._masked_mean_max(f_pol, tr["f_valid"])
        else:
            f_pol = torch.zeros((bsz, 1, b.policy_ch), device=device, dtype=p_pol.dtype)
            f_pol_mean = torch.zeros((bsz, b.policy_ch), device=device, dtype=p_pol.dtype)
            f_pol_max = torch.zeros((bsz, b.policy_ch), device=device, dtype=p_pol.dtype)

        pass_in = torch.cat([p_pol_mean, p_pol_max, f_pol_mean, f_pol_max], dim=-1)
        pass_logit = b.pass_fc2(F.relu(b.pass_norm(b.pass_fc1(pass_in)))).float()  # (B, 1)

        u_send = b.send_src_proj(p_pol)
        v_send = b.send_dst_proj(p_pol)
        send_act = (
            torch.matmul(u_send, v_send.transpose(-2, -1)) * b.pair_scale
            + b.send_src_bias(p_pol)
            + b.send_dst_bias(p_pol).transpose(-2, -1)
            + b.send_edge_out(tr["e_pp_h"]).squeeze(-1)
        ).float()

        if f_own_act > 0:
            f_own_pol = f_pol[:, :f_own_act, :]
            e_fp_h_own = tr["e_fp_h"][:, :f_own_act, :, :]
            u_red = b.redir_src_proj(f_own_pol)
            v_red = b.redir_dst_proj(p_pol)
            redir_act = (
                torch.matmul(u_red, v_red.transpose(-2, -1)) * b.pair_scale
                + b.redir_src_bias(f_own_pol)
                + b.redir_dst_bias(p_pol).transpose(-2, -1)
                + b.redir_edge_out(e_fp_h_own).squeeze(-1)
            ).float()
            pair_logits = torch.cat([send_act, redir_act], dim=1)  # (B, E_act, P_act)
        else:
            pair_logits = send_act

        e_act = p_act + f_own_act
        pair_logits = pair_logits.masked_fill(~pair_legal, -1.0e4)
        all_lp = F.log_softmax(torch.cat([pass_logit, pair_logits.reshape(bsz, e_act * p_act)], dim=-1), dim=-1)
        return all_lp[:, 0], all_lp[:, 1:].reshape(bsz, e_act, p_act)


def compute_single_select_loss(
    model: SingleSelectFactorizationModel,
    batch,
    use_bf16: bool,
    collect_slices: bool = False,
):
    features, _, label_policy, label_value, _, loss_scale, _, pct_batch, entity_counts, aux_batch, _ = batch
    p_act, f_own_act, f_ene_act = entity_counts
    p_max = model.base.max_planets
    f_side = model.base.max_fleets_per_side
    bsz = features.shape[0]
    device = features.device
    e_act = p_act + f_own_act

    # Slice target policy distribution from full (B, 1 + P_max*P_max + F_side*P_max) to active (B, 1 + E_act*P_act)
    pol_full = label_policy[:, 0].float()
    t_pass = pol_full[:, 0]  # (B,)
    t_send = pol_full[:, 1:1 + p_max * p_max].view(bsz, p_max, p_max)[:, :p_act, :p_act]
    if f_own_act > 0:
        t_redir = pol_full[:, 1 + p_max * p_max:1 + p_max * p_max + f_side * p_max].view(bsz, f_side, p_max)[:, :f_own_act, :p_act]
        t_pair = torch.cat([t_send, t_redir], dim=1)  # (B, E_act, P_act)
    else:
        t_pair = t_send  # (B, P_act, P_act)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        tr = model.forward_trunk(features, p_act, f_own_act, f_ene_act)

    # Exact unified legal mask (B, E_act, P_act) shared identically across all 6 modes
    eye_p = torch.eye(p_act, device=device, dtype=torch.bool).unsqueeze(0)
    send_legal = tr["p_can_send"].unsqueeze(2) & tr["p_valid"].unsqueeze(1) & (~eye_p)
    if f_own_act > 0:
        p_ids = torch.arange(p_act, device=device, dtype=torch.long).view(1, 1, p_act)
        redir_legal = tr["f_own_valid"].unsqueeze(2) & tr["p_valid"].unsqueeze(1) & (tr["fleet_tgt_own"].unsqueeze(2) != p_ids)
        pair_legal = torch.cat([send_legal, redir_legal], dim=1)
    else:
        pair_legal = send_legal
    # Defensive union with non-zero target pairs (guards any floating-point edge near ships==1.0)
    pair_legal = pair_legal | (t_pair > 1e-8)

    mix_alpha_mean = 0.5
    gate_logit = None
    if model.mode == "joint_pair":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            lp_pass, lp_pair = model.joint_pair_log_probs(tr, p_act, f_own_act, pair_legal)
    else:
        val_in = tr["val_in"].float()
        h_p = tr["h_p"].float()
        h_ent = tr["h_ent"].float()
        e_ep_h = tr["e_ep_h"].float()
        is_fl = tr["is_fleet_1d"].float()
        if model.mode in ("joint_pair_mlp", "tgt_first", "src_first", "tf_mix2"):
            lp_pass, lp_pair = model.head_main.log_probs(val_in, h_p, h_ent, e_ep_h, is_fl, pair_legal)
        else:  # hybrid_tf_sf
            lp_pass_tf, lp_pair_tf = model.head_tf.log_probs(val_in, h_p, h_ent, e_ep_h, is_fl, pair_legal)
            lp_pass_sf, lp_pair_sf = model.head_sf.log_probs(val_in, h_p, h_ent, e_ep_h, is_fl, pair_legal)
            gate_logit = model.mix_gate(val_in).squeeze(-1).float()
            log_a = F.logsigmoid(gate_logit)
            log_1ma = F.logsigmoid(-gate_logit)
            lp_pass = torch.logaddexp(log_a + lp_pass_tf, log_1ma + lp_pass_sf)
            lp_pair = torch.logaddexp(log_a[:, None, None] + lp_pair_tf, log_1ma[:, None, None] + lp_pair_sf)
            lp_pair = lp_pair.masked_fill(~pair_legal, -1.0e4)
            mix_alpha_mean = float(torch.sigmoid(gate_logit).detach().mean().item())

    # Exact soft MCTS NLL on (s, d) / PASS
    policy_mask = ((t_pass + t_pair.sum(dim=(1, 2))) > 1e-6).to(dtype=loss_scale.dtype)
    nll_sd_per_sample = -(t_pass * lp_pass + (t_pair * lp_pair).sum(dim=(1, 2)))
    loss_pol_sd = (nll_sd_per_sample * loss_scale * policy_mask).mean()

    # Shared conditional send-percentage head P(q | src_p, dst_p) (exact cross-entropy)
    pct_pair_idx, pct_pair_weight, pct_target = pct_batch
    src_idx = torch.div(pct_pair_idx, p_max, rounding_mode="floor")
    dst_idx = pct_pair_idx % p_max
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        pct_logits = model.base.score_pct(tr["pct_feat"], src_idx, dst_idx).float()
    pct_lp = F.log_softmax(pct_logits, dim=-1)
    nll_pct_per_pair = -(pct_target.float() * pct_lp).sum(dim=-1)
    loss_pol_pct = ((nll_pct_per_pair * pct_pair_weight.float()).sum(dim=-1) * loss_scale * policy_mask).mean()

    # Value + aux losses (identical to vs010_aux)
    loss_val = (F.mse_loss(tr["value"], label_value[:, 0], reduction="none").squeeze(1) * loss_scale).mean()
    aux_own_t, aux_prod_t = aux_batch
    own_target = aux_own_t[:, :p_act, :].to(torch.long)
    ce_own = F.cross_entropy(
        tr["aux_own_logit"].reshape(-1, 3), own_target.reshape(-1), ignore_index=-1, reduction="none"
    ).view(bsz, p_act, 3)
    own_valid_f = (own_target >= 0).to(ce_own.dtype)
    loss_aux_own = (((ce_own * own_valid_f).sum(dim=(1, 2)) / own_valid_f.sum(dim=(1, 2)).clamp_min(1.0)) * loss_scale).mean()
    loss_aux_prod = (F.binary_cross_entropy_with_logits(tr["aux_prod_logit"], aux_prod_t, reduction="none").mean(dim=1) * loss_scale).mean()

    loss = loss_pol_sd + loss_pol_pct + 0.1 * loss_val + 0.2 * loss_aux_own + 0.05 * loss_aux_prod

    metrics = {
        "total": float(loss.detach().item()),
        "nll_full": float((loss_pol_sd + loss_pol_pct).detach().item()),
        "nll_sd": float(loss_pol_sd.detach().item()),
        "nll_pct": float(loss_pol_pct.detach().item()),
        "val": float(loss_val.detach().item()),
        "aux_own": float(loss_aux_own.detach().item()),
        "mix_alpha": mix_alpha_mean,
    }

    slices = None
    if collect_slices:
        with torch.no_grad():
            pm_bool = policy_mask > 0.5
            flat_t = torch.cat([t_pass.unsqueeze(1), t_pair.reshape(bsz, e_act * p_act)], dim=-1)
            flat_lp = torch.cat([lp_pass.unsqueeze(1), lp_pair.reshape(bsz, e_act * p_act)], dim=-1)
            top1_idx = flat_t.argmax(dim=-1)  # (B,)
            pred_idx = flat_lp.argmax(dim=-1)
            top1_nll = -torch.gather(flat_lp, 1, top1_idx.unsqueeze(-1)).squeeze(-1)
            top1_hit = (pred_idx == top1_idx).float()

            is_pass = top1_idx == 0
            pair_flat = (top1_idx - 1).clamp(min=0)
            src_e = torch.div(pair_flat, p_act, rounding_mode="floor")
            dst_p = pair_flat % p_act
            is_planet = (~is_pass) & (src_e < p_act)
            is_fleet = (~is_pass) & (src_e >= p_act)
            dst_is_mine = torch.gather(tr["p_is_mine"], 1, dst_p.unsqueeze(-1)).squeeze(-1)

            masks = {
                "all_top1": pm_bool,
                "pass": pm_bool & is_pass,
                "p_send": pm_bool & is_planet,
                "fr_shuttle": pm_bool & is_planet & dst_is_mine,
                "hos_send": pm_bool & is_planet & (~dst_is_mine),
                "fl_redir": pm_bool & is_fleet,
                "fr_fl": pm_bool & is_fleet & dst_is_mine,
                "hos_fl": pm_bool & is_fleet & (~dst_is_mine),
            }
            slices = {}
            for sname, smask in masks.items():
                cnt = int(smask.sum().item())
                s_nll = float(top1_nll[smask].sum().item()) if cnt > 0 else 0.0
                s_acc = float(top1_hit[smask].sum().item()) if cnt > 0 else 0.0
                slices[sname] = (cnt, s_nll, s_acc)
            if model.mode == "hybrid_tf_sf" and gate_logit is not None:
                alpha_v = torch.sigmoid(gate_logit.detach())
                for sname in ("pass", "p_send", "fr_shuttle", "hos_send", "fl_redir", "fr_fl", "hos_fl"):
                    smask = masks[sname]
                    cnt = int(smask.sum().item())
                    slices[f"alpha_{sname}"] = (cnt, float(alpha_v[smask].sum().item()) if cnt > 0 else 0.0, 0.0)
    return loss, metrics, slices


def verify_exact_normalization(device):
    """Brute-force verify sum_a P(a) == 1.000000 for all 6 single-select factorizations."""
    print("[verify] Running brute-force exact normalization check (sum_a P(a) == 1.0)...", flush=True)
    in_c = py.get_nn_num_input_channels()
    in_h = py.get_nn_input_channel_height()
    in_w = py.get_nn_input_channel_width()
    p_max = py.get_env_galcon_max_planets()
    feat = torch.zeros((1, in_c, in_h, in_w), device=device)
    feat[0, -2, :, :] = 1.0
    for i, (x, y, mine, ships_f) in enumerate([(0.2, 0.2, 1.0, 0.3), (0.5, 0.3, 1.0, 0.2), (0.8, 0.7, 0.0, 0.15)]):
        feat[0, 0, i, 0] = 1.0
        feat[0, 1, i, 0] = x
        feat[0, 2, i, 0] = y
        feat[0, 3, i, 0] = mine
        feat[0, 4, i, 0] = 1.0 - mine
        feat[0, 6, i, 0] = ships_f
        feat[0, 8, i, 0] = 0.3
    fi = p_max + 0
    feat[0, 0, fi, 0] = 1.0
    feat[0, 1, fi, 0] = 0.4
    feat[0, 2, fi, 0] = 0.5
    feat[0, 6, fi, 0] = 0.2
    feat[0, 10, fi, 0] = 1.0
    feat[0, 13, fi, 0] = 2.0

    p_act, f_own_act = 3, 1
    eye_p = torch.eye(p_act, device=device, dtype=torch.bool).unsqueeze(0)

    for mode in ("joint_pair", "joint_pair_mlp", "tgt_first", "src_first", "tf_mix2", "hybrid_tf_sf"):
        torch.manual_seed(7)
        m = SingleSelectFactorizationModel(mode, d_model=80, num_blocks=2).to(device).eval()
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim >= 1:
                    p.add_(torch.randn_like(p) * 0.15)
            tr = m.forward_trunk(feat, p_act, f_own_act, 0)
            p_ids = torch.arange(p_act, device=device, dtype=torch.long).view(1, 1, p_act)
            send_legal = tr["p_can_send"].unsqueeze(2) & tr["p_valid"].unsqueeze(1) & (~eye_p)
            redir_legal = tr["f_own_valid"].unsqueeze(2) & tr["p_valid"].unsqueeze(1) & (tr["fleet_tgt_own"].unsqueeze(2) != p_ids)
            pair_legal = torch.cat([send_legal, redir_legal], dim=1)
            if mode == "joint_pair":
                lp_pass, lp_pair = m.joint_pair_log_probs(tr, p_act, f_own_act, pair_legal)
            elif mode == "hybrid_tf_sf":
                lp1, lpr1 = m.head_tf.log_probs(tr["val_in"].float(), tr["h_p"].float(), tr["h_ent"].float(), tr["e_ep_h"].float(), tr["is_fleet_1d"].float(), pair_legal)
                lp2, lpr2 = m.head_sf.log_probs(tr["val_in"].float(), tr["h_p"].float(), tr["h_ent"].float(), tr["e_ep_h"].float(), tr["is_fleet_1d"].float(), pair_legal)
                gl = m.mix_gate(tr["val_in"].float()).squeeze(-1)
                lp_pass = torch.logaddexp(F.logsigmoid(gl) + lp1, F.logsigmoid(-gl) + lp2)
                lp_pair = torch.logaddexp(F.logsigmoid(gl)[:, None, None] + lpr1, F.logsigmoid(-gl)[:, None, None] + lpr2).masked_fill(~pair_legal, -1.0e4)
            else:
                lp_pass, lp_pair = m.head_main.log_probs(tr["val_in"].float(), tr["h_p"].float(), tr["h_ent"].float(), tr["e_ep_h"].float(), tr["is_fleet_1d"].float(), pair_legal)
            total_prob = float(lp_pass.exp().sum().item() + lp_pair[pair_legal].exp().sum().item())
            print(f"  {mode:15s}: sum_a P(a) = {total_prob:.6f}", flush=True)
            assert abs(total_prob - 1.0) < 1e-4, f"Normalization failed for {mode}: {total_prob}"
    print("[verify] ALL 6 SINGLE-SELECT FACTORIZATIONS EXACTLY NORMALIZED (sum_a P(a) == 1.000000)!", flush=True)


def _move_batch(batch, device):
    features, af, lp, lv, lr_t, ls, si, pb, ec, aux_b, ms_b = batch
    return (
        features.to(device, non_blocking=True),
        af,
        lp.to(device, non_blocking=True),
        lv.to(device, non_blocking=True),
        lr_t,
        ls.to(device, non_blocking=True),
        si,
        tuple(t.to(device, non_blocking=True) for t in pb) if pb is not None else None,
        ec,
        tuple(t.to(device, non_blocking=True) for t in aux_b) if aux_b is not None else None,
        ms_b,
    )


@torch.no_grad()
def eval_val(model, val_batches_cpu, device):
    model.eval()
    acc_m: Dict[str, float] = {}
    acc_s: Dict[str, List[float]] = {}
    for b_cpu in val_batches_cpu:
        b_gpu = _move_batch(b_cpu, device)
        _, m, sl = compute_single_select_loss(model, b_gpu, use_bf16=True, collect_slices=True)
        for k, v in m.items():
            acc_m[k] = acc_m.get(k, 0.0) + v
        for sk, (cnt, s_nll, s_acc) in sl.items():
            if sk not in acc_s:
                acc_s[sk] = [0, 0.0, 0.0]
            acc_s[sk][0] += cnt
            acc_s[sk][1] += s_nll
            acc_s[sk][2] += s_acc
    n = max(1, len(val_batches_cpu))
    model.train()
    out_m = {k: v / n for k, v in acc_m.items()}
    out_s = {
        sk: {
            "n": int(v[0]),
            "nll": (v[1] / v[0]) if v[0] > 0 else 0.0,
            "acc": (v[2] / v[0]) if v[0] > 0 else 0.0,
        }
        for sk, v in acc_s.items()
    }
    return out_m, out_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run-dir", default="/home/evan/minizero_runs/exp_20p_etf_4l80_sim025_vs010_aux")
    ap.add_argument("--out-dir", default="/home/evan/minizero_runs/fact_bench_single_select")
    ap.add_argument("--train-start", type=int, default=1000)
    ap.add_argument("--train-end", type=int, default=1199)
    ap.add_argument("--val-start", type=int, default=1210)
    ap.add_argument("--val-end", type=int, default=1259)
    ap.add_argument("--val-batches", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--chunk-steps", type=int, default=250)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--hub-url", default="http://127.0.0.1:8788")
    ap.add_argument("--yield-s", type=float, default=0.5)
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_cfg = Path(args.src_run_dir) / "exp_20p_etf_4l80_sim025_vs010_aux.cfg"
    base_cfg_txt = src_cfg.read_text(encoding="utf-8")
    bench_cfg = out_dir / "bench.cfg"
    lines = []
    for line in base_cfg_txt.splitlines():
        if line.startswith("zero_replay_buffer="):
            lines.append("zero_replay_buffer=200")
        elif line.startswith("learner_num_thread="):
            lines.append("learner_num_thread=6")
        else:
            lines.append(line)
    bench_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    py.load_config_file(str(bench_cfg))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. Exact normalization check inside brief OP gate
    tok = acquire_op_gate(args.hub_url, "fact_bench_ss_verify")
    try:
        with mz_train._GpuProcessLock.hold(device):
            verify_exact_normalization(device)
    finally:
        release_op_gate(args.hub_url, tok)

    # 2. Load fixed held-out val batches
    print(f"[fact_bench_ss] Loading held-out VAL SGFs {args.val_start}..{args.val_end}...", flush=True)
    val_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    val_loader.load_data(args.src_run_dir, args.val_start, args.val_end)
    val_batches_cpu = []
    for batch in val_loader.iter_batches(args.val_batches, torch.device("cpu"), prefetch=False):
        f, af, lp, lv, lrt, ls, si, pb, ec, ab, mb = batch
        val_batches_cpu.append((
            f.clone(), af, lp.clone(), lv.clone(), lrt, ls.clone(), si,
            tuple(t.clone() for t in pb) if pb is not None else None,
            ec,
            tuple(t.clone() for t in ab) if ab is not None else None,
            mb,
        ))
    del val_loader
    gc.collect()
    print(f"[fact_bench_ss] Cached {len(val_batches_cpu)} fixed val batches ({len(val_batches_cpu)*py.get_batch_size()} pos).", flush=True)

    # 3. Load train SGFs
    print(f"[fact_bench_ss] Loading TRAIN SGFs {args.train_start}..{args.train_end}...", flush=True)
    train_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    train_loader.load_data(args.src_run_dir, args.train_start, args.train_end)

    modes = [
        ("joint_pair", "Production Bilinear+Edge Joint Softmax over PASS + (s, d)"),
        ("joint_pair_mlp", "Pairwise-MLP Joint Softmax over PASS + (s, d)"),
        ("tgt_first", "Target-First Single-Select: P(PASS or d) * P_Cat(s | d)"),
        ("src_first", "Source-First Single-Select: P(PASS or s) * P_Cat(d | s)"),
        ("tf_mix2", "Per-Target 2-Mix Single-Select: P(d) * sum_2 pi_m(d,x)*P_Cat^(m)(s|d)"),
        ("hybrid_tf_sf", "Hybrid Mixture: alpha(x)*P_TF(s,d) + (1-alpha(x))*P_SF(s,d)"),
    ]
    sel_modes = [s.strip() for s in args.only.split(",") if s.strip()]
    modes = [m for m in modes if not sel_modes or m[0] in sel_modes]

    results_path = out_dir / "results.jsonl"
    for mode, desc in modes:
        print(f"\n==================== {mode}: {desc} ====================", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        model = SingleSelectFactorizationModel(mode, d_model=80, num_blocks=4).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(mz_train._build_optimizer_param_groups(model, 0.01), lr=args.lr, fused=(device.type == "cuda"))

        step = 0
        t_start = time.perf_counter()
        step_times = []
        history = []
        final_slices = {}
        while step < args.steps:
            chunk = min(args.chunk_steps, args.steps - step)
            tok = acquire_op_gate(args.hub_url, f"fact_bench_ss_{mode}")
            try:
                with mz_train._GpuProcessLock.hold(device):
                    model.train()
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
                        loss, _, _ = compute_single_select_loss(model, batch, use_bf16=True, collect_slices=False)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        opt.step()
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        step_times.append(dt * 1000.0)
                        mz_train._OP_GPU_PACER.after_step(device, dt, already_synced=True)

                        if step % args.eval_every == 0 or step == args.steps:
                            vm, vs = eval_val(model, val_batches_cpu, device)
                            vm["step"] = step
                            history.append(vm)
                            final_slices = vs
                            print(
                                f"  [{mode}] step={step:4d} | nll_full={vm['nll_full']:.4f} nll_sd={vm['nll_sd']:.4f} "
                                f"nll_pct={vm['nll_pct']:.4f} val={vm['val']:.4f} | top1={vs['all_top1']['nll']:.4f} "
                                f"acc={vs['all_top1']['acc']*100:.1f}% (pass={vs['pass']['nll']:.3f} psnd={vs['p_send']['nll']:.3f} "
                                f"sh={vs['fr_shuttle']['nll']:.3f} hos={vs['hos_send']['nll']:.3f} fl={vs['fl_redir']['nll']:.3f})",
                                flush=True,
                            )
            finally:
                release_op_gate(args.hub_url, tok)
            if args.yield_s > 0 and step < args.steps:
                time.sleep(args.yield_s)

        wall_s = time.perf_counter() - t_start
        tr_ms = float(np.median(step_times[50:] if len(step_times) > 50 else step_times))
        rec = {
            "mode": mode,
            "desc": desc,
            "params": n_params,
            "train_ms_step": round(tr_ms, 2),
            "wall_s": round(wall_s, 1),
            "final": history[-1],
            "slices": final_slices,
            "history": history,
        }
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    by_mode = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_mode[r["mode"]] = r
    combined = list(by_mode.values())
    print("\n==================== SINGLE-SELECT EXACT JOINT NLL SUMMARY (lower is better) ====================", flush=True)
    hdr = f"{'Mode':15s} {'Params':>7s} {'TrMS':>5s} | {'MCTS_SD':>7s} {'Top1_SD':>7s} {'Acc%':>5s} | {'PASS':>6s} {'P_Snd':>6s} {'FrSh':>6s} {'HosSnd':>6s} {'FlRed':>6s} {'FrFl':>6s} {'HosFl':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in sorted(combined, key=lambda x: x["final"]["nll_sd"]):
        m, s = r["final"], r["slices"]
        print(
            f"{r['mode']:15s} {r['params']/1e3:6.1f}k {r['train_ms_step']:5.1f} | "
            f"{m['nll_sd']:7.4f} {s['all_top1']['nll']:7.4f} {s['all_top1']['acc']*100:5.1f} | "
            f"{s['pass']['nll']:6.3f} {s['p_send']['nll']:6.3f} {s['fr_shuttle']['nll']:6.3f} {s['hos_send']['nll']:6.3f} "
            f"{s['fl_redir']['nll']:6.3f} {s['fr_fl']['nll']:6.3f} {s['hos_fl']['nll']:6.3f}",
            flush=True,
        )
    if "hybrid_tf_sf" in by_mode:
        hr = by_mode["hybrid_tf_sf"]
        print("\n=== hybrid_tf_sf Learned Gate alpha (TF weight vs 1-alpha SF) ===", flush=True)
        for k, v in hr["slices"].items():
            if k.startswith("alpha_"):
                print(f"  {k:22s}: alpha_TF = {v['nll']:.3f}  (n={v['n']})", flush=True)


if __name__ == "__main__":
    main()
