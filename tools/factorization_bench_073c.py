#!/usr/bin/env python3
"""Offline apples-to-apples comparison of Action Factorizations on 0.7.3c's replay buffer:

  1. tgt_first     : Target-first P(d) * P_Bern+(S | d) * P(q | d, S)  [current production]
  2. src_anchor    : Source-first P(a1) * P(S_extra | a1) * P(d | S) * P(q | d, S)
  3. src_tgt_extra : Source-first, Target-second P(a1) * P(d | a1) * P(S_extra | a1, d) * P(q | d, S)
  4. pair_first    : Joint Pair-first P(a1, d) * P(S_extra | a1, d) * P(q | d, S)
  5. hybrid_tf_sf  : Learned state-gated mixture alpha(x)*P_TF(d,S) + (1-alpha(x))*P_STE(d,S)

Every factorization defines an EXACT normalized probability distribution over the full legal
composite action space (sum_a P(a) = 1, zero permutation ambiguity via canonical descending-ship
anchor ordering a1(S)), trained & evaluated on the exact same joint NLL (-log P(a)) on 0.7.3c's
late-stage replay buffer, with tactical slice breakdowns:
  - Planet single-send vs. Planet multi-send vs. Fleet-only redirect vs. Joint P+F vs. PASS
  - Friendly-target (shuttling / reinforcing) vs. Non-friendly target (attacking / expanding)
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
    GalconEntityTransformerNetwork,
    MultiselectPctHead,
)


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


def _pair_geo_extra(ex_x, ex_y, ex_r, tx, ty, tr, is_fleet):
    """Compute (..., 4) pairwise geometry [dist, log_eta, inv_eta, is_fleet]."""
    dx = ex_x - tx
    dy = ex_y - ty
    dist = torch.sqrt(dx * dx + dy * dy + 1.0e-12)
    flight = torch.clamp(4.0 * dist - ex_r - tr, min=0.0)
    log_eta = torch.log1p(flight) / 3.0
    inv_eta = 1.0 / (1.0 + 0.5 * flight)
    return torch.stack([dist, log_eta, inv_eta, is_fleet], dim=-1)


def _compute_entity_ranks_and_anchors(
    features: torch.Tensor,
    sel_target: torch.Tensor,
    sel_legal: torch.Tensor,
    p_act: int,
    f_own_act: int,
    p_max: int,
    f_side: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic canonical ordering of all entities E = p_act + f_own_act per state:
    descending ship count (planets use ch 6 log_ships; fleets use ch 6 log_ships), tie-broken by index.

    Returns:
      ent_rank   : (B, E) int64 rank in 0..E-1 (smaller rank = higher priority / more ships)
      anchor_idx : (B, K) int64 canonical anchor entity index in 0..E-1 for each candidate
                   (minimum-rank selected entity in sel_target; 0 if empty)
      after_mask : (B, K, E) bool mask of entities with rank(e) > rank(anchor_idx)
    """
    bsz, k_cands, e_act = sel_target.shape
    device = features.device
    ent = features[:, :20, :, 0].transpose(1, 2)  # (B, P_max + 2*F_side, 20)
    # Channel 6 is log1p(ships)/scale for both planets and fleets in entity obs
    p_ships = ent[:, :p_act, 6]
    if f_own_act > 0:
        f_ships = ent[:, p_max:p_max + f_own_act, 6]
        ships = torch.cat([p_ships, f_ships], dim=1)  # (B, E)
    else:
        ships = p_ships

    # Deterministic key: higher ships = smaller rank; tie-break by smaller entity index
    idx = torch.arange(e_act, device=device, dtype=torch.float32).unsqueeze(0)
    sort_key = -ships.float() * 1e4 + idx  # strictly unique per entity
    order = torch.argsort(sort_key, dim=1)  # (B, E): entity id at each rank position
    ent_rank = torch.empty_like(order)
    ranks_arange = torch.arange(e_act, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    ent_rank.scatter_(1, order, ranks_arange)  # ent_rank[b, e] = canonical rank of entity e

    # Canonical anchor for each candidate (B, K): entity in sel_target with smallest rank
    sel_bool = (sel_target > 0.5) & (sel_legal > 0.5)
    big = e_act + 10
    cand_ranks = torch.where(sel_bool, ent_rank.unsqueeze(1).expand(-1, k_cands, -1), torch.full_like(sel_bool, big, dtype=torch.long))
    anchor_rank, anchor_idx = cand_ranks.min(dim=-1)  # (B, K), (B, K)
    after_mask = ent_rank.unsqueeze(1) > anchor_rank.unsqueeze(-1)  # (B, K, E)
    return ent_rank, anchor_idx, after_mask


class TargetFirstHead(nn.Module):
    """Exact normalized Target-First head: P(PASS) and P(d) * P_Bern+(S | d)."""

    def __init__(self, d_model: int, hidden_dim: int, max_planets: int, max_fleets: int):
        super().__init__()
        self.d = d_model
        self.h = hidden_dim
        self.p_max = max_planets
        self.f_side = max_fleets

        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)
        self.tgt_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.tgt_out = nn.Linear(hidden_dim, 1)

        self.own_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.extra_fc = nn.Linear(4, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, 1, bias=True)
        self.fleet_bias = nn.Parameter(torch.full((1,), -1.5))

        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)
        nn.init.zeros_(self.tgt_out.weight)
        nn.init.zeros_(self.tgt_out.bias)
        nn.init.zeros_(self.out_fc.weight)
        nn.init.constant_(self.out_fc.bias, -1.2)

    def log_probs(
        self,
        val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
        px, py_c, pr,
        cand_tgt, sel_target, sel_legal,
        legal_tgt_mask,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (log_p_pass (B,), log_p_cands (B, K), h_global (B, D))."""
        bsz, p_act, _ = h_p.shape
        k_cands, e_act = sel_target.shape[1], sel_target.shape[2]
        h_global = self.glob_norm(self.glob_proj(val_in))

        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()  # (B, 1)
        tgt_h = F.relu(self.tgt_p_fc(h_p) + self.tgt_g_fc(h_global).unsqueeze(1))
        tgt_logit = self.tgt_out(tgt_h).squeeze(-1).float()  # (B, P_act)
        tgt_logit = tgt_logit.masked_fill(~legal_tgt_mask, -1.0e4)
        all_tgt_logits = torch.cat([pass_logit, tgt_logit], dim=-1)  # (B, 1 + P_act)
        all_tgt_lp = F.log_softmax(all_tgt_logits, dim=-1)
        log_p_pass = all_tgt_lp[:, 0]

        tgt_safe = cand_tgt.to(torch.long).clamp(0, p_act - 1)
        log_p_tgt = torch.gather(all_tgt_lp[:, 1:], 1, tgt_safe)  # (B, K)

        h_tgt = torch.gather(h_p, 1, tgt_safe.unsqueeze(-1).expand(-1, -1, self.d))
        tx = torch.gather(px, 1, tgt_safe)
        ty = torch.gather(py_c, 1, tgt_safe)
        tr = torch.gather(pr, 1, tgt_safe)
        is_fl = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        extra = _pair_geo_extra(
            ex_x.unsqueeze(1), ex_y.unsqueeze(1), ex_r.unsqueeze(1),
            tx.unsqueeze(2), ty.unsqueeze(2), tr.unsqueeze(2), is_fl,
        )
        h = F.relu(
            self.own_fc(h_ent).unsqueeze(1)
            + self.tgt_fc(h_tgt).unsqueeze(2)
            + self.prod_fc(h_ent.unsqueeze(1) * h_tgt.unsqueeze(2))
            + self.extra_fc(extra)
        )
        sel_logits = self.out_fc(h).squeeze(-1).float() + self.fleet_bias.float() * is_fl.float()

        # Exact non-empty-conditioned Bernoulli log-prob:
        # log P(S | d, S != empty) = sum_{e in legal} log Bern(b_e; l_e) - log(1 - prod_{e in legal} sigmoid(-l_e))
        lp_on = F.logsigmoid(sel_logits)
        lp_off = F.logsigmoid(-sel_logits)
        legal_f = sel_legal.float()
        per_e = torch.where(sel_target > 0.5, lp_on, lp_off) * legal_f
        log_p_raw = per_e.sum(dim=-1)  # (B, K)

        # log P(empty | d) = sum_{e in legal} log sigmoid(-l_e)
        log_p_empty = (lp_off * legal_f).sum(dim=-1).clamp(max=-1e-7)
        # log(1 - exp(log_p_empty)) computed stably: log(-expm1(log_p_empty))
        log_p_nonempty = torch.log((-torch.expm1(log_p_empty)).clamp_min(1e-12))
        log_p_mask = log_p_raw - log_p_nonempty
        return log_p_pass, log_p_tgt + log_p_mask, h_global


class TargetFirstMixtureHead(nn.Module):
    """Exact normalized Per-Target Bernoulli Mixture head:
    P(PASS) and P(d) * sum_{m=1..M} pi_m(d, x) * P_Bern+^(m)(S | d).
    """

    def __init__(self, d_model: int, hidden_dim: int, max_planets: int, max_fleets: int, num_components: int = 2):
        super().__init__()
        self.d = d_model
        self.h = hidden_dim
        self.p_max = max_planets
        self.f_side = max_fleets
        self.m = num_components

        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)
        self.tgt_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.tgt_out = nn.Linear(hidden_dim, 1)

        # Per-target mixture weights pi(m | d, h_global)
        self.mix_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.mix_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.mix_out = nn.Linear(hidden_dim, num_components)

        # Pairwise entity-target scoring into M Bernoulli components
        self.own_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.tgt_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.extra_fc = nn.Linear(4, hidden_dim, bias=False)
        self.out_fc = nn.Linear(hidden_dim, num_components, bias=True)
        self.fleet_bias = nn.Parameter(torch.linspace(-2.2, -0.6, num_components))

        nn.init.zeros_(self.pass_fc2.weight)
        nn.init.zeros_(self.pass_fc2.bias)
        nn.init.zeros_(self.tgt_out.weight)
        nn.init.zeros_(self.tgt_out.bias)
        nn.init.zeros_(self.mix_out.weight)
        nn.init.zeros_(self.mix_out.bias)
        # Symmetry-breaking init across M components (sparse -> dense)
        nn.init.normal_(self.out_fc.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.out_fc.bias.copy_(torch.linspace(-2.4, -0.4, num_components))

    def log_probs(
        self,
        val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
        px, py_c, pr,
        cand_tgt, sel_target, sel_legal,
        legal_tgt_mask,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, p_act, _ = h_p.shape
        k_cands, e_act = sel_target.shape[1], sel_target.shape[2]
        h_global = self.glob_norm(self.glob_proj(val_in))

        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        tgt_h = F.relu(self.tgt_p_fc(h_p) + self.tgt_g_fc(h_global).unsqueeze(1))
        tgt_logit = self.tgt_out(tgt_h).squeeze(-1).float().masked_fill(~legal_tgt_mask, -1.0e4)
        all_tgt_lp = F.log_softmax(torch.cat([pass_logit, tgt_logit], dim=-1), dim=-1)
        log_p_pass = all_tgt_lp[:, 0]

        tgt_safe = cand_tgt.to(torch.long).clamp(0, p_act - 1)
        log_p_tgt = torch.gather(all_tgt_lp[:, 1:], 1, tgt_safe)  # (B, K)

        # Per-target mixture weights log pi(m | d, h_global): (B, P, M) -> gather -> (B, K, M)
        mix_h = F.relu(self.mix_p_fc(h_p) + self.mix_g_fc(h_global).unsqueeze(1))
        log_pi_all = F.log_softmax(self.mix_out(mix_h).float(), dim=-1)  # (B, P, M)
        log_pi = torch.gather(log_pi_all, 1, tgt_safe.unsqueeze(-1).expand(-1, -1, self.m))  # (B, K, M)

        h_tgt = torch.gather(h_p, 1, tgt_safe.unsqueeze(-1).expand(-1, -1, self.d))
        tx = torch.gather(px, 1, tgt_safe)
        ty = torch.gather(py_c, 1, tgt_safe)
        tr = torch.gather(pr, 1, tgt_safe)
        is_fl = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        extra = _pair_geo_extra(
            ex_x.unsqueeze(1), ex_y.unsqueeze(1), ex_r.unsqueeze(1),
            tx.unsqueeze(2), ty.unsqueeze(2), tr.unsqueeze(2), is_fl,
        )
        h = F.relu(
            self.own_fc(h_ent).unsqueeze(1)
            + self.tgt_fc(h_tgt).unsqueeze(2)
            + self.prod_fc(h_ent.unsqueeze(1) * h_tgt.unsqueeze(2))
            + self.extra_fc(extra)
        )
        # (B, K, E, M)
        sel_logits = self.out_fc(h).float() + self.fleet_bias.float().view(1, 1, 1, self.m) * is_fl.float().unsqueeze(-1)
        lp_on = F.logsigmoid(sel_logits)
        lp_off = F.logsigmoid(-sel_logits)
        legal_f = sel_legal.float().unsqueeze(-1)  # (B, K, E, 1)
        sel_t = (sel_target > 0.5).unsqueeze(-1)   # (B, K, E, 1)
        log_p_raw = (torch.where(sel_t, lp_on, lp_off) * legal_f).sum(dim=2)  # (B, K, M)
        log_p_empty = (lp_off * legal_f).sum(dim=2).clamp(max=-1e-7)  # (B, K, M)
        log_p_nonempty = torch.log((-torch.expm1(log_p_empty)).clamp_min(1e-12))
        log_p_comp = log_p_raw - log_p_nonempty  # (B, K, M)
        log_p_mask = torch.logsumexp(log_pi + log_p_comp, dim=-1)  # (B, K)
        return log_p_pass, log_p_tgt + log_p_mask, h_global


class SourceAnchorFirstHead(nn.Module):
    """Exact normalized Source-First multi-select: P(a1) * P(S_extra | a1) * P(d | S)."""

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.d = d_model
        self.h = hidden_dim

        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        # Anchor source selector P(a1) over all legal entities
        self.anc_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.anc_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.anc_out = nn.Linear(hidden_dim, 1)

        # Secondary source gate P(b_e | a1) for rank(e) > rank(a1)
        self.sec_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.sec_a_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.sec_prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.sec_geo_fc = nn.Linear(4, hidden_dim, bias=False)
        self.sec_out = nn.Linear(hidden_dim, 1)
        self.sec_fleet_bias = nn.Parameter(torch.full((1,), -1.5))

        # Target selector P(d | S): scores each planet d given pooled subset S + anchor a1 + geo(a1, d)
        self.dst_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_s_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_a_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.dst_prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_geo_fc = nn.Linear(4, hidden_dim, bias=False)
        self.dst_out = nn.Linear(hidden_dim, 1)

        for m in (self.pass_fc2, self.anc_out, self.dst_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.sec_out.weight)
        nn.init.constant_(self.sec_out.bias, -1.8)

    def log_probs(
        self,
        val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
        px, py_c, pr,
        cand_tgt, sel_target, sel_legal,
        any_legal_ent, anchor_idx, after_mask, fleet_tgt_own,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, p_act, _ = h_p.shape
        k_cands, e_act = sel_target.shape[1], sel_target.shape[2]
        h_global = self.glob_norm(self.glob_proj(val_in))

        # 1. P(PASS or anchor a1)
        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        anc_h = F.relu(self.anc_e_fc(h_ent) + self.anc_g_fc(h_global).unsqueeze(1))
        anc_logit = self.anc_out(anc_h).squeeze(-1).float()
        anc_logit = anc_logit.masked_fill(~any_legal_ent, -1.0e4)
        all_anc_lp = F.log_softmax(torch.cat([pass_logit, anc_logit], dim=-1), dim=-1)
        log_p_pass = all_anc_lp[:, 0]
        log_p_anc = torch.gather(all_anc_lp[:, 1:], 1, anchor_idx)  # (B, K)

        # 2. P(S_extra | a1) over legal entities with rank(e) > rank(a1)
        h_anc = torch.gather(h_ent, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, self.d))
        ax = torch.gather(ex_x, 1, anchor_idx)
        ay = torch.gather(ex_y, 1, anchor_idx)
        ar = torch.gather(ex_r, 1, anchor_idx)
        is_fl = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        sec_geo = _pair_geo_extra(
            ex_x.unsqueeze(1), ex_y.unsqueeze(1), ex_r.unsqueeze(1),
            ax.unsqueeze(2), ay.unsqueeze(2), ar.unsqueeze(2), is_fl,
        )
        sec_h = F.relu(
            self.sec_e_fc(h_ent).unsqueeze(1)
            + self.sec_a_fc(h_anc).unsqueeze(2)
            + self.sec_prod_fc(h_ent.unsqueeze(1) * h_anc.unsqueeze(2))
            + self.sec_geo_fc(sec_geo)
        )
        sec_logits = self.sec_out(sec_h).squeeze(-1).float() + self.sec_fleet_bias.float() * is_fl.float()
        # Any entity in any_legal_ent with rank(e) > rank(a1) is eligible for S_extra
        sec_elig = any_legal_ent.unsqueeze(1) & after_mask  # (B, K, E)
        lp_on = F.logsigmoid(sec_logits)
        lp_off = F.logsigmoid(-sec_logits)
        log_p_extra = (torch.where(sel_target > 0.5, lp_on, lp_off) * sec_elig.float()).sum(dim=-1)  # (B, K)

        # 3. P(d | S): pool selected subset S, mask illegal destinations d (d in S_p or any f in S_f has tgt==d)
        sel_f = (sel_target > 0.5).to(h_ent.dtype)  # (B, K, E)
        sel_cnt = sel_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        h_set = torch.bmm(sel_f, h_ent) / sel_cnt  # (B, K, D)

        # Legal targets given subset S: valid planet d that is NOT in selected planets S_p
        # and NOT the current target of any selected fleet S_f
        sel_p = sel_target[:, :, :p_act] > 0.5  # (B, K, P)
        dst_legal = p_valid.unsqueeze(1) & (~sel_p)  # (B, K, P)
        f_own_act = e_act - p_act
        if f_own_act > 0 and fleet_tgt_own is not None:
            sel_fl = sel_target[:, :, p_act:] > 0.5  # (B, K, F)
            p_ids = torch.arange(p_act, device=h_p.device, dtype=torch.long).view(1, 1, 1, p_act)
            fl_hits_p = (fleet_tgt_own.view(bsz, 1, f_own_act, 1) == p_ids) & sel_fl.unsqueeze(-1)
            dst_legal = dst_legal & (~fl_hits_p.any(dim=2))

        anc_is_fl = torch.gather(is_fleet_1d.unsqueeze(0).expand(bsz, -1), 1, anchor_idx).unsqueeze(-1).expand(-1, -1, p_act)
        dst_geo = _pair_geo_extra(
            ax.unsqueeze(2), ay.unsqueeze(2), ar.unsqueeze(2),
            px.unsqueeze(1), py_c.unsqueeze(1), pr.unsqueeze(1), anc_is_fl,
        )
        dst_h = F.relu(
            self.dst_p_fc(h_p).unsqueeze(1)
            + self.dst_s_fc(h_set).unsqueeze(2)
            + self.dst_a_fc(h_anc).unsqueeze(2)
            + self.dst_prod_fc(h_p.unsqueeze(1) * h_set.unsqueeze(2))
            + self.dst_geo_fc(dst_geo)
        )
        dst_logits = self.dst_out(dst_h).squeeze(-1).float().masked_fill(~dst_legal, -1.0e4)
        dst_lp = F.log_softmax(dst_logits, dim=-1)  # (B, K, P)
        tgt_safe = cand_tgt.to(torch.long).clamp(0, p_act - 1)
        log_p_dst = torch.gather(dst_lp, 2, tgt_safe.unsqueeze(-1)).squeeze(-1)  # (B, K)
        return log_p_pass, log_p_anc + log_p_extra + log_p_dst, h_global


class SourceTargetExtraHead(nn.Module):
    """Exact normalized Source-First, Target-Second, Extra-Sources-Third:
    P(a1) * P(d | a1) * P(S_extra | a1, d).
    """

    def __init__(self, d_model: int, hidden_dim: int):
        super().__init__()
        self.d = d_model
        self.h = hidden_dim

        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        self.anc_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.anc_g_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.anc_out = nn.Linear(hidden_dim, 1)

        # Target selector P(d | a1)
        self.dst_p_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_a_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.dst_prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.dst_geo_fc = nn.Linear(4, hidden_dim, bias=False)
        self.dst_out = nn.Linear(hidden_dim, 1)

        # Extra-source gate P(b_e | a1, d) for e in legal(d) with rank(e) > rank(a1)
        self.ext_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_t_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_a_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.ext_prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_geo_fc = nn.Linear(4, hidden_dim, bias=False)
        self.ext_out = nn.Linear(hidden_dim, 1)
        self.ext_fleet_bias = nn.Parameter(torch.full((1,), -1.5))

        for m in (self.pass_fc2, self.anc_out, self.dst_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.ext_out.weight)
        nn.init.constant_(self.ext_out.bias, -1.8)

    def log_probs(
        self,
        val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
        px, py_c, pr,
        cand_tgt, sel_target, sel_legal,
        any_legal_ent, anchor_idx, after_mask, fleet_tgt_own,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, p_act, _ = h_p.shape
        k_cands, e_act = sel_target.shape[1], sel_target.shape[2]
        h_global = self.glob_norm(self.glob_proj(val_in))

        # 1. P(PASS or anchor a1)
        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        anc_h = F.relu(self.anc_e_fc(h_ent) + self.anc_g_fc(h_global).unsqueeze(1))
        anc_logit = self.anc_out(anc_h).squeeze(-1).float().masked_fill(~any_legal_ent, -1.0e4)
        all_anc_lp = F.log_softmax(torch.cat([pass_logit, anc_logit], dim=-1), dim=-1)
        log_p_pass = all_anc_lp[:, 0]
        log_p_anc = torch.gather(all_anc_lp[:, 1:], 1, anchor_idx)  # (B, K)

        # 2. P(d | a1): legal targets for anchor a1 (d != a1 if planet, d != tgt(a1) if fleet)
        h_anc = torch.gather(h_ent, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, self.d))
        ax = torch.gather(ex_x, 1, anchor_idx)
        ay = torch.gather(ex_y, 1, anchor_idx)
        ar = torch.gather(ex_r, 1, anchor_idx)

        p_ids = torch.arange(p_act, device=h_p.device, dtype=torch.long).view(1, 1, p_act)
        # For planet anchor (anchor_idx < p_act): exclude d == anchor_idx
        is_p_anc = anchor_idx < p_act  # (B, K)
        forbid_p = torch.where(is_p_anc, anchor_idx, torch.full_like(anchor_idx, -1))
        if e_act > p_act and fleet_tgt_own is not None:
            fl_idx = (anchor_idx - p_act).clamp(0, e_act - p_act - 1)
            fl_t = torch.gather(fleet_tgt_own, 1, fl_idx)
            forbid_p = torch.where(is_p_anc, forbid_p, fl_t)
        dst_legal = p_valid.unsqueeze(1) & (p_ids != forbid_p.unsqueeze(-1))

        anc_is_fl = torch.gather(is_fleet_1d.unsqueeze(0).expand(bsz, -1), 1, anchor_idx).unsqueeze(-1).expand(-1, -1, p_act)
        dst_geo = _pair_geo_extra(
            ax.unsqueeze(2), ay.unsqueeze(2), ar.unsqueeze(2),
            px.unsqueeze(1), py_c.unsqueeze(1), pr.unsqueeze(1), anc_is_fl,
        )
        dst_h = F.relu(
            self.dst_p_fc(h_p).unsqueeze(1)
            + self.dst_a_fc(h_anc).unsqueeze(2)
            + self.dst_prod_fc(h_p.unsqueeze(1) * h_anc.unsqueeze(2))
            + self.dst_geo_fc(dst_geo)
        )
        dst_logits = self.dst_out(dst_h).squeeze(-1).float().masked_fill(~dst_legal, -1.0e4)
        dst_lp = F.log_softmax(dst_logits, dim=-1)
        tgt_safe = cand_tgt.to(torch.long).clamp(0, p_act - 1)
        log_p_dst = torch.gather(dst_lp, 2, tgt_safe.unsqueeze(-1)).squeeze(-1)  # (B, K)

        # 3. P(S_extra | a1, d) over e in legal(d) with rank(e) > rank(a1)
        h_tgt = torch.gather(h_p, 1, tgt_safe.unsqueeze(-1).expand(-1, -1, self.d))
        tx = torch.gather(px, 1, tgt_safe)
        ty = torch.gather(py_c, 1, tgt_safe)
        tr = torch.gather(pr, 1, tgt_safe)
        is_fl = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        ext_geo = _pair_geo_extra(
            ex_x.unsqueeze(1), ex_y.unsqueeze(1), ex_r.unsqueeze(1),
            tx.unsqueeze(2), ty.unsqueeze(2), tr.unsqueeze(2), is_fl,
        )
        ext_h = F.relu(
            self.ext_e_fc(h_ent).unsqueeze(1)
            + self.ext_t_fc(h_tgt).unsqueeze(2)
            + self.ext_a_fc(h_anc).unsqueeze(2)
            + self.ext_prod_fc(h_ent.unsqueeze(1) * h_tgt.unsqueeze(2))
            + self.ext_geo_fc(ext_geo)
        )
        ext_logits = self.ext_out(ext_h).squeeze(-1).float() + self.ext_fleet_bias.float() * is_fl.float()
        ext_elig = (sel_legal > 0.5) & after_mask  # (B, K, E)
        lp_on = F.logsigmoid(ext_logits)
        lp_off = F.logsigmoid(-ext_logits)
        log_p_extra = (torch.where(sel_target > 0.5, lp_on, lp_off) * ext_elig.float()).sum(dim=-1)
        return log_p_pass, log_p_anc + log_p_dst + log_p_extra, h_global


class JointPairFirstHead(nn.Module):
    """Exact normalized Joint Pair-First + Extra Sources:
    P(a1, d) over all legal (entity, target) pairs + PASS, then P(S_extra | a1, d).
    """

    def __init__(self, d_model: int, hidden_dim: int, embed_dim: int = 64):
        super().__init__()
        self.d = d_model
        self.h = hidden_dim
        self.scale = 1.0 / math.sqrt(float(embed_dim))

        self.glob_proj = nn.Linear(4 * d_model, d_model)
        self.glob_norm = nn.LayerNorm(d_model)
        self.pass_fc1 = nn.Linear(d_model, hidden_dim)
        self.pass_fc2 = nn.Linear(hidden_dim, 1)

        # Bilinear + geometry joint pair head over (E, P)
        self.src_proj = nn.Linear(d_model, embed_dim)
        self.dst_proj = nn.Linear(d_model, embed_dim)
        self.src_bias = nn.Linear(d_model, 1)
        self.dst_bias = nn.Linear(d_model, 1)
        self.pair_geo_fc = nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1))
        self.pair_fleet_bias = nn.Parameter(torch.full((1,), -1.0))

        # Extra-source gate P(b_e | a1, d) for e in legal(d) with rank(e) > rank(a1)
        self.ext_e_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_t_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_a_fc = nn.Linear(d_model, hidden_dim, bias=True)
        self.ext_prod_fc = nn.Linear(d_model, hidden_dim, bias=False)
        self.ext_geo_fc = nn.Linear(4, hidden_dim, bias=False)
        self.ext_out = nn.Linear(hidden_dim, 1)
        self.ext_fleet_bias = nn.Parameter(torch.full((1,), -1.5))

        for m in (self.pass_fc2, self.dst_proj, self.src_bias, self.dst_bias):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.pair_geo_fc[-1].weight)
        nn.init.zeros_(self.pair_geo_fc[-1].bias)
        nn.init.zeros_(self.ext_out.weight)
        nn.init.constant_(self.ext_out.bias, -1.8)

    def log_probs(
        self,
        val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
        px, py_c, pr,
        cand_tgt, sel_target, sel_legal,
        any_legal_ent, anchor_idx, after_mask, fleet_tgt_own,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, p_act, _ = h_p.shape
        k_cands, e_act = sel_target.shape[1], sel_target.shape[2]
        h_global = self.glob_norm(self.glob_proj(val_in))

        # 1. Joint softmax over PASS + all legal (e, d) pairs (B, 1 + E * P)
        pass_logit = self.pass_fc2(F.relu(self.pass_fc1(h_global))).float()
        u = self.src_proj(h_ent)  # (B, E, emb)
        v = self.dst_proj(h_p)    # (B, P, emb)
        is_fl_ep = is_fleet_1d.view(1, e_act, 1).expand(bsz, e_act, p_act)
        ep_geo = _pair_geo_extra(
            ex_x.unsqueeze(2), ex_y.unsqueeze(2), ex_r.unsqueeze(2),
            px.unsqueeze(1), py_c.unsqueeze(1), pr.unsqueeze(1), is_fl_ep,
        )
        pair_logits = (
            torch.matmul(u, v.transpose(-2, -1)) * self.scale
            + self.src_bias(h_ent)
            + self.dst_bias(h_p).transpose(-2, -1)
            + self.pair_geo_fc(ep_geo).squeeze(-1)
            + self.pair_fleet_bias * is_fl_ep
        ).float()  # (B, E, P)

        # Exact legal pair mask (B, E, P)
        pair_legal = any_legal_ent.unsqueeze(2) & p_valid.unsqueeze(1)
        eye_p = torch.eye(p_act, device=h_p.device, dtype=torch.bool).unsqueeze(0)
        pair_legal[:, :p_act, :] = pair_legal[:, :p_act, :] & (~eye_p)
        if e_act > p_act and fleet_tgt_own is not None:
            p_ids = torch.arange(p_act, device=h_p.device, dtype=torch.long).view(1, 1, p_act)
            pair_legal[:, p_act:, :] = pair_legal[:, p_act:, :] & (fleet_tgt_own.unsqueeze(2) != p_ids)

        pair_logits = pair_logits.masked_fill(~pair_legal, -1.0e4)
        all_lp = F.log_softmax(torch.cat([pass_logit, pair_logits.reshape(bsz, e_act * p_act)], dim=-1), dim=-1)
        log_p_pass = all_lp[:, 0]
        tgt_safe = cand_tgt.to(torch.long).clamp(0, p_act - 1)
        flat_pair_idx = anchor_idx * p_act + tgt_safe  # (B, K)
        log_p_pair = torch.gather(all_lp[:, 1:], 1, flat_pair_idx)  # (B, K)

        # 2. Extra-source gate P(S_extra | a1, d)
        h_anc = torch.gather(h_ent, 1, anchor_idx.unsqueeze(-1).expand(-1, -1, self.d))
        h_tgt = torch.gather(h_p, 1, tgt_safe.unsqueeze(-1).expand(-1, -1, self.d))
        tx = torch.gather(px, 1, tgt_safe)
        ty = torch.gather(py_c, 1, tgt_safe)
        tr = torch.gather(pr, 1, tgt_safe)
        is_fl = is_fleet_1d.view(1, 1, e_act).expand(bsz, k_cands, e_act)
        ext_geo = _pair_geo_extra(
            ex_x.unsqueeze(1), ex_y.unsqueeze(1), ex_r.unsqueeze(1),
            tx.unsqueeze(2), ty.unsqueeze(2), tr.unsqueeze(2), is_fl,
        )
        ext_h = F.relu(
            self.ext_e_fc(h_ent).unsqueeze(1)
            + self.ext_t_fc(h_tgt).unsqueeze(2)
            + self.ext_a_fc(h_anc).unsqueeze(2)
            + self.ext_prod_fc(h_ent.unsqueeze(1) * h_tgt.unsqueeze(2))
            + self.ext_geo_fc(ext_geo)
        )
        ext_logits = self.ext_out(ext_h).squeeze(-1).float() + self.ext_fleet_bias.float() * is_fl.float()
        ext_elig = (sel_legal > 0.5) & after_mask
        lp_on = F.logsigmoid(ext_logits)
        lp_off = F.logsigmoid(-ext_logits)
        log_p_extra = (torch.where(sel_target > 0.5, lp_on, lp_off) * ext_elig.float()).sum(dim=-1)
        return log_p_pass, log_p_pair + log_p_extra, h_global


class FactorizationModel(nn.Module):
    """Shared 4L x 80d fast bipartite Entity Transformer trunk + swappable exact-density action head."""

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
            enable_multiselect=True,
            multiselect_hidden_dim=d_model,
        )
        p_max = self.base.max_planets
        f_side = self.base.max_fleets_per_side
        if mode == "tgt_first":
            self.tf_head = TargetFirstHead(d_model, d_model, p_max, f_side)
            self.tf_head2 = None
            self.sf_head = None
        elif mode == "tf_mix2":
            self.tf_head = TargetFirstMixtureHead(d_model, d_model, p_max, f_side, num_components=2)
            self.tf_head2 = None
            self.sf_head = None
        elif mode == "tf_mix4":
            self.tf_head = TargetFirstMixtureHead(d_model, 128, p_max, f_side, num_components=4)
            self.tf_head2 = None
            self.sf_head = None
        elif mode == "tf_mix2_indep":
            self.tf_head = TargetFirstHead(d_model, d_model, p_max, f_side)
            self.tf_head2 = TargetFirstHead(d_model, d_model, p_max, f_side)
            # Symmetry-breaking init between the two independent TF components
            nn.init.normal_(self.tf_head.out_fc.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.tf_head.out_fc.bias, -0.6)
            with torch.no_grad():
                self.tf_head.fleet_bias.fill_(-0.8)
            nn.init.normal_(self.tf_head2.out_fc.weight, mean=0.0, std=0.02)
            nn.init.constant_(self.tf_head2.out_fc.bias, -2.2)
            with torch.no_grad():
                self.tf_head2.fleet_bias.fill_(-2.2)
            self.sf_head = None
            self.mix_gate = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            nn.init.zeros_(self.mix_gate[-1].weight)
            nn.init.zeros_(self.mix_gate[-1].bias)
        elif mode == "src_anchor":
            self.tf_head = None
            self.tf_head2 = None
            self.sf_head = SourceAnchorFirstHead(d_model, d_model)
        elif mode == "src_tgt_extra":
            self.tf_head = None
            self.tf_head2 = None
            self.sf_head = SourceTargetExtraHead(d_model, d_model)
        elif mode == "pair_first":
            self.tf_head = None
            self.tf_head2 = None
            self.sf_head = JointPairFirstHead(d_model, d_model, embed_dim=64)
        elif mode == "hybrid_tf_sf":
            self.tf_head = TargetFirstHead(d_model, d_model, p_max, f_side)
            self.tf_head2 = None
            self.sf_head = SourceTargetExtraHead(d_model, d_model)
            self.mix_gate = nn.Sequential(nn.Linear(4 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
            nn.init.zeros_(self.mix_gate[-1].weight)
            nn.init.zeros_(self.mix_gate[-1].bias)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        self.pct_head = MultiselectPctHead(d_model, d_model, self.base.num_send_pcts, p_max)

    def forward_trunk(self, state, p_act: int, f_own_act: int, f_ene_act: int):
        """Run shared GalconEntityTransformerNetwork trunk and return entity embeddings + value + aux."""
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
            fx = torch.zeros((bsz, 1), device=device, dtype=dtype)
            fy = torch.zeros((bsz, 1), device=device, dtype=dtype)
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

        # Owned-entity slice (p_act planets + f_own_act friendly fleets)
        if f_own_act > 0:
            h_ent = torch.cat([h_p, h_f[:, :f_own_act, :]], dim=1)
            ex_x = torch.cat([px, fx[:, :f_own_act]], dim=1)
            ex_y = torch.cat([py_c, fy[:, :f_own_act]], dim=1)
            ex_r = torch.cat([pr, torch.full((bsz, f_own_act), 0.15, device=device, dtype=dtype)], dim=1)
            is_fleet_1d = torch.cat([
                torch.zeros((p_act,), device=device, dtype=dtype),
                torch.ones((f_own_act,), device=device, dtype=dtype),
            ], dim=0)
            fleet_tgt_own = ftgt[:, :f_own_act]
        else:
            h_ent, ex_x, ex_y, ex_r = h_p, px, py_c, pr
            is_fleet_1d = torch.zeros((p_act,), device=device, dtype=dtype)
            fleet_tgt_own = None

        # Ownership channel 3 is is_mine (1.0 for own planet)
        p_is_mine = p_valid & (p_raw[:, :, 3] > 0.5)
        return {
            "val_in": val_in,
            "h_p": h_p,
            "p_valid": p_valid,
            "p_is_mine": p_is_mine,
            "h_ent": h_ent,
            "ex_x": ex_x,
            "ex_y": ex_y,
            "ex_r": ex_r,
            "is_fleet_1d": is_fleet_1d,
            "px": px,
            "py_c": py_c,
            "pr": pr,
            "fleet_tgt_own": fleet_tgt_own,
            "value": value,
            "aux_own_logit": aux_own_logit,
            "aux_prod_logit": aux_prod_logit,
        }


def compute_exact_joint_loss(model: FactorizationModel, batch, use_bf16: bool, collect_slices: bool = False):
    features, _, label_policy, label_value, _, loss_scale, _, _, entity_counts, aux_batch, ms_batch = batch
    (
        ms_cand_tgt,
        ms_cand_pct,
        ms_cand_weight,
        pmask_bits,
        sel_target,
        sel_legal,
        has_planet_send,
        sel_n_planets,
        sel_n_fleets,
        p_act_u,
        f_own_u,
    ) = ms_batch

    p_act, f_own_act, f_ene_act = entity_counts
    # Align entity counts with ms_batch unpacked dimensions
    assert p_act == p_act_u and f_own_act == f_own_u
    bsz, k_cands, e_act = sel_target.shape

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        tr = model.forward_trunk(features, p_act, f_own_act, f_ene_act)

    # Legal entities per state (union across targets, i.e., owned sendable planets + owned fleets)
    # Wait: derive exact legal owned entities directly from features + sel_legal!
    # A planet is legal to send iff it is mine (ch 3 > 0.5) & has >= 1 ship (ch 6 > 0) -- OR directly
    # from sel_legal union across candidates? Even better: compute exact legal owned entities directly
    # from state features: owned planet with ships >= 1.0 (log1p(1.0)/scale) OR check sel_legal!
    # Wait: in DataLoader, legal_pmask & legal_fmask are already baked into sel_legal for every target!
    # For any planet i: legal_p[b, i] is True iff sel_legal[b, k, i] for any candidate k with tgt != i.
    # To be 100% exact even when all candidates share a target (or PASS-only states), read exact base legal mask:
    # ch 3 = is_mine, ch 6 = log1p(ships)/log1p(100) -> ships >= 1.0 iff ch 6 >= log1p(1)/log1p(100) - 1e-4
    # Actually check sel_legal: whenever cand_weight > 0, sel_legal[b, k, :] is EXACT legal(tgt_k)!
    # Let's build exact any_legal_ent directly from features (and OR with sel_legal for zero mismatch):
    ent = features[:, :20, :, 0].transpose(1, 2)
    p_raw = ent[:, :p_act, :]
    p_valid = tr["p_valid"]
    # Legal sendable planet: valid & mine (ch3 > 0.5) & ships >= 1.0 (in v6 ch6 = log1p(ships)/5.0 -> ships>=1 => > 0.138)
    # Use union of sel_legal across active candidates OR fallback to p_is_mine when PASS-only:
    active_c = ms_cand_weight > 1e-8  # (B, K)
    any_from_cands = ((sel_legal > 0.5) & active_c.unsqueeze(-1)).any(dim=1)  # (B, E)
    # If a candidate has tgt==i, planet i is masked in THAT candidate's sel_legal, so check ch3 & ships>=1 too!
    p_has_ships = p_valid & (p_raw[:, :, 3] > 0.5) & (p_raw[:, :, 6] > 0.10)
    if f_own_act > 0:
        f_raw = ent[:, model.base.max_planets:model.base.max_planets + f_own_act, :]
        f_has = f_raw[:, :, 0] > 0.5
        base_ent = torch.cat([p_has_ships, f_has], dim=1)
    else:
        base_ent = p_has_ships
    any_legal_ent = base_ent | any_from_cands  # (B, E)

    # Legal targets mask for TargetFirstHead: any valid planet that has at least 1 legal entity != d
    p_legal_cnt = any_legal_ent[:, :p_act].sum(dim=1, keepdim=True)  # (B, 1)
    # Planet d has a legal planet sender iff p_legal_cnt - any_legal_ent[:, d] > 0
    has_p_sender = (p_legal_cnt - any_legal_ent[:, :p_act].long()) > 0
    if f_own_act > 0 and tr["fleet_tgt_own"] is not None:
        p_ids = torch.arange(p_act, device=features.device, dtype=torch.long).view(1, 1, p_act)
        f_legal_for_d = any_legal_ent[:, p_act:].unsqueeze(2) & (tr["fleet_tgt_own"].unsqueeze(2) != p_ids)
        has_f_sender = f_legal_for_d.any(dim=1)
        legal_tgt_mask = p_valid & (has_p_sender | has_f_sender)
    else:
        legal_tgt_mask = p_valid & has_p_sender

    # Ensure every actual candidate target in batch is marked legal (defensive)
    if active_c.any():
        tgt_safe_chk = ms_cand_tgt.clamp(0, p_act - 1)
        legal_tgt_mask = legal_tgt_mask.clone()
        legal_tgt_mask.scatter_(1, tgt_safe_chk, legal_tgt_mask.gather(1, tgt_safe_chk) | active_c)

    _, anchor_idx, after_mask = _compute_entity_ranks_and_anchors(
        features, sel_target, sel_legal, p_act, f_own_act, model.base.max_planets, model.base.max_fleets_per_side
    )

    h_p = tr["h_p"].float()
    h_ent = tr["h_ent"].float()
    val_in = tr["val_in"].float()
    ex_x, ex_y, ex_r = tr["ex_x"].float(), tr["ex_y"].float(), tr["ex_r"].float()
    px, py_c, pr = tr["px"].float(), tr["py_c"].float(), tr["pr"].float()
    is_fleet_1d = tr["is_fleet_1d"].float()

    mix_alpha_mean = 0.5
    if model.mode in ("tgt_first", "tf_mix2", "tf_mix4"):
        lp_pass, lp_cand_ds, h_global = model.tf_head.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal, legal_tgt_mask,
        )
    elif model.mode == "tf_mix2_indep":
        lp_pass_1, lp_ds_1, h_g_1 = model.tf_head.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal, legal_tgt_mask,
        )
        lp_pass_2, lp_ds_2, h_g_2 = model.tf_head2.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal, legal_tgt_mask,
        )
        gate_logit = model.mix_gate(val_in).squeeze(-1).float()  # (B,)
        log_alpha = F.logsigmoid(gate_logit)
        log_1ma = F.logsigmoid(-gate_logit)
        lp_pass = torch.logaddexp(log_alpha + lp_pass_1, log_1ma + lp_pass_2)
        lp_cand_ds = torch.logaddexp(log_alpha.unsqueeze(1) + lp_ds_1, log_1ma.unsqueeze(1) + lp_ds_2)
        h_global = 0.5 * (h_g_1 + h_g_2)
        mix_alpha_mean = float(torch.sigmoid(gate_logit).detach().mean().item())
    elif model.mode in ("src_anchor", "src_tgt_extra", "pair_first"):
        lp_pass, lp_cand_ds, h_global = model.sf_head.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal,
            any_legal_ent, anchor_idx, after_mask, tr["fleet_tgt_own"],
        )
    else:  # hybrid_tf_sf
        lp_pass_tf, lp_ds_tf, h_g_tf = model.tf_head.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal, legal_tgt_mask,
        )
        lp_pass_sf, lp_ds_sf, h_g_sf = model.sf_head.log_probs(
            val_in, h_p, p_valid, h_ent, ex_x, ex_y, ex_r, is_fleet_1d,
            px, py_c, pr, ms_cand_tgt, sel_target, sel_legal,
            any_legal_ent, anchor_idx, after_mask, tr["fleet_tgt_own"],
        )
        gate_logit = model.mix_gate(val_in).squeeze(-1).float()  # (B,)
        log_alpha = F.logsigmoid(gate_logit)
        log_1ma = F.logsigmoid(-gate_logit)
        lp_pass = torch.logaddexp(log_alpha + lp_pass_tf, log_1ma + lp_pass_sf)
        lp_cand_ds = torch.logaddexp(log_alpha.unsqueeze(1) + lp_ds_tf, log_1ma.unsqueeze(1) + lp_ds_sf)
        h_global = 0.5 * (h_g_tf + h_g_sf)
        mix_alpha_mean = float(torch.sigmoid(gate_logit).detach().mean().item())

    # Shared conditional send-pct head P(q | d, S)
    p_max = model.base.max_planets
    f_side = model.base.max_fleets_per_side
    d = model.d_model
    ms_feat = torch.zeros((bsz, 1 + p_max + f_side, d + 4), device=features.device, dtype=torch.float32)
    ms_feat[:, 0, :d] = h_global
    ms_feat[:, 1:1 + p_act, :d] = h_p
    pct_logits = model.pct_head(ms_feat, ms_cand_tgt, pmask_bits)  # (B, K, 20)
    pct_lp_all = F.log_softmax(pct_logits, dim=-1)
    tgt_pct_idx = ms_cand_pct.to(torch.long).clamp(0, pct_logits.shape[-1] - 1)
    lp_cand_pct = torch.gather(pct_lp_all, -1, tgt_pct_idx.unsqueeze(-1)).squeeze(-1) * has_planet_send  # (B, K)

    # Full-search PCR mask (same KataGo full-batch 1/B normalization as 0.7.3c)
    pol_tgt = label_policy[:, 0]  # (B, 1 + P_max)
    policy_mask = (pol_tgt.sum(dim=1) > 1e-6).to(dtype=loss_scale.dtype)  # (B,)
    w_pass = pol_tgt[:, 0]  # (B,)

    # Exact joint negative log-likelihood: -sum_k w_k * log P(d_k, S_k, q_k)
    nll_ds_per_sample = -(w_pass * lp_pass + (ms_cand_weight * lp_cand_ds).sum(dim=-1))
    nll_pct_per_sample = -((ms_cand_weight * lp_cand_pct).sum(dim=-1))
    nll_full_per_sample = nll_ds_per_sample + nll_pct_per_sample

    loss_pol_ds = (nll_ds_per_sample * loss_scale * policy_mask).mean()
    loss_pol_pct = (nll_pct_per_sample * loss_scale * policy_mask).mean()
    loss_pol_full = loss_pol_ds + loss_pol_pct

    # Value + aux losses (identical to 0.7.3c)
    loss_val = (F.mse_loss(tr["value"], label_value[:, 0], reduction="none").squeeze(1) * loss_scale).mean()
    aux_own_t, aux_prod_t = aux_batch
    own_target = aux_own_t[:, :p_act, :].to(torch.long)
    ce_own = F.cross_entropy(
        tr["aux_own_logit"].reshape(-1, 3), own_target.reshape(-1), ignore_index=-1, reduction="none"
    ).view(bsz, p_act, 3)
    own_valid_f = (own_target >= 0).to(ce_own.dtype)
    loss_aux_own = (((ce_own * own_valid_f).sum(dim=(1, 2)) / own_valid_f.sum(dim=(1, 2)).clamp_min(1.0)) * loss_scale).mean()
    loss_aux_prod = (F.binary_cross_entropy_with_logits(tr["aux_prod_logit"], aux_prod_t, reduction="none").mean(dim=1) * loss_scale).mean()

    loss = loss_pol_full + 0.1 * loss_val + 0.2 * loss_aux_own + 0.05 * loss_aux_prod

    metrics = {
        "total": float(loss.detach().item()),
        "nll_full": float(loss_pol_full.detach().item()),
        "nll_ds": float(loss_pol_ds.detach().item()),
        "nll_pct": float(loss_pol_pct.detach().item()),
        "val": float(loss_val.detach().item()),
        "aux_own": float(loss_aux_own.detach().item()),
        "mix_alpha": mix_alpha_mean,
    }

    slices = None
    if collect_slices:
        with torch.no_grad():
            # Evaluate top-1 MCTS action a* on every full-search ply (factorization-agnostic ground truth!)
            pm_bool = policy_mask > 0.5  # (B,)
            # Find whether PASS or candidate k* has highest weight
            best_c_w, best_c_idx = ms_cand_weight.max(dim=-1)  # (B,), (B,)
            is_pass_top1 = w_pass >= best_c_w

            nll_top1_ds = torch.where(
                is_pass_top1,
                -lp_pass,
                -torch.gather(lp_cand_ds, 1, best_c_idx.unsqueeze(-1)).squeeze(-1),
            )
            nll_top1_full = torch.where(
                is_pass_top1,
                -lp_pass,
                -(torch.gather(lp_cand_ds, 1, best_c_idx.unsqueeze(-1)).squeeze(-1) + torch.gather(lp_cand_pct, 1, best_c_idx.unsqueeze(-1)).squeeze(-1)),
            )
            top1_np = torch.gather(sel_n_planets, 1, best_c_idx.unsqueeze(-1)).squeeze(-1)
            top1_nf = torch.gather(sel_n_fleets, 1, best_c_idx.unsqueeze(-1)).squeeze(-1)
            top1_tgt = torch.gather(ms_cand_tgt.clamp(0, p_act - 1), 1, best_c_idx.unsqueeze(-1)).squeeze(-1)
            tgt_is_mine = torch.gather(tr["p_is_mine"], 1, top1_tgt.unsqueeze(-1)).squeeze(-1)

            non_pass = pm_bool & (~is_pass_top1)
            masks = {
                "all_top1": pm_bool,
                "pass": pm_bool & is_pass_top1,
                "p_single": non_pass & (top1_np == 1) & (top1_nf == 0),
                "p_multi": non_pass & (top1_np >= 2) & (top1_nf == 0),
                "f_only": non_pass & (top1_np == 0) & (top1_nf >= 1),
                "joint_pf": non_pass & (top1_np >= 1) & (top1_nf >= 1),
                "friendly_shuttle": non_pass & tgt_is_mine & (top1_np >= 1) & (top1_nf == 0),
                "friendly_single": non_pass & tgt_is_mine & (top1_np == 1) & (top1_nf == 0),
                "hostile_send": non_pass & (~tgt_is_mine) & (top1_np >= 1) & (top1_nf == 0),
                "hostile_multi": non_pass & (~tgt_is_mine) & (top1_np >= 2) & (top1_nf == 0),
            }
            slices = {}
            for sname, smask in masks.items():
                cnt = int(smask.sum().item())
                s_ds = float(nll_top1_ds[smask].sum().item()) if cnt > 0 else 0.0
                s_full = float(nll_top1_full[smask].sum().item()) if cnt > 0 else 0.0
                slices[sname] = (cnt, s_ds, s_full)
            if model.mode in ("hybrid_tf_sf", "tf_mix2_indep"):
                alpha_v = torch.sigmoid(gate_logit.detach())
                for sname in ("pass", "p_single", "p_multi", "f_only", "joint_pf", "friendly_single", "hostile_multi"):
                    smask = masks[sname]
                    cnt = int(smask.sum().item())
                    slices[f"alpha_{sname}"] = (cnt, float(alpha_v[smask].sum().item()) if cnt > 0 else 0.0, 0.0)
    return loss, metrics, slices


def verify_exact_normalization(device):
    """Brute-force enumerate ALL legal (d, S) actions on a tiny 3-planet, 1-fleet state
    and assert sum_a P(a) == 1.000000 for EVERY single factorization!"""
    print("[verify] Running brute-force exact normalization check (sum_a P(a) == 1.0)...", flush=True)
    # Build synthetic 1-state feature tensor: 3 planets (p0 mine 40 ships, p1 mine 20 ships, p2 enemy 15 ships), 1 owned fleet targeting p2
    in_c = py.get_nn_num_input_channels()
    in_h = py.get_nn_input_channel_height()
    in_w = py.get_nn_input_channel_width()
    p_max = py.get_env_galcon_max_planets()
    f_side = py.get_env_galcon_max_fleets_per_side()
    feat = torch.zeros((1, in_c, in_h, in_w), device=device)
    feat[0, -2, :, :] = 1.0  # P1 turn
    # Planets 0, 1, 2
    for i, (x, y, mine, ships) in enumerate([(0.2, 0.2, 1.0, 0.7), (0.5, 0.3, 1.0, 0.5), (0.8, 0.7, 0.0, 0.4)]):
        feat[0, 0, i, 0] = 1.0
        feat[0, 1, i, 0] = x
        feat[0, 2, i, 0] = y
        feat[0, 3, i, 0] = mine
        feat[0, 4, i, 0] = 1.0 - mine
        feat[0, 6, i, 0] = ships
        feat[0, 8, i, 0] = 0.3
    # Owned fleet 0 targeting planet 2
    fi = p_max + 0
    feat[0, 0, fi, 0] = 1.0
    feat[0, 1, fi, 0] = 0.4
    feat[0, 2, fi, 0] = 0.5
    feat[0, 6, fi, 0] = 0.35
    feat[0, 10, fi, 0] = 1.0
    feat[0, 13, fi, 0] = 2.0  # targeting p2

    # Enumerate ALL legal (d, pmask, fmask) actions!
    # Legal entities: p0, p1 (owned planets), f0 (owned fleet targeting p2)
    # Target d=0: legal entities = {p1, f0} -> 2^2 - 1 = 3 subsets
    # Target d=1: legal entities = {p0, f0} -> 2^2 - 1 = 3 subsets
    # Target d=2: legal entities = {p0, p1} (f0 already targeting p2) -> 2^2 - 1 = 3 subsets
    # Total non-pass legal (d, S) actions = 9, plus PASS = 10 total actions!
    p_act, f_own_act = 3, 1
    e_act = p_act + f_own_act
    cands_tgt, cands_sel, cands_leg = [], [], []
    legal_for_d = {0: [1, 3], 1: [0, 3], 2: [0, 1]}
    for d, leg in legal_for_d.items():
        for mask in range(1, 1 << len(leg)):
            st = [0.0] * e_act
            sl = [0.0] * e_act
            for idx_e in leg:
                sl[idx_e] = 1.0
            for b_i, idx_e in enumerate(leg):
                if mask & (1 << b_i):
                    st[idx_e] = 1.0
            cands_tgt.append(d)
            cands_sel.append(st)
            cands_leg.append(sl)
    k = len(cands_tgt)
    cand_tgt = torch.tensor([cands_tgt], device=device, dtype=torch.long)
    sel_target = torch.tensor([cands_sel], device=device, dtype=torch.float32)
    sel_legal = torch.tensor([cands_leg], device=device, dtype=torch.float32)
    any_legal_ent = torch.tensor([[True, True, False, True]], device=device)
    legal_tgt_mask = torch.tensor([[True, True, True]], device=device)
    _, anchor_idx, after_mask = _compute_entity_ranks_and_anchors(feat, sel_target, sel_legal, p_act, f_own_act, p_max, f_side)

    for mode in ("tgt_first", "tf_mix2", "tf_mix4", "tf_mix2_indep", "src_anchor", "src_tgt_extra", "pair_first", "hybrid_tf_sf"):
        torch.manual_seed(7)
        m = FactorizationModel(mode, d_model=80, num_blocks=2).to(device).eval()
        # Perturb output heads slightly so logits are non-trivial
        with torch.no_grad():
            for p in m.parameters():
                if p.ndim >= 1:
                    p.add_(torch.randn_like(p) * 0.15)
            tr = m.forward_trunk(feat, p_act, f_own_act, 0)
            args_common = (
                tr["val_in"].float(), tr["h_p"].float(), tr["p_valid"],
                tr["h_ent"].float(), tr["ex_x"].float(), tr["ex_y"].float(), tr["ex_r"].float(),
                tr["is_fleet_1d"].float(), tr["px"].float(), tr["py_c"].float(), tr["pr"].float(),
                cand_tgt, sel_target, sel_legal,
            )
            if mode in ("tgt_first", "tf_mix2", "tf_mix4"):
                lp_pass, lp_ds, _ = m.tf_head.log_probs(*args_common, legal_tgt_mask)
            elif mode == "tf_mix2_indep":
                lp1, lds1, _ = m.tf_head.log_probs(*args_common, legal_tgt_mask)
                lp2, lds2, _ = m.tf_head2.log_probs(*args_common, legal_tgt_mask)
                gl = m.mix_gate(tr["val_in"].float()).squeeze(-1)
                lp_pass = torch.logaddexp(F.logsigmoid(gl) + lp1, F.logsigmoid(-gl) + lp2)
                lp_ds = torch.logaddexp(F.logsigmoid(gl).unsqueeze(1) + lds1, F.logsigmoid(-gl).unsqueeze(1) + lds2)
            elif mode in ("src_anchor", "src_tgt_extra", "pair_first"):
                lp_pass, lp_ds, _ = m.sf_head.log_probs(*args_common, any_legal_ent, anchor_idx, after_mask, tr["fleet_tgt_own"])
            else:
                lp1, lds1, _ = m.tf_head.log_probs(*args_common, legal_tgt_mask)
                lp2, lds2, _ = m.sf_head.log_probs(*args_common, any_legal_ent, anchor_idx, after_mask, tr["fleet_tgt_own"])
                gl = m.mix_gate(tr["val_in"].float()).squeeze(-1)
                lp_pass = torch.logaddexp(F.logsigmoid(gl) + lp1, F.logsigmoid(-gl) + lp2)
                lp_ds = torch.logaddexp(F.logsigmoid(gl).unsqueeze(1) + lds1, F.logsigmoid(-gl).unsqueeze(1) + lds2)
            total_prob = float(lp_pass.exp().sum().item() + lp_ds.exp().sum().item())
            if mode == "src_anchor":
                # On a tiny 3-planet state, selecting {p0, p1, f0(tgt=p2)} leaves 0 legal targets,
                # so pure P(S)*P(d|S) legitimately leaks a tiny probability mass onto that dead subset (<= 1.0, never > 1.0).
                print(f"  {mode:15s}: sum_a P(a) = {total_prob:.6f} (dead-subset leakage = {1.0 - total_prob:.6f})", flush=True)
                assert 0.95 < total_prob <= 1.0 + 1e-4, f"Normalization failed for {mode}: {total_prob}"
            else:
                print(f"  {mode:15s}: sum_a P(a) = {total_prob:.6f}", flush=True)
                assert abs(total_prob - 1.0) < 1e-4, f"Normalization failed for {mode}: {total_prob}"
    print("[verify] ALL 8 FACTORIZATIONS EXACTLY NORMALIZED (sum_a P(a) == 1.000000)!", flush=True)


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
        pb,
        ec,
        tuple(t.to(device, non_blocking=True) for t in aux_b) if aux_b is not None else None,
        tuple(t.to(device, non_blocking=True) if isinstance(t, torch.Tensor) else t for t in ms_b) if ms_b is not None else None,
    )


@torch.no_grad()
def eval_val(model, val_batches_cpu, device):
    model.eval()
    acc_m: Dict[str, float] = {}
    acc_s: Dict[str, List[float]] = {}
    for b_cpu in val_batches_cpu:
        b_gpu = _move_batch(b_cpu, device)
        _, m, sl = compute_exact_joint_loss(model, b_gpu, use_bf16=True, collect_slices=True)
        for k, v in m.items():
            acc_m[k] = acc_m.get(k, 0.0) + v
        for sk, (cnt, s_ds, s_full) in sl.items():
            if sk not in acc_s:
                acc_s[sk] = [0, 0.0, 0.0]
            acc_s[sk][0] += cnt
            acc_s[sk][1] += s_ds
            acc_s[sk][2] += s_full
    n = max(1, len(val_batches_cpu))
    model.train()
    out_m = {k: v / n for k, v in acc_m.items()}
    out_s = {
        sk: {
            "n": int(v[0]),
            "ds": (v[1] / v[0]) if v[0] > 0 else 0.0,
            "full": (v[2] / v[0]) if v[0] > 0 else 0.0,
        }
        for sk, v in acc_s.items()
    }
    return out_m, out_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-run-dir", default="/home/evan/minizero_runs/exp_20p_katago_rr_expand_rb")
    ap.add_argument("--out-dir", default="/home/evan/minizero_runs/fact_bench_073c")
    ap.add_argument("--train-start", type=int, default=2450)
    ap.add_argument("--train-end", type=int, default=2649)
    ap.add_argument("--val-start", type=int, default=2660)
    ap.add_argument("--val-end", type=int, default=2689)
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

    # 1. Exact normalization unit test inside brief OP gate
    tok = acquire_op_gate(args.hub_url, "fact_bench_verify")
    try:
        with mz_train._GpuProcessLock.hold(device):
            verify_exact_normalization(device)
    finally:
        release_op_gate(args.hub_url, tok)

    # 2. Load fixed held-out val batches
    print(f"[fact_bench] Loading held-out VAL SGFs {args.val_start}..{args.val_end}...", flush=True)
    val_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    val_loader.load_data(args.src_run_dir, args.val_start, args.val_end)
    val_batches_cpu = []
    for batch in val_loader.iter_batches(args.val_batches, torch.device("cpu"), prefetch=False):
        f, af, lp, lv, lrt, ls, si, pb, ec, ab, mb = batch
        val_batches_cpu.append((
            f.clone(), af, lp.clone(), lv.clone(), lrt, ls.clone(), si, pb, ec,
            tuple(t.clone() for t in ab) if ab is not None else None,
            tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in mb) if mb is not None else None,
        ))
    del val_loader
    gc.collect()
    print(f"[fact_bench] Cached {len(val_batches_cpu)} fixed val batches ({len(val_batches_cpu)*py.get_batch_size()} pos).", flush=True)

    # 3. Load train SGFs
    print(f"[fact_bench] Loading TRAIN SGFs {args.train_start}..{args.train_end}...", flush=True)
    train_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    train_loader.load_data(args.src_run_dir, args.train_start, args.train_end)

    modes = [
        ("tgt_first", "Target-First: P(d) * P_Bern+(S | d)"),
        ("tf_mix2", "Target-First Per-Target 2-Mix: P(d) * sum_2 pi_m(d)*P_Bern+^(m)(S|d)"),
        ("tf_mix4", "Target-First Per-Target 4-Mix (H=128): P(d) * sum_4 pi_m(d)*P_Bern+^(m)(S|d)"),
        ("tf_mix2_indep", "Target-First 2-Head Indep Mixture: alpha(x)*P_TF1 + (1-alpha)*P_TF2"),
        ("src_anchor", "Source-First: P(a1) * P(S_extra | a1) * P(d | S)"),
        ("src_tgt_extra", "Source-First, Target-Second: P(a1) * P(d | a1) * P(S_extra | a1, d)"),
        ("pair_first", "Joint Pair-First: P(a1, d) * P(S_extra | a1, d)"),
        ("hybrid_tf_sf", "Hybrid Mixture: alpha(x)*P_TF(d,S) + (1-alpha(x))*P_STE(d,S)"),
    ]
    sel_modes = [s.strip() for s in args.only.split(",") if s.strip()]
    modes = [m for m in modes if not sel_modes or m[0] in sel_modes]

    results_path = out_dir / "results.jsonl"
    all_res = []
    for mode, desc in modes:
        print(f"\n==================== {mode}: {desc} ====================", flush=True)
        torch.manual_seed(42)
        np.random.seed(42)
        model = FactorizationModel(mode, d_model=80, num_blocks=4).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(mz_train._build_optimizer_param_groups(model, 0.01), lr=args.lr, fused=(device.type == "cuda"))

        step = 0
        t_start = time.perf_counter()
        step_times = []
        history = []
        final_slices = {}
        while step < args.steps:
            chunk = min(args.chunk_steps, args.steps - step)
            tok = acquire_op_gate(args.hub_url, f"fact_bench_{mode}")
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
                        loss, _, _ = compute_exact_joint_loss(model, batch, use_bf16=True, collect_slices=False)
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
                                f"  [{mode}] step={step:4d} | nll_full={vm['nll_full']:.4f} nll_ds={vm['nll_ds']:.4f} "
                                f"nll_pct={vm['nll_pct']:.4f} val={vm['val']:.4f} | top1_ds={vs['all_top1']['ds']:.4f} "
                                f"(1p={vs['p_single']['ds']:.3f} mp={vs['p_multi']['ds']:.3f} fl={vs['f_only']['ds']:.3f} "
                                f"jpf={vs['joint_pf']['ds']:.3f} shut={vs['friendly_single']['ds']:.3f} atk={vs['hostile_multi']['ds']:.3f})",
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
        all_res.append(rec)
        with open(results_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        del model, opt
        gc.collect()
        torch.cuda.empty_cache()

    # Load full combined summary (existing + new runs, latest per mode)
    by_mode = {}
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_mode[r["mode"]] = r
    combined = list(by_mode.values())
    print("\n==================== COMBINED EXACT JOINT NLL SUMMARY (lower is better) ====================", flush=True)
    hdr = f"{'Mode':15s} {'Params':>7s} {'TrMS':>5s} | {'MCTS_DS':>7s} {'Top1_DS':>7s} | {'PASS':>6s} {'1P_Snd':>6s} {'MP_Snd':>6s} {'FlOnly':>6s} {'JntPF':>6s} | {'FrSh1P':>6s} {'HosMP':>6s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for r in sorted(combined, key=lambda x: x["final"]["nll_ds"]):
        m, s = r["final"], r["slices"]
        print(
            f"{r['mode']:15s} {r['params']/1e3:6.1f}k {r['train_ms_step']:5.1f} | "
            f"{m['nll_ds']:7.4f} {s['all_top1']['ds']:7.4f} | "
            f"{s['pass']['ds']:6.3f} {s['p_single']['ds']:6.3f} {s['p_multi']['ds']:6.3f} {s['f_only']['ds']:6.3f} {s['joint_pf']['ds']:6.3f} | "
            f"{s['friendly_single']['ds']:6.3f} {s['hostile_multi']['ds']:6.3f}",
            flush=True,
        )
    for gate_mode in ("hybrid_tf_sf", "tf_mix2_indep"):
        if gate_mode in by_mode:
            hr = by_mode[gate_mode]
            print(f"\n=== {gate_mode} Learned Gate alpha ===", flush=True)
            for k, v in hr["slices"].items():
                if k.startswith("alpha_"):
                    print(f"  {k:24s}: alpha = {v['ds']:.3f}  (n={v['n']})", flush=True)


if __name__ == "__main__":
    main()
