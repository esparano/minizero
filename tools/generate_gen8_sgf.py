#!/usr/bin/env python3
"""Generate MiniZero multiselect SGF games via noisy AClaybrook Gen 8.6 (soup4) self-play.

Runs directly on ``minizero_py.Environment`` (the exact C++ ``GalconEnv`` + ``sim_core``)
so ``SD[seed]``, planet indices, sorted fleet slots, multiselect legal masks, and physics
are 100% bit-exact with ``GalconEnvLoader::actFastReplay()``.

At every ply:
  - Evaluates Gen 8.6's relational transformer trunk once per player.
  - Writes clean, calibrated top-K soft policy targets ``P[tok:prob,...]`` combining
    Gen 8.6's step-0 gate logit (ACT vs PASS), legal target distribution, primary+secondary
    source selection heads, and 20-bucket send-percentage head.
  - Executes a mildly noisy action (stronger perturbation in opening ticks 0..11 to break
    180-degree map symmetry, light stochasticity thereafter) so the self-play buffer has
    broad state coverage and decisive +1/-1 outcomes for value + auxiliary heads.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARENA_ROOT = Path(os.environ.get("GALCON_BOT_ARENA_DIR", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena"))
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

import build.galcon.minizero_py as mz_py
from galcon_bot_arena.bots.aclaybrook.extract import (
    augment_gen8_batch,
    compute_dynamic_legal_targets,
    compute_gen8_sel_extra_batch,
    extract_gen8_state,
    stack_gen8_encoded,
)
from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.sim.sim import Fleet as ArenaFleet
from galcon_bot_arena.sim.sim import GalconSim
from galcon_bot_arena.sim.sim import Planet as ArenaPlanet


def _softmax(x: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = x.astype(np.float64) / max(1e-6, float(temp))
    z -= np.max(z)
    e = np.exp(z)
    s = float(np.sum(e))
    if s <= 0.0 or not np.isfinite(s):
        out = np.zeros_like(z)
        out[int(np.argmax(x))] = 1.0
        return out
    return e / s


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))


def _build_arena_sim(
    env: mz_py.Environment,
    *,
    fleet_speed: float = 40.0,
    tick_dt: float = 0.25,
    allow_redirect: bool = True,
    physics_substeps: int = 5,
) -> GalconSim:
    mx = float(env.episode_half_x())
    my = float(env.episode_half_y())
    ep_max_ticks = int(env.episode_max_steps())
    planets = [
        ArenaPlanet(
            id=int(p["id"]),
            owner=int(p["owner"]),
            ships=float(p["ships"]),
            x=float(p["x"]) + mx,
            y=float(p["y"]) + my,
            production=float(p["production"]),
            radius=float(p["radius"]),
        )
        for p in env.get_planets()
    ]
    fleets = [
        ArenaFleet(
            id=int(f["id"]),
            owner=int(f["owner"]),
            ships=float(f["ships"]),
            x=float(f["x"]) + mx,
            y=float(f["y"]) + my,
            source=int(f["source"]),
            target=int(f["target_id"]),
            radius=float(f["radius"]),
            num_units=int(f["num_units"]),
        )
        for f in env.get_fleets()
    ]
    return GalconSim(
        planets,
        fleets,
        width=2.0 * mx,
        height=2.0 * my,
        fleet_speed=fleet_speed,
        tick_dt=tick_dt,
        max_ticks=ep_max_ticks,
        tick=int(env.step_count()),
        allow_redirect=allow_redirect,
        physics_substeps=physics_substeps,
        use_cpp=False,
    )


def _encode_ms_token(
    env: mz_py.Environment,
    env_tgt_idx: int,
    pct_idx: int,
    sel_bool: np.ndarray,
    planet_ids: Sequence[int],
    fleet_ids: Sequence[int],
    pid_to_env_idx: Dict[int, int],
    fid_to_slot: Dict[int, int],
) -> str:
    """Encode Gen 8.6 selection into a 100%-legal MiniZero multiselect token."""
    p_cnt = len(planet_ids)
    if env_tgt_idx < 0 or env_tgt_idx >= p_cnt:
        return "PASS"
    legal_pmask, legal_fmask = env.legal_multiselect_masks(int(env_tgt_idx))

    pmask = 0
    for i, pid in enumerate(planet_ids):
        if sel_bool[i]:
            e_idx = pid_to_env_idx.get(int(pid), -1)
            if 0 <= e_idx < 64 and e_idx != env_tgt_idx:
                bit = 1 << e_idx
                if legal_pmask & bit:
                    pmask |= bit

    fmask = 0
    for k, fid in enumerate(fleet_ids):
        if sel_bool[p_cnt + k]:
            slot = fid_to_slot.get(int(fid))
            if slot is not None and slot < 64:
                bit = 1 << slot
                if legal_fmask & bit:
                    fmask |= bit

    if pmask == 0 and fmask == 0:
        return "PASS"

    if pmask != 0:
        min_pct_idx = int(env.min_legal_pct_for_planet_mask(int(pmask)))
        if min_pct_idx >= 20:
            pmask = 0
            if fmask == 0:
                return "PASS"
            pct_idx = 0
        else:
            pct_idx = max(int(pct_idx), min_pct_idx)
    else:
        pct_idx = 0

    pct_idx = max(0, min(19, int(pct_idx)))
    pct_int = (pct_idx + 1) * 5
    return f"MS{env_tgt_idx}_{pct_int}_{pmask:x}_{fmask:x}"


@torch.inference_mode()
def _gen8_trunk_and_step0_both(bot1, bot2, sim: GalconSim):
    """Run Gen 8.6 trunk + step-0 gate & target heads for BOTH P1 and P2 in ONE batched pass."""
    encs = []
    players = []
    agents = []
    for pl, b in ((1, bot1), (2, bot2)):
        if not any(p.owner == pl for p in sim.planets.values()) and not any(
            fl.owner == pl for fl in sim.fleets.values()
        ):
            continue
        ag = b._agent
        mx, my = ag._get_mirror(sim, pl)
        enc = extract_gen8_state(sim, pl, mirror_x=mx, mirror_y=my)
        if len(enc.planet_ids) > 0 and np.any(enc.legal_targets):
            encs.append(enc)
            players.append(pl)
            agents.append(ag)

    results = {1: None, 2: None}
    if not encs:
        return results

    dev = agents[0].device
    B = len(encs)
    batch = stack_gen8_encoded(encs, dev)
    tok8, glob8, pair = augment_gen8_batch(
        batch["tok"], batch["coords"], batch["ftgt"], batch["glob"],
        batch["tok_mask"], batch["planet_mask"], batch["raw_ships"],
        batch["raw_x"], batch["raw_y"], batch["raw_p_rad"],
        batch["raw_p_ships"], batch["raw_p_own_sign"],
        batch["map_diag"], batch["fleet_speed"],
    )
    net = agents[0].active_model(sim)
    h_cls_all, h_ent_all = net.encode(tok8, pair, glob8, batch["tok_mask"])
    h_own_all = net.sel_own_proj(h_ent_all)

    max_p = int(batch["max_p"])
    T = int(tok8.shape[1])
    rem_ships = batch["raw_ships"]
    init_my_ships = (rem_ships[:, :max_p] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1).clamp(min=1.0)
    used_tgt = torch.zeros((B, max_p), dtype=torch.bool, device=dev)
    used_fleet = torch.zeros((B, T), dtype=torch.bool, device=dev)
    committed = torch.zeros((B, max_p), dtype=torch.float32, device=dev)

    lt_0 = compute_dynamic_legal_targets(
        batch["planet_mask"], batch["sel_mask"], rem_ships, used_tgt, used_fleet, batch["ftgt"], max_p
    )
    open_smooth = torch.exp(-batch["glob"][:, 0] * 6.0)
    rem_my = (rem_ships[:, :max_p] * (batch["raw_p_own_sign"] > 0.5).float()).sum(dim=1)
    step_sum = torch.stack(
        [
            (rem_my / init_my_ships).clamp(0.0, 1.0),
            (committed.sum(dim=1) / 100.0).clamp(0.0, 5.0),
            lt_0.float().sum(dim=1) / float(max(1, max_p)),
            open_smooth,
        ],
        dim=-1,
    )
    h_cls_0 = net.make_step_cls(h_cls_all, 0, step_sum)
    gate_l, tgt_l = net.decode_gate_and_target(
        h_cls_0, h_ent_all, batch["planet_mask"], lt_0, 0, committed_to_tgt=committed, used_tgt=used_tgt
    )

    for bi, (pl, enc, ag) in enumerate(zip(players, encs, agents)):
        p_cnt = len(enc.planet_ids)
        lt_np = lt_0[bi, :p_cnt].cpu().numpy().astype(bool)
        if not np.any(lt_np):
            continue
        gv = float(gate_l[bi].item()) + float(ag.gate_bias)
        tl = tgt_l[bi, :p_cnt].cpu().numpy().astype(np.float64)
        sub_b = {k: (v[bi : bi + 1] if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        results[pl] = (
            enc,
            sub_b,
            tok8[bi : bi + 1],
            net,
            h_cls_0[bi : bi + 1],
            h_ent_all[bi : bi + 1],
            h_own_all[bi : bi + 1],
            used_fleet[bi : bi + 1],
            committed[bi : bi + 1],
            max_p,
            gv,
            tl,
            lt_np,
        )
    return results


@torch.inference_mode()
def _score_gen8_target(
    tgt_slot: int,
    agent,
    batch,
    tok8,
    net,
    h_cls_0,
    h_ent,
    h_own,
    used_fleet,
    committed,
    max_p: int,
):
    """Return (prim_logits[T], sec_logits[T], legal_sel[T], pct_logits[20]) for tgt_slot."""
    dev = agent.device
    tgt_t = torch.tensor([tgt_slot], dtype=torch.long, device=dev)
    sel_ex, legal_sel = compute_gen8_sel_extra_batch(
        tgt_t, batch["raw_ships"], batch["raw_ships"], batch["raw_x"], batch["raw_y"],
        batch["raw_p_rad"], batch["raw_p_ships"], batch["raw_p_own_sign"],
        batch["ftgt"], batch["sel_mask"], used_fleet, tok8, committed,
        batch["map_diag"], batch["fleet_speed"], max_p,
    )
    if not bool(legal_sel[0].any().item()):
        return None
    prim_l, sec_l = net.decode_sources(h_cls_0, h_ent, tgt_t, sel_ex, legal_sel, max_p, h_own=h_own)
    prim_i = int(torch.argmax(prim_l[0]).item())
    prim_t = torch.tensor([prim_i], dtype=torch.long, device=dev)
    pct_l = net.decode_pct(h_cls_0, h_ent, tgt_t, prim_t, sel_ex)
    return (
        prim_l[0].cpu().numpy().astype(np.float32),
        sec_l[0].cpu().numpy().astype(np.float32),
        legal_sel[0].cpu().numpy().astype(bool),
        pct_l[0, :20].cpu().numpy().astype(np.float32),
    )


def _joint_probs(gate_val: float, tgt_logits: np.ndarray, lt_np: np.ndarray, temp: float) -> np.ndarray:
    """Return length-(P+1) probability vector: [0..P-1] = targets, [P] = PASS."""
    p_cnt = len(tgt_logits)
    out = np.zeros(p_cnt + 1, dtype=np.float64)
    p_act = _sigmoid(gate_val / max(1e-6, float(temp)))
    if not np.any(lt_np):
        out[p_cnt] = 1.0
        return out
    masked = np.where(lt_np, tgt_logits, -1e9)
    t_probs = _softmax(masked, temp=temp)
    t_probs = np.where(lt_np, t_probs, 0.0)
    tsum = float(np.sum(t_probs))
    if tsum > 0.0:
        t_probs /= tsum
    out[:p_cnt] = p_act * t_probs
    out[p_cnt] = max(0.0, 1.0 - p_act)
    tot = float(np.sum(out))
    if tot > 0.0:
        out /= tot
    else:
        out[p_cnt] = 1.0
    return out


def _choose_ply_action_and_policy(
    bot,
    env: mz_py.Environment,
    player: int,
    out,
    rng: np.random.Generator,
    pid_to_env_idx: Dict[int, int],
    *,
    tick: int,
    label_temp: float,
    top_k: int,
    open_ticks: int,
    open_tgt_temp: float,
    open_pct_temp: float,
    open_sel_noise: float,
    play_explore_prob: float,
    play_tgt_temp: float,
    play_pct_temp: float,
    play_sel_noise: float,
) -> Tuple[str, str]:
    """Return (executed_token, sgf_P_str) for one player's ply."""
    if out is None:
        return "PASS", "PASS:1"

    (
        enc, batch, tok8, net, h_cls_0, h_ent, h_own,
        used_fleet, committed, max_p, gate_val, tgt_logits, lt_np,
    ) = out
    agent = bot._agent
    p_cnt = len(enc.planet_ids)
    sorted_fids = env.sorted_friendly_fleet_ids(int(player))
    fid_to_slot = {int(fid): idx for idx, fid in enumerate(sorted_fids)}

    def _sel_to_bool(prim_l: np.ndarray, sec_l: np.ndarray, leg_np: np.ndarray, sigma: float = 0.0) -> np.ndarray:
        T = len(leg_np)
        sel_bits = np.zeros(T, dtype=bool)
        if sigma > 0.0:
            sec_s = sec_l + rng.normal(0.0, sigma, size=sec_l.shape).astype(np.float32)
            prim_s = prim_l + rng.normal(0.0, sigma * 0.5, size=prim_l.shape).astype(np.float32)
            prim_s = np.where(leg_np, prim_s, -1e9)
            prim_i = int(np.argmax(prim_s))
        else:
            sec_s = sec_l
            prim_i = int(np.argmax(prim_l))
        sec_p = 1.0 / (1.0 + np.exp(-np.clip(sec_s.astype(np.float64), -30.0, 30.0)))
        sel_bits[:p_cnt] = leg_np[:p_cnt] & (sec_p[:p_cnt] >= agent.sel_threshold)
        if T > p_cnt:
            sel_bits[p_cnt:] = leg_np[p_cnt:] & (sec_p[p_cnt:] >= agent.redir_threshold)
        if leg_np[prim_i]:
            sel_bits[prim_i] = True
        return sel_bits

    # --- 1. Clean soft top-K policy target P[...] from Gen 8.6 ---
    probs_clean = _joint_probs(gate_val, tgt_logits, lt_np, temp=label_temp)
    max_p_val = float(np.max(probs_clean))
    order = np.argsort(-probs_clean)

    tok_probs: Dict[str, float] = {}
    cand_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    greedy_tok_for_slot: Dict[int, str] = {}

    kept = 0
    for idx in order:
        p_val = float(probs_clean[idx])
        if kept >= top_k or (kept >= 1 and p_val < 0.01 * max_p_val):
            break
        idx_i = int(idx)
        if idx_i == p_cnt:
            tok = "PASS"
        else:
            scored = _score_gen8_target(
                idx_i, agent, batch, tok8, net, h_cls_0, h_ent, h_own, used_fleet, committed, max_p
            )
            if scored is None:
                tok = "PASS"
            else:
                cand_cache[idx_i] = scored
                prim_l, sec_l, leg_np, pct_l = scored
                sel_bool = _sel_to_bool(prim_l, sec_l, leg_np, sigma=0.0)
                pct_idx = int(np.argmax(pct_l))
                env_tgt = pid_to_env_idx.get(int(enc.planet_ids[idx_i]), -1)
                tok = _encode_ms_token(
                    env, env_tgt, pct_idx, sel_bool, enc.planet_ids, enc.fleet_ids, pid_to_env_idx, fid_to_slot
                )
                greedy_tok_for_slot[idx_i] = tok
        tok_probs[tok] = tok_probs.get(tok, 0.0) + p_val
        kept += 1

    if not tok_probs:
        tok_probs["PASS"] = 1.0

    sorted_items = sorted(tok_probs.items(), key=lambda kv: -kv[1])
    top_v = sorted_items[0][1]
    if top_v <= 0.0:
        p_str = "PASS:1"
    else:
        p_str = ",".join(f"{t}:{v / top_v:.6g}" for t, v in sorted_items)

    # --- 2. Executed action (noisy self-play for state diversity & symmetry breaking) ---
    is_opening = tick < open_ticks
    do_noise = is_opening or (rng.random() < play_explore_prob)

    if not do_noise:
        p_act_raw = _sigmoid(gate_val)
        if p_act_raw < agent.gate_threshold:
            exec_tok = "PASS"
        else:
            masked = np.where(lt_np, tgt_logits, -1e9)
            best_slot = int(np.argmax(masked))
            if best_slot in greedy_tok_for_slot:
                exec_tok = greedy_tok_for_slot[best_slot]
            else:
                scored = _score_gen8_target(
                    best_slot, agent, batch, tok8, net, h_cls_0, h_ent, h_own, used_fleet, committed, max_p
                )
                if scored is None:
                    exec_tok = "PASS"
                else:
                    prim_l, sec_l, leg_np, pct_l = scored
                    sel_bool = _sel_to_bool(prim_l, sec_l, leg_np, sigma=0.0)
                    env_tgt = pid_to_env_idx.get(int(enc.planet_ids[best_slot]), -1)
                    exec_tok = _encode_ms_token(
                        env, env_tgt, int(np.argmax(pct_l)), sel_bool,
                        enc.planet_ids, enc.fleet_ids, pid_to_env_idx, fid_to_slot,
                    )
    else:
        tgt_temp = open_tgt_temp if is_opening else play_tgt_temp
        pct_temp = open_pct_temp if is_opening else play_pct_temp
        sel_sigma = open_sel_noise if is_opening else play_sel_noise

        play_probs = _joint_probs(gate_val, tgt_logits, lt_np, temp=tgt_temp)
        chosen_idx = int(rng.choice(p_cnt + 1, p=play_probs))
        if chosen_idx == p_cnt:
            exec_tok = "PASS"
        else:
            if chosen_idx in cand_cache:
                scored = cand_cache[chosen_idx]
            else:
                scored = _score_gen8_target(
                    chosen_idx, agent, batch, tok8, net, h_cls_0, h_ent, h_own, used_fleet, committed, max_p
                )
            if scored is None:
                exec_tok = "PASS"
            else:
                prim_l, sec_l, leg_np, pct_l = scored
                sel_bool = _sel_to_bool(prim_l, sec_l, leg_np, sigma=sel_sigma)
                if not np.any(sel_bool):
                    sel_bool = _sel_to_bool(prim_l, sec_l, leg_np, sigma=0.0)
                pct_probs = _softmax(pct_l, temp=pct_temp)
                pct_idx = int(rng.choice(20, p=pct_probs))
                env_tgt = pid_to_env_idx.get(int(enc.planet_ids[chosen_idx]), -1)
                exec_tok = _encode_ms_token(
                    env, env_tgt, pct_idx, sel_bool,
                    enc.planet_ids, enc.fleet_ids, pid_to_env_idx, fid_to_slot,
                )

    return exec_tok, p_str


_WORKER_ENV = None
_WORKER_BOT_P1 = None
_WORKER_BOT_P2 = None
_WORKER_CFG = None


def _init_worker(cfg_path: str, bot_name: str, params: dict) -> None:
    global _WORKER_ENV, _WORKER_BOT_P1, _WORKER_BOT_P2, _WORKER_CFG
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    assert mz_py.load_config_file(cfg_path), f"Failed to load cfg {cfg_path}"
    _WORKER_ENV = mz_py.Environment()
    _WORKER_BOT_P1 = make_bot(bot_name, device="cpu")
    _WORKER_BOT_P2 = make_bot(bot_name, device="cpu")
    _WORKER_CFG = (bot_name, params)


def _play_one_game(args: Tuple[int, int]) -> Tuple[str, int, float]:
    game_idx, map_seed = args
    bot_name, p = _WORKER_CFG
    env = _WORKER_ENV
    bot1 = _WORKER_BOT_P1
    bot2 = _WORKER_BOT_P2

    env.reset_seed(int(map_seed))
    bot1.reset()
    bot2.reset()
    rng = np.random.default_rng(int(map_seed) ^ (game_idx * 0x9E3779B9 + 31))
    pid_to_env_idx = {int(pl["id"]): idx for idx, pl in enumerate(env.get_planets())}

    moves: List[str] = []
    while not env.is_terminal():
        tick = int(env.step_count())
        sim = _build_arena_sim(env)
        both_out = _gen8_trunk_and_step0_both(bot1, bot2, sim)

        # P1 ('B')
        tok1, pstr1 = _choose_ply_action_and_policy(
            bot1, env, 1, both_out[1], rng, pid_to_env_idx, tick=tick, **p
        )
        ok1 = env.act_str(1, tok1)
        if not ok1:
            tok1 = "PASS"
            ok1 = env.act_str(1, "PASS")
            assert ok1, f"P1 PASS failed at tick {tick}, seed {map_seed}"
        moves.append(f";B[{tok1}]P[{pstr1}]V[0]R[0]")

        if env.is_terminal():
            break

        # P2 ('W') — observes the exact same pre-step simultaneous state!
        tok2, pstr2 = _choose_ply_action_and_policy(
            bot2, env, 2, both_out[2], rng, pid_to_env_idx, tick=tick, **p
        )
        ok2 = env.act_str(2, tok2)
        if not ok2:
            tok2 = "PASS"
            ok2 = env.act_str(2, "PASS")
            assert ok2, f"P2 PASS failed at tick {tick}, seed {map_seed}"
        moves.append(f";W[{tok2}]P[{pstr2}]V[0]R[0]")

    ret = float(env.eval_score())
    n_plies = len(moves)
    header = (
        f"(;GM[{env.name()}]RE[{ret:.6f}]OBS[]SD[{map_seed}]SZ[22]"
        f"EV[{bot_name}]DLEN[0-{max(0, n_plies - 1)}]"
    )
    sgf = header + "".join(moves) + ") #"
    return sgf, n_plies, ret


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="MiniZero Galcon cfg path")
    ap.add_argument("--out-dir", required=True, help="Output SGF directory (writes 1.sgf .. N.sgf)")
    ap.add_argument("--bot", default="gen8_6_soup4_pure", help="AClaybrook Gen 8 bot name in galcon-bot-arena registry")
    ap.add_argument("--num-files", type=int, default=60, help="Number of SGF iteration files")
    ap.add_argument("--games-per-file", type=int, default=50, help="Games per SGF file")
    ap.add_argument("--workers", type=int, default=8, help="CPU worker processes")
    ap.add_argument("--seed-base", type=int, default=8100001, help="Base map seed (disjoint from eval & WaffleNN seeds)")
    ap.add_argument("--label-temp", type=float, default=1.0, help="Softmax temperature for clean P[...] policy targets")
    ap.add_argument("--top-k", type=int, default=8, help="Max target candidates in P[...]")
    ap.add_argument("--open-ticks", type=int, default=12, help="Opening ticks with higher exploration")
    ap.add_argument("--open-tgt-temp", type=float, default=1.25)
    ap.add_argument("--open-pct-temp", type=float, default=1.5)
    ap.add_argument("--open-sel-noise", type=float, default=0.35)
    ap.add_argument("--play-explore-prob", type=float, default=0.18, help="Per-ply noise probability after opening")
    ap.add_argument("--play-tgt-temp", type=float, default=0.85)
    ap.add_argument("--play-pct-temp", type=float, default=1.25)
    ap.add_argument("--play-sel-noise", type=float, default=0.25)
    ap.add_argument("--verify-dataloader", action="store_true", help="Verify first SGF loads cleanly in C++ DataLoader")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_games = args.num_files * args.games_per_file

    params = {
        "label_temp": args.label_temp,
        "top_k": args.top_k,
        "open_ticks": args.open_ticks,
        "open_tgt_temp": args.open_tgt_temp,
        "open_pct_temp": args.open_pct_temp,
        "open_sel_noise": args.open_sel_noise,
        "play_explore_prob": args.play_explore_prob,
        "play_tgt_temp": args.play_tgt_temp,
        "play_pct_temp": args.play_pct_temp,
        "play_sel_noise": args.play_sel_noise,
    }

    tasks = [
        (i, ((args.seed_base + i) * 2654435761) & 0x7FFFFFFF)
        for i in range(total_games)
    ]

    t0 = time.monotonic()
    p1_wins = 0
    p2_wins = 0
    draws = 0
    total_plies = 0
    buf: List[str] = []
    file_idx = 1

    print(
        f"[gen_gen8] Generating {total_games} games ({args.num_files} files x {args.games_per_file}) "
        f"with bot={args.bot} workers={args.workers} -> {out_dir}",
        flush=True,
    )

    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(Path(args.cfg).resolve()), args.bot, params),
    ) as pool:
        for done, (sgf, n_plies, ret) in enumerate(pool.imap_unordered(_play_one_game, tasks, chunksize=4), start=1):
            buf.append(sgf)
            total_plies += n_plies
            if ret > 0.5:
                p1_wins += 1
            elif ret < -0.5:
                p2_wins += 1
            else:
                draws += 1

            if len(buf) >= args.games_per_file:
                sgf_path = out_dir / f"{file_idx}.sgf"
                sgf_path.write_text("\n".join(buf) + "\n", encoding="utf-8")
                buf.clear()
                file_idx += 1

            if done % 200 == 0 or done == total_games:
                dt = max(1e-3, time.monotonic() - t0)
                rate = done / dt
                eta = (total_games - done) / max(1e-3, rate)
                print(
                    f"[gen_gen8] {done}/{total_games} games ({rate:.1f} g/s, ETA {eta:.0f}s) | "
                    f"P1={p1_wins} P2={p2_wins} D={draws} | avg_plies={total_plies / done:.1f}",
                    flush=True,
                )

    if args.verify_dataloader:
        print("[gen_gen8] Verifying C++ DataLoader loads 1.sgf cleanly...", flush=True)
        dl = mz_py.DataLoader(str(Path(args.cfg).resolve()))
        dl.initialize()
        dl.load_data_from_file(str(out_dir / "1.sgf"))
        print("[gen_gen8] C++ DataLoader load_data_from_file(1.sgf) OK!", flush=True)


if __name__ == "__main__":
    main()
