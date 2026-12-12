#!/usr/bin/env python3
"""Generate MiniZero multiselect SGF games via noisy WaffleNN (av1_s5) self-play.

Runs directly on ``minizero_py.Environment`` (the exact C++ ``GalconEnv`` + ``sim_core``)
so ``SD[seed]``, planet indices, sorted fleet slots, multiselect legal masks, and physics
are 100% bit-exact with ``GalconEnvLoader::actFastReplay()``.

At every ply:
  - Evaluates WaffleNN's transformer trunk once per player.
  - Writes clean, calibrated top-K soft policy targets ``P[tok:prob,...]`` from WaffleNN's
    exact target, selection, and send-percentage heads (preserving healthy policy entropy
    and giving multi-candidate supervision to the multiselect selection & pct heads).
  - Executes a mildly noisy action (stronger perturbation in opening ticks 0..10 to break
    180-degree map symmetry, light stochasticity thereafter) so the self-play buffer has
    broad state coverage and decisive +1/-1 outcomes for value + auxiliary heads.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARENA_ROOT = Path(os.environ.get("GALCON_BOT_ARENA_DIR", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena"))
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

import build.galcon.minizero_py as mz_py
from galcon_bot_arena.bots.registry import make_bot
from galcon_bot_arena.bots.wafflenn.model import _gelu, _layernorm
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


def _build_arena_sim(env: mz_py.Environment, *, fleet_speed: float = 40.0, tick_dt: float = 0.25, allow_redirect: bool = True, physics_substeps: int = 5) -> GalconSim:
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


def _wafflenn_trunk_and_target_logits(
    bot,
    sim: GalconSim,
    player: int,
):
    """Run WaffleNN observe + transformer trunk once and return reusable tensors for all heads."""
    if not any(p.owner == player for p in sim.planets.values()):
        return None
    planet_ids, fleet_ids, tok, ftgt, selok, glob = bot.observe(sim, player)
    if not planet_ids:
        return None
    model = bot._model
    match_t = float(sim.tick) * float(sim.tick_dt)
    net_idx = model.net_index_for(match_t, use_opening_net=bot.use_opening_net, swap_t=bot.swap_t)
    net = model.nets[net_idx if 0 <= net_idx < model.num_nets else 0]

    p_cnt = len(planet_ids)
    f_cnt = len(fleet_ids)
    tn = p_cnt + f_cnt
    t_tot = 1 + tn
    d_model = model.d_model
    heads = model.heads
    dh = model.dh

    x = np.zeros(t_tot, dtype=np.float32)
    y = np.zeros(t_tot, dtype=np.float32)
    if tn > 0:
        x[1:] = tok[:, 5] * np.float32(480.0)
        y[1:] = tok[:, 6] * np.float32(320.0)
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    dist = np.sqrt(dx * dx + dy * dy) * np.float32(1.0 / 480.0)
    dist[0, :] = np.float32(0.0)
    dist[:, 0] = np.float32(0.0)

    h = np.empty((t_tot, d_model), dtype=np.float32)
    nin0 = net.w_tok0.shape[0]
    if tok.shape[1] != nin0:
        x0 = np.zeros((tn, nin0), dtype=np.float32)
        x0[:, : tok.shape[1]] = tok
    else:
        x0 = tok
    if tn > 0:
        h[1:] = _gelu(x0 @ net.w_tok0 + net.b_tok0) @ net.w_tok1 + net.b_tok1

    nin2 = net.w_glob0.shape[0]
    if glob.shape[0] != nin2:
        g0 = np.zeros(nin2, dtype=np.float32)
        g0[: glob.shape[0]] = glob
    else:
        g0 = glob
    h[0] = _gelu(g0 @ net.w_glob0 + net.b_glob0) @ net.w_glob1 + net.b_glob1

    # Attention bias (H, T, T) matching WaffleNNModel.forward() EXACTLY
    bias = dist[None, :, :] * net.w_slope[:, None, None]
    if f_cnt > 0:
        f_idx = np.arange(p_cnt, tn, dtype=np.intp)
        t_idx = ftgt[f_idx]
        valid = (t_idx >= 0) & (t_idx < p_cnt)
        if np.any(valid):
            fi = 1 + f_idx[valid]
            ti = 1 + t_idx[valid]
            bias[:, fi, ti] += net.w_rel_ft[:, None]
            bias[:, ti, fi] += net.w_rel_tf[:, None]

    for l_idx in range(model.n_layers):
        w_qkv, b_qkv, w_out, b_out, w_mlp0, b_mlp0, w_mlp1, b_mlp1 = net.layers[l_idx]
        hn = _layernorm(h, net.ln_gamma[2 * l_idx], net.ln_beta[2 * l_idx])
        qkv = (hn @ w_qkv + b_qkv).reshape(t_tot, 3, heads, dh)
        q = qkv[:, 0].transpose(1, 0, 2)
        k = qkv[:, 1].transpose(1, 2, 0)
        v = qkv[:, 2].transpose(1, 0, 2)

        scores = np.matmul(q, k) + bias
        scores -= scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores)
        attn /= attn.sum(axis=-1, keepdims=True)

        av = np.matmul(attn, v).transpose(1, 0, 2).reshape(t_tot, d_model)
        h = h + (av @ w_out + b_out)

        hn = _layernorm(h, net.ln_gamma[2 * l_idx + 1], net.ln_beta[2 * l_idx + 1])
        mlp = _gelu(hn @ w_mlp0 + b_mlp0)
        h = h + (mlp @ w_mlp1 + b_mlp1)

    hn = _layernorm(h, net.ln_gamma[2 * model.n_layers], net.ln_beta[2 * model.n_layers])

    th = _gelu(hn[1 : 1 + p_cnt] @ net.w_tgt0 + net.b_tgt0)
    to = th @ net.w_tgt1 + net.b_tgt1
    hh = _gelu(hn[0:1] @ net.w_hold0 + net.b_hold0)
    ho = hh @ net.w_hold1 + net.b_hold1

    tl = np.empty(p_cnt + 1, dtype=np.float32)
    tl[:p_cnt] = to[:, 0]
    if bot.locked and len(glob) > 18 and float(glob[18]) > 0.5:
        enemy_mask = tok[:p_cnt, 3] > np.float32(0.5)
        tl[:p_cnt] = np.where(enemy_mask, np.float32(-1e9), tl[:p_cnt])
    tl[p_cnt] = ho[0, 0]

    return planet_ids, fleet_ids, ftgt, selok, net, hn, dist, tl


def _score_target_heads(
    target_slot: int,
    p_cnt: int,
    ftgt: np.ndarray,
    selok: np.ndarray,
    net,
    hn: np.ndarray,
    dist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (sel_logits[P+F], pct_logits[20]) conditioned on target_slot."""
    tn = hn.shape[0] - 1
    ti = 1 + target_slot
    ht = hn[ti]
    tb = ht @ net.w_sel_tgt + net.b_sel0
    he = hn[1:]
    pr = he * ht[None, :]
    ex = np.zeros((tn, 4), dtype=np.float32)
    ex[:, 0] = dist[1:, ti]
    ex[:, 1] = (ftgt == target_slot).astype(np.float32)
    sh = _gelu(tb[None, :] + he @ net.w_sel_own + pr @ net.w_sel_prod + ex @ net.w_sel_ex)
    so = sh @ net.w_sel1 + net.b_sel1  # (Tn, 4)

    pi = np.concatenate((hn[0], ht))[None, :]
    ph = _gelu(pi @ net.w_pct0 + net.b_pct0)
    po = ph @ net.w_pct1 + net.b_pct1  # (1, 20+)
    return so[:, 0].astype(np.float32), po[0, :20].astype(np.float32)


def _encode_ms_token(
    env: mz_py.Environment,
    target_idx: int,
    pct_idx: int,
    sel_bool: np.ndarray,
    p_cnt: int,
    fleet_ids: Sequence[int],
    fid_to_slot: Dict[int, int],
) -> str:
    """Encode WaffleNN selection into a 100%-legal MiniZero multiselect token."""
    if target_idx < 0 or target_idx >= p_cnt:
        return "PASS"
    legal_pmask, legal_fmask = env.legal_multiselect_masks(int(target_idx))

    pmask = 0
    for i in range(p_cnt):
        if i != target_idx and sel_bool[i]:
            bit = 1 << i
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
    return f"MS{target_idx}_{pct_int}_{pmask:x}_{fmask:x}"


def _choose_ply_action_and_policy(
    bot,
    env: mz_py.Environment,
    sim: GalconSim,
    player: int,
    rng: np.random.Generator,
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
    out = _wafflenn_trunk_and_target_logits(bot, sim, player)
    if out is None:
        return "PASS", "PASS:1"

    planet_ids, fleet_ids, ftgt, selok, net, hn, dist, tl = out
    p_cnt = len(planet_ids)
    sorted_fids = env.sorted_friendly_fleet_ids(int(player))
    fid_to_slot = {int(fid): idx for idx, fid in enumerate(sorted_fids)}

    # --- 1. Clean soft top-K policy target P[...] from WaffleNN ---
    probs_clean = _softmax(tl, temp=label_temp)
    max_p = float(np.max(probs_clean))
    order = np.argsort(-probs_clean)

    tok_probs: Dict[str, float] = {}
    cand_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    greedy_tok_for_target: Dict[int, str] = {}

    kept = 0
    for idx in order:
        p_val = float(probs_clean[idx])
        if kept >= top_k or (kept >= 1 and p_val < 0.01 * max_p):
            break
        idx_i = int(idx)
        if idx_i == p_cnt:
            tok = "PASS"
        else:
            sel_logits, pct_logits = _score_target_heads(idx_i, p_cnt, ftgt, selok, net, hn, dist)
            cand_cache[idx_i] = (sel_logits, pct_logits)
            sel_bool = (selok != 0) & (sel_logits > np.float32(0.0))
            pct_idx = int(np.argmax(pct_logits))
            tok = _encode_ms_token(env, idx_i, pct_idx, sel_bool, p_cnt, fleet_ids, fid_to_slot)
            greedy_tok_for_target[idx_i] = tok
        tok_probs[tok] = tok_probs.get(tok, 0.0) + p_val
        kept += 1

    if not tok_probs:
        tok_probs["PASS"] = 1.0

    # Format P[...] matching MiniZero's SGF convention (sorted desc, normalized to max=1 or probs)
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
        # Exact greedy WaffleNN action (with MarginTarget hold rule)
        best_t = bot._model.margin_target(tl, p_cnt) if bot.margin_hold else (
            int(np.argmax(tl[:p_cnt])) if float(np.max(tl[:p_cnt])) > float(tl[p_cnt]) else -1
        )
        if best_t < 0:
            exec_tok = "PASS"
        elif best_t in greedy_tok_for_target:
            exec_tok = greedy_tok_for_target[best_t]
        else:
            sel_logits, pct_logits = _score_target_heads(best_t, p_cnt, ftgt, selok, net, hn, dist)
            sel_bool = (selok != 0) & (sel_logits > np.float32(0.0))
            exec_tok = _encode_ms_token(env, best_t, int(np.argmax(pct_logits)), sel_bool, p_cnt, fleet_ids, fid_to_slot)
    else:
        tgt_temp = open_tgt_temp if is_opening else play_tgt_temp
        pct_temp = open_pct_temp if is_opening else play_pct_temp
        sel_sigma = open_sel_noise if is_opening else play_sel_noise

        play_probs = _softmax(tl, temp=tgt_temp)
        chosen_idx = int(rng.choice(p_cnt + 1, p=play_probs))
        if chosen_idx == p_cnt:
            exec_tok = "PASS"
        else:
            if chosen_idx in cand_cache:
                sel_logits, pct_logits = cand_cache[chosen_idx]
            else:
                sel_logits, pct_logits = _score_target_heads(chosen_idx, p_cnt, ftgt, selok, net, hn, dist)
            noisy_sel = sel_logits + rng.normal(0.0, sel_sigma, size=sel_logits.shape).astype(np.float32)
            sel_bool = (selok != 0) & (noisy_sel > np.float32(0.0))
            if not np.any(sel_bool):
                # Fallback to clean selection if noise zeroed out all sources
                sel_bool = (selok != 0) & (sel_logits > np.float32(0.0))
            pct_probs = _softmax(pct_logits, temp=pct_temp)
            pct_idx = int(rng.choice(20, p=pct_probs))
            exec_tok = _encode_ms_token(env, chosen_idx, pct_idx, sel_bool, p_cnt, fleet_ids, fid_to_slot)

    return exec_tok, p_str


_WORKER_ENV = None
_WORKER_BOT_P1 = None
_WORKER_BOT_P2 = None
_WORKER_CFG = None


def _init_worker(cfg_path: str, bot_name: str, params: dict) -> None:
    global _WORKER_ENV, _WORKER_BOT_P1, _WORKER_BOT_P2, _WORKER_CFG
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    assert mz_py.load_config_file(cfg_path), f"Failed to load cfg {cfg_path}"
    _WORKER_ENV = mz_py.Environment()
    _WORKER_BOT_P1 = make_bot(bot_name)
    _WORKER_BOT_P2 = make_bot(bot_name)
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
    rng = np.random.default_rng(int(map_seed) ^ (game_idx * 0x9E3779B9 + 17))

    moves: List[str] = []
    while not env.is_terminal():
        tick = int(env.step_count())
        sim = _build_arena_sim(env)

        # P1 ('B')
        tok1, pstr1 = _choose_ply_action_and_policy(
            bot1, env, sim, 1, rng, tick=tick, **p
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
            bot2, env, sim, 2, rng, tick=tick, **p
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True, help="MiniZero Galcon cfg path (e.g. galcon_20p_v6_deep_pcr.cfg)")
    ap.add_argument("--out-dir", required=True, help="Output SGF directory (writes 1.sgf .. N.sgf)")
    ap.add_argument("--bot", default="wafflenn_av1_s5", help="WaffleNN bot name in galcon-bot-arena registry")
    ap.add_argument("--num-files", type=int, default=80, help="Number of SGF iteration files")
    ap.add_argument("--games-per-file", type=int, default=50, help="Games per SGF file")
    ap.add_argument("--workers", type=int, default=10, help="CPU worker processes")
    ap.add_argument("--seed-base", type=int, default=7000001, help="Base map seed (disjoint from eval seeds)")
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
    ap.add_argument("--verify-dataloader", action="store_true", help="Verify first SGF loads & samples cleanly in C++ DataLoader")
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

    # Mix seeds with Knuth multiplicative hash so adjacent games have independent maps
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
        f"[gen_wafflenn] Generating {total_games} games ({args.num_files} files x {args.games_per_file}) "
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

            if done % 250 == 0 or done == total_games:
                dt = max(1e-3, time.monotonic() - t0)
                rate = done / dt
                eta = (total_games - done) / max(1e-3, rate)
                print(
                    f"[gen_wafflenn] {done}/{total_games} games ({rate:.1f} g/s, ETA {eta:.0f}s) | "
                    f"P1={p1_wins} P2={p2_wins} D={draws} | avg_plies={total_plies / done:.1f}",
                    flush=True,
                )

    if args.verify_dataloader:
        print("[gen_wafflenn] Verifying exact WaffleNN logit parity + C++ DataLoader...", flush=True)
        assert mz_py.load_config_file(str(Path(args.cfg).resolve()))
        ev_check = mz_py.Environment()
        ev_check.reset_seed(123456)
        b_ref = make_bot(args.bot)
        b_ref.reset()
        sim_check = _build_arena_sim(ev_check)
        _, _, ref_res = b_ref.decide(sim_check, 1)
        b_ref.reset()
        ours = _wafflenn_trunk_and_target_logits(b_ref, sim_check, 1)
        assert ref_res is not None and ours is not None
        max_diff = float(np.max(np.abs(ref_res.target_logits - ours[7])))
        print(f"[gen_wafflenn] WaffleNN target_logits max_abs_diff = {max_diff:.3e}", flush=True)
        assert max_diff < 1e-4, f"Parity mismatch: {max_diff}"

        dl = mz_py.DataLoader(str(Path(args.cfg).resolve()))
        dl.initialize()
        dl.load_data_from_file(str(out_dir / "1.sgf"))
        print("[gen_wafflenn] C++ DataLoader load_data_from_file(1.sgf) OK!", flush=True)


if __name__ == "__main__":
    main()
