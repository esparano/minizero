#!/usr/bin/env python3
"""Live Bradley-Terry Elo ladder + TensorBoard metric mirror for MiniZero Galcon.

Zero LightZero dependency — uses ONLY MiniZero (build/galcon/minizero_galcon + minizero_py)
and galcon-bot-arena (EloLadder + native benchmark bots).

Logs LightZero-compatible TensorBoard scalars under:
  - <run_dir>/log/learner/       (learner_iter/*, async_learner/* mirrored from op.log & Training.log)
  - <run_dir>/log/evaluator/     (evaluator_iter/eval_episode_return_mean, eval/episode_length vs bot:random)
  - <run_dir>/log/elo_evaluator/ (elo_iter/*, elo_step/* from joint Bradley-Terry MLE ladder)

Persists ladder state & promoted checkpoints under <run_dir>/elo_ladder/ (full resume support).
"""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
from datetime import datetime
try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]
import json
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from torch.utils.tensorboard import SummaryWriter

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.elo.elo_rating import EloLadder, MatchRecord, PlayerEntry
from tools.benchmark_pool import (
    BenchmarkRung,
    DEFAULT_BENCHMARK_POOL_DIR,
    DEFAULT_BENCHMARK_POOL_PATH,
    FrozenBenchmarkPool,
    _parse_cfg_kv,
    allocate_fisher_pairs,
    default_canonical_6p_ladder_path,
    default_pool_path_for_cfg,
    env_signature_from_cfg,
    env_signature_slug,
    fit_1d_elo_against_fixed_rungs,
)
from tools.eval_galcon_bots import (
    ArenaSimSpec,
    MiniZeroConsolePlayer,
    MiniZeroPolicyPlayer,
    _bot_pick_action,
    _bot_pick_native_tokens,
    action_id_to_token,
    token_to_action_id,
)
from tools.galcon_behavior_metrics import (
    GalconBehaviorTracker,
    GalconMetricsConfig,
    analyze_sgf_file,
)

_CKPT_RE = re.compile(r"^weight_iter_(\d+)\.pt$")
_OP_STEP_RE = re.compile(r"nn step (\d+),\s*lr:\s*([0-9eE.+-]+)\.")
_OP_KV_RE = re.compile(r"^\s*([a-zA-Z0-9_]+):\s*([0-9eE.+-]+)\s*$")
_TS_RE = re.compile(r"^\[(\d{4}/\d{2}/\d{2}_\d{2}:\d{2}:\d{2}(?:\.\d+)?)\]")
_SP_ITER_RE = re.compile(r"\[Iteration\]\s*=+(\d+)=+")
_SP_START_RE = re.compile(r"\[SelfPlay\]\s+Start\b")
_SP_END_RE = re.compile(r"\[SelfPlay\]\s+Finished\.")
_OP_START_RE = re.compile(r"\[Optimization\]\s+Start\.")
_OP_END_RE = re.compile(r"\[Optimization\]\s+Finished\.")
_SP_GAMES_RE = re.compile(r"\[SelfPlay # Finished Games\]\s*(\d+)")
_SP_LEN_RE = re.compile(r"\[SelfPlay Avg\. Game Lengths\]\s*([0-9eE.+-]+)")
_SP_RET_RE = re.compile(r"\[SelfPlay Avg\. Game Returns\]\s*([0-9eE.+-]+)")


def _parse_log_timestamp(raw: str) -> Optional[float]:
    m = _TS_RE.match(raw)
    if not m:
        return None
    ts = m.group(1)
    fmt = "%Y/%m/%d_%H:%M:%S.%f" if "." in ts else "%Y/%m/%d_%H:%M:%S"
    try:
        return datetime.strptime(ts, fmt).timestamp()
    except ValueError:
        return None


def _finalize_training_iter(cur: Dict[str, float]) -> None:
    sp_t0 = cur.get("_sp_t0")
    sp_t1 = cur.get("_sp_t1")
    if sp_t0 is not None and sp_t1 is not None and sp_t1 >= sp_t0:
        cur["sp_time_sec"] = float(sp_t1 - sp_t0)
    op_t0 = cur.get("_op_t0")
    op_t1 = cur.get("_op_t1")
    if op_t0 is not None and op_t1 is not None and op_t1 >= op_t0:
        cur["op_time_sec"] = float(op_t1 - op_t0)
    sp_dur = cur.get("sp_time_sec")
    op_dur = cur.get("op_time_sec")
    if sp_dur is not None and op_dur is not None and (sp_dur + op_dur) > 1e-9:
        tot = sp_dur + op_dur
        cur["sp_time_fraction"] = float(sp_dur / tot)
        # Same sign convention as LightZero compute_actor_learner_balance:
        #   -1.0 => actors (self-play) bottleneck; 0.0 => balanced; +1.0 => learner (op) bottleneck
        cur["actor_learner_balance"] = float((op_dur - sp_dur) / tot)


def parse_training_log(path: Path) -> List[Dict[str, float]]:
    """Parse per-iteration self-play summaries & phase timings from MiniZero Training.log."""
    if not path.is_file():
        return []
    iters: List[Dict[str, float]] = []
    cur: Optional[Dict[str, float]] = None
    open_op_iter: Optional[Dict[str, float]] = None
    cum_envsteps = 0.0
    cum_episodes = 0.0
    for raw in path.read_text(errors="ignore").splitlines():
        ts = _parse_log_timestamp(raw)
        m = _SP_ITER_RE.search(raw)
        if m:
            if cur is not None and "games" in cur and "avg_len" in cur:
                cum_envsteps += round(cur["games"] * cur["avg_len"])
                cum_episodes += cur["games"]
                cur["cum_envsteps"] = cum_envsteps
                cur["cum_episodes"] = cum_episodes
                _finalize_training_iter(cur)
                iters.append(cur)
            cur = {"iteration": float(int(m.group(1)))}
            continue
        if cur is None:
            continue
        if ts is not None:
            if _SP_START_RE.search(raw) and "_sp_t0" not in cur:
                cur["_sp_t0"] = ts
                continue
            if _SP_END_RE.search(raw):
                cur["_sp_t1"] = ts
                continue
            if _OP_START_RE.search(raw) and "_op_t0" not in cur:
                cur["_op_t0"] = ts
                open_op_iter = cur
                continue
            if _OP_END_RE.search(raw):
                target = open_op_iter if open_op_iter is not None else cur
                target["_op_t1"] = ts
                if target is not cur:
                    _finalize_training_iter(target)
                open_op_iter = None
                continue
        mg = _SP_GAMES_RE.search(raw)
        if mg:
            cur["games"] = float(int(mg.group(1)))
            continue
        ml = _SP_LEN_RE.search(raw)
        if ml:
            cur["avg_len"] = float(ml.group(1))
            continue
        mr = _SP_RET_RE.search(raw)
        if mr:
            cur["avg_ret"] = float(mr.group(1))
            continue
    if cur is not None and "games" in cur and "avg_len" in cur:
        cum_envsteps += round(cur["games"] * cur["avg_len"])
        cum_episodes += cur["games"]
        cur["cum_envsteps"] = cum_envsteps
        cur["cum_episodes"] = cum_episodes
        _finalize_training_iter(cur)
        iters.append(cur)
    return iters


def parse_op_log(path: Path) -> List[Dict[str, float]]:
    """Parse optimizer step logs from MiniZero op.log."""
    if not path.is_file():
        return []
    rows: List[Dict[str, float]] = []
    cur: Optional[Dict[str, float]] = None
    cur_iter = 0
    for raw in path.read_text(errors="ignore").splitlines():
        mi = _SP_ITER_RE.search(raw)
        if mi:
            cur_iter = int(mi.group(1))
            continue
        ms = _OP_STEP_RE.search(raw)
        if ms:
            if cur is not None:
                rows.append(cur)
            cur = {
                "step": float(int(ms.group(1))),
                "lr": float(ms.group(2)),
                "iteration": float(cur_iter),
            }
            continue
        if cur is not None:
            mkv = _OP_KV_RE.match(raw)
            if mkv:
                cur[mkv.group(1)] = float(mkv.group(2))
    if cur is not None:
        rows.append(cur)
    return rows


def estimate_envsteps_for_step(step: int, sp_iters: List[Dict[str, float]], op_rows: List[Dict[str, float]]) -> int:
    """Estimate cumulative self-play envsteps corresponding to a given training step."""
    if not sp_iters:
        return 0
    iter_to_env = {int(r["iteration"]): int(round(r["cum_envsteps"])) for r in sp_iters}
    # Match exact or nearest preceding op_row iteration
    best_iter = 0
    for row in op_rows:
        if int(row["step"]) <= step and int(row["iteration"]) > best_iter:
            best_iter = int(row["iteration"])
    if best_iter in iter_to_env:
        return iter_to_env[best_iter]
    if step == 0:
        return 0
    return int(round(sp_iters[-1]["cum_envsteps"]))


def list_checkpoints(model_dir: Path) -> List[Tuple[int, Path]]:
    if not model_dir.is_dir():
        return []
    found: List[Tuple[int, Path]] = []
    for p in model_dir.iterdir():
        m = _CKPT_RE.match(p.name)
        if m and p.is_file() and p.stat().st_size > 0:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    return found


def _play_single_game(
    env: mz_py.Environment,
    map_seed: int,
    p1_kind: str,
    p1_obj,
    p1_name: str,
    p2_kind: str,
    p2_obj,
    p2_name: str,
    rng_seed: int,
    tracker: Optional[GalconBehaviorTracker] = None,
    sim_spec: Optional[ArenaSimSpec] = None,
) -> Tuple[float, int, Optional[Dict[int, Dict[str, float]]]]:
    """Play one Galcon game; returns (score_p1 in {-1, 0, +1}, num_steps, by_player_behavior)."""
    env.reset_seed(map_seed)
    if tracker is not None:
        tracker.reset(env)
    for kind, obj in ((p1_kind, p1_obj), (p2_kind, p2_obj)):
        if kind == "console" and obj is not None:
            obj.reset_seed(map_seed)
        elif kind == "bot" and obj is not None and hasattr(obj, "reset"):
            obj.reset()

    spec = sim_spec or ArenaSimSpec()
    rng = np.random.RandomState(rng_seed)
    if spec.simultaneous_moves:
        def _player_stride(kind: str, obj) -> int:
            if kind == "console" and obj is not None and spec.tick_dt > 0.0:
                ratio = obj.sim_spec.tick_dt / spec.tick_dt
                if ratio > 1.0 + 1e-6:
                    return max(1, int(round(ratio)))
            return 1

        p1_stride = _player_stride(p1_kind, p1_obj)
        p2_stride = _player_stride(p2_kind, p2_obj)

        while not env.is_terminal():
            tick_idx = int(env.step_count())
            p1_tokens: List[str]
            p2_tokens: List[str]
            p1_act_id: Optional[int] = None
            p2_act_id: Optional[int] = None

            if p1_kind == "console":
                if tick_idx % p1_stride == 0:
                    tok1 = p1_obj.reg_genmove_token(1)
                    if tracker is not None:
                        lv1 = p1_obj.last_value()
                        if lv1 is not None:
                            tracker.record_value(1, lv1[0])
                    if tok1 and tok1[:2].upper() == "MS":
                        p1_act_id = None
                    else:
                        p1_act_id = token_to_action_id(tok1, spec) if p1_obj.sim_spec.obs_mode == spec.obs_mode else None
                    p1_tokens = [] if (not tok1 or tok1.upper() == "PASS" or tok1 == "0") else [tok1]
                else:
                    p1_act_id = 0
                    p1_tokens = []
            elif p1_kind == "policy":
                env.set_turn(1)
                tok1 = p1_obj.pick_token(env, spec)
                if tracker is not None:
                    tracker.record_value(1, getattr(p1_obj, "last_value_own", None))
                p1_act_id = None if (tok1 and tok1[:2].upper() == "MS") else token_to_action_id(tok1, spec)
                p1_tokens = [] if (not tok1 or tok1.upper() == "PASS" or tok1 == "0") else [tok1]
            else:
                p1_tokens = _bot_pick_native_tokens(p1_obj, p1_name, env, 1, rng, sim_spec=spec)

            if p2_kind == "console":
                if tick_idx % p2_stride == 0:
                    tok2 = p2_obj.reg_genmove_token(2)
                    if tracker is not None:
                        lv2 = p2_obj.last_value()
                        if lv2 is not None:
                            tracker.record_value(2, lv2[0])
                    if tok2 and tok2[:2].upper() == "MS":
                        p2_act_id = None
                    else:
                        p2_act_id = token_to_action_id(tok2, spec) if p2_obj.sim_spec.obs_mode == spec.obs_mode else None
                    p2_tokens = [] if (not tok2 or tok2.upper() == "PASS" or tok2 == "0") else [tok2]
                else:
                    p2_act_id = 0
                    p2_tokens = []
            elif p2_kind == "policy":
                env.set_turn(2)
                tok2 = p2_obj.pick_token(env, spec)
                if tracker is not None:
                    tracker.record_value(2, getattr(p2_obj, "last_value_own", None))
                p2_act_id = None if (tok2 and tok2[:2].upper() == "MS") else token_to_action_id(tok2, spec)
                p2_tokens = [] if (not tok2 or tok2.upper() == "PASS" or tok2 == "0") else [tok2]
            else:
                p2_tokens = _bot_pick_native_tokens(p2_obj, p2_name, env, 2, rng, sim_spec=spec)

            if tracker is not None:
                if p1_act_id is not None:
                    tracker.before_action(env, 1, p1_act_id)
                elif p1_tokens and p1_tokens[0][:2].upper() == "MS":
                    from tools.galcon_behavior_metrics import _record_ms_token_in_tracker
                    _record_ms_token_in_tracker(tracker, env, 1, p1_tokens[0])
                if p2_act_id is not None:
                    tracker.before_action(env, 2, p2_act_id)
                elif p2_tokens and p2_tokens[0][:2].upper() == "MS":
                    from tools.galcon_behavior_metrics import _record_ms_token_in_tracker
                    _record_ms_token_in_tracker(tracker, env, 2, p2_tokens[0])

            if p1_kind == "console" and p1_obj is not None:
                if p1_stride > 1:
                    p1_obj.step_simultaneous_dt(
                        p1_tokens,
                        p2_tokens,
                        spec.tick_dt,
                        spec.physics_substeps,
                        advance_step=((tick_idx + 1) % p1_stride == 0),
                    )
                else:
                    p1_obj.step_simultaneous(p1_tokens, p2_tokens)
            if p2_kind == "console" and p2_obj is not None and p2_obj is not p1_obj:
                if p2_stride > 1:
                    p2_obj.step_simultaneous_dt(
                        p1_tokens,
                        p2_tokens,
                        spec.tick_dt,
                        spec.physics_substeps,
                        advance_step=((tick_idx + 1) % p2_stride == 0),
                    )
                else:
                    p2_obj.step_simultaneous(p1_tokens, p2_tokens)

            assert env.step_simultaneous(p1_tokens, p2_tokens), (
                f"Failed simultaneous step p1={p1_tokens} ({p1_name}) p2={p2_tokens} ({p2_name})"
            )
            if tracker is not None:
                tracker.after_step(env)
    else:
        while not env.is_terminal():
            cur = env.turn()
            if cur == 1:
                act_kind, act_obj, act_name = p1_kind, p1_obj, p1_name
                other_kind, other_obj = p2_kind, p2_obj
            else:
                act_kind, act_obj, act_name = p2_kind, p2_obj, p2_name
                other_kind, other_obj = p1_kind, p1_obj

            move_token: Optional[str] = None
            use_str_env = False
            if act_kind == "console":
                move_token = act_obj.genmove_token(cur)
                if tracker is not None:
                    lv = act_obj.last_value()
                    if lv is not None:
                        tracker.record_value(cur, lv[0])
                if act_obj.sim_spec.obs_mode != spec.obs_mode:
                    use_str_env = True
                    act_id = 0 if move_token.strip().upper() in ("PASS", "0") else 1
                else:
                    act_id = token_to_action_id(move_token, spec)
            elif act_kind == "policy":
                act_id = act_obj.pick_action(env)
                if tracker is not None:
                    tracker.record_value(cur, getattr(act_obj, "last_value_own", None))
            else:
                act_id = _bot_pick_action(act_obj, act_name, env, cur, rng, sim_spec=spec)

            if other_kind == "console" and other_obj is not None:
                need_token = (
                    other_obj.sim_spec.num_send_pcts != spec.num_send_pcts
                    or other_obj.sim_spec.obs_mode != spec.obs_mode
                    or use_str_env
                )
                if need_token:
                    tok_to_play = move_token if move_token is not None else action_id_to_token(act_id, spec)
                    other_obj.play_token(cur, tok_to_play)
                else:
                    other_obj.play(cur, act_id)

            if tracker is not None:
                tracker.before_action(env, cur, act_id)
            if use_str_env:
                assert move_token is not None
                assert env.act_str(cur, move_token), f"Illegal cross-mode action token={move_token} by player {cur} ({act_name})"
            else:
                assert env.act(act_id), f"Illegal action {act_id} (token={move_token}) by player {cur} ({act_name})"
            if tracker is not None:
                tracker.after_step(env)

    by_player = None
    if tracker is not None:
        by_player, _ = tracker.finalize(env)
    return float(env.eval_score(False)), int(env.step_count()), by_player


def play_paired_match(
    env: mz_py.Environment,
    seeds: Sequence[int],
    a_kind: str,
    a_obj,
    a_name: str,
    b_kind: str,
    b_obj,
    b_name: str,
    tracker: Optional[GalconBehaviorTracker] = None,
    sim_spec: Optional[ArenaSimSpec] = None,
) -> Dict[str, object]:
    """Play 2*len(seeds) side-swapped games on identical map seeds."""
    wins_a = draws = losses_a = 0
    wins_a_p1 = draws_a_p1 = games_a_p1 = 0
    wins_a_p2 = draws_a_p2 = games_a_p2 = 0
    p1_wins = p1_draws = p1_games = 0
    total_steps = 0
    behavior_a: Dict[str, List[float]] = {}

    def _accum_behavior(bm: Optional[Dict[str, float]]) -> None:
        if not bm:
            return
        for bk, bv in bm.items():
            if math.isfinite(bv):
                behavior_a.setdefault(bk, []).append(float(bv))

    for map_seed in seeds:
        # Game 1: A as P1, B as P2
        s1, st1, bp1 = _play_single_game(
            env, map_seed, a_kind, a_obj, a_name, b_kind, b_obj, b_name, map_seed * 31 + 1,
            tracker=tracker, sim_spec=sim_spec,
        )
        total_steps += st1
        p1_games += 1
        games_a_p1 += 1
        if s1 > 0:
            wins_a += 1
            wins_a_p1 += 1
            p1_wins += 1
        elif s1 < 0:
            losses_a += 1
        else:
            draws += 1
            draws_a_p1 += 1
            p1_draws += 1
        if bp1 is not None:
            _accum_behavior(bp1.get(1))

        # Game 2: B as P1, A as P2
        s2, st2, bp2 = _play_single_game(
            env, map_seed, b_kind, b_obj, b_name, a_kind, a_obj, a_name, map_seed * 31 + 2,
            tracker=tracker, sim_spec=sim_spec,
        )
        total_steps += st2
        p1_games += 1
        games_a_p2 += 1
        if s2 > 0:
            losses_a += 1
            p1_wins += 1
        elif s2 < 0:
            wins_a += 1
            wins_a_p2 += 1
        else:
            draws += 1
            draws_a_p2 += 1
            p1_draws += 1
        if bp2 is not None:
            _accum_behavior(bp2.get(2))

    n_games = wins_a + draws + losses_a
    return {
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "games": n_games,
        "total_steps": total_steps,
        "p1_score": p1_wins + 0.5 * p1_draws,
        "p1_games": p1_games,
        "wins_a_p1": wins_a_p1,
        "draws_a_p1": draws_a_p1,
        "games_a_p1": games_a_p1,
        "wins_a_p2": wins_a_p2,
        "draws_a_p2": draws_a_p2,
        "games_a_p2": games_a_p2,
        "behavior_a": behavior_a,
    }


def _seed_anchor_bot_matches(
    env: mz_py.Environment,
    ladder: EloLadder,
    num_pairs: int = 8,
    base_seed: int = 900000,
    sim_spec: Optional[ArenaSimSpec] = None,
) -> None:
    """Seed round-robin anchor bot matches if ladder has no matches yet."""
    if ladder.matches:
        return
    bots = list(ladder.anchor_bot_types)
    if len(bots) < 2:
        return
    print(f"[EloLadder] Seeding anchor bot calibration ({len(bots)} bots, {2 * num_pairs} games/pair)...", flush=True)
    seed_cursor = base_seed
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            ba, bb = bots[i], bots[j]
            obj_a = make_bot(ba) if ba not in ("random", "pass") else None
            obj_b = make_bot(bb) if bb not in ("random", "pass") else None
            seeds = list(range(seed_cursor, seed_cursor + num_pairs))
            seed_cursor += num_pairs
            res = play_paired_match(env, seeds, "bot", obj_a, ba, "bot", obj_b, bb, sim_spec=sim_spec)
            ladder.record_match(
                f"bot:{ba}",
                f"bot:{bb}",
                wins_a=int(res["wins_a"]),
                draws=int(res["draws"]),
                losses_a=int(res["losses_a"]),
                metadata={"calibration": True},
            )
    ladder.fit_ratings()
    print("[EloLadder] Anchor calibration complete:\n" + ladder.format_leaderboard(), flush=True)


def resolve_benchmark_pool_arg(
    raw: Optional[str],
    cfg_path: Optional[Path] = None,
    pool_root: Path = DEFAULT_BENCHMARK_POOL_DIR,
    eval_tick_dt: Optional[float] = None,
) -> Optional[Path]:
    """Resolve --benchmark-pool CLI value ('auto', 'none', or explicit path).

    In 'auto' mode, resolves strictly to the ruleset-keyed pool matching cfg_path
    (e.g. '<pool_root>/6p_8x8_noredir_t100/benchmark_pool.json' vs '6p_8x8_redir_t100')
    so redirect/no-redirect or different map sizes never mix Elo scales.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "off", "false", "disabled"):
        return None
    if s.lower() == "auto":
        if cfg_path is not None:
            keyed = default_pool_path_for_cfg(cfg_path, pool_root=pool_root, eval_tick_dt=eval_tick_dt)
            if keyed.is_file():
                return keyed
            slug = env_signature_slug(env_signature_from_cfg(cfg_path))
            try:
                from galcon_bot_arena.ladders import calibrate_cli_hint, sim_config_from_minizero_cfg

                hint = calibrate_cli_hint(sim_config_from_minizero_cfg(cfg_path))
            except Exception:
                hint = "python -m galcon_bot_arena ladder calibrate ..."
            print(
                f"[BenchElo] No canonical galcon-bot-arena ladder found for env '{slug}' at {keyed}; "
                f"falling back to self-play ladder (calibrate one in galcon-bot-arena via: {hint}).",
                flush=True,
            )
            return None
        canon = default_canonical_6p_ladder_path()
        if canon is not None and canon.is_file():
            return canon
        return DEFAULT_BENCHMARK_POOL_PATH if DEFAULT_BENCHMARK_POOL_PATH.is_file() else None
    p = Path(s).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Benchmark pool file not found: {p}")
    return p


class MiniZeroEloDaemon:
    def __init__(
        self,
        run_dir: Path,
        cfg_path: Path,
        simulations: int = 50,
        gpu_id: int = -1,
        anchor_bots: Optional[Sequence[str]] = None,
        games_per_opponent: int = 24,
        opponents_per_eval: int = 4,
        allocation_mode: str = "fisher",
        min_games_per_opponent: int = 4,
        max_ladder_size: int = 10,
        promotion_win_rate: float = 0.55,
        promotion_elo_margin: float = 50.0,
        prior_draws: float = 0.1,
        min_step_gap: int = 1500,
        eval_random_games: int = 16,
        poll_interval: float = 15.0,
        base_seed: int = 100000,
        benchmark_pool_path: Optional[Path] = None,
        enable_self_play_elo: Optional[bool] = None,
        eval_tick_dt: Optional[float] = None,
        estimate_elo: Optional[float] = None,
        refresh_benchmark_snapshot: bool = False,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.cfg_path = cfg_path.resolve()
        cfg_spec = ArenaSimSpec.from_cfg(self.cfg_path)
        self._cfg_sim_spec = cfg_spec
        self.eval_tick_dt: Optional[float] = (
            float(eval_tick_dt) if (eval_tick_dt is not None and float(eval_tick_dt) > 0.0) else None
        )
        if self.eval_tick_dt is not None and abs(self.eval_tick_dt - cfg_spec.tick_dt) > 1e-9:
            target_max_ticks = max(1, int(round(cfg_spec.max_ticks * cfg_spec.tick_dt / self.eval_tick_dt)))
            target_substeps = max(1, int(round(cfg_spec.physics_substeps * self.eval_tick_dt / cfg_spec.tick_dt)))
            self._sim_spec = dc_replace(
                cfg_spec,
                tick_dt=self.eval_tick_dt,
                max_ticks=target_max_ticks,
                physics_substeps=target_substeps,
            )
        else:
            self._sim_spec = cfg_spec
        from tools.eval_galcon_bots import resolve_arena_bots

        anchor_bots = tuple(resolve_arena_bots(anchor_bots))
        self.simulations = int(simulations)
        self.gpu_id = int(gpu_id)
        self.games_per_opponent = max(2, int(games_per_opponent))
        self.opponents_per_eval = max(1, int(opponents_per_eval))
        self.allocation_mode = str(allocation_mode or "fisher").strip().lower()
        if self.allocation_mode not in ("fisher", "uniform"):
            raise ValueError(f"Unsupported allocation_mode: {allocation_mode!r}")
        self.min_games_per_opponent = max(2, int(min_games_per_opponent))
        self.eval_random_games = max(2, int(eval_random_games))
        self.min_step_gap = max(0, int(min_step_gap))
        self.poll_interval = float(poll_interval)
        self.base_seed = int(base_seed)

        self.elo_dir = self.run_dir / "elo_ladder"
        self.rungs_dir = self.elo_dir / "rungs"
        self.state_path = self.elo_dir / "state.json"
        self.leaderboard_path = self.elo_dir / "leaderboard.txt"
        self.benchmark_history_path = self.elo_dir / "benchmark_history.txt"
        self.benchmark_snapshot_path = self.elo_dir / "benchmark_pool_snapshot.json"
        self.best_ckpt_path = self.elo_dir / "elo_ckpt_best.pt"
        self.self_best_ckpt_path = self.elo_dir / "elo_ckpt_self_best.pt"
        self.elo_dir.mkdir(parents=True, exist_ok=True)

        self.benchmark_pool: Optional[FrozenBenchmarkPool] = None
        if benchmark_pool_path is not None:
            if self.benchmark_snapshot_path.is_file() and not refresh_benchmark_snapshot:
                self.benchmark_pool = FrozenBenchmarkPool.load(self.benchmark_snapshot_path)
                self.benchmark_pool.validate_compatible(self.cfg_path, eval_tick_dt=self.eval_tick_dt)
                print(
                    f"[EloLadder] Loaded static run benchmark snapshot: {self.benchmark_snapshot_path} "
                    f"({len(self.benchmark_pool.rungs)} rungs)",
                    flush=True,
                )
            else:
                src_pool = FrozenBenchmarkPool.load(benchmark_pool_path)
                src_pool.validate_compatible(self.cfg_path, eval_tick_dt=self.eval_tick_dt)
                if self._sim_spec.simultaneous_moves:
                    # Filter out legacy alternating-turn neural rungs when evaluating a simultaneous-move
                    # model against a canonical arena ladder (arena bots are natively simultaneous).
                    compatible_rungs = []
                    for rung in src_pool.rungs:
                        if rung.kind == "bot":
                            compatible_rungs.append(rung)
                        else:
                            rung_cfg = rung.resolved_cfg_path(src_pool.pool_dir)
                            if rung_cfg is not None and rung_cfg.is_file():
                                # Require explicit env_galcon_simultaneous_moves=true on saved rung configs so
                                # legacy pre-simultaneous neural rungs (which omit the key) are never misclassified.
                                rung_kv = _parse_cfg_kv(rung_cfg)
                                if rung_kv.get("env_galcon_simultaneous_moves", "false").lower() in ("1", "true", "yes", "on"):
                                    compatible_rungs.append(rung)
                    if compatible_rungs:
                        src_pool.rungs = sorted(compatible_rungs, key=lambda r: (r.elo, r.rung_id))
                        src_pool.rung_map = {r.rung_id: r for r in src_pool.rungs}
                # Copy a static, self-contained snapshot into <run_dir>/elo_ladder/ so future ladder
                # updates or bot republishes in galcon-bot-arena never mutate this run's Elo benchmark.
                self.benchmark_pool = src_pool.snapshot_to(self.benchmark_snapshot_path)
                print(
                    f"[EloLadder] Copied static benchmark snapshot -> {self.benchmark_snapshot_path} "
                    f"({len(self.benchmark_pool.rungs)} rungs from {benchmark_pool_path.name})",
                    flush=True,
                )
            if self.benchmark_pool is not None and self.benchmark_pool.arena_sim_config is not None:
                canon_max_ticks = int(self.benchmark_pool.arena_sim_config.get("max_ticks", self._sim_spec.max_ticks))
                if canon_max_ticks != self._sim_spec.max_ticks:
                    print(
                        f"[EloLadder] Aligning eval horizon to canonical ladder max_ticks={canon_max_ticks} "
                        f"(training cfg max_ticks={self._sim_spec.max_ticks}, timeout_is_draw overridden to false for canonical eval)",
                        flush=True,
                    )
                    self._sim_spec = dc_replace(self._sim_spec, max_ticks=canon_max_ticks)
        if enable_self_play_elo is None:
            # Default: frozen benchmark Elo ONLY when a pool is configured; legacy self-play otherwise.
            self.enable_self_play_elo: bool = self.benchmark_pool is None
        else:
            self.enable_self_play_elo = bool(enable_self_play_elo)
        if self.benchmark_pool is None and not self.enable_self_play_elo:
            raise ValueError("At least one of benchmark_pool_path or enable_self_play_elo must be enabled.")
        if self.enable_self_play_elo:
            self.rungs_dir.mkdir(parents=True, exist_ok=True)

        self.learner_tb = SummaryWriter(str(self.run_dir / "log" / "learner"))
        self.eval_tb = SummaryWriter(str(self.run_dir / "log" / "evaluator"))
        self.elo_tb = SummaryWriter(str(self.run_dir / "log" / "elo_evaluator"))

        assert mz_py.load_config_file(str(self.cfg_path)), f"Failed to load cfg {self.cfg_path}"
        self.sgf_env = mz_py.Environment()
        self.sgf_metrics_cfg = GalconMetricsConfig.from_cfg_file(self.cfg_path)
        cfg_kv = _parse_cfg_kv(self.cfg_path)
        needs_eval_override = (
            abs(self._sim_spec.tick_dt - self._cfg_sim_spec.tick_dt) > 1e-9
            or self._sim_spec.max_ticks != self._cfg_sim_spec.max_ticks
            or (
                self.benchmark_pool is not None
                and self.benchmark_pool.arena_sim_config is not None
                and (
                    cfg_kv.get("env_galcon_timeout_is_draw", "false").lower() in ("1", "true", "yes", "on")
                    or abs(float(cfg_kv.get("env_galcon_timeout_reward", "1.0")) - 1.0) > 1e-6
                    or float(cfg_kv.get("env_galcon_timeout_margin_base", "-1.0")) >= 0.0
                )
            )
        )
        if needs_eval_override:
            eval_override = (
                f"env_galcon_tick_seconds={self._sim_spec.tick_dt}:"
                f"env_galcon_max_episode_steps={self._sim_spec.max_ticks}:"
                f"env_galcon_physics_substeps={self._sim_spec.physics_substeps}:"
                f"env_galcon_timeout_is_draw=false:"
                f"env_galcon_timeout_reward=1.0:"
                f"env_galcon_timeout_margin_base=-1.0"
            )
            assert mz_py.load_config_string(eval_override), f"Failed to apply eval override: {eval_override}"
            self.env = mz_py.Environment()
            assert mz_py.load_config_file(str(self.cfg_path))
            self.metrics_cfg = dc_replace(
                self.sgf_metrics_cfg,
                tick_seconds=self._sim_spec.tick_dt,
                max_episode_steps=self._sim_spec.max_ticks,
            )
        else:
            self.env = self.sgf_env
            self.metrics_cfg = self.sgf_metrics_cfg
        self._behavior_tracker = GalconBehaviorTracker(self.metrics_cfg)
        self._sgf_metrics_cache: Dict[int, Tuple[Optional[float], Dict[str, float]]] = {}

        self.ladder: Optional[EloLadder] = None
        self.estimate_elo: Optional[float] = float(estimate_elo) if estimate_elo is not None else None
        self.benchmark_last_elo: Optional[float] = None
        self.benchmark_best_elo: float = float("-inf")
        self.benchmark_best_step: Optional[int] = None
        self.benchmark_history: List[Dict[str, object]] = []

        def _lock_canonical_arena_bot_elos(lad: EloLadder) -> bool:
            """Pin bot Elos strictly to galcon-bot-arena so MiniZero never overrides them."""
            import types as _types
            from galcon_bot_arena.elo import fit_bradley_terry_elo_fixed_anchors
            from galcon_bot_arena.ladders import (
                find_ladder_for_config,
                load_canonical_ladder,
                sim_config_from_minizero_cfg,
            )

            arena_path = find_ladder_for_config(sim_config_from_minizero_cfg(self.cfg_path))
            if arena_path is None:
                return False
            canon = load_canonical_ladder(arena_path)
            fixed_map = canon.fixed_elos(kinds=["bot"])
            if not fixed_map:
                return False
            for r in canon.curate_benchmark_rungs(kinds=("bot",)):
                if r.player_id not in lad.players:
                    lad.register_player(
                        PlayerEntry(
                            player_id=r.player_id,
                            kind="bot",
                            bot_type=r.bot_type,
                            is_anchor=(r.player_id == lad.anchor_id),
                            active=True,
                        )
                    )

            def _fit_fixed(self_lad: EloLadder):
                self_lad.estimates = fit_bradley_terry_elo_fixed_anchors(
                    player_ids=list(self_lad.players.keys()),
                    matches=self_lad.matches,
                    fixed_elos=fixed_map,
                    anchor_id=self_lad.anchor_id,
                    anchor_elo=self_lad.anchor_elo,
                    prior_draws=self_lad.prior_draws,
                    l2_reg=self_lad.l2_reg,
                )
                if self_lad.best_player_id is not None and self_lad.best_player_id in self_lad.estimates:
                    self_lad.best_elo = float(self_lad.estimates[self_lad.best_player_id].elo)
                return self_lad.estimates

            lad.fit_ratings = _types.MethodType(_fit_fixed, lad)  # type: ignore[method-assign]
            lad.fit_ratings()
            return True

        if self.state_path.is_file():
            data = json.loads(self.state_path.read_text())
            self.last_eval_step: int = int(data.get("last_eval_step", -1))
            self.eval_count: int = int(data.get("eval_count", 0))
            self.last_mirrored_op_step: int = int(data.get("last_mirrored_op_step", -1))
            if "benchmark" in data and isinstance(data["benchmark"], dict):
                bdata = data["benchmark"]
                raw_last = bdata.get("last_elo")
                self.benchmark_last_elo = float(raw_last) if raw_last is not None else None
                raw_best = bdata.get("best_elo")
                self.benchmark_best_elo = float(raw_best) if raw_best is not None else float("-inf")
                self.benchmark_best_step = bdata.get("best_step")
                self.benchmark_history = list(bdata.get("history", []))
            if self.enable_self_play_elo:
                if data.get("ladder") is not None:
                    self.ladder = EloLadder.from_dict(data["ladder"])
                    _lock_canonical_arena_bot_elos(self.ladder)
                else:
                    self.ladder = EloLadder(
                        anchor_bots=anchor_bots,
                        anchor_elo=0.0,
                        max_ladder_size=max_ladder_size,
                        opponents_per_eval=self.opponents_per_eval,
                        promotion_win_rate=promotion_win_rate,
                        promotion_elo_margin=promotion_elo_margin,
                        prior_draws=prior_draws,
                    )
                    if not _lock_canonical_arena_bot_elos(self.ladder):
                        _seed_anchor_bot_matches(self.env, self.ladder, sim_spec=self._sim_spec)
                    self._save_state()
            print(f"[EloLadder] Resumed from {self.state_path} (last_eval_step={self.last_eval_step})", flush=True)
        else:
            self.last_eval_step = -1
            self.eval_count = 0
            self.last_mirrored_op_step = -1
            if self.enable_self_play_elo:
                self.ladder = EloLadder(
                    anchor_bots=anchor_bots,
                    anchor_elo=0.0,
                    max_ladder_size=max_ladder_size,
                    opponents_per_eval=self.opponents_per_eval,
                    promotion_win_rate=promotion_win_rate,
                    promotion_elo_margin=promotion_elo_margin,
                    prior_draws=prior_draws,
                )
                if not _lock_canonical_arena_bot_elos(self.ladder):
                    _seed_anchor_bot_matches(self.env, self.ladder, sim_spec=self._sim_spec)
            self._save_state()

        self._cand_console: Optional[MiniZeroConsolePlayer] = None
        self._opp_consoles: Dict[Tuple[str, int], Tuple[MiniZeroConsolePlayer, str]] = {}
        self._stop = False

    def _format_benchmark_history(self) -> str:
        lines = []
        if self.benchmark_pool is not None:
            lines.append(self.benchmark_pool.format_table())
            lines.append("")
        lines.append("Evaluation History (Frozen External Benchmark Scale):")
        lines.append(f"{'Step':>8}  {'Envsteps':>10}  {'Elo':>8}  {'±Std':>6}  {'Best':>8}  {'WR%':>6}  {'Games':>5}  Opponents")
        lines.append("-" * 100)
        for row in self.benchmark_history:
            opps_s = ", ".join(f"{o['rung_id']}({o['wins']}-{o['losses']})" for o in row.get("opponents", []))
            lines.append(
                f"{int(row['step']):8d}  {int(row['envsteps']):10d}  "
                f"{float(row['elo']):8.1f}  {float(row['elo_std']):6.1f}  "
                f"{float(row['best_elo']):8.1f}  {float(row['win_rate']) * 100.0:5.1f}%  "
                f"{int(row['games']):5d}  {opps_s}"
            )
        return "\n".join(lines) + "\n"

    def _save_state(self) -> None:
        payload: Dict[str, object] = {
            "last_eval_step": self.last_eval_step,
            "eval_count": self.eval_count,
            "last_mirrored_op_step": self.last_mirrored_op_step,
            "mode": {
                "benchmark_pool": str(self.benchmark_pool.pool_path) if self.benchmark_pool is not None else None,
                "enable_self_play_elo": self.enable_self_play_elo,
            },
            "benchmark": {
                "pool_path": str(self.benchmark_pool.pool_path) if self.benchmark_pool is not None else None,
                "last_elo": self.benchmark_last_elo,
                "best_elo": self.benchmark_best_elo if math.isfinite(self.benchmark_best_elo) else None,
                "best_step": self.benchmark_best_step,
                "history": self.benchmark_history,
            },
            "ladder": self.ladder.to_dict() if self.ladder is not None else None,
        }
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        os.replace(tmp, self.state_path)
        if self.ladder is not None:
            self.leaderboard_path.write_text(self.ladder.format_leaderboard() + "\n")
        if self.benchmark_pool is not None:
            self.benchmark_history_path.write_text(self._format_benchmark_history())

    def _get_sgf_metrics(self, iteration: int) -> Tuple[Optional[float], Dict[str, float]]:
        if iteration <= 0:
            return None, {}
        if iteration not in self._sgf_metrics_cache:
            sgf_path = self.run_dir / "sgf" / f"{iteration}.sgf"
            if sgf_path.is_file():
                self._sgf_metrics_cache[iteration] = analyze_sgf_file(
                    sgf_path, self.sgf_env, cfg=self.sgf_metrics_cfg, max_replay_games=32
                )
            else:
                return None, {}
        return self._sgf_metrics_cache[iteration]

    def mirror_learner_logs(self) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
        sp_iters = parse_training_log(self.run_dir / "Training.log")
        op_rows = parse_op_log(self.run_dir / "op.log")

        iter_sp_map = {int(r["iteration"]): r for r in sp_iters}
        # Track most recent completed timing snapshot as fallback if current iter's Optimization isn't finished yet
        latest_timed_sp: Optional[Dict[str, float]] = None
        for r in sp_iters:
            if "actor_learner_balance" in r:
                latest_timed_sp = r

        wrote = False
        for row in op_rows:
            step = int(row["step"])
            if step <= self.last_mirrored_op_step:
                continue
            if "loss_policy" in row:
                self.learner_tb.add_scalar("learner_iter/policy_loss_avg", row["loss_policy"], step)
            if "loss_policy_pair" in row:
                self.learner_tb.add_scalar("learner_iter/policy_pair_loss_avg", row["loss_policy_pair"], step)
            if "loss_policy_pct" in row:
                self.learner_tb.add_scalar("learner_iter/policy_pct_loss_avg", row["loss_policy_pct"], step)
            if "policy_pct_entropy" in row:
                self.learner_tb.add_scalar("learner_iter/policy_pct_entropy_avg", row["policy_pct_entropy"], step)
            if "target_pct_entropy" in row:
                self.learner_tb.add_scalar("learner_iter/target_pct_entropy_avg", row["target_pct_entropy"], step)
            if "policy_mean_send_pct" in row:
                self.learner_tb.add_scalar("learner_iter/policy_mean_send_pct_avg", row["policy_mean_send_pct"], step)
            if "target_mean_send_pct" in row:
                self.learner_tb.add_scalar("learner_iter/target_mean_send_pct_avg", row["target_mean_send_pct"], step)
            if "accuracy_policy_pct" in row:
                self.learner_tb.add_scalar("learner_iter/policy_pct_accuracy_avg", row["accuracy_policy_pct"], step)
            if "loss_value" in row:
                self.learner_tb.add_scalar("learner_iter/value_loss_avg", row["loss_value"], step)
            if "loss_aux_own" in row:
                self.learner_tb.add_scalar("learner_iter/aux_own_loss_avg", row["loss_aux_own"], step)
            if "loss_aux_prod" in row:
                self.learner_tb.add_scalar("learner_iter/aux_prod_loss_avg", row["loss_aux_prod"], step)
            if "accuracy_aux_own" in row:
                self.learner_tb.add_scalar("learner_iter/aux_own_accuracy_avg", row["accuracy_aux_own"], step)
            if "loss_total" in row:
                self.learner_tb.add_scalar("learner_iter/total_loss_avg", row["loss_total"], step)
            elif "loss_policy" in row and "loss_value" in row:
                self.learner_tb.add_scalar(
                    "learner_iter/total_loss_avg", row["loss_policy"] + row["loss_value"], step
                )
            if "accuracy_policy" in row:
                self.learner_tb.add_scalar("learner_iter/policy_accuracy_avg", row["accuracy_policy"], step)
            if "policy_entropy" in row:
                self.learner_tb.add_scalar("learner_iter/policy_entropy_avg", row["policy_entropy"], step)
            if "target_policy_entropy" in row:
                self.learner_tb.add_scalar("learner_iter/target_policy_entropy_avg", row["target_policy_entropy"], step)
            if "policy_action0_prob" in row:
                self.learner_tb.add_scalar("learner_iter/policy_action0_prob_avg", row["policy_action0_prob"], step)
            if "target_action0_prob" in row:
                self.learner_tb.add_scalar("learner_iter/target_action0_prob_avg", row["target_action0_prob"], step)
            if "total_grad_norm_before_clip" in row:
                self.learner_tb.add_scalar(
                    "learner_iter/total_grad_norm_before_clip_avg", row["total_grad_norm_before_clip"], step
                )
            if "predicted_values" in row:
                self.learner_tb.add_scalar("learner_iter/predicted_values_avg", row["predicted_values"], step)
            if "target_value" in row:
                self.learner_tb.add_scalar("learner_iter/target_value_avg", row["target_value"], step)
            if "lr" in row:
                self.learner_tb.add_scalar("learner_iter/cur_lr_avg", row["lr"], step)

            it = int(row["iteration"])
            sgf_action0_rate, sgf_behavior = self._get_sgf_metrics(it)
            if sgf_action0_rate is not None:
                self.learner_tb.add_scalar("learner_iter/action0_taken_rate_avg", sgf_action0_rate, step)
                self.learner_tb.add_scalar("async_learner/behavior_action0_taken_rate", sgf_action0_rate, step)
            elif "target_action0_prob" in row:
                self.learner_tb.add_scalar("learner_iter/action0_taken_rate_avg", row["target_action0_prob"], step)

            sp = iter_sp_map.get(it) or (sp_iters[-1] if sp_iters else None)
            if sp is not None:
                cum_env = float(sp["cum_envsteps"])
                self.learner_tb.add_scalar("async_learner/ingested_envsteps", cum_env, step)
                if "cum_episodes" in sp:
                    self.learner_tb.add_scalar("async_learner/ingested_episodes", float(sp["cum_episodes"]), step)
                if cum_env > 0:
                    self.learner_tb.add_scalar("async_learner/replay_ratio", step / cum_env, step)
                if "avg_len" in sp:
                    self.learner_tb.add_scalar("async_learner/avg_game_length", sp["avg_len"], step)
                if "avg_ret" in sp:
                    self.learner_tb.add_scalar("async_learner/behavior_p1_win_rate", 0.5 * (sp["avg_ret"] + 1.0), step)

                timing_src = sp if "actor_learner_balance" in sp else latest_timed_sp
                if timing_src is not None and "actor_learner_balance" in timing_src:
                    self.learner_tb.add_scalar(
                        "async_learner/actor_learner_balance", timing_src["actor_learner_balance"], step
                    )
                    self.learner_tb.add_scalar("async_learner/sp_time_sec", timing_src["sp_time_sec"], step)
                    self.learner_tb.add_scalar("async_learner/op_time_sec", timing_src["op_time_sec"], step)
                    self.learner_tb.add_scalar("async_learner/sp_time_fraction", timing_src["sp_time_fraction"], step)

            for bk, bv in sgf_behavior.items():
                if bk == "p1_win_rate" and sp is not None and "avg_ret" in sp:
                    continue  # exact full-iteration p1_win_rate already logged from Training.log
                if math.isfinite(bv):
                    self.learner_tb.add_scalar(f"async_learner/behavior_{bk}", bv, step)

            self.last_mirrored_op_step = step
            wrote = True

        if wrote:
            self.learner_tb.flush()
            self._save_state()
        return sp_iters, op_rows

    def _snapshot_checkpoint(self, ckpt_path: Path, snap_dir: Path) -> Path:
        """Copy checkpoint after waiting briefly for its size to stabilize (avoids mid-write reads)."""
        prev_size = -1
        for _ in range(10):
            cur_size = ckpt_path.stat().st_size if ckpt_path.is_file() else -1
            if cur_size > 0 and cur_size == prev_size:
                break
            prev_size = cur_size
            time.sleep(0.15)
        snap_pt = snap_dir / ckpt_path.name
        shutil.copy2(ckpt_path, snap_pt)
        return snap_pt

    def _get_player(
        self,
        slot: str,
        model_pt: Path,
        cfg_path: Optional[Path] = None,
        simulations: Optional[int] = None,
    ):
        sims = self.simulations if simulations is None else int(simulations)
        cfg = (self.cfg_path if cfg_path is None else cfg_path).resolve()
        if sims <= 0:
            return "policy", MiniZeroPolicyPlayer(model_pt, gpu_id=self.gpu_id)
        if slot == "cand":
            if self._cand_console is None:
                self._cand_console = MiniZeroConsolePlayer(model_pt, cfg, sims, gpu_id=self.gpu_id)
            else:
                try:
                    self._cand_console.load_model(model_pt)
                except RuntimeError:
                    # Recover cleanly if console exited on a transient load error
                    self._cand_console.close()
                    self._cand_console = MiniZeroConsolePlayer(model_pt, cfg, sims, gpu_id=self.gpu_id)
            return "console", self._cand_console
        else:
            key = (str(cfg), sims)
            entry = self._opp_consoles.get(key)
            if entry is None:
                # Only one opponent is played at a time; close any previous opponent
                # console worker before spawning a new (cfg, sims) process.
                for prev_player, _ in self._opp_consoles.values():
                    prev_player.close()
                self._opp_consoles.clear()
                player = MiniZeroConsolePlayer(model_pt, cfg, sims, gpu_id=self.gpu_id)
                self._opp_consoles[key] = (player, str(model_pt))
                return "console", player
            player, loaded_pt = entry
            if loaded_pt != str(model_pt):
                try:
                    player.load_model(model_pt)
                except RuntimeError:
                    player.close()
                    player = MiniZeroConsolePlayer(model_pt, cfg, sims, gpu_id=self.gpu_id)
                self._opp_consoles[key] = (player, str(model_pt))
            return "console", player

    def _close_consoles(self) -> None:
        if self._cand_console is not None:
            self._cand_console.close()
            self._cand_console = None
        for player, _ in self._opp_consoles.values():
            player.close()
        self._opp_consoles.clear()

    def _play_benchmark_rung(
        self,
        step: int,
        rung: BenchmarkRung,
        num_pairs: int,
        cand_kind: str,
        cand_obj,
        candidate_id: str,
    ) -> Dict[str, object]:
        assert self.benchmark_pool is not None
        seeds = self.benchmark_pool.seeds_for_rung(rung.rung_id, num_pairs)
        if rung.kind == "bot":
            bot_name = rung.bot_type or rung.rung_id.replace("bot:", "")
            opp_obj = make_bot(bot_name) if bot_name not in ("random", "pass") else None
            res = play_paired_match(
                self.env, seeds, cand_kind, cand_obj, candidate_id, "bot", opp_obj, bot_name,
                tracker=self._behavior_tracker, sim_spec=self._sim_spec,
            )
        else:
            opp_pt = rung.resolved_model_path(self.benchmark_pool.pool_dir)
            opp_cfg = rung.resolved_cfg_path(self.benchmark_pool.pool_dir)
            assert opp_pt is not None and opp_pt.is_file(), f"Missing frozen rung model: {opp_pt}"
            assert opp_cfg is not None and opp_cfg.is_file(), f"Missing frozen rung cfg: {opp_cfg}"
            opp_kind, opp_obj = self._get_player("opp", opp_pt, cfg_path=opp_cfg, simulations=rung.simulations)
            res = play_paired_match(
                self.env, seeds, cand_kind, cand_obj, candidate_id, opp_kind, opp_obj, rung.rung_id,
                tracker=self._behavior_tracker, sim_spec=self._sim_spec,
            )
        w, d, l = int(res["wins_a"]), int(res["draws"]), int(res["losses_a"])
        wr = (w + 0.5 * d) / max(1, w + d + l)
        print(
            f"  [bench iter {step}] vs {rung.rung_id:20s} (Elo {rung.elo:6.1f}): "
            f"{w}W/{d}D/{l}L ({wr * 100:5.1f}%)",
            flush=True,
        )
        return res

    def _benchmark_target_elo(self) -> Optional[float]:
        """Target Elo for bracket selection & Fisher allocation (measured last_elo, else --estimate-elo)."""
        return self.benchmark_last_elo if self.benchmark_last_elo is not None else self.estimate_elo

    def _evaluate_benchmark_pool(
        self,
        step: int,
        envsteps: int,
        snap_pt: Path,
        cand_kind: str,
        cand_obj,
        candidate_id: str,
        random_res_accum: Dict[str, int],
        random_behavior_pools: Dict[str, List[float]],
    ) -> Tuple[float, float, Dict[str, float]]:
        assert self.benchmark_pool is not None
        t0 = time.perf_counter()
        num_pairs = max(1, self.games_per_opponent // 2)
        target_elo = self._benchmark_target_elo()
        initial_rungs = self.benchmark_pool.select_opponents(target_elo, k=self.opponents_per_eval)
        total_pairs = num_pairs * len(initial_rungs)
        if self.allocation_mode == "fisher":
            pairs_by_rung = allocate_fisher_pairs(
                initial_rungs,
                target_elo,
                total_pairs=total_pairs,
                min_pairs=max(1, self.min_games_per_opponent // 2),
            )
        else:
            pairs_by_rung = {r.rung_id: num_pairs for r in initial_rungs}
        expand_pairs = max(1, min(num_pairs, 8))

        played_ids: set = set()
        bt_inputs: List[Tuple[float, int, int, int]] = []
        opp_summaries: List[Dict[str, object]] = []
        bot_win_rates: Dict[str, float] = {}
        score_vs_top: Optional[float] = None
        score_vs_anchor: Optional[float] = None

        tot_wins = tot_draws = tot_losses = tot_steps = 0
        tot_p1_score = 0.0
        tot_p1_games = 0
        tot_wins_as_p1 = tot_draws_as_p1 = tot_games_as_p1 = 0
        tot_wins_as_p2 = tot_draws_as_p2 = tot_games_as_p2 = 0
        elo_behavior_pools: Dict[str, List[float]] = {}

        def _record_rung_result(rung: BenchmarkRung, res: Dict[str, object]) -> None:
            nonlocal tot_wins, tot_draws, tot_losses, tot_steps
            nonlocal tot_p1_score, tot_p1_games
            nonlocal tot_wins_as_p1, tot_draws_as_p1, tot_games_as_p1
            nonlocal tot_wins_as_p2, tot_draws_as_p2, tot_games_as_p2
            nonlocal score_vs_top, score_vs_anchor

            w, d, l = int(res["wins_a"]), int(res["draws"]), int(res["losses_a"])
            n = w + d + l
            wr = (w + 0.5 * d) / max(1, n)
            played_ids.add(rung.rung_id)
            bt_inputs.append((rung.elo, w, d, l))
            opp_summaries.append({"rung_id": rung.rung_id, "elo": rung.elo, "wins": w, "draws": d, "losses": l})

            tot_wins += w
            tot_draws += d
            tot_losses += l
            tot_steps += int(res["total_steps"])
            tot_p1_score += float(res["p1_score"])
            tot_p1_games += int(res["p1_games"])
            tot_wins_as_p1 += int(res["wins_a_p1"])
            tot_draws_as_p1 += int(res["draws_a_p1"])
            tot_games_as_p1 += int(res["games_a_p1"])
            tot_wins_as_p2 += int(res["wins_a_p2"])
            tot_draws_as_p2 += int(res["draws_a_p2"])
            tot_games_as_p2 += int(res["games_a_p2"])
            for bk, bvals in res["behavior_a"].items():
                elo_behavior_pools.setdefault(bk, []).extend(bvals)

            if rung.kind == "bot":
                bname = rung.bot_type or rung.rung_id.replace("bot:", "")
                bot_win_rates[bname] = wr
                if bname == "random":
                    for k in random_res_accum:
                        random_res_accum[k] += int(res[k])
                    for bk, bvals in res["behavior_a"].items():
                        random_behavior_pools.setdefault(bk, []).extend(bvals)
            if rung.rung_id == self.benchmark_pool.top_rung.rung_id:
                score_vs_top = wr
            if rung.rung_id == self.benchmark_pool.anchor_id:
                score_vs_anchor = wr

        for rung in initial_rungs:
            rung_pairs = pairs_by_rung.get(rung.rung_id, num_pairs)
            _record_rung_result(rung, self._play_benchmark_rung(step, rung, rung_pairs, cand_kind, cand_obj, candidate_id))

        # Smart bracket expansion: if candidate crushed (>=90%) or got crushed (<=10%) by its
        # initial bracket (e.g., rapid early jump from iter 0 -> iter 3000), step up/down immediately.
        init_n = tot_wins + tot_draws + tot_losses
        init_wr = (tot_wins + 0.5 * tot_draws) / max(1, init_n)
        if init_wr >= 0.90:
            extra_rungs = self.benchmark_pool.select_expansion_opponents(played_ids, direction=+1, max_extra=2)
            for rung in extra_rungs:
                _record_rung_result(rung, self._play_benchmark_rung(step, rung, expand_pairs, cand_kind, cand_obj, candidate_id))
        elif init_wr <= 0.10:
            extra_rungs = self.benchmark_pool.select_expansion_opponents(played_ids, direction=-1, max_extra=2)
            for rung in extra_rungs:
                _record_rung_result(rung, self._play_benchmark_rung(step, rung, expand_pairs, cand_kind, cand_obj, candidate_id))

        cand_elo, cand_std = fit_1d_elo_against_fixed_rungs(bt_inputs)
        self.benchmark_last_elo = cand_elo
        is_new_best = (not math.isfinite(self.benchmark_best_elo)) or (cand_elo >= self.benchmark_best_elo)
        if is_new_best:
            self.benchmark_best_elo = cand_elo
            self.benchmark_best_step = step
            shutil.copy2(snap_pt, self.best_ckpt_path)

        n_games = tot_wins + tot_draws + tot_losses
        overall_wr = (tot_wins + 0.5 * tot_draws) / max(1, n_games)
        avg_ep_len = tot_steps / max(1, n_games)
        p1_wr = tot_p1_score / max(1, tot_p1_games)
        elapsed = time.perf_counter() - t0

        self.benchmark_history.append({
            "step": step,
            "envsteps": envsteps,
            "elo": round(cand_elo, 2),
            "elo_std": round(cand_std, 2),
            "best_elo": round(self.benchmark_best_elo, 2),
            "win_rate": round(overall_wr, 4),
            "games": n_games,
            "opponents": opp_summaries,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

        scalars: Dict[str, float] = {
            "rating": cand_elo,
            "rating_std": cand_std if math.isfinite(cand_std) else 0.0,
            "best_rating": self.benchmark_best_elo,
            "top_rung_rating": self.benchmark_pool.top_rung.elo,
            "win_rate_overall": overall_wr,
            "avg_episode_length": avg_ep_len,
            "p1_win_rate": p1_wr,
            "benchmark_rungs": float(len(self.benchmark_pool.rungs)),
            "games_played": float(n_games),
            "eval_time_sec": elapsed,
        }
        if score_vs_top is not None:
            scalars["win_rate_vs_top_rung"] = score_vs_top
        if score_vs_anchor is not None:
            scalars["win_rate_vs_anchor"] = score_vs_anchor
        for bname, bwr in bot_win_rates.items():
            scalars[f"win_rate_vs_bot_{bname}"] = bwr
        for bk, bvals in sorted(elo_behavior_pools.items()):
            if bvals:
                mean_val = float(sum(bvals) / len(bvals))
                if math.isfinite(mean_val):
                    scalars[f"behavior_{bk}"] = mean_val
        if tot_games_as_p1 > 0 and tot_games_as_p2 > 0:
            wr_p1 = (tot_wins_as_p1 + 0.5 * tot_draws_as_p1) / tot_games_as_p1
            wr_p2 = (tot_wins_as_p2 + 0.5 * tot_draws_as_p2) / tot_games_as_p2
            scalars["behavior_p1_minus_p2_win_rate"] = float(wr_p1 - wr_p2)

        return cand_elo, cand_std, scalars

    def _evaluate_self_play_ladder(
        self,
        step: int,
        envsteps: int,
        snap_pt: Path,
        cand_kind: str,
        cand_obj,
        candidate_id: str,
        random_res_accum: Dict[str, int],
        random_behavior_pools: Dict[str, List[float]],
        is_primary: bool,
    ) -> Tuple[float, float, float, str, Dict[str, float]]:
        assert self.ladder is not None
        t0 = time.perf_counter()
        opponents = self.ladder.select_opponents(candidate_id)
        champ_before = self.ladder.get_champion()
        champ_before_id = champ_before.player_id if champ_before is not None else None

        num_pairs = max(1, self.games_per_opponent // 2)
        seed_base = self.base_seed + self.eval_count * 1000
        new_matches: List[MatchRecord] = []
        bot_win_rates: Dict[str, float] = {}
        score_vs_champ: Optional[float] = None
        score_vs_anchor: Optional[float] = None

        tot_wins = tot_draws = tot_losses = tot_steps = 0
        tot_p1_score = 0.0
        tot_p1_games = 0
        tot_wins_as_p1 = tot_draws_as_p1 = tot_games_as_p1 = 0
        tot_wins_as_p2 = tot_draws_as_p2 = tot_games_as_p2 = 0
        elo_behavior_pools: Dict[str, List[float]] = {}

        for opp_idx, opp in enumerate(opponents):
            seeds = list(range(seed_base + opp_idx * num_pairs, seed_base + (opp_idx + 1) * num_pairs))
            if opp.kind == "bot":
                bot_name = opp.bot_type or opp.player_id.replace("bot:", "")
                opp_obj = make_bot(bot_name) if bot_name not in ("random", "pass") else None
                res = play_paired_match(
                    self.env, seeds, cand_kind, cand_obj, candidate_id, "bot", opp_obj, bot_name,
                    tracker=self._behavior_tracker, sim_spec=self._sim_spec,
                )
            else:
                assert opp.ckpt_path is not None and Path(opp.ckpt_path).is_file(), f"Missing rung {opp.ckpt_path}"
                opp_cfg = Path(opp.config_path) if opp.config_path else self.cfg_path
                opp_kind, opp_obj = self._get_player("opp", Path(opp.ckpt_path), cfg_path=opp_cfg)
                res = play_paired_match(
                    self.env, seeds, cand_kind, cand_obj, candidate_id, opp_kind, opp_obj, opp.player_id,
                    tracker=self._behavior_tracker,
                )

            rec = MatchRecord(
                player_a=candidate_id,
                player_b=opp.player_id,
                wins_a=int(res["wins_a"]),
                draws=int(res["draws"]),
                losses_a=int(res["losses_a"]),
                metadata={"train_iter": step, "envstep": envsteps},
            )
            new_matches.append(rec)

            tot_wins += int(res["wins_a"])
            tot_draws += int(res["draws"])
            tot_losses += int(res["losses_a"])
            tot_steps += int(res["total_steps"])
            tot_p1_score += float(res["p1_score"])
            tot_p1_games += int(res["p1_games"])
            tot_wins_as_p1 += int(res["wins_a_p1"])
            tot_draws_as_p1 += int(res["draws_a_p1"])
            tot_games_as_p1 += int(res["games_a_p1"])
            tot_wins_as_p2 += int(res["wins_a_p2"])
            tot_draws_as_p2 += int(res["draws_a_p2"])
            tot_games_as_p2 += int(res["games_a_p2"])
            for bk, bvals in res["behavior_a"].items():
                elo_behavior_pools.setdefault(bk, []).extend(bvals)

            wr = rec.win_rate_a
            if opp.kind == "bot":
                bot_name = opp.bot_type or opp.player_id.replace("bot:", "")
                bot_win_rates[bot_name] = wr
                if bot_name == "random":
                    for k in random_res_accum:
                        random_res_accum[k] += int(res[k])
                    for bk, bvals in res["behavior_a"].items():
                        random_behavior_pools.setdefault(bk, []).extend(bvals)
            if champ_before_id is not None and opp.player_id == champ_before_id:
                score_vs_champ = wr
            if opp.player_id == self.ladder.anchor_id:
                score_vs_anchor = wr

            print(
                f"  [self iter {step}] vs {opp.player_id:16s}: {rec.wins_a}W/{rec.draws}D/{rec.losses_a}L ({wr * 100:5.1f}%)",
                flush=True,
            )

        est_map = self.ladder.fit_with_candidate(candidate_id, new_matches, ignore_existing_matches=True)
        cand_est = est_map[candidate_id]
        cand_elo = float(cand_est.elo)
        cand_std = float(cand_est.elo_std)

        existing_ckpts = [p for p in self.ladder.active_checkpoint_rungs() if p.player_id != candidate_id]
        if not existing_ckpts:
            promoted, reason = True, "first_checkpoint_seed"
        else:
            champ_elo_post = max(float(est_map[p.player_id].elo) for p in existing_ckpts)
            if (
                math.isfinite(cand_elo)
                and cand_elo >= champ_elo_post + self.ladder.promotion_elo_margin
                and (score_vs_champ is None or score_vs_champ >= 0.5)
            ):
                promoted, reason = True, f"elo_margin (+{cand_elo - champ_elo_post:.1f})"
            elif (
                math.isfinite(cand_elo)
                and score_vs_champ is not None
                and score_vs_champ >= self.ladder.promotion_win_rate
                and cand_elo > champ_elo_post
            ):
                promoted, reason = True, f"beat_champion ({score_vs_champ:.1%})"
            else:
                promoted, reason = False, "below_promotion_threshold"

        if promoted:
            rung_path = self.rungs_dir / f"rung_iter_{step}.pt"
            shutil.copy2(snap_pt, rung_path)
            self.ladder.register_player(
                PlayerEntry(
                    player_id=candidate_id,
                    kind="checkpoint",
                    ckpt_path=str(rung_path),
                    config_path=str(self.cfg_path),
                    train_iter=step,
                    envstep=envsteps,
                    active=True,
                )
            )
            for m in new_matches:
                self.ladder.record_match(m.player_a, m.player_b, m.wins_a, m.draws, m.losses_a, m.metadata)
            self.ladder.fit_ratings()
            self.ladder.last_candidate_elo = float(self.ladder.get_elo(candidate_id))
            self.ladder.evals_since_promotion = 0

            cand_elo = float(self.ladder.estimates[candidate_id].elo)
            cand_std = float(self.ladder.estimates[candidate_id].elo_std)

            if self.ladder.best_player_id is None or cand_elo >= self.ladder.best_elo:
                self.ladder.best_elo = cand_elo
                self.ladder.best_player_id = candidate_id
                shutil.copy2(snap_pt, self.best_ckpt_path if is_primary else self.self_best_ckpt_path)

            protected = {candidate_id}
            if self.ladder.best_player_id is not None:
                protected.add(self.ladder.best_player_id)
            self.ladder.prune_if_needed(protected_ids=protected)
        else:
            self.ladder.estimate_candidate(
                candidate_id,
                new_matches,
                update_last_candidate_elo=True,
                record_history=True,
            )
            self.ladder.evals_since_promotion += 1

        champ_after = self.ladder.get_champion()
        champ_rating = self.ladder.get_elo(champ_after.player_id) if champ_after is not None else cand_elo
        best_rating = self.ladder.best_elo if math.isfinite(self.ladder.best_elo) else cand_elo

        n_games = tot_wins + tot_draws + tot_losses
        overall_wr = (tot_wins + 0.5 * tot_draws) / max(1, n_games)
        avg_ep_len = tot_steps / max(1, n_games)
        p1_wr = tot_p1_score / max(1, tot_p1_games)
        elapsed = time.perf_counter() - t0

        prefix = "" if is_primary else "self_"
        scalars: Dict[str, float] = {
            f"{prefix}rating": cand_elo,
            f"{prefix}rating_std": cand_std if math.isfinite(cand_std) else 0.0,
            f"{prefix}best_rating": best_rating,
            f"{prefix}champion_rating": champ_rating,
            f"{prefix}win_rate_overall": overall_wr,
            f"{prefix}promoted": 1.0 if promoted else 0.0,
            f"{prefix}checkpoint_rungs": float(len(self.ladder.active_checkpoint_rungs())),
            f"{prefix}ladder_size": float(len(self.ladder.active_rungs())),
            f"{prefix}games_played": float(n_games),
            f"{prefix}eval_time_sec": elapsed,
        }
        if is_primary:
            scalars["avg_episode_length"] = avg_ep_len
            scalars["p1_win_rate"] = p1_wr
            if score_vs_champ is not None:
                scalars["win_rate_vs_champion"] = score_vs_champ
            if score_vs_anchor is not None:
                scalars["win_rate_vs_anchor"] = score_vs_anchor
            for bname, bwr in bot_win_rates.items():
                scalars[f"win_rate_vs_bot_{bname}"] = bwr
            for bk, bvals in sorted(elo_behavior_pools.items()):
                if bvals:
                    mean_val = float(sum(bvals) / len(bvals))
                    if math.isfinite(mean_val):
                        scalars[f"behavior_{bk}"] = mean_val
            if tot_games_as_p1 > 0 and tot_games_as_p2 > 0:
                wr_p1 = (tot_wins_as_p1 + 0.5 * tot_draws_as_p1) / tot_games_as_p1
                wr_p2 = (tot_wins_as_p2 + 0.5 * tot_draws_as_p2) / tot_games_as_p2
                scalars["behavior_p1_minus_p2_win_rate"] = float(wr_p1 - wr_p2)

        return cand_elo, cand_std, (1.0 if promoted else 0.0), reason, scalars

    def evaluate_checkpoint(self, step: int, ckpt_path: Path, envsteps: int) -> Dict[str, float]:
        t0 = time.perf_counter()
        candidate_id = f"ckpt_iter_{step}"
        snap_dir = Path(tempfile.mkdtemp(prefix=f"mz_elo_snap_{step}_"))
        snap_pt = self._snapshot_checkpoint(ckpt_path, snap_dir)

        try:
            cand_kind, cand_obj = self._get_player("cand", snap_pt)
            random_behavior_pools: Dict[str, List[float]] = {}
            random_res_accum = {"wins_a": 0, "draws": 0, "losses_a": 0, "games": 0, "total_steps": 0}
            scalars: Dict[str, float] = {}

            primary_elo = 0.0
            primary_std = 0.0
            self_elo: Optional[float] = None
            promoted_flag = 0.0
            promo_reason = "n/a"

            if self.benchmark_pool is not None:
                primary_elo, primary_std, bench_scalars = self._evaluate_benchmark_pool(
                    step, envsteps, snap_pt, cand_kind, cand_obj, candidate_id,
                    random_res_accum, random_behavior_pools,
                )
                scalars.update(bench_scalars)

            if self.enable_self_play_elo:
                is_primary = self.benchmark_pool is None
                s_elo, s_std, promoted_flag, promo_reason, self_scalars = self._evaluate_self_play_ladder(
                    step, envsteps, snap_pt, cand_kind, cand_obj, candidate_id,
                    random_res_accum, random_behavior_pools, is_primary=is_primary,
                )
                scalars.update(self_scalars)
                self_elo = s_elo
                if is_primary:
                    primary_elo, primary_std = s_elo, s_std

            # Top up standalone bot:random eval to eval_random_games (matching LightZero evaluator_iter/*)
            extra_rand_games = max(0, self.eval_random_games - random_res_accum["games"])
            if extra_rand_games > 0:
                extra_pairs = max(1, (extra_rand_games + 1) // 2)
                if self.benchmark_pool is not None:
                    rand_seeds = self.benchmark_pool.seeds_for_rung("bot:random", extra_pairs)
                else:
                    seed_base = self.base_seed + self.eval_count * 1000
                    rand_seeds = list(range(seed_base + 500, seed_base + 500 + extra_pairs))
                rres = play_paired_match(
                    self.env, rand_seeds, cand_kind, cand_obj, candidate_id, "bot", None, "random",
                    tracker=self._behavior_tracker, sim_spec=self._sim_spec,
                )
                for k in random_res_accum:
                    random_res_accum[k] += int(rres[k])
                for bk, bvals in rres["behavior_a"].items():
                    random_behavior_pools.setdefault(bk, []).extend(bvals)

            # Log LightZero-compatible evaluator_iter/* & evaluator_step/* (vs bot:random)
            rn = max(1, random_res_accum["games"])
            rand_ret = (random_res_accum["wins_a"] - random_res_accum["losses_a"]) / rn
            rand_len = random_res_accum["total_steps"] / rn
            self.eval_tb.add_scalar("evaluator_iter/eval_episode_return_mean", rand_ret, step)
            self.eval_tb.add_scalar("evaluator_iter/eval/episode_length", rand_len, step)
            self.eval_tb.add_scalar("evaluator_step/eval_episode_return_mean", rand_ret, envsteps)
            self.eval_tb.add_scalar("evaluator_step/eval/episode_length", rand_len, envsteps)
            for bk, bvals in sorted(random_behavior_pools.items()):
                if bvals:
                    mean_val = float(sum(bvals) / len(bvals))
                    if math.isfinite(mean_val):
                        self.eval_tb.add_scalar(f"evaluator_iter/behavior_{bk}", mean_val, step)
                        self.eval_tb.add_scalar(f"evaluator_step/behavior_{bk}", mean_val, envsteps)
            self.eval_tb.flush()

            for k, v in scalars.items():
                self.elo_tb.add_scalar(f"elo_iter/{k}", float(v), step)
                self.elo_tb.add_scalar(f"elo_step/{k}", float(v), envsteps)
            self.elo_tb.flush()

            self.last_eval_step = step
            self.eval_count += 1
            self._save_state()

            elapsed = time.perf_counter() - t0
            if self.benchmark_pool is not None:
                self_part = f" | SelfElo={self_elo:+.1f} (promoted={bool(promoted_flag)})" if self_elo is not None else ""
                print(
                    f"[BenchElo] iter={step} envsteps={envsteps} | Elo={primary_elo:+.1f} ± {primary_std:.1f} "
                    f"(best={self.benchmark_best_elo:+.1f}){self_part} | vs_random={rand_ret:+.3f} | {elapsed:.1f}s",
                    flush=True,
                )
            else:
                best_r = self.ladder.best_elo if (self.ladder is not None and math.isfinite(self.ladder.best_elo)) else primary_elo
                print(
                    f"[EloLadder] iter={step} envsteps={envsteps} | Elo={primary_elo:+.1f} ± {primary_std:.1f} "
                    f"(best={best_r:+.1f}) | vs_random={rand_ret:+.3f} | "
                    f"promoted={bool(promoted_flag)} ({promo_reason}) | {elapsed:.1f}s",
                    flush=True,
                )
            out = {"elo": primary_elo, "elo_std": primary_std, "eval_random_return": rand_ret, "promoted": promoted_flag}
            if self_elo is not None:
                out["self_elo"] = self_elo
            return out
        finally:
            self._close_consoles()
            shutil.rmtree(snap_dir, ignore_errors=True)

    def step_once(self) -> Optional[Dict[str, float]]:
        sp_iters, op_rows = self.mirror_learner_logs()
        ckpts = list_checkpoints(self.run_dir / "model")
        if not ckpts:
            return None
        latest_step, latest_path = ckpts[-1]
        if self.last_eval_step < 0:
            # Evaluate step 0 first if available, unless --estimate-elo was explicitly set
            # for a warm-started / bootstrapped run that already has checkpoints past step 0
            # (otherwise evaluating untrained weight_iter_0.pt would overwrite last_elo with ~0).
            step0 = next(((s, p) for s, p in ckpts if s == 0), None)
            if step0 is not None and (self.estimate_elo is None or latest_step == 0):
                target_step, target_path = step0
            else:
                target_step, target_path = (latest_step, latest_path)
            envsteps = estimate_envsteps_for_step(target_step, sp_iters, op_rows)
            return self.evaluate_checkpoint(target_step, target_path, envsteps)

        if latest_step - self.last_eval_step >= self.min_step_gap:
            envsteps = estimate_envsteps_for_step(latest_step, sp_iters, op_rows)
            return self.evaluate_checkpoint(latest_step, latest_path, envsteps)
        return None

    def run_forever(self) -> None:
        def _handle_sig(_signum, _frame):
            self._stop = True

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        mode_parts = []
        if self.benchmark_pool is not None:
            mode_parts.append(f"benchmark={self.benchmark_pool.pool_path.name}({len(self.benchmark_pool.rungs)} rungs)")
        if self.enable_self_play_elo:
            mode_parts.append("self_play=ON")
        else:
            mode_parts.append("self_play=OFF")
        if self.estimate_elo is not None:
            mode_parts.append(f"estimate_elo={self.estimate_elo:+.1f}")
        print(
            f"[EloLadder] Watching {self.run_dir} (cfg={self.cfg_path.name}, sims={self.simulations}, "
            f"gpu={self.gpu_id}, min_step_gap={self.min_step_gap}, games={self.games_per_opponent}x{self.opponents_per_eval} "
            f"[{self.allocation_mode}], {', '.join(mode_parts)})",
            flush=True,
        )
        try:
            while not self._stop:
                self.step_once()
                deadline = time.monotonic() + self.poll_interval
                while not self._stop and time.monotonic() < deadline:
                    time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        finally:
            self.close()

    def close(self) -> None:
        self._close_consoles()
        self.learner_tb.close()
        self.eval_tb.close()
        self.elo_tb.close()


def acquire_run_dir_lock(run_dir: Path):
    """Acquire a non-blocking exclusive flock for ``run_dir`` to prevent duplicate evaluators.

    Returns an open file handle that must stay open for the lifetime of the process,
    or ``None`` if another live process already holds the lock.
    """
    if fcntl is None:
        return None
    elo_dir = run_dir / "elo_ladder"
    elo_dir.mkdir(parents=True, exist_ok=True)
    lock_path = elo_dir / ".elo_ladder.lock"
    fh = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        try:
            fh.seek(0)
            holder = fh.read().strip()
        except OSError:
            holder = ""
        fh.close()
        holder_desc = f" (pid={holder})" if holder else ""
        print(
            f"[EloLadder] Another elo_ladder_galcon.py instance{holder_desc} already holds "
            f"{lock_path}; exiting to prevent duplicate TensorBoard events.",
            flush=True,
        )
        return None
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
    except OSError:
        pass
    return fh


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Bradley-Terry Elo evaluator + TB mirror for MiniZero Galcon")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--cfg", type=Path, default=None, help="Path to .cfg (auto-detected inside run-dir if omitted)")
    parser.add_argument("--simulations", type=int, default=50)
    parser.add_argument("--gpu", type=int, default=-1, help="GPU ID or -1 for CPU-only")
    parser.add_argument(
        "--benchmark-pool",
        type=str,
        default="auto",
        help="Path to frozen benchmark_pool.json, 'auto' (default: use standard pool if present), or 'none' to disable",
    )
    parser.add_argument(
        "--enable-self-play-elo",
        action="store_true",
        default=False,
        help="Also run mutable self-play ladder (logged under elo_iter/self_rating when benchmark pool is active; off by default)",
    )
    parser.add_argument(
        "--anchor-bots",
        type=str,
        default="all",
        help="Comma-separated bot names or 'all' (default: all from galcon-bot-arena)",
    )
    parser.add_argument("--games-per-opponent", type=int, default=24)
    parser.add_argument("--opponents-per-eval", type=int, default=4)
    parser.add_argument(
        "--allocation-mode",
        type=str,
        choices=("fisher", "uniform"),
        default="fisher",
        help="How to split the total game budget (games_per_opponent * opponents_per_eval) across rungs (default: fisher)",
    )
    parser.add_argument(
        "--min-games-per-opponent",
        type=int,
        default=4,
        help="Minimum games per selected rung under Fisher-weighted allocation (default: 4)",
    )
    parser.add_argument("--max-ladder-size", type=int, default=10)
    parser.add_argument("--promotion-win-rate", type=float, default=0.55)
    parser.add_argument("--promotion-elo-margin", type=float, default=50.0)
    parser.add_argument("--prior-draws", type=float, default=0.1)
    parser.add_argument("--min-step-gap", type=int, default=3000)
    parser.add_argument("--eval-random-games", type=int, default=16)
    parser.add_argument("--poll-interval", type=float, default=15.0)
    parser.add_argument(
        "--eval-tick-dt",
        type=float,
        default=0.0,
        help="Optional finer tick_dt (e.g. 0.25) for evaluating slower-cadence simultaneous models (e.g. 0.50s) on the canonical 0.25s ladder",
    )
    parser.add_argument(
        "--estimate-elo",
        type=float,
        default=None,
        help="Optional initial Elo estimate for the first benchmark bracket and Fisher allocation "
             "(useful for bootstrapped/warm-started runs; skips untrained weight_iter_0.pt when newer checkpoints exist)",
    )
    parser.add_argument(
        "--refresh-benchmark-snapshot",
        action="store_true",
        default=False,
        help="Overwrite an existing <run_dir>/elo_ladder/benchmark_pool_snapshot.json from --benchmark-pool",
    )
    parser.add_argument("--once", action="store_true", help="Evaluate once and exit")
    parser.add_argument(
        "--mirror-only",
        action="store_true",
        help="Only mirror Training.log/op.log/sgf metrics to log/learner and exit (no Elo games)",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    lock_fh = None
    if fcntl is not None:
        lock_fh = acquire_run_dir_lock(run_dir)
        if lock_fh is None:
            sys.exit(0)
    try:
        cfg_path = args.cfg
        if cfg_path is None:
            # Wait up to 60s for train-galcon.sh to create <run_dir>/<name>.cfg
            for _ in range(120):
                cfgs = sorted(run_dir.glob("*.cfg"))
                if cfgs:
                    cfg_path = cfgs[0]
                    break
                time.sleep(0.5)
            if cfg_path is None:
                raise FileNotFoundError(f"No .cfg file found in {run_dir}")

        from tools.eval_galcon_bots import resolve_arena_bots

        eval_tick_dt = float(args.eval_tick_dt) if args.eval_tick_dt and args.eval_tick_dt > 0.0 else None
        pool_path = resolve_benchmark_pool_arg(args.benchmark_pool, cfg_path=cfg_path, eval_tick_dt=eval_tick_dt)
        enable_self_play = bool(args.enable_self_play_elo) or (pool_path is None)
        anchors = resolve_arena_bots(args.anchor_bots)
        daemon = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=cfg_path,
            simulations=args.simulations,
            gpu_id=args.gpu,
            anchor_bots=anchors,
            games_per_opponent=args.games_per_opponent,
            opponents_per_eval=args.opponents_per_eval,
            allocation_mode=args.allocation_mode,
            min_games_per_opponent=args.min_games_per_opponent,
            max_ladder_size=args.max_ladder_size,
            promotion_win_rate=args.promotion_win_rate,
            promotion_elo_margin=args.promotion_elo_margin,
            prior_draws=args.prior_draws,
            min_step_gap=args.min_step_gap,
            eval_random_games=args.eval_random_games,
            poll_interval=args.poll_interval,
            benchmark_pool_path=pool_path,
            enable_self_play_elo=enable_self_play,
            eval_tick_dt=eval_tick_dt,
            estimate_elo=args.estimate_elo,
            refresh_benchmark_snapshot=args.refresh_benchmark_snapshot,
        )
        if args.mirror_only:
            try:
                daemon.mirror_learner_logs()
            finally:
                daemon.close()
        elif args.once:
            try:
                daemon.step_once()
            finally:
                daemon.close()
        else:
            daemon.run_forever()
    finally:
        if lock_fh is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                lock_fh.close()
            except OSError:
                pass


if __name__ == "__main__":
    main()
