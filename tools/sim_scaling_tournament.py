#!/usr/bin/env python3
"""Parallel anchored round-robin + adjacent-tier MCTS simulation scaling tournament.

Evaluates a single MiniZero checkpoint across simulation budgets S in {0, 10, 20, 50, 200, 500, 1000}
with budget-matched Gumbel (K, m) settings, anchored against canonical 20p arena bots, and fits a
unified Bradley-Terry Elo curve + log2(S) scaling regression.

Runs strictly CPU-only (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=1) across many parallel workers
so live RTX 5080 training/SP is never disturbed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ARENA_ROOT = Path(os.environ.get("GALCON_BOT_ARENA_DIR", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena"))
if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))

import numpy as np
import build.galcon.minizero_py as mz_py
from galcon_bot_arena.bots.registry import make_bot
from tools.elo_ladder_galcon import _play_single_game
from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, MiniZeroPolicyPlayer


# Canonical 20p ladder anchors from g2_542x361_20p_sym_ns0-35_np15-100_t240_redir.json
# (+ im7/av1_s5 unified BT offsets from bot_suite: im7 = im5 + 42.1, av1_s5 = im5 + 86.4)
CANONICAL_ANCHORS: Dict[str, float] = {
    "bot:wafflenn": 1785.32,
    "bot:gen8_pure": 1884.98,
    "bot:wafflenn_im5": 2007.84,
    "bot:wafflenn_im7": 2049.94,
    "bot:wafflenn_av1_s5": 2094.24,
}


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    sims: int
    k_sample: int
    m_gumbel: int
    k_root: int = 0


ARMS: Dict[str, ArmSpec] = {
    "s0": ArmSpec("s0", sims=0, k_sample=0, m_gumbel=0),
    "s10": ArmSpec("s10", sims=10, k_sample=4, m_gumbel=4),
    "s20": ArmSpec("s20", sims=20, k_sample=8, m_gumbel=8),
    "s50": ArmSpec("s50", sims=50, k_sample=8, m_gumbel=8),
    "s200": ArmSpec("s200", sims=200, k_sample=16, m_gumbel=16),
    "s500": ArmSpec("s500", sims=500, k_sample=24, m_gumbel=16),
    "s1000": ArmSpec("s1000", sims=1000, k_sample=32, m_gumbel=32),
    "s1000_m16": ArmSpec("s1000_m16", sims=1000, k_sample=24, m_gumbel=16),
}


class CustomConsolePlayer(MiniZeroConsolePlayer):
    """MiniZeroConsolePlayer with explicit K, K_root, m, PCR-off overrides and move timing."""

    def __init__(
        self,
        model_pt: Path,
        cfg_path: Path,
        simulations: int,
        k_sample: int,
        m_gumbel: int,
        k_root: int = 0,
    ) -> None:
        self.sim_spec = ArenaSimSpec.from_cfg(cfg_path)
        exe = REPO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"
        root_k_part = (
            f"actor_sampled_root_action_size={k_root}:actor_sampled_root_apply_without_noise=true:"
            if k_root > 0
            else "actor_sampled_root_action_size=0:actor_sampled_root_apply_without_noise=false:"
        )
        conf_str = (
            f"nn_file_name={model_pt}:"
            f"actor_num_simulation={simulations}:"
            f"actor_use_playout_cap_randomization=false:"
            f"actor_use_gumbel=true:"
            f"actor_use_gumbel_noise=false:"
            f"actor_use_dirichlet_noise=false:"
            f"actor_use_sampled_actions=true:"
            f"actor_sampled_action_size={k_sample}:"
            f"{root_k_part}"
            f"actor_gumbel_sample_size={m_gumbel}:"
            f"actor_select_action_by_count=true:"
            f"actor_select_action_by_softmax_count=false:"
            f"actor_resign_threshold=-1.0:"
            f"program_quiet=true"
        )
        self.proc = subprocess.Popen(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_path), "-conf_str", conf_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env_vars,
            bufsize=1,
        )
        self._has_last_value = None
        self._has_eval_value = None
        self.move_time_s = 0.0
        self.move_count = 0

    def reg_genmove_token(self, player: int) -> str:
        t0 = time.monotonic()
        tok = super().reg_genmove_token(player)
        self.move_time_s += time.monotonic() - t0
        self.move_count += 1
        return tok


class TimedPolicyPlayer(MiniZeroPolicyPlayer):
    def __init__(self, model_pt: Path) -> None:
        super().__init__(model_pt, gpu_id=-1)
        self.move_time_s = 0.0
        self.move_count = 0

    def pick_token(self, env: mz_py.Environment, sim_spec: ArenaSimSpec) -> str:
        t0 = time.monotonic()
        tok = super().pick_token(env, sim_spec)
        self.move_time_s += time.monotonic() - t0
        self.move_count += 1
        return tok


_W_CFG: Optional[Path] = None
_W_MODEL: Optional[Path] = None
_W_ENV: Optional[mz_py.Environment] = None
_W_SPEC: Optional[ArenaSimSpec] = None


def _init_worker(model_pt: str, cfg_path: str) -> None:
    global _W_CFG, _W_MODEL, _W_ENV, _W_SPEC
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_MODEL = Path(model_pt)
    _W_CFG = Path(cfg_path)
    assert mz_py.load_config_file(str(_W_CFG)), f"Failed loading {_W_CFG}"
    _W_ENV = mz_py.Environment()
    _W_SPEC = ArenaSimSpec.from_cfg(_W_CFG)


def _make_player(pid: str):
    assert _W_MODEL is not None and _W_CFG is not None
    if pid.startswith("bot:"):
        bname = pid.split(":", 1)[1]
        bot = make_bot(bname)
        if hasattr(bot, "reset"):
            bot.reset()
        return "bot", bot, bname
    arm = ARMS[pid]
    if arm.sims <= 0:
        return "policy", TimedPolicyPlayer(_W_MODEL), pid
    return "console", CustomConsolePlayer(_W_MODEL, _W_CFG, arm.sims, arm.k_sample, arm.m_gumbel, k_root=arm.k_root), pid


def _run_one_game(job: Tuple[str, str, int, int]) -> Dict[str, object]:
    p1_id, p2_id, map_seed, rng_seed = job
    assert _W_ENV is not None and _W_SPEC is not None
    k1, o1, n1 = _make_player(p1_id)
    k2, o2, n2 = _make_player(p2_id)
    t0 = time.monotonic()
    try:
        score, steps, _ = _play_single_game(
            _W_ENV,
            int(map_seed),
            k1,
            o1,
            n1,
            k2,
            o2,
            n2,
            int(rng_seed),
            sim_spec=_W_SPEC,
        )
        ms1 = (1000.0 * o1.move_time_s / max(1, o1.move_count)) if hasattr(o1, "move_count") else None
        ms2 = (1000.0 * o2.move_time_s / max(1, o2.move_count)) if hasattr(o2, "move_count") else None
    finally:
        for obj in (o1, o2):
            if hasattr(obj, "close"):
                obj.close()
    dt = time.monotonic() - t0
    return {
        "p1": p1_id,
        "p2": p2_id,
        "seed": int(map_seed),
        "score_p1": float(score),
        "steps": int(steps),
        "ms_p1": ms1,
        "ms_p2": ms2,
        "wall_s": round(dt, 2),
    }


def _build_schedule(base_seed: int, scale: float = 1.0, fast_high_sim: bool = False) -> List[Tuple[str, str, int, int]]:
    """Build side-swapped pairs sorted longest-first for optimal multi-core packing."""
    # (player_a, player_b, num_pairs -> 2*num_pairs games)
    if fast_high_sim:
        matchups: List[Tuple[str, str, int]] = [
            # High-sim anchor + adjacent + skip-1 links (compact, high Fisher info)
            ("s1000", "s500", 6),
            ("s1000", "s200", 5),
            ("s1000", "bot:wafflenn_av1_s5", 6),
            ("s1000", "s1000_m16", 4),
            ("s500", "s200", 6),
            ("s500", "s50", 5),
            ("s500", "bot:wafflenn_av1_s5", 6),
            ("s200", "s50", 8),
            ("s200", "bot:wafflenn_im5", 8),
            ("s200", "bot:wafflenn_av1_s5", 8),
            ("s50", "s20", 10),
            ("s50", "bot:gen8_pure", 10),
            ("s50", "bot:wafflenn_im5", 10),
            ("s50", "bot:wafflenn_av1_s5", 10),
            ("s20", "s10", 10),
            ("s20", "bot:wafflenn_im5", 10),
            ("s20", "bot:wafflenn_av1_s5", 10),
            ("s10", "s0", 10),
            ("s10", "bot:wafflenn", 10),
            ("s10", "bot:wafflenn_im5", 10),
            ("s10", "bot:wafflenn_av1_s5", 10),
            ("s0", "bot:wafflenn", 10),
            ("s0", "bot:wafflenn_im5", 10),
            ("s0", "bot:wafflenn_im7", 10),
            ("s0", "bot:wafflenn_av1_s5", 10),
        ]
    else:
        matchups = [
            # High-sim anchor + adjacent + skip-1 links
            ("s1000", "s500", 8),
            ("s1000", "s200", 6),
            ("s1000", "bot:wafflenn_av1_s5", 8),
            ("s1000", "s1000_m16", 6),
            ("s1000_m16", "s500", 6),
            ("s500", "s200", 8),
            ("s500", "s50", 6),
            ("s500", "bot:wafflenn_av1_s5", 8),
            ("s200", "s50", 8),
            ("s200", "bot:wafflenn_im5", 8),
            ("s200", "bot:wafflenn_av1_s5", 8),
            ("s50", "s20", 10),
            ("s50", "bot:gen8_pure", 10),
            ("s50", "bot:wafflenn_im5", 10),
            ("s50", "bot:wafflenn_av1_s5", 10),
            ("s20", "s10", 10),
            ("s20", "bot:wafflenn_im5", 10),
            ("s20", "bot:wafflenn_av1_s5", 10),
            ("s10", "s0", 10),
            ("s10", "bot:wafflenn", 10),
            ("s10", "bot:wafflenn_im5", 10),
            ("s10", "bot:wafflenn_av1_s5", 10),
            ("s0", "bot:wafflenn", 10),
            ("s0", "bot:wafflenn_im5", 10),
            ("s0", "bot:wafflenn_im7", 10),
            ("s0", "bot:wafflenn_av1_s5", 10),
        ]

    def _cost(pid: str) -> int:
        if pid.startswith("bot:"):
            return 2
        return max(1, ARMS[pid].sims)

    jobs: List[Tuple[int, Tuple[str, str, int, int]]] = []
    seed_cursor = base_seed
    for a, b, n_pairs in matchups:
        np_eff = max(1, int(round(n_pairs * scale)))
        est_cost = _cost(a) + _cost(b)
        for k in range(np_eff):
            s = seed_cursor
            seed_cursor += 1
            jobs.append((est_cost, (a, b, s, s * 31 + 1)))
            jobs.append((est_cost, (b, a, s, s * 31 + 2)))

    # Longest-job-first scheduling avoids tail stragglers at the end
    jobs.sort(key=lambda x: -x[0])
    return [j for _, j in jobs]


def fit_anchored_bt(games: Sequence[Dict[str, object]], anchors: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Joint multi-player Bradley-Terry MLE with fixed canonical anchors + Hessian stderr."""
    free_ids = sorted({
        pid
        for g in games
        for pid in (str(g["p1"]), str(g["p2"]))
        if pid not in anchors
    })
    idx_map = {pid: i for i, pid in enumerate(free_ids)}
    n_free = len(free_ids)
    scale = math.log(10.0) / 400.0
    r = np.full(n_free, 2100.0, dtype=np.float64)

    # Aggregate pairwise counts
    pair_stats: Dict[Tuple[str, str], List[float]] = {}
    for g in games:
        a, b = str(g["p1"]), str(g["p2"])
        sc = float(g["score_p1"])
        w_a = 1.0 if sc > 0.5 else (0.5 if sc >= -0.5 else 0.0)
        key = (a, b) if a < b else (b, a)
        if key not in pair_stats:
            pair_stats[key] = [0.0, 0.0]  # [score_first, total_games]
        if a < b:
            pair_stats[key][0] += w_a
        else:
            pair_stats[key][0] += 1.0 - w_a
        pair_stats[key][1] += 1.0

    # Damped Newton-Raphson with tiny L2 prior (1e-6) for stability
    for _ in range(80):
        grad = np.zeros(n_free, dtype=np.float64)
        hess = np.eye(n_free, dtype=np.float64) * 1e-6
        for (a, b), (sa, n_g) in pair_stats.items():
            ra = anchors[a] if a in anchors else r[idx_map[a]]
            rb = anchors[b] if b in anchors else r[idx_map[b]]
            # Add tiny prior draw (0.05) per pair to avoid +/-inf on 100% sweeps
            s_eff = sa + 0.025
            n_eff = n_g + 0.05
            p = 1.0 / (1.0 + math.exp(scale * (rb - ra)))
            g_val = scale * (s_eff - n_eff * p)
            h_val = (scale ** 2) * n_eff * p * (1.0 - p)
            ia = idx_map.get(a)
            ib = idx_map.get(b)
            if ia is not None:
                grad[ia] += g_val
                hess[ia, ia] += h_val
            if ib is not None:
                grad[ib] -= g_val
                hess[ib, ib] += h_val
            if ia is not None and ib is not None:
                hess[ia, ib] -= h_val
                hess[ib, ia] -= h_val
        delta = np.linalg.solve(hess, grad)
        r += delta
        if float(np.max(np.abs(delta))) < 1e-6:
            break

    # Fisher covariance (without prior)
    info = np.eye(n_free, dtype=np.float64) * 1e-8
    for (a, b), (_, n_g) in pair_stats.items():
        ra = anchors[a] if a in anchors else r[idx_map[a]]
        rb = anchors[b] if b in anchors else r[idx_map[b]]
        p = 1.0 / (1.0 + math.exp(scale * (rb - ra)))
        h_val = (scale ** 2) * n_g * p * (1.0 - p)
        ia = idx_map.get(a)
        ib = idx_map.get(b)
        if ia is not None:
            info[ia, ia] += h_val
        if ib is not None:
            info[ib, ib] += h_val
        if ia is not None and ib is not None:
            info[ia, ib] -= h_val
            info[ib, ia] -= h_val
    cov = np.linalg.inv(info)
    elos = {pid: float(r[i]) for i, pid in enumerate(free_ids)}
    stds = {pid: float(math.sqrt(max(0.0, cov[i, i]))) for i, pid in enumerate(free_ids)}
    return elos, stds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--cfg", required=True, type=Path)
    ap.add_argument("--out-jsonl", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-seed", type=int, default=550000)
    ap.add_argument("--scale", type=float, default=1.0, help="Scale game counts (e.g. 0.5 for quick run)")
    ap.add_argument("--fast-high-sim", action="store_true", help="Compact high-sim pairs (drop redundant s1000_m16 vs s500)")
    args = ap.parse_args()

    jobs = _build_schedule(args.base_seed, scale=args.scale, fast_high_sim=args.fast_high_sim)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    # Support clean resume if jsonl already has completed games
    done_keys = set()
    pair_done_counts: Dict[Tuple[str, str], int] = {}
    games: List[Dict[str, object]] = []
    if args.out_jsonl.exists():
        for line in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            games.append(g)
            done_keys.add((g["p1"], g["p2"], int(g["seed"])))
            pk = (g["p1"], g["p2"]) if g["p1"] < g["p2"] else (g["p2"], g["p1"])
            pair_done_counts[pk] = pair_done_counts.get(pk, 0) + 1

    # Count target games per matchup in schedule and skip already-satisfied matchups
    pair_target_counts: Dict[Tuple[str, str], int] = {}
    for j in jobs:
        pk = (j[0], j[1]) if j[0] < j[1] else (j[1], j[0])
        pair_target_counts[pk] = pair_target_counts.get(pk, 0) + 1

    pending = []
    pair_planned = dict(pair_done_counts)
    for j in jobs:
        if (j[0], j[1], int(j[2])) in done_keys:
            continue
        pk = (j[0], j[1]) if j[0] < j[1] else (j[1], j[0])
        if pair_planned.get(pk, 0) >= pair_target_counts.get(pk, 0):
            continue
        pending.append(j)
        pair_planned[pk] = pair_planned.get(pk, 0) + 1
    print(
        f"[sim_scaling] model={args.model.name} | total={len(jobs)} games "
        f"(done={len(games)}, pending={len(pending)}) | workers={args.workers}",
        flush=True,
    )

    t0 = time.monotonic()
    if pending:
        ctx = __import__("multiprocessing").get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max(1, args.workers),
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(str(args.model.resolve()), str(args.cfg.resolve())),
        ) as ex:
            with args.out_jsonl.open("a", encoding="utf-8") as fout:
                futs = [ex.submit(_run_one_game, j) for j in pending]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                    rec = fut.result()
                    games.append(rec)
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if idx % 10 == 0 or idx == len(pending):
                        dt = time.monotonic() - t0
                        print(
                            f"[sim_scaling] {len(games)}/{len(jobs)} done (+{idx}/{len(pending)} in {dt/60:.1f}m) | "
                            f"last: {rec['p1']} vs {rec['p2']} sc={rec['score_p1']:+.0f} {rec['steps']}t ({rec['wall_s']}s)",
                            flush=True,
                        )

    # Fit unified anchored Bradley-Terry Elo
    elos, stds = fit_anchored_bt(games, CANONICAL_ANCHORS)

    # Per-arm summary + move latency
    lat: Dict[str, List[float]] = {}
    rec_map: Dict[Tuple[str, str], List[int]] = {}
    for g in games:
        p1, p2, sc = str(g["p1"]), str(g["p2"]), float(g["score_p1"])
        if g.get("ms_p1") is not None:
            lat.setdefault(p1, []).append(float(g["ms_p1"]))
        if g.get("ms_p2") is not None:
            lat.setdefault(p2, []).append(float(g["ms_p2"]))
        a, b = (p1, p2) if p1 < p2 else (p2, p1)
        st = rec_map.setdefault((a, b), [0, 0, 0])
        if sc > 0.5:
            st[0 if p1 == a else 2] += 1
        elif sc < -0.5:
            st[2 if p1 == a else 0] += 1
        else:
            st[1] += 1

    print("\n=== Unified Anchored Bradley-Terry Elo (Sim Scaling) ===")
    order = ["s0", "s10", "s20", "s50", "s200", "s500", "s1000", "s1000_m16"]
    xs, ys = [], []
    for aid in order:
        if aid not in elos:
            continue
        arm = ARMS[aid]
        n_g = sum(1 for g in games if g["p1"] == aid or g["p2"] == aid)
        ms = float(np.mean(lat[aid])) if aid in lat else 0.0
        print(
            f"{aid:10s} | S={arm.sims:4d} K={arm.k_sample:2d} m={arm.m_gumbel:2d} | "
            f"Elo={elos[aid]:7.1f} +- {stds[aid]:4.1f} | {n_g:3d}g | {ms:7.1f} ms/move"
        )
        if aid != "s1000_m16" and arm.sims > 0:
            xs.append(math.log2(float(arm.sims)))
            ys.append(elos[aid])

    if len(xs) >= 2:
        x_arr = np.array(xs, dtype=np.float64)
        y_arr = np.array(ys, dtype=np.float64)
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        y_hat = slope * x_arr + intercept
        ss_res = float(np.sum((y_arr - y_hat) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
        print(f"\nLog-linear fit (S >= 10): Elo(S) = {intercept:.1f} + {slope:.1f} * log2(S)  (R^2 = {r2:.3f})")

    print("\n=== Key Pairwise Results ===")
    for (a, b), (w, d, l) in sorted(rec_map.items()):
        wr = 100.0 * (w + 0.5 * d) / max(1, w + d + l)
        print(f"  {a:20s} vs {b:20s}: {w:2d}W/{d:2d}D/{l:2d}L ({wr:5.1f}%)")


if __name__ == "__main__":
    main()
