#!/usr/bin/env python3
"""Two-stage <=50ms CPU search optimization tournament on weight_iter_31600.pt.

Runs strictly CPU-only (CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=1) across 16 workers
so live RTX 5080 training/SP is never disturbed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import build.galcon.minizero_py as mz_py
from galcon_bot_arena.bots.registry import make_bot
from tools.elo_ladder_galcon import _play_single_game
from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, MiniZeroPolicyPlayer
from tools.sim_scaling_tournament import CANONICAL_ANCHORS, fit_anchored_bt


@dataclass(frozen=True)
class FastArm:
    arm_id: str
    sims: int
    k_int: int
    m_gumbel: int
    k_root: int = 0
    use_gumbel: bool = True
    c_scale: float = 1.0
    c_visit: float = 50.0
    think_batch_size: int = 1
    puct_c_base: float = 19652.0
    puct_c_init: float = 1.25


STAGE1_ARMS: Dict[str, FastArm] = {
    # Baselines / latency ladder
    "s0_raw":          FastArm("s0_raw",          sims=0,  k_int=0, m_gumbel=0),
    "s10_k4_m4":       FastArm("s10_k4_m4",       sims=10, k_int=4, m_gumbel=4),
    "s12_k4_m4":       FastArm("s12_k4_m4",       sims=12, k_int=4, m_gumbel=4),
    "s12_kr6_ki4_m8":  FastArm("s12_kr6_ki4_m8",  sims=12, k_int=4, m_gumbel=8, k_root=6),
    # S=15 (~45-48 ms unloaded mean) (K_root, K_int, m) sweep
    "s15_k2_m2":       FastArm("s15_k2_m2",       sims=15, k_int=2, m_gumbel=2),
    "s15_k4_m4":       FastArm("s15_k4_m4",       sims=15, k_int=4, m_gumbel=4),
    "s15_kr4_ki2_m4":  FastArm("s15_kr4_ki2_m4",  sims=15, k_int=2, m_gumbel=4, k_root=4),
    "s15_k4_m8":       FastArm("s15_k4_m8",       sims=15, k_int=4, m_gumbel=8),
    "s15_kr6_ki4_m4":  FastArm("s15_kr6_ki4_m4",  sims=15, k_int=4, m_gumbel=4, k_root=6),
    "s15_kr6_ki4_m8":  FastArm("s15_kr6_ki4_m8",  sims=15, k_int=4, m_gumbel=8, k_root=6),
    "s15_kr8_ki4_m8":  FastArm("s15_kr8_ki4_m8",  sims=15, k_int=4, m_gumbel=8, k_root=8),
    "s15_k8_m8":       FastArm("s15_k8_m8",       sims=15, k_int=8, m_gumbel=8),
    "s15_kr8_ki2_m8":  FastArm("s15_kr8_ki2_m8",  sims=15, k_int=2, m_gumbel=8, k_root=8),
    # Gumbel sigma weighting & PUCT at S=15
    "s15_k4_m4_cs03":  FastArm("s15_k4_m4_cs03",  sims=15, k_int=4, m_gumbel=4, c_scale=0.3),
    "s15_k4_m4_cs06":  FastArm("s15_k4_m4_cs06",  sims=15, k_int=4, m_gumbel=4, c_scale=0.6),
    "s15_k4_m4_cs20":  FastArm("s15_k4_m4_cs20",  sims=15, k_int=4, m_gumbel=4, c_scale=2.0),
    "s15_puct_k4":     FastArm("s15_puct_k4",     sims=15, k_int=4, m_gumbel=4, use_gumbel=False),
    "s15_puct_k8":     FastArm("s15_puct_k8",     sims=15, k_int=8, m_gumbel=8, use_gumbel=False),
    # Batched virtual-loss MCTS (think_batch_size=2 -> 20 sims in ~46 ms unloaded!)
    "s20_b2_k4_m4":    FastArm("s20_b2_k4_m4",    sims=20, k_int=4, m_gumbel=4, think_batch_size=2),
    "s20_b2_kr8_ki4":  FastArm("s20_b2_kr8_ki4",  sims=20, k_int=4, m_gumbel=8, k_root=8, think_batch_size=2),
    "s20_b2_k8_m8":    FastArm("s20_b2_k8_m8",    sims=20, k_int=8, m_gumbel=8, think_batch_size=2),
    "s20_b2_puct_k4":  FastArm("s20_b2_puct_k4",  sims=20, k_int=4, m_gumbel=4, use_gumbel=False, think_batch_size=2),
    "s20_b2_puct_k8":  FastArm("s20_b2_puct_k8",  sims=20, k_int=8, m_gumbel=8, use_gumbel=False, think_batch_size=2),
}


class FastConsolePlayer(MiniZeroConsolePlayer):
    def __init__(self, model_pt: Path, cfg_path: Path, arm: FastArm) -> None:
        self.sim_spec = ArenaSimSpec.from_cfg(cfg_path)
        exe = REPO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"
        root_k_part = (
            f"actor_sampled_root_action_size={arm.k_root}:actor_sampled_root_apply_without_noise=true:"
            if arm.k_root > 0
            else "actor_sampled_root_action_size=0:actor_sampled_root_apply_without_noise=false:"
        )
        conf_str = (
            f"nn_file_name={model_pt}:"
            f"actor_num_simulation={arm.sims}:"
            f"actor_mcts_think_batch_size={arm.think_batch_size}:"
            f"actor_use_playout_cap_randomization=false:"
            f"actor_use_gumbel={'true' if arm.use_gumbel else 'false'}:"
            f"actor_use_gumbel_noise=false:"
            f"actor_use_dirichlet_noise=false:"
            f"actor_use_sampled_actions=true:"
            f"actor_sampled_action_size={arm.k_int}:"
            f"{root_k_part}"
            f"actor_gumbel_sample_size={arm.m_gumbel}:"
            f"actor_gumbel_sigma_scale_c={arm.c_scale}:"
            f"actor_gumbel_sigma_visit_c={arm.c_visit}:"
            f"actor_mcts_puct_base={arm.puct_c_base}:"
            f"actor_mcts_puct_init={arm.puct_c_init}:"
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
        self.move_ms: List[float] = []

    def reg_genmove_token(self, player: int) -> str:
        t0 = time.perf_counter()
        tok = super().reg_genmove_token(player)
        self.move_ms.append((time.perf_counter() - t0) * 1000.0)
        return tok


class FastPolicyPlayer(MiniZeroPolicyPlayer):
    def __init__(self, model_pt: Path) -> None:
        super().__init__(model_pt, gpu_id=-1)
        self.move_ms: List[float] = []

    def pick_token(self, env: mz_py.Environment, sim_spec: ArenaSimSpec) -> str:
        t0 = time.perf_counter()
        tok = super().pick_token(env, sim_spec)
        self.move_ms.append((time.perf_counter() - t0) * 1000.0)
        return tok


_W_CFG: Optional[Path] = None
_W_MODEL: Optional[Path] = None
_W_ENV: Optional[mz_py.Environment] = None
_W_SPEC: Optional[ArenaSimSpec] = None
_W_ARMS: Dict[str, FastArm] = {}


def _init_worker(model_pt: str, cfg_path: str, arms_dict: Dict[str, FastArm]) -> None:
    global _W_CFG, _W_MODEL, _W_ENV, _W_SPEC, _W_ARMS
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_MODEL = Path(model_pt)
    _W_CFG = Path(cfg_path)
    _W_ARMS = dict(arms_dict)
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
    arm = _W_ARMS[pid]
    if arm.sims <= 0:
        return "policy", FastPolicyPlayer(_W_MODEL), pid
    return "console", FastConsolePlayer(_W_MODEL, _W_CFG, arm), pid


def _run_one_game(job: Tuple[str, str, int, int]) -> Dict[str, object]:
    p1_id, p2_id, map_seed, rng_seed = job
    assert _W_ENV is not None and _W_SPEC is not None
    k1, o1, n1 = _make_player(p1_id)
    k2, o2, n2 = _make_player(p2_id)
    t0 = time.monotonic()
    try:
        score, steps, _ = _play_single_game(
            _W_ENV, int(map_seed), k1, o1, n1, k2, o2, n2, int(rng_seed), sim_spec=_W_SPEC
        )
        ms1 = float(np.mean(o1.move_ms[2:] if len(o1.move_ms) > 4 else o1.move_ms)) if hasattr(o1, "move_ms") and o1.move_ms else None
        ms2 = float(np.mean(o2.move_ms[2:] if len(o2.move_ms) > 4 else o2.move_ms)) if hasattr(o2, "move_ms") and o2.move_ms else None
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


def bench_unloaded_latencies(model_pt: Path, cfg_path: Path, arms: Dict[str, FastArm], arm_ids: List[str]) -> Dict[str, Tuple[float, float, float]]:
    """Measure true unloaded 1-thread CPU latency (mean, p50, p95 ms/move) over 2 games vs av1_s5."""
    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()
    spec = ArenaSimSpec.from_cfg(cfg_path)
    out: Dict[str, Tuple[float, float, float]] = {}
    for aid in arm_ids:
        arm = arms[aid]
        all_ms: List[float] = []
        for s_off in range(2):
            bot = make_bot("wafflenn_av1_s5")
            if hasattr(bot, "reset"):
                bot.reset()
            if arm.sims <= 0:
                pl = FastPolicyPlayer(model_pt)
                kind = "policy"
            else:
                pl = FastConsolePlayer(model_pt, cfg_path, arm)
                kind = "console"
            try:
                _play_single_game(env, 820000 + s_off, kind, pl, aid, "bot", bot, "wafflenn_av1_s5", s_off + 1, sim_spec=spec)
                if len(pl.move_ms) > 4:
                    all_ms.extend(pl.move_ms[2:])
                else:
                    all_ms.extend(pl.move_ms)
            finally:
                if hasattr(pl, "close"):
                    pl.close()
        arr = np.array(all_ms)
        out[aid] = (float(arr.mean()), float(np.percentile(arr, 50)), float(np.percentile(arr, 95)))
    return out


def build_stage1_matchups(arms: Dict[str, FastArm]) -> List[Tuple[str, str, int]]:
    hub = "s15_k4_m4"
    matchups: List[Tuple[str, str, int]] = []
    # Every arm vs strong canonical anchors: 16g vs av1_s5, 10g vs im7
    for aid in arms:
        matchups.append((aid, "bot:wafflenn_av1_s5", 8))
        matchups.append((aid, "bot:wafflenn_im7", 5))
    # Every arm vs hub s15_k4_m4 (10g each)
    for aid in arms:
        if aid != hub:
            matchups.append((aid, hub, 5))
    # Extra cross-links among top structural families (8g each)
    cross = [
        ("s15_k4_m8", "s15_kr6_ki4_m8"),
        ("s15_kr6_ki4_m8", "s15_kr8_ki4_m8"),
        ("s15_kr8_ki4_m8", "s15_k8_m8"),
        ("s15_kr6_ki4_m4", "s15_kr6_ki4_m8"),
        ("s15_k4_m4_cs06", "s15_k4_m4_cs03"),
        ("s15_k4_m4_cs06", "s15_k4_m4_cs20"),
        ("s15_puct_k4", "s15_puct_k8"),
        ("s20_b2_k4_m4", "s20_b2_kr8_ki4"),
        ("s20_b2_kr8_ki4", "s20_b2_k8_m8"),
        ("s20_b2_k4_m4", "s20_b2_puct_k4"),
        ("s20_b2_puct_k4", "s20_b2_puct_k8"),
        ("s12_k4_m4", "s12_kr6_ki4_m8"),
        ("s10_k4_m4", "s12_k4_m4"),
    ]
    for a, b in cross:
        if a in arms and b in arms:
            matchups.append((a, b, 4))
    return matchups


def run_tournament(
    name: str,
    model_pt: Path,
    cfg_path: Path,
    arms: Dict[str, FastArm],
    matchups: List[Tuple[str, str, int]],
    out_jsonl: Path,
    seed_start: int,
    workers: int = 16,
) -> List[Dict[str, object]]:
    jobs: List[Tuple[str, str, int, int]] = []
    seed_cursor = seed_start
    for a, b, n_pairs in matchups:
        for _ in range(n_pairs):
            s = seed_cursor
            seed_cursor += 1
            jobs.append((a, b, s, s * 31 + 1))
            jobs.append((b, a, s, s * 31 + 2))
    jobs.sort(key=lambda j: (j[0].startswith("bot:") or j[1].startswith("bot:")))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        out_jsonl.unlink()

    print(f"[{name}] Running {len(jobs)} games across {workers} CPU workers...", flush=True)
    t0 = time.monotonic()
    games: List[Dict[str, object]] = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_worker,
        initargs=(str(model_pt), str(cfg_path), arms),
    ) as ex:
        with out_jsonl.open("w", encoding="utf-8") as fout:
            futs = [ex.submit(_run_one_game, j) for j in jobs]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rec = fut.result()
                games.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if idx % 50 == 0 or idx == len(jobs):
                    dt = time.monotonic() - t0
                    print(
                        f"[{name}] {idx}/{len(jobs)} done in {dt/60:.1f}m | "
                        f"last: {rec['p1']} vs {rec['p2']} sc={rec['score_p1']:+.0f} {rec['steps']}t ({rec['wall_s']}s)",
                        flush=True,
                    )
    return games


def print_summary(title: str, arms: Dict[str, FastArm], games: List[Dict[str, object]], unloaded_lat: Optional[Dict[str, Tuple[float, float, float]]] = None) -> List[str]:
    elos, stds = fit_anchored_bt(games, CANONICAL_ANCHORS)
    av1_rec: Dict[str, List[int]] = {}
    im7_rec: Dict[str, List[int]] = {}
    for g in games:
        p1, p2, sc = str(g["p1"]), str(g["p2"]), float(g["score_p1"])
        for bot_id, store in (("bot:wafflenn_av1_s5", av1_rec), ("bot:wafflenn_im7", im7_rec)):
            if p1 == bot_id or p2 == bot_id:
                aid = p2 if p1 == bot_id else p1
                st = store.setdefault(aid, [0, 0, 0])
                a_sc = sc if p1 == aid else -sc
                if a_sc > 0.5:
                    st[0] += 1
                elif a_sc < -0.5:
                    st[2] += 1
                else:
                    st[1] += 1

    ranked = sorted(arms.keys(), key=lambda x: -elos.get(x, 0.0))
    print(f"\n=== {title} ===")
    for aid in ranked:
        arm = arms[aid]
        n_g = sum(1 for g in games if g["p1"] == aid or g["p2"] == aid)
        aw, ad, al = av1_rec.get(aid, [0, 0, 0])
        awr = 100.0 * (aw + 0.5 * ad) / max(1, aw + ad + al)
        iw, id_, il = im7_rec.get(aid, [0, 0, 0])
        iwr = 100.0 * (iw + 0.5 * id_) / max(1, iw + id_ + il)
        lat_s = ""
        if unloaded_lat and aid in unloaded_lat:
            mn, p50, p95 = unloaded_lat[aid]
            lat_s = f" | unloaded={mn:5.1f}ms (p95={p95:5.1f}ms)"
        algo = "G" if arm.use_gumbel else "P"
        print(
            f"{aid:16s} | {algo} S={arm.sims:2d} Kr={arm.k_root or arm.k_int:2d} Ki={arm.k_int:2d} m={arm.m_gumbel:2d} cs={arm.c_scale:.1f} | "
            f"Elo={elos[aid]:7.1f} +- {stds[aid]:4.1f} | {n_g:3d}g | av1={aw:2d}-{al:2d}({awr:4.1f}%) im7={iw:2d}-{il:2d}({iwr:4.1f}%){lat_s}"
        )
    return ranked


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--stage", type=int, choices=(1,), default=1)
    args = ap.parse_args()

    model_pt = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_31600.pt")
    cfg_path = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/exp_20p_v6_pcr_deep_boot_wafflenn.cfg")
    out_dir = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/fast50ms_eval")

    matchups = build_stage1_matchups(STAGE1_ARMS)
    games = run_tournament(
        "fast50ms_s1",
        model_pt,
        cfg_path,
        STAGE1_ARMS,
        matchups,
        out_dir / "stage1_sweep.jsonl",
        seed_start=830000,
        workers=args.workers,
    )
    ranked = print_summary("Stage 1: <=50ms CPU Search Sweep (weight_iter_31600.pt)", STAGE1_ARMS, games)
    print("\n[fast50ms_s1] Measuring unloaded 1-thread CPU latency for Top 8 arms...", flush=True)
    top_lat = bench_unloaded_latencies(model_pt, cfg_path, STAGE1_ARMS, ranked[:8])
    print_summary("Stage 1 Final Ranked (with Unloaded 1-Thread CPU Latency)", STAGE1_ARMS, games, unloaded_lat=top_lat)


if __name__ == "__main__":
    main()
