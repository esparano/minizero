#!/usr/bin/env python3
"""Stage 2 High-Precision <=50ms Finals (10 finalists, full round-robin + heavy anchors, 1,100 games)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from tools import fast50ms_tournament as ft
from tools.sim_scaling_tournament import CANONICAL_ANCHORS, fit_anchored_bt

STAGE2_ARMS: Dict[str, ft.FastArm] = {
    # Refined Stage 1 winners + c_scale=0.5/0.6 synergy + batched bs=2 (all calibrated <= 50ms mean)
    "s14_k4_m4_cs05":       ft.FastArm("s14_k4_m4_cs05",       sims=14, k_int=4, m_gumbel=4, c_scale=0.5),
    "s14_k4_m4_cs06":       ft.FastArm("s14_k4_m4_cs06",       sims=14, k_int=4, m_gumbel=4, c_scale=0.6),
    "s14_kr8_ki2_m8_cs10":  ft.FastArm("s14_kr8_ki2_m8_cs10",  sims=14, k_int=2, m_gumbel=8, k_root=8, c_scale=1.0),
    "s14_kr8_ki2_m8_cs06":  ft.FastArm("s14_kr8_ki2_m8_cs06",  sims=14, k_int=2, m_gumbel=8, k_root=8, c_scale=0.6),
    "s14_kr6_ki4_m8_cs06":  ft.FastArm("s14_kr6_ki4_m8_cs06",  sims=14, k_int=4, m_gumbel=8, k_root=6, c_scale=0.6),
    "s14_k2_m2_cs06":       ft.FastArm("s14_k2_m2_cs06",       sims=14, k_int=2, m_gumbel=2, c_scale=0.6),
    "s18_b2_k8_m8_cs06":    ft.FastArm("s18_b2_k8_m8_cs06",    sims=18, k_int=8, m_gumbel=8, c_scale=0.6, think_batch_size=2),
    "s18_b2_kr8_ki4_cs06":  ft.FastArm("s18_b2_kr8_ki4_cs06",  sims=18, k_int=4, m_gumbel=8, k_root=8, c_scale=0.6, think_batch_size=2),
    "s18_b2_k8_m8_cs10":    ft.FastArm("s18_b2_k8_m8_cs10",    sims=18, k_int=8, m_gumbel=8, c_scale=1.0, think_batch_size=2),
    # Strict p95 <= 50ms real-time contender
    "s10_k4_m4_cs06":       ft.FastArm("s10_k4_m4_cs06",       sims=10, k_int=4, m_gumbel=4, c_scale=0.6),
}


def main() -> None:
    model_pt = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_31600.pt")
    cfg_path = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/exp_20p_v6_pcr_deep_boot_wafflenn.cfg")
    out_dir = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/fast50ms_eval")

    arm_ids = list(STAGE2_ARMS.keys())
    matchups: List[Tuple[str, str, int]] = []
    # Full all-pairs round-robin: 45 pairs * 6 seed-pairs = 540 games (12g per pair)
    for i in range(len(arm_ids)):
        for j in range(i + 1, len(arm_ids)):
            matchups.append((arm_ids[i], arm_ids[j], 6))
    # Heavy canonical anchors: 36g vs av1_s5 + 20g vs im7 per finalist = 560 games
    for aid in arm_ids:
        matchups.append((aid, "bot:wafflenn_av1_s5", 18))
        matchups.append((aid, "bot:wafflenn_im7", 10))

    games = ft.run_tournament(
        "fast50ms_s2",
        model_pt,
        cfg_path,
        STAGE2_ARMS,
        matchups,
        out_dir / "stage2_finals.jsonl",
        seed_start=860000,
        workers=16,
    )

    print("\n[fast50ms_s2] Measuring unloaded 1-thread CPU latency (3 games each) for all 10 finalists...", flush=True)
    # 3 full games per finalist for solid unloaded mean/p50/p95
    import build.galcon.minizero_py as mz_py
    from galcon_bot_arena.bots.registry import make_bot
    from tools.elo_ladder_galcon import _play_single_game
    from tools.eval_galcon_bots import ArenaSimSpec

    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()
    spec = ArenaSimSpec.from_cfg(cfg_path)
    unloaded_lat: Dict[str, Tuple[float, float, float]] = {}
    for aid in arm_ids:
        arm = STAGE2_ARMS[aid]
        all_ms: List[float] = []
        for s_off in range(3):
            bot = make_bot("wafflenn_av1_s5")
            if hasattr(bot, "reset"):
                bot.reset()
            pl = ft.FastConsolePlayer(model_pt, cfg_path, arm)
            try:
                _play_single_game(env, 890000 + s_off, "console", pl, aid, "bot", bot, "wafflenn_av1_s5", s_off + 1, sim_spec=spec)
                all_ms.extend(pl.move_ms[2:] if len(pl.move_ms) > 4 else pl.move_ms)
            finally:
                pl.close()
        arr = np.array(all_ms)
        unloaded_lat[aid] = (float(arr.mean()), float(np.percentile(arr, 50)), float(np.percentile(arr, 95)))

    ranked = ft.print_summary(
        "Stage 2 High-Precision Finals (1,100 games, weight_iter_31600.pt)",
        STAGE2_ARMS,
        games,
        unloaded_lat=unloaded_lat,
    )

    # Also compute round-robin-only win rate among the 10 finalists
    rr_wins: Dict[str, float] = {a: 0.0 for a in arm_ids}
    rr_n: Dict[str, int] = {a: 0 for a in arm_ids}
    for g in games:
        p1, p2, sc = str(g["p1"]), str(g["p2"]), float(g["score_p1"])
        if p1 in STAGE2_ARMS and p2 in STAGE2_ARMS:
            rr_n[p1] += 1
            rr_n[p2] += 1
            if sc > 0.5:
                rr_wins[p1] += 1.0
            elif sc < -0.5:
                rr_wins[p2] += 1.0
            else:
                rr_wins[p1] += 0.5
                rr_wins[p2] += 0.5

    print("\n=== Round-Robin Win Rate Among Finalists (108g each) ===")
    for aid in ranked:
        wr = 100.0 * rr_wins[aid] / max(1, rr_n[aid])
        mn, p50, p95 = unloaded_lat[aid]
        print(f"  {aid:22s} | RR={rr_wins[aid]:5.1f}/{rr_n[aid]:3d} ({wr:5.1f}%) | mean={mn:5.1f}ms p50={p50:5.1f}ms p95={p95:5.1f}ms")

    # Save latency summary JSON for reference
    (out_dir / "stage2_unloaded_latency.json").write_text(
        json.dumps({k: {"mean_ms": round(v[0], 2), "p50_ms": round(v[1], 2), "p95_ms": round(v[2], 2)} for k, v in unloaded_lat.items()}, indent=2)
    )


if __name__ == "__main__":
    main()
