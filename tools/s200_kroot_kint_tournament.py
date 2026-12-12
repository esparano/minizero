#!/usr/bin/env python3
"""S=200 K_root vs K_interior ablation tournament on CPU.

Tests keeping K_root wider (16 or 24) while shrinking K_interior (1..4, 8)
using actor_sampled_root_apply_without_noise=true, directly anchored against
our S=200 champion (K_root=16, K_int=16, m=32) and bot:wafflenn_av1_s5.
"""

from __future__ import annotations

import concurrent.futures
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
from tools import sim_scaling_tournament as sst

KROOT_ARMS: Dict[str, sst.ArmSpec] = {
    # Interior K sweep at K_root=16, m=32 (matching our task-481 champion's halving schedule)
    "kr16_ki1_m32": sst.ArmSpec("kr16_ki1_m32", sims=200, k_sample=1, m_gumbel=32, k_root=16),
    "kr16_ki2_m32": sst.ArmSpec("kr16_ki2_m32", sims=200, k_sample=2, m_gumbel=32, k_root=16),
    "kr16_ki3_m32": sst.ArmSpec("kr16_ki3_m32", sims=200, k_sample=3, m_gumbel=32, k_root=16),
    "kr16_ki4_m32": sst.ArmSpec("kr16_ki4_m32", sims=200, k_sample=4, m_gumbel=32, k_root=16),
    "kr16_ki8_m32": sst.ArmSpec("kr16_ki8_m32", sims=200, k_sample=8, m_gumbel=32, k_root=16),
    "kr16_ki16_m32": sst.ArmSpec("kr16_ki16_m32", sims=200, k_sample=16, m_gumbel=32, k_root=16),
    # Wider K_root=24 with narrow K_interior={2, 4} at m=32 + m=16 check
    "kr24_ki2_m32": sst.ArmSpec("kr24_ki2_m32", sims=200, k_sample=2, m_gumbel=32, k_root=24),
    "kr24_ki4_m32": sst.ArmSpec("kr24_ki4_m32", sims=200, k_sample=4, m_gumbel=32, k_root=24),
    "kr16_ki4_m16": sst.ArmSpec("kr16_ki4_m16", sims=200, k_sample=4, m_gumbel=16, k_root=16),
}


def _init_w(model_pt: str, cfg_path: str) -> None:
    sst.ARMS.update(KROOT_ARMS)
    sst._init_worker(model_pt, cfg_path)


def main() -> None:
    model_pt = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/model/weight_iter_6000.pt")
    cfg_path = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/boot_v6_wafflenn_av1_s5.cfg")
    out_jsonl = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/s200_kroot_kint_tournament.jsonl")
    sst.ARMS.update(KROOT_ARMS)

    # Every variant vs our kr16_ki16_m32 champion + adjacent K_int chain + wider K_root comparisons + av1_s5 anchor
    matchups: List[Tuple[str, str, int]] = [
        # All 8 challengers vs control kr16_ki16_m32 (12g each = 96g)
        ("kr16_ki1_m32", "kr16_ki16_m32", 6),
        ("kr16_ki2_m32", "kr16_ki16_m32", 6),
        ("kr16_ki3_m32", "kr16_ki16_m32", 6),
        ("kr16_ki4_m32", "kr16_ki16_m32", 6),
        ("kr16_ki8_m32", "kr16_ki16_m32", 6),
        ("kr24_ki2_m32", "kr16_ki16_m32", 6),
        ("kr24_ki4_m32", "kr16_ki16_m32", 6),
        ("kr16_ki4_m16", "kr16_ki16_m32", 6),
        # Cross-links across interior K & K_root=24 vs 16 (10g each = 80g)
        ("kr16_ki1_m32", "kr16_ki2_m32", 5),
        ("kr16_ki2_m32", "kr16_ki3_m32", 5),
        ("kr16_ki3_m32", "kr16_ki4_m32", 5),
        ("kr16_ki4_m32", "kr16_ki8_m32", 5),
        ("kr16_ki2_m32", "kr24_ki2_m32", 5),
        ("kr16_ki4_m32", "kr24_ki4_m32", 5),
        ("kr24_ki2_m32", "kr24_ki4_m32", 5),
        ("kr16_ki4_m16", "kr16_ki4_m32", 5),
        # Canonical strong anchor (16g each = 144 fast games)
        ("kr16_ki1_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki2_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki3_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki4_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki8_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki16_m32", "bot:wafflenn_av1_s5", 8),
        ("kr24_ki2_m32", "bot:wafflenn_av1_s5", 8),
        ("kr24_ki4_m32", "bot:wafflenn_av1_s5", 8),
        ("kr16_ki4_m16", "bot:wafflenn_av1_s5", 8),
    ]

    jobs: List[Tuple[str, str, int, int]] = []
    seed_cursor = 720000
    for a, b, n_pairs in matchups:
        for _ in range(n_pairs):
            s = seed_cursor
            seed_cursor += 1
            jobs.append((a, b, s, s * 31 + 1))
            jobs.append((b, a, s, s * 31 + 2))

    # MCTS-vs-MCTS first, faster bot matches last for better load balancing
    jobs.sort(key=lambda j: (j[0].startswith("bot:") or j[1].startswith("bot:")))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        out_jsonl.unlink()

    print(f"[s200_kr_ki] Running {len(jobs)} games across 16 CPU workers...", flush=True)
    t0 = time.monotonic()
    games: List[Dict[str, object]] = []
    ctx = __import__("multiprocessing").get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=16,
        mp_context=ctx,
        initializer=_init_w,
        initargs=(str(model_pt), str(cfg_path)),
    ) as ex:
        with out_jsonl.open("w", encoding="utf-8") as fout:
            futs = [ex.submit(sst._run_one_game, j) for j in jobs]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rec = fut.result()
                games.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if idx % 20 == 0 or idx == len(jobs):
                    dt = time.monotonic() - t0
                    print(
                        f"[s200_kr_ki] {idx}/{len(jobs)} done in {dt/60:.1f}m | "
                        f"last: {rec['p1']} vs {rec['p2']} sc={rec['score_p1']:+.0f} {rec['steps']}t ({rec['wall_s']}s)",
                        flush=True,
                    )

    elos, stds = sst.fit_anchored_bt(games, sst.CANONICAL_ANCHORS)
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

    print("\n=== S=200 K_root vs K_interior Unified Anchored Bradley-Terry Elo ===")
    for aid in sorted(KROOT_ARMS.keys(), key=lambda x: -elos.get(x, 0.0)):
        arm = KROOT_ARMS[aid]
        n_g = sum(1 for g in games if g["p1"] == aid or g["p2"] == aid)
        ms = float(np.mean(lat[aid])) if aid in lat else 0.0
        print(
            f"{aid:14s} | K_root={arm.k_root:2d} K_int={arm.k_sample:2d} m={arm.m_gumbel:2d} | "
            f"Elo={elos[aid]:7.1f} +- {stds[aid]:4.1f} | {n_g:3d}g | {ms:6.1f} ms/move"
        )

    print("\n=== Pairwise Results ===")
    for (a, b), (w, d, l) in sorted(rec_map.items()):
        wr = 100.0 * (w + 0.5 * d) / max(1, w + d + l)
        print(f"  {a:18s} vs {b:20s}: {w:2d}W/{d:2d}D/{l:2d}L ({wr:5.1f}%)")


if __name__ == "__main__":
    main()
