#!/usr/bin/env python3
"""Focused S=200 K vs m ablation tournament (testing K < m vs K = m) on CPU."""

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

# Register S=200 K/m arms cleanly into sst.ARMS
S200_ARMS = {
    "k8_m8": sst.ArmSpec("k8_m8", sims=200, k_sample=8, m_gumbel=8),
    "k8_m16": sst.ArmSpec("k8_m16", sims=200, k_sample=8, m_gumbel=16),
    "k8_m32": sst.ArmSpec("k8_m32", sims=200, k_sample=8, m_gumbel=32),
    "k12_m24": sst.ArmSpec("k12_m24", sims=200, k_sample=12, m_gumbel=24),
    "k16_m16": sst.ArmSpec("k16_m16", sims=200, k_sample=16, m_gumbel=16),
    "k16_m32": sst.ArmSpec("k16_m32", sims=200, k_sample=16, m_gumbel=32),
}


def _init_w(model_pt: str, cfg_path: str) -> None:
    sst.ARMS.update(S200_ARMS)
    sst._init_worker(model_pt, cfg_path)


def main() -> None:
    model_pt = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/model/weight_iter_6000.pt")
    cfg_path = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/boot_v6_wafflenn_av1_s5.cfg")
    out_jsonl = Path("/home/evan/minizero_runs/boot_v6_wafflenn_av1_s5/s200_km_ablation.jsonl")
    sst.ARMS.update(S200_ARMS)

    # All K<m variants directly vs our k16_m16 champion + cross-links + strong anchors
    matchups: List[Tuple[str, str, int]] = [
        ("k8_m16", "k16_m16", 10),
        ("k8_m32", "k16_m16", 10),
        ("k12_m24", "k16_m16", 10),
        ("k16_m32", "k16_m16", 10),
        ("k8_m8", "k16_m16", 10),
        ("k8_m16", "k8_m32", 8),
        ("k12_m24", "k16_m32", 8),
        ("k8_m16", "k12_m24", 8),
        ("k8_m16", "bot:wafflenn_av1_s5", 10),
        ("k8_m32", "bot:wafflenn_av1_s5", 10),
        ("k12_m24", "bot:wafflenn_av1_s5", 10),
        ("k16_m32", "bot:wafflenn_av1_s5", 10),
        ("k16_m16", "bot:wafflenn_av1_s5", 10),
        ("k8_m8", "bot:wafflenn_av1_s5", 10),
    ]

    jobs: List[Tuple[str, str, int, int]] = []
    seed_cursor = 650000
    for a, b, n_pairs in matchups:
        for _ in range(n_pairs):
            s = seed_cursor
            seed_cursor += 1
            jobs.append((a, b, s, s * 31 + 1))
            jobs.append((b, a, s, s * 31 + 2))

    # Dispatch MCTS-vs-MCTS first, MCTS-vs-bot last
    jobs.sort(key=lambda j: (j[0].startswith("bot:") or j[1].startswith("bot:")))

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        out_jsonl.unlink()

    print(f"[s200_km] Running {len(jobs)} games across 16 CPU workers...", flush=True)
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
                        f"[s200_km] {idx}/{len(jobs)} done in {dt/60:.1f}m | "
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

    print("\n=== S=200 K vs m Unified Anchored Bradley-Terry Elo ===")
    for aid in sorted(S200_ARMS.keys(), key=lambda x: -elos.get(x, 0.0)):
        arm = S200_ARMS[aid]
        n_g = sum(1 for g in games if g["p1"] == aid or g["p2"] == aid)
        ms = float(np.mean(lat[aid])) if aid in lat else 0.0
        print(
            f"{aid:10s} | K={arm.k_sample:2d} m={arm.m_gumbel:2d} | "
            f"Elo={elos[aid]:7.1f} +- {stds[aid]:4.1f} | {n_g:3d}g | {ms:6.1f} ms/move"
        )

    print("\n=== Pairwise Results ===")
    for (a, b), (w, d, l) in sorted(rec_map.items()):
        wr = 100.0 * (w + 0.5 * d) / max(1, w + d + l)
        print(f"  {a:18s} vs {b:20s}: {w:2d}W/{d:2d}D/{l:2d}L ({wr:5.1f}%)")


if __name__ == "__main__":
    main()
