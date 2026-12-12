#!/usr/bin/env python3
"""Paired side-swapped H2H match evaluator between two MiniZero Galcon checkpoints (CPU-only)."""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import build.galcon.minizero_py as mz_py
from tools.elo_ladder_galcon import play_paired_match
from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, MiniZeroPolicyPlayer


def _elo_diff(w: int, d: int, l: int) -> str:
    n = w + d + l
    if n == 0:
        return "n/a"
    p = (w + 0.5 * d) / n
    p = max(1e-4, min(1.0 - 1e-4, p))
    diff = 400.0 * math.log10(p / (1.0 - p))
    return f"{diff:+.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-a", required=True, type=Path)
    ap.add_argument("--cfg-a", required=True, type=Path)
    ap.add_argument("--name-a", default="model_a")
    ap.add_argument("--model-b", required=True, type=Path)
    ap.add_argument("--cfg-b", required=True, type=Path)
    ap.add_argument("--name-b", default="model_b")
    ap.add_argument("--simulations", type=int, default=50, help="0 = raw policy argmax, >0 = MCTS sims")
    ap.add_argument("--num-seeds", type=int, default=15, help="Paired side-swapped seeds (2*N games)")
    ap.add_argument("--base-seed", type=int, default=800000)
    ap.add_argument("--gpu", type=int, default=-1)
    args = ap.parse_args()

    assert mz_py.load_config_file(str(args.cfg_a.resolve())), f"Failed loading {args.cfg_a}"
    env = mz_py.Environment()
    spec = ArenaSimSpec.from_cfg(args.cfg_a.resolve())
    seeds = [args.base_seed + i for i in range(args.num_seeds)]

    t0 = time.monotonic()
    if args.simulations <= 0:
        a_kind = b_kind = "policy"
        a_obj = MiniZeroPolicyPlayer(args.model_a.resolve(), gpu_id=args.gpu)
        b_obj = MiniZeroPolicyPlayer(args.model_b.resolve(), gpu_id=args.gpu)
    else:
        a_kind = b_kind = "console"
        a_obj = MiniZeroConsolePlayer(args.model_a.resolve(), args.cfg_a.resolve(), simulations=args.simulations, gpu_id=args.gpu)
        b_obj = MiniZeroConsolePlayer(args.model_b.resolve(), args.cfg_b.resolve(), simulations=args.simulations, gpu_id=args.gpu)

    try:
        res = play_paired_match(
            env,
            seeds,
            a_kind,
            a_obj,
            args.name_a,
            b_kind,
            b_obj,
            args.name_b,
            sim_spec=spec,
        )
    finally:
        for obj in (a_obj, b_obj):
            if hasattr(obj, "close"):
                obj.close()

    w, d, l = int(res["wins_a"]), int(res["draws"]), int(res["losses_a"])
    n = w + d + l
    wr = 100.0 * (w + 0.5 * d) / max(1, n)
    avg_steps = float(res.get("total_steps", 0)) / max(1, n)
    dt = time.monotonic() - t0
    print(
        f"[H2H sims={args.simulations}] {args.name_a} vs {args.name_b}: "
        f"{w}W / {d}D / {l}L ({wr:.1f}%, {_elo_diff(w, d, l)} Elo) | "
        f"avg_steps={avg_steps:.1f} | {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
