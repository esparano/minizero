#!/usr/bin/env python3
"""Calibrate unloaded single-game CPU latency (mean, p50, p95 ms/move) for <=50ms search configs."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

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


class BenchConsolePlayer(MiniZeroConsolePlayer):
    def __init__(
        self,
        model_pt: Path,
        cfg_path: Path,
        simulations: int,
        k_sample: int,
        m_gumbel: int,
        k_root: int = 0,
        use_gumbel: bool = True,
        think_time_limit: float = 0.0,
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
            f"actor_mcts_think_time_limit={think_time_limit}:"
            f"actor_use_playout_cap_randomization=false:"
            f"actor_use_gumbel={'true' if use_gumbel else 'false'}:"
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
        self.move_ms: List[float] = []

    def reg_genmove_token(self, player: int) -> str:
        t0 = time.perf_counter()
        tok = super().reg_genmove_token(player)
        self.move_ms.append((time.perf_counter() - t0) * 1000.0)
        return tok


class BenchPolicyPlayer(MiniZeroPolicyPlayer):
    def __init__(self, model_pt: Path) -> None:
        super().__init__(model_pt, gpu_id=-1)
        self.move_ms: List[float] = []

    def pick_token(self, env: mz_py.Environment, sim_spec: ArenaSimSpec) -> str:
        t0 = time.perf_counter()
        tok = super().pick_token(env, sim_spec)
        self.move_ms.append((time.perf_counter() - t0) * 1000.0)
        return tok


def main() -> None:
    model_pt = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/model/weight_iter_31600.pt")
    cfg_path = Path("/home/evan/minizero_runs/exp_20p_v6_pcr_deep_boot_wafflenn/exp_20p_v6_pcr_deep_boot_wafflenn.cfg")
    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()
    spec = ArenaSimSpec.from_cfg(cfg_path)

    specs = [
        ("s0_policy", 0, 0, 0, 0, True, 0.0),
        ("s1_console", 1, 1, 1, 0, True, 0.0),
        ("s8_k4_m4", 8, 4, 4, 0, True, 0.0),
        ("s10_k4_m4", 10, 4, 4, 0, True, 0.0),
        ("s12_k4_m8", 12, 4, 8, 0, True, 0.0),
        ("s14_k4_m8", 14, 4, 8, 0, True, 0.0),
        ("s16_k4_m8", 16, 4, 8, 0, True, 0.0),
        ("s16_kr8_ki4_m8", 16, 4, 8, 8, True, 0.0),
        ("s18_k4_m8", 18, 4, 8, 0, True, 0.0),
        ("s20_k8_m8", 20, 8, 8, 0, True, 0.0),
        ("tl45ms_puct_k4", 64, 4, 4, 0, False, 0.045),
        ("tl45ms_gum_k8m8", 64, 8, 8, 0, True, 0.045),
    ]
    print(f"Benchmarking unloaded 1-thread CPU latency on {model_pt.name}:", flush=True)
    for name, s, ki, m, kr, gum, tl in specs:
        bot = make_bot("wafflenn_av1_s5")
        if hasattr(bot, "reset"):
            bot.reset()
        if s <= 0:
            pl = BenchPolicyPlayer(model_pt)
            kind = "policy"
        else:
            pl = BenchConsolePlayer(model_pt, cfg_path, s, ki, m, k_root=kr, use_gumbel=gum, think_time_limit=tl)
            kind = "console"
        try:
            _play_single_game(env, 810001, kind, pl, name, "bot", bot, "wafflenn_av1_s5", 1, sim_spec=spec)
        finally:
            if hasattr(pl, "close"):
                pl.close()
        arr = np.array(pl.move_ms[2:] if len(pl.move_ms) > 4 else pl.move_ms)
        print(
            f"  {name:16s} | n={len(arr):3d} | mean={arr.mean():6.2f} ms | "
            f"p50={np.percentile(arr, 50):6.2f} ms | p95={np.percentile(arr, 95):6.2f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
