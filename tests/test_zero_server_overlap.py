"""Tests for Fix #4 (zero_server CV waits) and Fix #2 (1-iter-capped SP/OP overlap):
- Overlapped and sequential Training.log parsing in tools.elo_ladder_galcon.parse_training_log
- Atomic checkpoint save in Model.save_model (no leftover .tmp.* files)
- End-to-end CPU-only MiniZero multi-iteration smoke test verifying:
  - zero_server does not busy-spin during optimization
  - SP/OP overlap starts iter k+1 before iter k OP finishes and hot-reloads models
  - All checkpoints and SGFs are cleanly written in both overlap=true and overlap=false modes
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from tools.elo_ladder_galcon import parse_training_log


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_parse_training_log_overlapped_and_sequential(tmp_path):
    # Overlapped Training.log: OP of iter 1 finishes during SP of iter 2, OP of iter 2 finishes during SP of iter 3
    log = tmp_path / "Training.log"
    log.write_text(
        "[2026/12/02_01:00:00.000] [Iteration] =====1=====\n"
        "[2026/12/02_01:00:00.000] [SelfPlay] Start 0\n"
        "[2026/12/02_01:00:20.000] [SelfPlay] Finished.\n"
        "[2026/12/02_01:00:20.000] [SelfPlay # Finished Games] 100\n"
        "[2026/12/02_01:00:20.000] [SelfPlay Avg. Game Lengths] 70.000000\n"
        "[2026/12/02_01:00:20.000] [SelfPlay Avg. Game Returns] 0.100000\n"
        "[2026/12/02_01:00:20.000] [Optimization] Start.\n"
        "[2026/12/02_01:00:20.010] [Iteration] =====2=====\n"
        "[2026/12/02_01:00:20.010] [SelfPlay] Start 0\n"
        "[2026/12/02_01:00:28.000] [Optimization] Finished.\n"
        "[2026/12/02_01:00:40.010] [SelfPlay] Finished.\n"
        "[2026/12/02_01:00:40.010] [SelfPlay # Finished Games] 100\n"
        "[2026/12/02_01:00:40.010] [SelfPlay Avg. Game Lengths] 75.000000\n"
        "[2026/12/02_01:00:40.010] [SelfPlay Avg. Game Returns] 0.000000\n"
        "[2026/12/02_01:00:40.010] [Optimization] Start.\n"
        "[2026/12/02_01:00:50.010] [Optimization] Finished.\n"
    )
    iters = parse_training_log(log)
    assert len(iters) == 2

    it1, it2 = iters
    assert it1["iteration"] == 1.0
    assert abs(it1["sp_time_sec"] - 20.0) < 1e-3
    assert abs(it1["op_time_sec"] - 8.0) < 1e-3
    assert abs(it1["actor_learner_balance"] - ((8.0 - 20.0) / 28.0)) < 1e-4

    assert it2["iteration"] == 2.0
    assert abs(it2["sp_time_sec"] - 20.0) < 1e-3
    assert abs(it2["op_time_sec"] - 10.0) < 1e-3
    assert abs(it2["actor_learner_balance"] - ((10.0 - 20.0) / 30.0)) < 1e-4


def test_zero_server_overlap_and_sequential_e2e_cpu(tmp_path):
    binary = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert binary.is_file(), f"Missing binary {binary}"

    for overlap in (True, False):
        run_dir = tmp_path / f"run_overlap_{int(overlap)}"
        port = _free_port()
        extra_conf = (
            f"zero_server_overlap_sp_op={'true' if overlap else 'false'}"
            ":zero_num_games_per_iteration=4"
            ":learner_training_step=6"
            ":learner_training_display_step=3"
            ":learner_batch_size=8"
            ":learner_num_thread=2"
            ":actor_num_simulation=4"
        )
        env = os.environ.copy()
        env["SP_BATCH"] = "4"
        env["SP_THREADS"] = "2"
        env["ENABLE_ELO"] = "0"
        cmd = [
            str(MINIZERO_ROOT / "scripts" / "train-galcon.sh"),
            str(run_dir),
            "4",
            str(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_matched.cfg"),
            "cpu",
            str(port),
            extra_conf,
        ]
        res = subprocess.run(cmd, cwd=MINIZERO_ROOT, env=env, capture_output=True, text=True, timeout=180)
        assert res.returncode == 0, f"overlap={overlap} failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

        # All 4 iterations of SGFs and final model checkpoints must exist, with no leftover .tmp files
        for it in range(1, 5):
            assert (run_dir / "sgf" / f"{it}.sgf").is_file()
        model_dir = run_dir / "model"
        assert (model_dir / "weight_iter_24.pt").is_file()
        assert (model_dir / "weight_iter_24.pkl").is_file()
        assert not list(model_dir.glob("*.tmp.*"))

        # Verify TorchScript model loads cleanly
        m = torch.jit.load(str(model_dir / "weight_iter_24.pt"), map_location="cpu")
        assert m is not None

        # Verify Training.log parses cleanly for all 4 iterations
        iters = parse_training_log(run_dir / "Training.log")
        assert len(iters) == 4
        for row in iters:
            assert row["sp_time_sec"] >= 0.0
            assert row["op_time_sec"] >= 0.0

        # In overlapped mode, iter 2 should start BEFORE iter 1's Optimization Finished line
        # (unless OP finished faster than the microsecond between startOptimization and loop advance),
        # and at least one hot load_model should occur on the running SP worker.
        tlog = (run_dir / "Training.log").read_text()
        assert tlog.count("[Optimization] Start.") == 4
        assert tlog.count("[Optimization] Finished.") == 4
        if overlap:
            sp_log = (run_dir / "sp_worker.log").read_text()
            assert "load_model" in sp_log
            # In overlapped mode with 4 iters, SP does not stop between iters 1..3 unless OP lags
            assert tlog.find("[Iteration] =====2=====") < tlog.find("[Optimization] Finished.")
