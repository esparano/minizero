"""Tests for frozen external benchmark pool Elo and optional self-play Elo modes."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from minizero.network.py.alphazero_network import AlphaZeroNetwork
from tools.benchmark_pool import (
    BenchmarkRung,
    FrozenBenchmarkPool,
    default_pool_path_for_cfg,
    env_signature_from_cfg,
    env_signature_slug,
    fit_1d_elo_against_fixed_rungs,
)
from tools.elo_ladder_galcon import MiniZeroEloDaemon, resolve_benchmark_pool_arg


def test_fit_1d_elo_against_fixed_rungs_math():
    """Verify 1D Bradley-Terry MLE recovers exact ratings, handles 100%/0% sweeps, and reduces SE with N."""
    # Exact 50% against 1000 -> exact 1000.0
    elo50, se50 = fit_1d_elo_against_fixed_rungs([(1000.0, 20, 0, 20)])
    assert abs(elo50 - 1000.0) < 1e-6
    assert 40.0 < se50 < 70.0

    # 75% win rate against 1000 -> theoretical +400*log10(3) = +190.85 (slight prior shrinkage < 4 Elo)
    elo75, se75 = fit_1d_elo_against_fixed_rungs([(1000.0, 30, 0, 10)], prior_sigma=500.0)
    expected = 1000.0 + 400.0 * math.log10(3.0)
    assert abs(elo75 - expected) < 5.0
    assert se75 > 0.0

    # More games -> strictly smaller standard error
    _, se_small = fit_1d_elo_against_fixed_rungs([(1000.0, 4, 0, 4)])
    _, se_large = fit_1d_elo_against_fixed_rungs([(1000.0, 40, 0, 40)])
    assert se_large < se_small

    # 100% sweep and 0% sweep remain finite and properly ordered
    elo_hi, se_hi = fit_1d_elo_against_fixed_rungs([(1000.0, 16, 0, 0), (1100.0, 16, 0, 0)])
    elo_lo, se_lo = fit_1d_elo_against_fixed_rungs([(1000.0, 0, 0, 16), (1100.0, 0, 0, 16)])
    assert math.isfinite(elo_hi) and elo_hi > 1300.0 and math.isfinite(se_hi)
    assert math.isfinite(elo_lo) and elo_lo < 800.0 and math.isfinite(se_lo)


def test_benchmark_pool_selection_and_expansion():
    """Verify adaptive bracketing selection, deterministic seeds, and step-up/down expansion."""
    with tempfile.TemporaryDirectory(prefix="mz_pool_unit_") as td:
        pool_path = Path(td) / "benchmark_pool.json"
        rungs = [
            BenchmarkRung("bot:random", "bot", 0.0, bot_type="random"),
            BenchmarkRung("bot:expand", "bot", 200.0, bot_type="expand"),
            BenchmarkRung("bot:sparky", "bot", 650.0, bot_type="sparky"),
            BenchmarkRung("bot:waffleopt", "bot", 750.0, bot_type="waffleopt"),
            BenchmarkRung("ref:mid", "minizero", 1050.0, model_path="m1.pt", cfg_path="m1.cfg"),
            BenchmarkRung("ref:top", "minizero", 1225.0, model_path="m2.pt", cfg_path="m2.cfg"),
        ]
        pool = FrozenBenchmarkPool(pool_path, rungs, eval_seed_base=800000)
        pool.save()
        loaded = FrozenBenchmarkPool.load(pool_path)
        assert [r.rung_id for r in loaded.rungs] == [r.rung_id for r in rungs]

        # None target -> lowest 4 rungs
        init = loaded.select_opponents(None, k=4)
        assert [r.rung_id for r in init] == ["bot:random", "bot:expand", "bot:sparky", "bot:waffleopt"]

        # Bracketing around 900 -> includes waffleopt (750) and ref:mid (1050)
        mid = loaded.select_opponents(900.0, k=3)
        mid_ids = {r.rung_id for r in mid}
        assert "bot:waffleopt" in mid_ids and "ref:mid" in mid_ids

        # Step-up expansion after sweeping initial 4 rungs picks higher neural rungs
        extra_up = loaded.select_expansion_opponents({r.rung_id for r in init}, direction=+1, max_extra=2)
        assert [r.rung_id for r in extra_up] == ["ref:mid", "ref:top"]

        # Deterministic seeds per rung are identical across calls
        assert loaded.seeds_for_rung("ref:top", 8) == loaded.seeds_for_rung("ref:top", 8)
        assert loaded.seeds_for_rung("ref:top", 8) != loaded.seeds_for_rung("ref:mid", 8)


def test_resolve_benchmark_pool_arg():
    assert resolve_benchmark_pool_arg("none") is None
    assert resolve_benchmark_pool_arg("off") is None
    assert resolve_benchmark_pool_arg("") is None


def test_env_signature_keying_and_mismatch_guard():
    """Verify redirect vs no-redirect (and map size) get separate pools and mismatch raises ValueError."""
    import pytest

    with tempfile.TemporaryDirectory(prefix="mz_env_sig_") as td:
        td_path = Path(td)
        cfg_noredir = td_path / "noredir.cfg"
        cfg_redir = td_path / "redir.cfg"
        cfg_12p = td_path / "12p.cfg"

        base_txt = (
            "env_board_size=8\n"
            "env_galcon_num_planets=6\n"
            "env_galcon_max_episode_steps=100\n"
            "env_galcon_send_ratio=0.5\n"
            "env_galcon_map_seed=-1\n"
            "env_galcon_enable_fleet_redirection=false\n"
        )
        cfg_noredir.write_text(base_txt)
        cfg_redir.write_text(base_txt.replace("redirection=false", "redirection=true"))
        cfg_12p.write_text(base_txt.replace("num_planets=6", "num_planets=12").replace("board_size=8", "board_size=12").replace("steps=100", "steps=200"))

        sig_nr = env_signature_from_cfg(cfg_noredir)
        sig_r = env_signature_from_cfg(cfg_redir)
        sig_12 = env_signature_from_cfg(cfg_12p)
        assert env_signature_slug(sig_nr) == "6p_8x8_noredir_t100"
        assert env_signature_slug(sig_r) == "6p_8x8_redir_t100"
        assert env_signature_slug(sig_12) == "12p_12x12_noredir_t200"

        # Save a noredir pool under keyed folder
        pool_root = td_path / "pools"
        nr_pool_path = default_pool_path_for_cfg(cfg_noredir, pool_root=pool_root)
        pool = FrozenBenchmarkPool(
            pool_path=nr_pool_path,
            rungs=[BenchmarkRung("bot:random", "bot", 0.0, bot_type="random")],
            env_signature=sig_nr,
        )
        pool.save()
        loaded = FrozenBenchmarkPool.load(nr_pool_path)
        assert loaded.env_slug == "6p_8x8_noredir_t100"

        # Matching cfg passes validation & auto-resolves
        loaded.validate_compatible(cfg_noredir)
        assert resolve_benchmark_pool_arg("auto", cfg_path=cfg_noredir, pool_root=pool_root) == nr_pool_path

        # Mismatched redirect or 12p cfg: auto refuses to load wrong pool (returns None), explicit raises ValueError
        assert resolve_benchmark_pool_arg("auto", cfg_path=cfg_redir, pool_root=pool_root) is None
        assert resolve_benchmark_pool_arg("auto", cfg_path=cfg_12p, pool_root=pool_root) is None
        with pytest.raises(ValueError, match="enable_fleet_redirection"):
            loaded.validate_compatible(cfg_redir)
        with pytest.raises(ValueError, match="num_planets"):
            loaded.validate_compatible(cfg_12p)


def test_elo_daemon_frozen_benchmark_default_and_dual_mode():
    """End-to-end test: (1) frozen benchmark ONLY (default), (2) frozen benchmark + self-play Elo together."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file()

    with tempfile.TemporaryDirectory(prefix="mz_bench_daemon_test_") as td:
        td_path = Path(td)
        pool_dir = td_path / "pool"
        (pool_dir / "models").mkdir(parents=True)

        # Create a tiny valid cfg + frozen neural rung checkpoint
        ref_cfg = pool_dir / "models" / "ref_tiny.cfg"
        conf_str = (
            f"zero_training_directory={td_path}:"
            "actor_num_simulation=4:actor_gumbel_sample_size=4:"
            "nn_num_blocks=2:nn_num_hidden_channels=16:nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=16"
        )
        subprocess.run(
            [str(exe), "-gen", str(ref_cfg), "-conf_file", str(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_matched.cfg"), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        net = AlphaZeroNetwork("galcon_6p_8x8", 58, 8, 8, 16, 8, 8, 2, 4097, 32, 1, "LN", "factored_spatial", 32).eval()
        ref_pt = pool_dir / "models" / "ref_tiny.pt"
        torch.jit.script(net).save(str(ref_pt))

        pool = FrozenBenchmarkPool(
            pool_path=pool_dir / "benchmark_pool.json",
            rungs=[
                BenchmarkRung("bot:random", "bot", 0.0, bot_type="random"),
                BenchmarkRung("bot:expand", "bot", 175.0, bot_type="expand"),
                BenchmarkRung("ref:tiny", "minizero", 500.0, model_path="models/ref_tiny.pt", cfg_path="models/ref_tiny.cfg", simulations=4),
            ],
            eval_seed_base=850000,
        )
        pool.save()

        # --- Case 1: Frozen benchmark ONLY (default when benchmark_pool_path is provided) ---
        run1 = td_path / "run_bench_only"
        (run1 / "model").mkdir(parents=True)
        (run1 / "sgf").mkdir()
        run1_cfg = run1 / "run1.cfg"
        run1_cfg.write_text(ref_cfg.read_text())
        torch.jit.script(net).save(str(run1 / "model" / "weight_iter_0.pt"))

        d1 = MiniZeroEloDaemon(
            run_dir=run1,
            cfg_path=run1_cfg,
            simulations=4,
            gpu_id=-1,
            games_per_opponent=2,
            opponents_per_eval=3,
            min_step_gap=10,
            eval_random_games=2,
            benchmark_pool_path=pool.pool_path,
            # enable_self_play_elo omitted -> defaults to False!
        )
        try:
            assert d1.enable_self_play_elo is False
            assert d1.ladder is None
            res1 = d1.step_once()
            assert res1 is not None and math.isfinite(res1["elo"])
            assert "self_elo" not in res1
            assert (run1 / "elo_ladder" / "elo_ckpt_best.pt").is_file()
            assert (run1 / "elo_ladder" / "benchmark_history.txt").is_file()
            assert not (run1 / "elo_ladder" / "rungs").exists()
        finally:
            d1.close()

        acc1 = EventAccumulator(str(run1 / "log" / "elo_evaluator"))
        acc1.Reload()
        tags1 = set(acc1.Tags().get("scalars", []))
        assert "elo_iter/rating" in tags1
        assert "elo_iter/best_rating" in tags1
        assert "elo_iter/self_rating" not in tags1

        # --- Case 2: BOTH frozen benchmark AND self-play Elo enabled ---
        run2 = td_path / "run_dual"
        (run2 / "model").mkdir(parents=True)
        (run2 / "sgf").mkdir()
        run2_cfg = run2 / "run2.cfg"
        run2_cfg.write_text(ref_cfg.read_text())
        torch.jit.script(net).save(str(run2 / "model" / "weight_iter_0.pt"))

        d2 = MiniZeroEloDaemon(
            run_dir=run2,
            cfg_path=run2_cfg,
            simulations=4,
            gpu_id=-1,
            anchor_bots=("random", "expand"),
            games_per_opponent=2,
            opponents_per_eval=2,
            min_step_gap=10,
            eval_random_games=2,
            benchmark_pool_path=pool.pool_path,
            enable_self_play_elo=True,
        )
        try:
            assert d2.enable_self_play_elo is True
            assert d2.ladder is not None
            res2 = d2.step_once()
            assert res2 is not None and math.isfinite(res2["elo"]) and math.isfinite(res2["self_elo"])
            assert res2["promoted"] == 1.0
        finally:
            d2.close()

        acc2 = EventAccumulator(str(run2 / "log" / "elo_evaluator"))
        acc2.Reload()
        tags2 = set(acc2.Tags().get("scalars", []))
        assert "elo_iter/rating" in tags2
        assert "elo_iter/self_rating" in tags2
        assert "elo_step/self_rating" in tags2
