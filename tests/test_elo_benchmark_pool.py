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
        assert env_signature_slug(sig_nr) == "6p_8x8_noredir_t100_sim"
        assert env_signature_slug(sig_r) == "6p_8x8_redir_t100_sim"
        assert env_signature_slug(sig_12) == "12p_12x12_noredir_t200_sim"

        cfg_alt = td_path / "noredir_alt.cfg"
        cfg_alt.write_text(base_txt + "env_galcon_simultaneous_moves=false\n")
        assert env_signature_slug(env_signature_from_cfg(cfg_alt)) == "6p_8x8_noredir_t100"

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
        assert loaded.env_slug == "6p_8x8_noredir_t100_sim"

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


def test_canonical_arena_ladder_resolution_readonly_and_validation():
    """Verify canonical galcon-bot-arena 6p ladders auto-resolve, stay read-only, and enforce ruleset parity."""
    import pytest
    from tools.benchmark_pool import default_canonical_6p_ladder_path, sync_arena_bots

    cfg_noredir = MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"
    canon_path = default_pool_path_for_cfg(cfg_noredir)
    assert canon_path.name == "g2_200x200_6p_sym_ns0-10_np15-100_t100_noredir.json"
    assert canon_path.is_file()

    # No-cfg fallback must also point to the canonical 6p arena ladder (not stale local pool).
    assert default_canonical_6p_ladder_path() == canon_path
    assert resolve_benchmark_pool_arg("auto", cfg_path=None) == canon_path

    pool = FrozenBenchmarkPool.load(canon_path)
    assert pool.is_canonical_arena_ladder is True
    assert pool.get("bot:random").elo == 0.0
    assert "bot:hivemind" in pool.rung_map
    pool.validate_compatible(cfg_noredir)

    # Read-only protections: MiniZero must never overwrite or re-calibrate canonical arena ladders.
    with pytest.raises(RuntimeError, match="Refusing to overwrite canonical"):
        pool.save()
    with pytest.raises(RuntimeError, match="canonical galcon-bot-arena ladder"):
        sync_arena_bots(canon_path, cfg_noredir)

    # Redirect cfg (promoted 64ch baseline) must reject the noredir ladder and auto-resolve to the canonical redir ladder.
    cfg_redir = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    with pytest.raises(ValueError, match="allow_redirect"):
        pool.validate_compatible(cfg_redir)
    redir_path = default_pool_path_for_cfg(cfg_redir)
    assert redir_path.name == "g2_200x200_6p_sym_ns0-10_np15-100_t100_redir.json"
    assert redir_path.is_file()
    FrozenBenchmarkPool.load(redir_path).validate_compatible(cfg_redir)


def test_arena_sim_spec_and_redir_order_translation():
    """Verify ArenaSimSpec parses cfg rulesets and _bot_pick_action translates RedirOrder (1 action/tick)."""
    import numpy as np
    from galcon_bot_arena.sim.sim import RedirOrder, SendOrder
    from tools.eval_galcon_bots import ArenaSimSpec, _bot_pick_action, _build_arena_sim

    with tempfile.TemporaryDirectory(prefix="mz_sim_spec_") as td:
        cfg_path = Path(td) / "custom.cfg"
        cfg_path.write_text(
            "env_board_size=8\n"
            "env_galcon_grid_square_size=25.0\n"
            "env_galcon_grid_max_x=100.0\n"
            "env_galcon_grid_max_y=100.0\n"
            "env_galcon_fleet_speed=40.0\n"
            "env_galcon_tick_seconds=0.25\n"
            "env_galcon_max_episode_steps=150\n"
            "env_galcon_enable_fleet_redirection=true\n"
            "env_galcon_physics_substeps=5\n"
        )
        spec = ArenaSimSpec.from_cfg(cfg_path)
        assert spec.allow_redirect is True
        assert spec.max_ticks == 150
        assert spec.grid_w == 8 and spec.grid_h == 8

    class _FakeEnv:
        def get_planets(self):
            return [
                {"id": 1, "owner": 1, "ships": 50.0, "x": -87.5, "y": -87.5, "production": 100.0, "radius": 24.0},
                {"id": 2, "owner": 2, "ships": 50.0, "x": 87.5, "y": 87.5, "production": 100.0, "radius": 24.0},
            ]

        def get_fleets(self):
            return [
                {
                    "id": 10, "owner": 1, "ships": 30.0, "x": -12.5, "y": -12.5,
                    "source": 1, "target_id": 2, "radius": 6.0, "num_units": 4,
                }
            ]

        def step_count(self):
            return 6

        def legal_actions(self):
            # cell(0) = (-87.5,-87.5), cell(27) = (-12.5,-12.5) [gx=3,gy=3], cell(63) = (87.5,87.5)
            send_act = 1 + 0 * 64 + 63
            redir_act = 1 + 4096 + 27 * 64 + 63
            return [0, send_act, redir_act]

    class _RedirFirstBot:
        def act(self, sim, player):
            # GalconEnv::act() advances 1 full tick per ply, so sim.tick == env.step_count()
            assert sim.tick == 6
            assert sim.max_ticks == 150
            # Emits multiple orders; MiniZero picks the highest-ship legal order (30-ship redir > 25-ship send)
            return [RedirOrder(fleet_id=10, dst_id=2), SendOrder(src_id=1, dst_id=2, percent=50)]

    env = _FakeEnv()
    rng = np.random.RandomState(0)

    # With redirect enabled: RedirOrder (30 ships) beats SendOrder (25 ships) -> 1 + 4096 + 27*64 + 63
    sim_redir = _build_arena_sim(env, sim_spec=spec)
    assert sim_redir.allow_redirect is True and sim_redir.max_ticks == 150
    act_redir = _bot_pick_action(_RedirFirstBot(), "dummy", env, 1, rng, sim_spec=spec)
    assert act_redir == 1 + 4096 + 27 * 64 + 63

    # With redirect disabled: RedirOrder is skipped, falling through to SendOrder (1 + 0*64 + 63)
    spec_noredir = ArenaSimSpec(max_ticks=150, allow_redirect=False)
    act_send = _bot_pick_action(_RedirFirstBot(), "dummy", env, 1, rng, sim_spec=spec_noredir)
    assert act_send == 1 + 0 * 64 + 63


def test_bot_pick_action_prefers_largest_ship_order_in_entity_and_grid_modes():
    """Verify multi-select bots (e.g. wafflenn) don't get stuck sending 1 ship from depleted id=0."""
    import numpy as np
    from galcon_bot_arena.sim.sim import SendOrder
    from tools.eval_galcon_bots import ArenaSimSpec, _bot_pick_action

    class _MultiSelectEnv:
        def get_planets(self):
            return [
                {"id": 0, "owner": 1, "ships": 1.6, "x": -87.5, "y": -87.5, "production": 100.0, "radius": 24.0},
                {"id": 1, "owner": 1, "ships": 85.0, "x": -12.5, "y": -12.5, "production": 90.0, "radius": 22.0},
                {"id": 2, "owner": 0, "ships": 25.0, "x": 87.5, "y": 87.5, "production": 80.0, "radius": 20.0},
            ]

        def get_fleets(self):
            return []

        def step_count(self):
            return 14

        def episode_half_x(self):
            return 100.0

        def episode_half_y(self):
            return 100.0

        def episode_max_steps(self):
            return 240

        def legal_actions(self):
            # Allow all 70% sends (pct_idx=13 for num_send_pcts=20) from both planets in entity & grid modes
            ent_pair = 64 * 64
            ent_small = 1 + 13 * ent_pair + 0 * 64 + 2
            ent_large = 1 + 13 * ent_pair + 1 * 64 + 2
            grid_pair = 64 * 64
            grid_small = 1 + 13 * grid_pair + 0 * 64 + 63
            grid_large = 1 + 13 * grid_pair + 27 * 64 + 63
            return [0, ent_small, ent_large, grid_small, grid_large]

    class _WaffleLikeMultiBot:
        def act(self, sim, player):
            assert sim.tick == 14
            assert sim.max_ticks == 240
            # Ascending planet ID order: depleted home (1.6 ships) comes before 85-ship staging planet
            return [
                SendOrder(src_id=0, dst_id=2, percent=70),
                SendOrder(src_id=1, dst_id=2, percent=70),
            ]

    env = _MultiSelectEnv()
    rng = np.random.RandomState(0)

    spec_ent = ArenaSimSpec(obs_mode="entity", max_planets=64, num_send_pcts=20, allow_redirect=True)
    act_ent = _bot_pick_action(_WaffleLikeMultiBot(), "wafflenn", env, 1, rng, sim_spec=spec_ent)
    assert act_ent == 1 + 13 * (64 * 64) + 1 * 64 + 2

    spec_grid = ArenaSimSpec(obs_mode="grid", grid_w=8, grid_h=8, num_send_pcts=20, allow_redirect=True)
    act_grid = _bot_pick_action(_WaffleLikeMultiBot(), "wafflenn", env, 1, rng, sim_spec=spec_grid)
    assert act_grid == 1 + 13 * (64 * 64) + 27 * 64 + 63


def test_self_play_mode_locks_canonical_arena_bot_elos():
    """Verify self-play Elo mode pins arena bot ratings to galcon-bot-arena without drift."""
    from galcon_bot_arena.ladders import load_canonical_ladder

    cfg_64ch = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    canon_path = default_pool_path_for_cfg(cfg_64ch)
    canon = load_canonical_ladder(canon_path)
    expected_fixed = canon.fixed_elos(kinds=["bot"])

    with tempfile.TemporaryDirectory(prefix="mz_lock_bots_") as td:
        run_dir = Path(td) / "run"
        (run_dir / "model").mkdir(parents=True)
        (run_dir / "sgf").mkdir()
        run_cfg = run_dir / "run.cfg"
        run_cfg.write_text(cfg_64ch.read_text())

        daemon = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=canon_path,
            enable_self_play_elo=True,
        )
        try:
            assert daemon.ladder is not None
            # Every canonical bot's Elo must match galcon-bot-arena exactly
            for pid, exp_elo in expected_fixed.items():
                assert abs(daemon.ladder.estimates[pid].elo - exp_elo) < 1e-6

            # Recording a match involving a bot must NOT shift its canonical Elo
            daemon.ladder.record_match("cand:test", "bot:hivemind", wins_a=10, draws=0, losses_a=0)
            daemon.ladder.fit_ratings()
            assert abs(daemon.ladder.estimates["bot:hivemind"].elo - expected_fixed["bot:hivemind"]) < 1e-6
            assert abs(daemon.ladder.estimates["bot:random"].elo - 0.0) < 1e-6
        finally:
            daemon.close()


def test_allocate_fisher_pairs_concentrates_on_close_rungs():
    """Verify Fisher-weighted allocation focuses games on close rungs while honoring floor & exact budget."""
    from tools.benchmark_pool import allocate_fisher_pairs

    rungs = [
        BenchmarkRung(rung_id="bot:waffleopt", kind="bot", elo=1374.4, bot_type="waffleopt"),
        BenchmarkRung(rung_id="bot:hivemind", kind="bot", elo=1487.1, bot_type="hivemind"),
        BenchmarkRung(rung_id="bot:wafflenn", kind="bot", elo=1788.5, bot_type="wafflenn"),
        BenchmarkRung(rung_id="bot:wafflenn_im5", kind="bot", elo=2009.7, bot_type="wafflenn_im5"),
    ]

    # Case 1: target_elo=1925 with 96 games (48 pairs), floor 4 games (2 pairs)
    alloc = allocate_fisher_pairs(rungs, target_elo=1925.0, total_pairs=48, min_pairs=2)
    assert sum(alloc.values()) == 48
    assert all(v >= 2 for v in alloc.values())
    assert alloc["bot:waffleopt"] == 2  # distant -550 Elo rung clamped to floor (4 games)
    assert alloc["bot:wafflenn_im5"] > alloc["bot:wafflenn"] > alloc["bot:hivemind"]
    assert (alloc["bot:wafflenn"] + alloc["bot:wafflenn_im5"]) >= 40  # >= 80 of 96 games on top 2 close rungs

    # Case 2: target_elo=1800 right on top of wafflenn -> wafflenn gets the largest share
    alloc_mid = allocate_fisher_pairs(rungs, target_elo=1800.0, total_pairs=48, min_pairs=2)
    assert sum(alloc_mid.values()) == 48
    assert alloc_mid["bot:wafflenn"] > alloc_mid["bot:wafflenn_im5"] > alloc_mid["bot:hivemind"] >= alloc_mid["bot:waffleopt"]

    # Case 3: initial eval (target_elo=None) -> uniform fallback
    alloc_init = allocate_fisher_pairs(rungs, target_elo=None, total_pairs=48, min_pairs=2)
    assert alloc_init == {r.rung_id: 12 for r in rungs}

    # Case 4: tiny unit-test budget (4 pairs across 4 rungs -> 1 pair each)
    alloc_tiny = allocate_fisher_pairs(rungs, target_elo=1925.0, total_pairs=4, min_pairs=2)
    assert alloc_tiny == {r.rung_id: 1 for r in rungs}


def test_estimate_elo_seeds_initial_bracket_and_skips_step0():
    """Verify --estimate-elo seeds the initial benchmark target without polluting state, preserves resume last_elo, and skips step 0 when newer checkpoints exist."""
    import json
    from tools.benchmark_pool import default_pool_path_for_cfg
    from tools.elo_ladder_galcon import MiniZeroEloDaemon

    cfg_64ch = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    canon_path = default_pool_path_for_cfg(cfg_64ch)
    assert canon_path is not None and canon_path.is_file()

    with tempfile.TemporaryDirectory() as td:
        run_dir = Path(td) / "boot_run"
        model_dir = run_dir / "model"
        model_dir.mkdir(parents=True)
        (run_dir / "sgf").mkdir()
        run_cfg = run_dir / "run.cfg"
        run_cfg.write_text(cfg_64ch.read_text())
        (model_dir / "weight_iter_0.pt").write_bytes(b"stub0")
        (model_dir / "weight_iter_6000.pt").write_bytes(b"stub6000")

        # 1. With estimate_elo=2200: target uses 2200, state.json keeps last_elo=None, step_once skips step 0 -> picks 6000
        daemon = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=canon_path,
            enable_self_play_elo=False,
            estimate_elo=2200.0,
        )
        try:
            assert daemon.benchmark_last_elo is None
            assert daemon._benchmark_target_elo() == 2200.0
            saved = json.loads(daemon.state_path.read_text())
            assert saved["benchmark"]["last_elo"] is None

            evaluated = []
            daemon.evaluate_checkpoint = lambda step, path, envsteps: evaluated.append((step, path.name)) or {"elo": 2150.0}
            daemon.step_once()
            assert evaluated == [(6000, "weight_iter_6000.pt")]
        finally:
            daemon.close()

        # 2. Without estimate_elo: step_once still evaluates step 0 first (unchanged default behavior)
        run_dir2 = Path(td) / "fresh_run"
        (run_dir2 / "model").mkdir(parents=True)
        (run_dir2 / "sgf").mkdir()
        run_cfg2 = run_dir2 / "run.cfg"
        run_cfg2.write_text(cfg_64ch.read_text())
        (run_dir2 / "model" / "weight_iter_0.pt").write_bytes(b"stub0")
        (run_dir2 / "model" / "weight_iter_6000.pt").write_bytes(b"stub6000")

        daemon2 = MiniZeroEloDaemon(
            run_dir=run_dir2,
            cfg_path=run_cfg2,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=canon_path,
            enable_self_play_elo=False,
            estimate_elo=None,
        )
        try:
            assert daemon2._benchmark_target_elo() is None
            evaluated2 = []
            daemon2.evaluate_checkpoint = lambda step, path, envsteps: evaluated2.append((step, path.name)) or {"elo": 10.0}
            daemon2.step_once()
            assert evaluated2 == [(0, "weight_iter_0.pt")]
        finally:
            daemon2.close()

        # 3. Resume preserves measured benchmark.last_elo over estimate_elo
        state = json.loads((run_dir / "elo_ladder" / "state.json").read_text())
        state["last_eval_step"] = 6000
        state["benchmark"]["last_elo"] = 1950.5
        (run_dir / "elo_ladder" / "state.json").write_text(json.dumps(state))

        daemon3 = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=canon_path,
            enable_self_play_elo=False,
            estimate_elo=2200.0,
        )
        try:
            assert daemon3.benchmark_last_elo == 1950.5
            assert daemon3._benchmark_target_elo() == 1950.5
        finally:
            daemon3.close()


def test_elo_daemon_copies_static_benchmark_snapshot_immune_to_upstream_edits():
    """Verify MiniZeroEloDaemon copies a static snapshot into <run_dir>/elo_ladder/ and ignores upstream mutations."""
    import json

    cfg_64ch = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    canon_path = default_pool_path_for_cfg(cfg_64ch)

    with tempfile.TemporaryDirectory(prefix="mz_static_snap_") as td:
        tmp = Path(td)
        # Copy the canonical ladder to a mutable temp path to simulate an upstream ladder edit
        mutable_pool = tmp / "mutable_ladder.json"
        mutable_pool.write_text(canon_path.read_text(encoding="utf-8"), encoding="utf-8")

        run_dir = tmp / "run"
        (run_dir / "model").mkdir(parents=True)
        (run_dir / "sgf").mkdir()
        run_cfg = run_dir / "run.cfg"
        run_cfg.write_text(cfg_64ch.read_text())

        # 1. First launch snapshots the benchmark pool inside <run_dir>/elo_ladder/
        daemon1 = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=mutable_pool,
            enable_self_play_elo=False,
        )
        try:
            snap_path = run_dir / "elo_ladder" / "benchmark_pool_snapshot.json"
            assert snap_path.is_file()
            assert daemon1.benchmark_pool is not None
            assert daemon1.benchmark_pool.pool_path == snap_path.resolve()
            orig_elos = {r.rung_id: r.elo for r in daemon1.benchmark_pool.rungs}
        finally:
            daemon1.close()

        # 2. Mutate the upstream ladder (shift bot:wafflenn by +50 Elo)
        raw = json.loads(mutable_pool.read_text(encoding="utf-8"))
        raw["ladder"]["estimates"]["bot:wafflenn"]["elo"] = float(raw["ladder"]["estimates"]["bot:wafflenn"]["elo"]) + 50.0
        mutable_pool.write_text(json.dumps(raw), encoding="utf-8")

        # 3. Resume without refresh: MUST still load the static snapshot (0.0 drift!)
        daemon2 = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=mutable_pool,
            enable_self_play_elo=False,
        )
        try:
            assert daemon2.benchmark_pool is not None
            resumed_elos = {r.rung_id: r.elo for r in daemon2.benchmark_pool.rungs}
            assert resumed_elos == orig_elos
        finally:
            daemon2.close()

        # 4. Explicit refresh_benchmark_snapshot=True updates the snapshot from upstream
        daemon3 = MiniZeroEloDaemon(
            run_dir=run_dir,
            cfg_path=run_cfg,
            simulations=4,
            gpu_id=-1,
            benchmark_pool_path=mutable_pool,
            enable_self_play_elo=False,
            refresh_benchmark_snapshot=True,
        )
        try:
            assert daemon3.benchmark_pool is not None
            refreshed_elos = {r.rung_id: r.elo for r in daemon3.benchmark_pool.rungs}
            assert abs(refreshed_elos["bot:wafflenn"] - (orig_elos["bot:wafflenn"] + 50.0)) < 0.05
        finally:
            daemon3.close()


def test_family_stratified_select_opponents_and_fisher_balancing():
    """Verify select_opponents guarantees >=1 rung per in-window family and Fisher balances across families & anchor SE."""
    from tools.benchmark_pool import allocate_fisher_pairs, rung_family

    rungs = [
        BenchmarkRung(rung_id="bot:random", kind="bot", elo=0.0, elo_std=0.0, bot_type="random"),
        BenchmarkRung(rung_id="bot:wafflenn", kind="bot", elo=1785.0, elo_std=53.0, bot_type="wafflenn"),
        BenchmarkRung(rung_id="bot:wafflenn_im5", kind="bot", elo=2008.0, elo_std=60.0, bot_type="wafflenn_im5"),
        BenchmarkRung(rung_id="bot:wafflenn_im7", kind="bot", elo=2023.0, elo_std=21.0, bot_type="wafflenn_im7"),
        BenchmarkRung(rung_id="bot:wafflenn_av1_s5", kind="bot", elo=2125.0, elo_std=24.0, bot_type="wafflenn_av1_s5"),
        BenchmarkRung(rung_id="bot:gen8_5_search", kind="bot", elo=1977.0, elo_std=27.0, bot_type="gen8_5_search"),
        BenchmarkRung(rung_id="bot:gen8_6_mcts", kind="bot", elo=2198.0, elo_std=25.0, bot_type="gen8_6_mcts"),
        BenchmarkRung(rung_id="gz_0.7.4_pure", kind="minizero", elo=2214.0, elo_std=30.0, simulations=1),
        BenchmarkRung(rung_id="gz_0.7.4_mcts50", kind="minizero", elo=2386.0, elo_std=35.0, simulations=50),
    ]
    pool = FrozenBenchmarkPool(Path("/tmp/fake_family_pool.json"), rungs)

    # At target_elo=2050 with k=4: must include WaffleNN, AClaybrook, AND GalconZero (not 3 WaffleNNs!)
    picked = pool.select_opponents(2050.0, k=4)
    fams = {rung_family(r) for r in picked}
    assert fams == {"wafflenn", "aclaybrook", "galconzero"}
    # Still allows 2 WaffleNN rungs (im7 + av1_s5) for style diversity while covering all 3 families
    waffle_picked = [r.rung_id for r in picked if rung_family(r) == "wafflenn"]
    assert len(waffle_picked) == 2

    # Family-balanced Fisher: 3 WaffleNNs + 1 Austin + 1 GZ all at identical Elo 2100 -> ~1/3 per family!
    equal_rungs = [
        BenchmarkRung(rung_id="bot:wafflenn_im5", kind="bot", elo=2100.0, elo_std=20.0, bot_type="wafflenn_im5"),
        BenchmarkRung(rung_id="bot:wafflenn_im7", kind="bot", elo=2100.0, elo_std=20.0, bot_type="wafflenn_im7"),
        BenchmarkRung(rung_id="bot:wafflenn_av1_s5", kind="bot", elo=2100.0, elo_std=20.0, bot_type="wafflenn_av1_s5"),
        BenchmarkRung(rung_id="bot:gen8_6_mcts", kind="bot", elo=2100.0, elo_std=20.0, bot_type="gen8_6_mcts"),
        BenchmarkRung(rung_id="gz_0.7.4_pure", kind="minizero", elo=2100.0, elo_std=20.0, simulations=1),
    ]
    alloc = allocate_fisher_pairs(equal_rungs, target_elo=2100.0, total_pairs=60, min_pairs=2)
    assert sum(alloc.values()) == 60
    waffle_pairs = alloc["bot:wafflenn_im5"] + alloc["bot:wafflenn_im7"] + alloc["bot:wafflenn_av1_s5"]
    assert waffle_pairs == 20
    assert alloc["bot:gen8_6_mcts"] == 20
    assert alloc["gz_0.7.4_pure"] == 20

    # Anchor-SE attenuation: tighter anchor (±20) gets strictly more pairs than noisy anchor (±120) at same Elo
    se_rungs = [
        BenchmarkRung(rung_id="bot:wafflenn_im7", kind="bot", elo=2020.0, elo_std=20.0, bot_type="wafflenn_im7"),
        BenchmarkRung(rung_id="bot:gen8_5_search", kind="bot", elo=2020.0, elo_std=120.0, bot_type="gen8_5_search"),
    ]
    se_alloc = allocate_fisher_pairs(se_rungs, target_elo=2020.0, total_pairs=40, min_pairs=2)
    assert se_alloc["bot:wafflenn_im7"] > se_alloc["bot:gen8_5_search"]


def test_acquire_run_dir_lock_prevents_concurrent_evaluators(tmp_path):
    """Single-instance flock prevents two elo_ladder_galcon.py processes from overlapping on one run_dir."""
    from tools.elo_ladder_galcon import acquire_run_dir_lock

    run_dir = tmp_path / "run_lock_test"
    run_dir.mkdir()

    fh1 = acquire_run_dir_lock(run_dir)
    assert fh1 is not None
    try:
        # Second acquisition on the same run_dir must fail immediately (non-blocking)
        fh2 = acquire_run_dir_lock(run_dir)
        assert fh2 is None
    finally:
        fh1.close()

    # Once released, acquiring again must succeed
    fh3 = acquire_run_dir_lock(run_dir)
    assert fh3 is not None
    fh3.close()





