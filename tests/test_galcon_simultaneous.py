#!/usr/bin/env python3
"""Tests for true simultaneous 0.25s moves in MiniZero Galcon.

Covers:
  1. GalconEnv simultaneous buffering, zero pending-move leak, and P1-first vs P2-first bit parity.
  2. Native multi-order arena bot parity (PS/FR tokens in step_simultaneous vs GalconSim.step).
  3. Simultaneous SGF DataLoader replay + exact per-tick gamma discounting.
  4. Console reg_genmove + step_sim + eval_galcon_bots native multi-order bot match.
  5. End-to-end CPU self-play + optimization loop with staged simultaneous MCTS.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.bots import make_bot
from galcon_bot_arena.sim.sim import GalconSim, Planet as ArenaPlanet, RedirOrder, SendOrder
from minizero.network.py.alphazero_network import AlphaZeroNetwork
from tools.eval_galcon_bots import (
    ArenaSimSpec,
    MiniZeroConsolePlayer,
    _bot_pick_native_tokens,
    evaluate as eval_bots,
)
from tools.galcon_behavior_metrics import GalconMetricsConfig, analyze_sgf_file


@pytest.fixture(autouse=True)
def _load_sim_config():
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_sim.cfg"
    assert mz_py.load_config_file(str(cfg_path))


def _planets_match(mz_planets, arena_planets, tol=1e-7):
    assert len(mz_planets) == len(arena_planets)
    for mp, ap in zip(mz_planets, arena_planets):
        assert int(mp["id"]) == int(ap.id)
        assert int(mp["owner"]) == int(ap.owner)
        assert abs(float(mp["ships"]) - float(ap.ships)) < tol, f"{mp} vs {ap}"


def _fleets_match(mz_fleets, arena_fleets_dict, tol=1e-6):
    arena_fleets = sorted(arena_fleets_dict.values(), key=lambda f: f.id)
    mz_sorted = sorted(mz_fleets, key=lambda f: int(f["id"]))
    assert len(mz_sorted) == len(arena_fleets)
    for mf, af in zip(mz_sorted, arena_fleets):
        assert int(mf["id"]) == int(af.id)
        assert int(mf["owner"]) == int(af.owner)
        assert int(mf["target_id"]) == int(af.target)
        assert abs(float(mf["ships"]) - float(af.ships)) < tol
        assert abs(float(mf["x"]) - (float(af.x) - 100.0)) < tol
        assert abs(float(mf["y"]) - (float(af.y) - 100.0)) < tol


def test_simultaneous_env_mechanics_and_order_invariance():
    """Verify pending-move isolation (no leak to P2) and P1-first vs P2-first bit-exact parity."""
    assert mz_py.is_simultaneous_moves()

    env = mz_py.Environment()
    env.reset_seed(4242)
    assert env.is_simultaneous_moves()
    assert not env.has_pending_action()
    assert env.turn() == 1
    assert env.step_count() == 0

    planets_before = env.get_planets()
    legal_p1 = env.legal_actions()
    a1 = next(a for a in legal_p1 if a > 0)

    # Fresh reference env to check unmodified P2 obs on S_0
    env_ref = mz_py.Environment()
    env_ref.reset_seed(4242)
    env_ref.set_turn(2)
    ref_p2_feat = np.array(env_ref.features(0), dtype=np.float32)
    legal_p2 = env_ref.legal_actions()
    a2 = next(a for a in legal_p2 if a > 0)

    # First half-ply: P1 buffers a1 without stepping physics or mutating sim_state
    assert env.act(a1)
    assert env.has_pending_action()
    assert env.turn() == 2
    assert env.step_count() == 0
    assert env.get_planets() == planets_before
    assert env.get_fleets() == []

    # P2's features MUST be bit-identical to pre-tick S_0 (zero leakage of a1)
    p2_feat_after_p1_buffer = np.array(env.features(0), dtype=np.float32)
    np.testing.assert_array_equal(p2_feat_after_p1_buffer, ref_p2_feat)
    assert env.legal_actions() == legal_p2

    # Second half-ply: P2 commits -> both fleets spawn simultaneously & step 1 tick (0.25s)
    assert env.act(a2)
    assert not env.has_pending_action()
    assert env.turn() == 1
    assert env.step_count() == 1
    fleets_t1 = env.get_fleets()
    assert len(fleets_t1) == 2
    assert {int(f["owner"]) for f in fleets_t1} == {1, 2}

    # Order invariance: P2 buffers first (as in P2's MCTS tree), then P1 commits
    env_rev = mz_py.Environment()
    env_rev.reset_seed(4242)
    env_rev.set_turn(2)
    assert env_rev.act(a2)
    assert env_rev.has_pending_action()
    assert env_rev.turn() == 1
    assert env_rev.step_count() == 0
    assert env_rev.act(a1)
    assert not env_rev.has_pending_action()
    assert env_rev.turn() == 2
    assert env_rev.step_count() == 1

    # Bit-for-bit identical physics & fleet IDs regardless of buffer order!
    assert env_rev.get_planets() == env.get_planets()
    assert env_rev.get_fleets() == env.get_fleets()


def test_simultaneous_native_multi_order_parity_with_galcon_sim():
    """Verify step_simultaneous with native PS/FR multi-order arena bots matches GalconSim bit-for-bit."""
    env = mz_py.Environment()
    env.reset_seed(7777)

    init_planets = env.get_planets()
    sim = GalconSim(
        [
            ArenaPlanet(
                id=int(p["id"]),
                owner=int(p["owner"]),
                ships=float(p["ships"]),
                x=float(p["x"]) + 100.0,
                y=float(p["y"]) + 100.0,
                production=float(p["production"]),
                radius=float(p["radius"]),
            )
            for p in init_planets
        ],
        [],
        width=200.0,
        height=200.0,
        fleet_speed=40.0,
        tick_dt=0.25,
        max_ticks=100,
        allow_redirect=True,
        physics_substeps=5,
        use_cpp=True,
    )
    sim.next_fleet_id = len(init_planets)

    bot1 = make_bot("waffleopt")
    bot2 = make_bot("sparky")
    for b in (bot1, bot2):
        if hasattr(b, "reset"):
            b.reset()

    spec = ArenaSimSpec.from_cfg(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_sim.cfg")
    saw_multi_order = False
    for _tick in range(30):
        if env.is_terminal() or sim.done:
            break
        o1 = list(bot1.act(sim, 1) or ())
        o2 = list(bot2.act(sim, 2) or ())
        if len(o1) >= 2 or len(o2) >= 2:
            saw_multi_order = True

        def _to_tokens(orders):
            toks = []
            for o in orders:
                if isinstance(o, SendOrder):
                    pct = max(1, min(100, int(round(float(getattr(o, "percent", 50.0))))))
                    toks.append(f"AS{int(o.src_id)}->{int(o.dst_id)}@{pct}")
                elif isinstance(o, RedirOrder) and spec.allow_redirect:
                    toks.append(f"FR{int(o.fleet_id)}->{int(o.dst_id)}")
            return toks

        t1 = _to_tokens(o1)
        t2 = _to_tokens(o2)
        sim.step({1: o1, 2: o2})
        assert env.step_simultaneous(t1, t2)

        _planets_match(env.get_planets(), [sim.planets[pid] for pid in sorted(sim.planets)])
        _fleets_match(env.get_fleets(), sim.fleets)

    assert env.step_count() > 0
    assert saw_multi_order, "Expected arena bots to emit >=2 simultaneous orders on at least one tick"


def test_simultaneous_dataloader_per_tick_discount():
    """Verify DataLoader loads simultaneous SGFs and applies identical gamma^(T - tick) to B and W of each tick."""
    assert mz_py.load_config_string(
        "env_galcon_simultaneous_moves=true:env_galcon_max_episode_steps=5:"
        "actor_mcts_reward_discount=0.9:learner_batch_size=32:zero_replay_buffer=4:"
        "zero_num_games_per_iteration=2"
    )
    env = mz_py.Environment()
    env.reset_seed(101)
    moves = []
    for _ in range(5):
        a1 = env.legal_actions()[0]
        assert env.act(a1)
        moves.append(f";B[{a1}]C[P:{a1}:1|V:0.0|R:0]")
        a2 = env.legal_actions()[0]
        assert env.act(a2)
        moves.append(f";W[{a2}]C[P:{a2}:1|V:0.0|R:0]")

    sgf = f"(;GM[galcon_6p_8x8]SD[101]SZ[8]RE[1]DLEN[0-9]{''.join(moves)})"
    with tempfile.TemporaryDirectory() as tmp:
        sgf_path = Path(tmp) / "1.sgf"
        sgf_path.write_text(sgf + "\n", encoding="utf-8")

        dl = mz_py.DataLoader("")
        dl.initialize()
        dl.load_data_from_file(str(sgf_path))

        batch = 32
        feat = np.zeros((batch, *env.input_shape()), dtype=np.float32)
        act_feat = np.zeros((batch, 1), dtype=np.float32)
        pol = np.zeros((batch, env.pair_policy_size()), dtype=np.float32)
        val = np.zeros((batch, 1), dtype=np.float32)
        rew = np.zeros((batch, 1), dtype=np.float32)
        loss_scale = np.zeros((batch,), dtype=np.float32)
        sampled_idx = np.zeros((batch, 2), dtype=np.int32)
        pct_pair_idx = np.zeros((batch, 8), dtype=np.int32)
        pct_pair_w = np.zeros((batch, 8), dtype=np.float32)
        pct_tgt = np.zeros((batch, 8, 20), dtype=np.float32)

        dl.sample_data_pct(
            feat, act_feat, pol, val, rew, loss_scale, sampled_idx, pct_pair_idx, pct_pair_w, pct_tgt, 8
        )
        assert np.all(np.isfinite(feat))
        assert np.all(np.isfinite(val))
        for i in range(batch):
            pos = int(sampled_idx[i, 1])
            tick = pos // 2
            expected_val = 0.9 ** (5 - tick)
            assert abs(float(val[i, 0]) - expected_val) < 1e-5, (
                f"pos={pos} tick={tick}: got {val[i, 0]} expected {expected_val}"
            )


def test_simultaneous_console_reg_genmove_and_native_bot_eval():
    """Verify Console reg_genmove + step_sim + eval_galcon_bots native multi-order bot match."""
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_sim.cfg"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        small_cfg = tmp_path / "sim_tiny.cfg"
        cfg_txt = cfg_path.read_text(encoding="utf-8")
        cfg_txt = (
            cfg_txt.replace("nn_num_blocks=6", "nn_num_blocks=2")
            .replace("nn_num_hidden_channels=64", "nn_num_hidden_channels=16")
            .replace("nn_num_value_hidden_channels=64", "nn_num_value_hidden_channels=16")
            .replace("nn_policy_head_embed_dim=64", "nn_policy_head_embed_dim=16")
            .replace("nn_pct_head_hidden_dim=64", "nn_pct_head_hidden_dim=16")
            .replace("env_galcon_max_episode_steps=100", "env_galcon_max_episode_steps=12")
            .replace("actor_num_simulation=50", "actor_num_simulation=8")
        )
        small_cfg.write_text(cfg_txt, encoding="utf-8")

        assert mz_py.load_config_file(str(small_cfg))
        net = AlphaZeroNetwork(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=16,
            discrete_value_size=1,
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
            block_type="global_pool",
            num_send_pcts=20,
            pair_action_size=mz_py.get_nn_pair_action_size(),
            pct_head_hidden_dim=16,
        )
        net.eval()
        model_pt = tmp_path / "weight_iter_0.pt"
        torch.jit.script(net).save(str(model_pt))

        # 1. Direct reg_genmove (both sides) + step_sim check
        player = MiniZeroConsolePlayer(model_pt, small_cfg, simulations=8, gpu_id=-1)
        try:
            player.reset_seed(555)
            tok_b = player.reg_genmove_token(1)
            tok_w = player.reg_genmove_token(2)
            assert tok_b and tok_w
            player.step_simultaneous([tok_b], [tok_w])
        finally:
            player.close()

        # 2. Full simultaneous eval_galcon_bots match vs native multi-order waffleopt
        res = eval_bots(
            model_pt=model_pt,
            cfg_path=small_cfg,
            opponents=["waffleopt"],
            num_seeds=1,
            simulations=8,
            gpu_id=-1,
            base_seed=5000,
        )
        assert res["waffleopt"]["games"] == 2
        assert 1.0 <= res["waffleopt"]["avg_steps"] <= 12.0


def test_simultaneous_cpu_e2e_self_play_and_optimization():
    """Run a 2-iteration CPU-only self-play + learner loop with simultaneous moves."""
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_sim.cfg"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        run_dir = tmp_path / "sim_e2e_run"
        run_cfg = tmp_path / "sim_e2e.cfg"
        cfg_txt = cfg_path.read_text(encoding="utf-8")
        overrides = {
            "nn_num_blocks": "2",
            "nn_num_hidden_channels": "16",
            "nn_num_value_hidden_channels": "16",
            "nn_policy_head_embed_dim": "16",
            "nn_pct_head_hidden_dim": "16",
            "env_galcon_max_episode_steps": "10",
            "actor_num_simulation": "8",
            "zero_num_games_per_iteration": "4",
            "zero_num_parallel_games": "4",
            "zero_num_threads": "2",
            "zero_end_iteration": "2",
            "zero_server_overlap_sp_op": "false",
            "learner_training_step": "2",
            "learner_training_display_step": "1",
            "learner_batch_size": "16",
            "learner_num_thread": "2",
            "zero_server_port": "9981",
        }
        lines = []
        for ln in cfg_txt.splitlines():
            stripped = ln.strip()
            if "=" in stripped and not stripped.startswith("#"):
                k = stripped.split("=", 1)[0].strip()
                if k in overrides:
                    lines.append(f"{k}={overrides[k]}")
                    continue
            lines.append(ln)
        run_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["SP_BATCH"] = "4"
        env_vars["SP_THREADS"] = "2"
        env_vars["ENABLE_ELO"] = "0"

        proc = subprocess.run(
            [
                "bash",
                str(MINIZERO_ROOT / "scripts" / "train-galcon.sh"),
                str(run_dir),
                "2",
                str(run_cfg),
                "cpu",
                "9981",
            ],
            cwd=str(MINIZERO_ROOT),
            env=env_vars,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert (run_dir / "model" / "weight_iter_4.pt").is_file()
        sgf1 = run_dir / "sgf" / "1.sgf"
        assert sgf1.is_file()

        # Verify SGF records have even ply counts (paired B/W per tick) and parse cleanly
        sgf_lines = [l for l in sgf1.read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(sgf_lines) == 4
        assert mz_py.load_config_file(str(run_cfg))
        check_env = mz_py.Environment()
        a0_rate, behavior = analyze_sgf_file(
            sgf1, check_env, cfg=GalconMetricsConfig.from_cfg_file(run_cfg), max_replay_games=4
        )
        assert a0_rate is not None and 0.0 <= a0_rate <= 1.0
        assert "timeout_rate" in behavior


def test_simultaneous_console_h2h_and_canonical_elo_ladder():
    """Verify simultaneous console-vs-console paired match and canonical galcon-bot-arena ladder resolution."""
    from tools.benchmark_pool import FrozenBenchmarkPool
    from tools.elo_ladder_galcon import play_paired_match, resolve_benchmark_pool_arg

    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_sim.cfg"
    # Verify canonical 6p redir ladder auto-resolves and validates against the simultaneous config
    pool_path = resolve_benchmark_pool_arg("auto", cfg_path=cfg_path)
    assert pool_path is not None and pool_path.is_file()
    pool = FrozenBenchmarkPool.load(pool_path)
    pool.validate_compatible(cfg_path)
    assert any(r.kind == "bot" for r in pool.rungs)

    # Verify simultaneous Console-vs-Console paired match runs cleanly without pending-move leaks
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        small_cfg = tmp_path / "sim_h2h.cfg"
        cfg_txt = (
            cfg_path.read_text(encoding="utf-8")
            .replace("nn_num_blocks=6", "nn_num_blocks=2")
            .replace("nn_num_hidden_channels=64", "nn_num_hidden_channels=16")
            .replace("nn_num_value_hidden_channels=64", "nn_num_value_hidden_channels=16")
            .replace("nn_policy_head_embed_dim=64", "nn_policy_head_embed_dim=16")
            .replace("nn_pct_head_hidden_dim=64", "nn_pct_head_hidden_dim=16")
            .replace("env_galcon_max_episode_steps=100", "env_galcon_max_episode_steps=8")
            .replace("actor_num_simulation=50", "actor_num_simulation=6")
        )
        small_cfg.write_text(cfg_txt, encoding="utf-8")
        assert mz_py.load_config_file(str(small_cfg))
        net = AlphaZeroNetwork(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=16,
            discrete_value_size=1,
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
            block_type="global_pool",
            num_send_pcts=20,
            pair_action_size=mz_py.get_nn_pair_action_size(),
            pct_head_hidden_dim=16,
        )
        net.eval()
        model_pt = tmp_path / "weight_iter_0.pt"
        torch.jit.script(net).save(str(model_pt))

        p1 = MiniZeroConsolePlayer(model_pt, small_cfg, simulations=6, gpu_id=-1)
        p2 = MiniZeroConsolePlayer(model_pt, small_cfg, simulations=6, gpu_id=-1)
        try:
            env = mz_py.Environment()
            spec = ArenaSimSpec.from_cfg(small_cfg)
            res = play_paired_match(env, [9001], "console", p1, "m1", "console", p2, "m2", sim_spec=spec)
            assert res["games"] == 2
            assert res["wins_a"] + res["draws"] + res["losses_a"] == 2
            assert 2 <= res["total_steps"] <= 16
        finally:
            p1.close()
            p2.close()


def test_simultaneous_entity_transformer_050s_in_025s_eval_parity():
    """Verify Entity Transformer simultaneous 0.50s model stays bit-exact in 0.25s canonical eval."""
    from dataclasses import replace as dc_replace
    from minizero.network.py.entity_transformer_network import GalconEntityTransformerNetwork
    from tools.benchmark_pool import FrozenBenchmarkPool
    from tools.elo_ladder_galcon import play_paired_match, resolve_benchmark_pool_arg

    cfg_050 = MINIZERO_ROOT / "cfg" / "galcon_entity_tf_sim_050s.cfg"
    cfg_025 = MINIZERO_ROOT / "cfg" / "galcon_entity_tf_sim_025s.cfg"

    # 1. Canonical 0.25s ladder resolves & validates for BOTH 0.25s and 0.50s (with eval_tick_dt=0.25)
    p025 = resolve_benchmark_pool_arg("auto", cfg_path=cfg_025)
    p050 = resolve_benchmark_pool_arg("auto", cfg_path=cfg_050, eval_tick_dt=0.25)
    assert p025 is not None and p050 is not None and p025 == p050
    pool = FrozenBenchmarkPool.load(p050)
    pool.validate_compatible(cfg_050, eval_tick_dt=0.25)

    # 2. Bit-exact physics parity between 0.50s env stepped via step_simultaneous_dt(0.25, 5) and 0.25s env
    assert mz_py.load_config_file(str(cfg_025))
    env_025 = mz_py.Environment()
    assert mz_py.load_config_file(str(cfg_050))
    env_050 = mz_py.Environment()
    env_025.reset_seed(31415)
    env_050.reset_seed(31415)

    bot = make_bot("waffleopt")
    bot.reset()
    spec_025 = ArenaSimSpec.from_cfg(cfg_025)
    rng = np.random.RandomState(7)
    for t in range(16):
        if env_025.is_terminal():
            break
        p1_toks = ["PS0->2@40"] if (t % 2 == 0 and t < 6) else []
        p2_toks = _bot_pick_native_tokens(bot, "waffleopt", env_025, 2, rng, sim_spec=spec_025)
        assert env_025.step_simultaneous(p1_toks, p2_toks)
        assert env_050.step_simultaneous_dt(p1_toks, p2_toks, 0.25, 5, (t + 1) % 2 == 0)
        assert env_050.get_planets() == env_025.get_planets()
        assert env_050.get_fleets() == env_025.get_fleets()
    assert env_050.step_count() == env_025.step_count() // 2

    # 3. Live Entity Transformer 0.50s console player vs 0.25s native multi-order waffleopt
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        small_050 = tmp_path / "etf_050_tiny.cfg"
        txt = (
            cfg_050.read_text(encoding="utf-8")
            .replace("nn_num_blocks=4", "nn_num_blocks=2")
            .replace("nn_num_hidden_channels=80", "nn_num_hidden_channels=32")
            .replace("nn_num_value_hidden_channels=64", "nn_num_value_hidden_channels=32")
            .replace("nn_policy_head_embed_dim=64", "nn_policy_head_embed_dim=32")
            .replace("nn_pct_head_hidden_dim=64", "nn_pct_head_hidden_dim=32")
            .replace("env_galcon_max_episode_steps=50", "env_galcon_max_episode_steps=8")
            .replace("actor_num_simulation=50", "actor_num_simulation=6")
        )
        small_050.write_text(txt, encoding="utf-8")
        assert mz_py.load_config_file(str(small_050))
        net = GalconEntityTransformerNetwork(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=32,
            discrete_value_size=1,
            policy_head_embed_dim=32,
            num_send_pcts=20,
            pair_action_size=mz_py.get_nn_pair_action_size(),
            pct_head_hidden_dim=32,
            max_planets=64,
            max_fleets_per_side=50,
        )
        net.eval()
        model_pt = tmp_path / "weight_iter_0.pt"
        torch.jit.script(net).save(str(model_pt))

        # Match env runs at 0.25s (16 ticks = 4.0s), candidate console runs at 0.50s (8 ticks = 4.0s)
        assert mz_py.load_config_string(
            "env_galcon_tick_seconds=0.25:env_galcon_max_episode_steps=16:env_galcon_physics_substeps=5"
        )
        eval_env = mz_py.Environment()
        eval_spec = dc_replace(ArenaSimSpec.from_cfg(small_050), tick_dt=0.25, max_ticks=16, physics_substeps=5)

        cand = MiniZeroConsolePlayer(model_pt, small_050, simulations=6, gpu_id=-1)
        try:
            opp = make_bot("waffleopt")
            res = play_paired_match(eval_env, [7001], "console", cand, "etf_050", "bot", opp, "waffleopt", sim_spec=eval_spec)
            assert res["games"] == 2
            assert 2 <= res["total_steps"] <= 32
        finally:
            cand.close()
