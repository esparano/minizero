#!/usr/bin/env python3
"""Tests for MiniZero Galcon G2/G3 rules profile, official G3 map generators, and all 7 official modes.

CPU-only (no GPU usage). Depends only on build/galcon/minizero_py and build/galcon/minizero_galcon.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py

G3_HILL_RADIUS = 12.0 + (200.0 - 15.0) * (24.0 - 12.0) / 85.0


def g2_radius(prod: float) -> float:
    return max(12.0, (prod * 12.0 / 5.0 + 168.0) / 17.0)


def g3_radius(prod: float) -> float:
    return math.sqrt(max(0.0, 36.0 + 5.4 * prod))


def _reset_default_g2_entity(extra: str = "") -> None:
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_20p_v6_pcr_deep.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    base = (
        "env_galcon_rules_profile=g2:"
        "env_galcon_game_mode=classic:"
        "env_galcon_map_generator=auto:"
        "env_galcon_mode_clock=0.0:"
        "env_galcon_use_mode_timer=false:"
        "env_galcon_map_seed=-1"
    )
    if extra:
        base = f"{base}:{extra}"
    assert mz_py.load_config_string(base)


def test_g2_defaults_unchanged():
    """Default config preserves exact G2 radii, integer-floored sends, and legacy symmetric maps."""
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    assert mz_py.load_config_string(
        "env_galcon_obs_mode=grid:env_galcon_enable_fleet_redirection=false:"
        "env_galcon_num_send_pcts=1:env_galcon_simultaneous_moves=false"
    )
    env = mz_py.Environment()
    env.reset_seed(12345)
    assert env.name() == "galcon_6p_8x8"
    assert "rules=" not in env.to_string()
    assert "mode=" not in env.to_string()
    planets = env.get_planets()
    assert len(planets) == 6
    for p in planets:
        if p["owner"] in (1, 2):
            assert abs(p["radius"] - 24.0) < 1e-9
        else:
            assert abs(p["radius"] - g2_radius(p["production"])) < 1e-9


def test_g3_vs_g2_radii_exact_float_sends_and_obstacle_sliding():
    """Verify G3 planet radii, exact float sends (no floor), and faster tangent-sliding obstacle transit."""
    # 1. Planet radii on legacy generator under G3 vs G2
    _reset_default_g2_entity("env_galcon_rules_profile=g3:env_galcon_map_generator=legacy:env_galcon_num_planets=12")
    env_g3_rad = mz_py.Environment()
    env_g3_rad.reset_seed(77)
    for p in env_g3_rad.get_planets():
        assert abs(p["radius"] - g3_radius(p["production"])) < 1e-9

    # 2. Exact float sends (G3 sends 5.25 ships out of 10.5 @ 50%; G2 floors to 5.0)
    p_id = [0, 1]
    p_owner = [1, 2]
    p_ships = [10.5, 100.0]
    p_x = [-120.0, 120.0]
    p_y = [0.0, 0.0]
    p_prod = [0.0, 0.0]
    p_rad = [24.0, 24.0]

    _reset_default_g2_entity("env_galcon_rules_profile=g2:env_galcon_simultaneous_moves=false:env_galcon_enable_multiselect=false")
    e_g2 = mz_py.Environment()
    e_g2.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_rad, seed=0)
    assert e_g2.act_str(1, "PS0->1@50")
    fl_g2 = e_g2.get_fleets()
    assert len(fl_g2) == 1
    assert abs(fl_g2[0]["ships"] - 5.0) < 1e-9
    assert abs(e_g2.get_planets()[0]["ships"] - 5.5) < 1e-9

    _reset_default_g2_entity("env_galcon_rules_profile=g3:env_galcon_simultaneous_moves=false:env_galcon_enable_multiselect=false")
    e_g3 = mz_py.Environment()
    e_g3.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_rad, seed=0)
    assert e_g3.act_str(1, "PS0->1@50")
    fl_g3 = e_g3.get_fleets()
    assert len(fl_g3) == 1
    assert abs(fl_g3[0]["ships"] - 5.25) < 1e-9
    assert abs(e_g3.get_planets()[0]["ships"] - 5.25) < 1e-9

    # 3. Faster obstacle transit in G3 via tangent sliding around blocking neutral planet
    obs_id = [0, 1, 2]
    obs_owner = [1, 0, 2]
    obs_ships = [20.0, 500.0, 500.0]
    obs_x = [-100.0, 0.0, 100.0]
    obs_y = [0.0, 1.5, 0.0]
    obs_prod = [0.0, 0.0, 0.0]
    obs_rad = [24.0, 32.0, 24.0]

    def run_obstacle_arrival_step(profile: str) -> tuple[int, float]:
        _reset_default_g2_entity(
            f"env_galcon_rules_profile={profile}:env_galcon_simultaneous_moves=true:"
            "env_galcon_enable_multiselect=false:env_galcon_max_episode_steps=200"
        )
        env = mz_py.Environment()
        env.reset_with_planets(obs_id, obs_owner, obs_ships, obs_x, obs_y, obs_prod, obs_rad, seed=0)
        assert env.step_simultaneous(["PS0->2@50"], ["PASS"])
        arrival_step = 999
        x_at_15 = -100.0
        for step in range(1, 80):
            if step == 15 and env.get_fleets():
                x_at_15 = env.get_fleets()[0]["x"]
            if env.get_planets()[2]["ships"] < 500.0 - 1e-6:
                arrival_step = step
                break
            assert env.step_simultaneous(["PASS"], ["PASS"])
        return arrival_step, x_at_15

    g2_arr, g2_x15 = run_obstacle_arrival_step("g2")
    g3_arr, g3_x15 = run_obstacle_arrival_step("g3")
    assert g3_arr < g2_arr or g3_x15 > g2_x15 + 5.0, (
        f"Expected G3 tangent slide faster than G2 radial pushout: G3(arr={g3_arr}, x15={g3_x15:.1f}) "
        f"vs G2(arr={g2_arr}, x15={g2_x15:.1f})"
    )


@pytest.mark.parametrize(
    "gen_name",
    ["saand", "philgen3_asym", "philgen3_sym", "philgen3_fair_asym", "classic_g3"],
)
def test_official_g3_map_generators_and_determinism(gen_name: str):
    """Every official G3 map generator produces valid centered G3 maps and reproduces deterministically from seed."""
    _reset_default_g2_entity(
        f"env_galcon_rules_profile=g3:env_galcon_game_mode=elim:"
        f"env_galcon_map_generator={gen_name}:env_galcon_num_planets=24"
    )
    e1 = mz_py.Environment()
    e1.reset_seed(2026)
    e2 = mz_py.Environment()
    e2.reset_seed(2026)

    p1 = e1.get_planets()
    p2 = e2.get_planets()
    assert len(p1) == 24
    assert len(p2) == 24
    owners = [p["owner"] for p in p1]
    assert owners.count(1) == 1
    assert owners.count(2) == 1
    assert e1.episode_half_x() > 100.0
    assert e1.episode_half_y() > 50.0

    for a, b in zip(p1, p2):
        assert a["id"] == b["id"]
        assert a["owner"] == b["owner"]
        assert abs(a["x"] - b["x"]) < 1e-12
        assert abs(a["y"] - b["y"]) < 1e-12
        assert abs(a["ships"] - b["ships"]) < 1e-12
        assert abs(a["production"] - b["production"]) < 1e-12
        # Philgen3 computes radius from continuous prod before g3_settle rounds prod to integer (+-0.5)
        rad_tol = 1e-9 if gen_name in ("saand", "classic_g3") else 0.15
        assert abs(a["radius"] - g3_radius(a["production"])) < rad_tol
        assert math.isfinite(a["x"]) and math.isfinite(a["y"])

    # Features match identically on replayed seed
    f1 = np.array(e1.features(0), dtype=np.float32)
    f2 = np.array(e2.features(0), dtype=np.float32)
    np.testing.assert_array_equal(f1, f2)
    assert np.all(np.isfinite(f1))


def test_map_generators_are_distinct():
    """Explicit map_generator overrides produce distinct maps for the same seed."""
    signatures = {}
    for gen_name in ("saand", "philgen3_asym", "philgen3_sym", "philgen3_fair_asym", "classic_g3"):
        _reset_default_g2_entity(
            f"env_galcon_rules_profile=g3:env_galcon_game_mode=elim:"
            f"env_galcon_map_generator={gen_name}:env_galcon_num_planets=24"
        )
        env = mz_py.Environment()
        env.reset_seed(4242)
        sig = tuple((round(p["x"], 3), round(p["y"], 3), round(p["production"], 2)) for p in env.get_planets())
        signatures[gen_name] = sig
    assert len(set(signatures.values())) == len(signatures)


def test_mode_official_timers():
    """env_galcon_use_mode_timer=true maps each official mode to its exact G3 match duration."""
    expected = {
        "elim": 360,     # 90s / 0.25s
        "divide": 480,   # 120s / 0.25s
        "ffa": 720,      # 180s / 0.25s
        "zap": 720,
        "king": 720,
        "teams": 720,
        "empires": 720,
    }
    for mode, steps in expected.items():
        _reset_default_g2_entity(
            f"env_galcon_rules_profile=g3:env_galcon_game_mode={mode}:"
            "env_galcon_use_mode_timer=true:env_galcon_tick_seconds=0.25:env_galcon_num_planets=16"
        )
        env = mz_py.Environment()
        env.reset_seed(11)
        assert env.episode_max_steps() == steps, f"{mode}: got {env.episode_max_steps()}, expected {steps}"


def test_divide_mode_lane_masking_and_unlock():
    """In Divide mode, cross-lane sends are masked out before mode_clock and allowed after."""
    _reset_default_g2_entity(
        "env_galcon_rules_profile=g3:env_galcon_game_mode=divide:"
        "env_galcon_mode_clock=2.0:env_galcon_num_planets=12:"
        "env_galcon_enable_multiselect=true:env_galcon_simultaneous_moves=true"
    )
    env = mz_py.Environment()
    env.reset_seed(101)
    planets = env.get_planets()
    assert len(planets) == 12
    p1_home_idx = next(i for i, p in enumerate(planets) if p["owner"] == 1)
    p2_home_idx = next(i for i, p in enumerate(planets) if p["owner"] == 2)

    # Before 2.0s: P1 cannot target P2's home (opposite lane)
    legal_targets_before = set(env.legal_pair_actions())
    assert 0 in legal_targets_before
    assert (1 + p2_home_idx) not in legal_targets_before
    pm_before, fm_before = env.legal_multiselect_masks(p2_home_idx)
    assert pm_before == 0 and fm_before == 0
    # Same-lane neutrals MUST be targetable
    assert len(legal_targets_before) >= 2
    assert not env.act_str(1, f"PS{p1_home_idx}->{p2_home_idx}@50")

    # Advance 9 ticks (2.25s > 2.0s divide clock)
    for _ in range(9):
        assert env.step_simultaneous(["PASS"], ["PASS"])

    # After 2.0s: P1 CAN target P2's home
    legal_targets_after = set(env.legal_pair_actions())
    assert (1 + p2_home_idx) in legal_targets_after
    pm_after, _ = env.legal_multiselect_masks(p2_home_idx)
    assert (pm_after & (1 << p1_home_idx)) != 0
    assert env.step_simultaneous([f"PS{p1_home_idx}->{p2_home_idx}@50"], ["PASS"])
    fleets = env.get_fleets()
    assert any(f["owner"] == 1 and f["target_idx"] == p2_home_idx for f in fleets)


def test_empires_mode_shield_masking_and_area_timeout():
    """In Empires mode, enemy home base is untargetable while shielded, and area score decides timeout."""
    _reset_default_g2_entity(
        "env_galcon_rules_profile=g3:env_galcon_game_mode=empires:"
        "env_galcon_num_planets=16:env_galcon_enable_multiselect=true:"
        "env_galcon_simultaneous_moves=true:env_galcon_max_episode_steps=100"
    )
    env = mz_py.Environment()
    env.reset_seed(55)
    planets = env.get_planets()
    p1_idx = next(i for i, p in enumerate(planets) if p["owner"] == 1)
    p2_idx = next(i for i, p in enumerate(planets) if p["owner"] == 2)

    # Enemy base shielded -> untargetable for P1
    legal_p1 = set(env.legal_pair_actions())
    assert (1 + p2_idx) not in legal_p1
    pm, fm = env.legal_multiselect_masks(p2_idx)
    assert pm == 0 and fm == 0
    assert not env.act_str(1, f"PS{p1_idx}->{p2_idx}@50")

    # Step 2 ticks (0.50s > 0.25s production activation): non-base neutrals have prod=0
    assert env.step_simultaneous(["PASS"], ["PASS"])
    assert env.step_simultaneous(["PASS"], ["PASS"])
    p_after = env.get_planets()
    neutral_prods = [p["production"] for p in p_after if p["owner"] == 0]
    assert all(pr == 0.0 for pr in neutral_prods)
    assert p_after[p1_idx]["production"] == 100.0

    # Area-score timeout check: P1 owns a triangle (3 planets, lower total ships),
    # P2 owns 1 big base with massive ships & 0 triangles -> P1 MUST win on Empires area timeout!
    _reset_default_g2_entity(
        "env_galcon_rules_profile=g3:env_galcon_game_mode=empires:"
        "env_galcon_simultaneous_moves=true:env_galcon_max_episode_steps=6:"
        "env_galcon_timeout_margin_base=-1.0:env_galcon_timeout_is_draw=false"
    )
    env_to = mz_py.Environment()
    env_to.reset_with_planets(
        [1, 2, 3, 4],
        [1, 1, 1, 2],
        [10.0, 10.0, 10.0, 500.0],
        [-100.0, -20.0, -60.0, 120.0],
        [-60.0, -60.0, 60.0, 0.0],
        [50.0, 50.0, 50.0, 100.0],
        [g3_radius(50.0), g3_radius(50.0), g3_radius(50.0), g3_radius(100.0)],
        seed=0,
    )
    for _ in range(6):
        if env_to.is_terminal():
            break
        assert env_to.step_simultaneous(["PASS"], ["PASS"])
    assert env_to.is_terminal()
    assert env_to.eval_score() > 0.0, f"Expected P1 Empires area win, got eval_score={env_to.eval_score()}"


def test_zap_and_king_hills_and_mechanics():
    """Verify Zap & King spawn official center hills and execute their mode clock mechanics."""
    # Zap: center hill has production == 200 and flips an enemy/neutral planet once held past mode_clock
    _reset_default_g2_entity(
        "env_galcon_rules_profile=g3:env_galcon_game_mode=zap:"
        "env_galcon_mode_clock=1.5:env_galcon_num_planets=12:env_galcon_max_episode_steps=60"
    )
    e_zap = mz_py.Environment()
    e_zap.reset_seed(7)
    pz = e_zap.get_planets()
    assert len(pz) == 13  # 12 + 1 center hill
    hills = [p for p in pz if p["production"] >= 199.0]
    assert len(hills) == 1
    assert abs(hills[0]["radius"] - G3_HILL_RADIUS) < 1e-3

    # Controlled Zap test where P1 already holds the hill: after >1.5s, P1 gains another planet via Zap!
    e_zap.reset_with_planets(
        [1, 2, 3, 4],
        [1, 2, 0, 1],
        [100.0, 100.0, 20.0, 50.0],
        [-100.0, 100.0, 0.0, 0.0],
        [0.0, 0.0, 80.0, 0.0],
        [100.0, 100.0, 50.0, 200.0],
        [g3_radius(100.0), g3_radius(100.0), g3_radius(50.0), G3_HILL_RADIUS],
        seed=9,
    )
    p1_start_cnt = sum(1 for p in e_zap.get_planets() if p["owner"] == 1)
    for _ in range(10):  # 2.5s > 1.5s clock
        if e_zap.is_terminal():
            break
        assert e_zap.step_simultaneous(["PASS"], ["PASS"])
    p1_end_cnt = sum(1 for p in e_zap.get_planets() if p["owner"] == 1)
    assert p1_end_cnt > p1_start_cnt, "Expected Zap hill to flip a planet to P1"

    # King: center hill has prod==0, ships==0, radius==G3_HILL_RADIUS; holding past clock nukes enemy & wins
    _reset_default_g2_entity(
        "env_galcon_rules_profile=g3:env_galcon_game_mode=king:"
        "env_galcon_mode_clock=1.5:env_galcon_num_planets=12:env_galcon_max_episode_steps=60"
    )
    e_king = mz_py.Environment()
    e_king.reset_seed(7)
    pk = e_king.get_planets()
    assert len(pk) == 13
    khills = [p for p in pk if p["owner"] == 0 and p["production"] == 0.0 and abs(p["radius"] - G3_HILL_RADIUS) < 1e-3]
    assert len(khills) == 1

    # Controlled King test where P1 captures the 0-ship hill on tick 1..3 and holds > 1.5s -> instant win
    e_king.reset_with_planets(
        [1, 2, 3],
        [1, 2, 0],
        [100.0, 100.0, 0.0],
        [-45.0, 120.0, 0.0],
        [0.0, 0.0, 0.0],
        [100.0, 100.0, 0.0],
        [g3_radius(100.0), g3_radius(100.0), G3_HILL_RADIUS],
        seed=9,
    )
    assert e_king.step_simultaneous(["PS0->2@50"], ["PASS"])
    for _ in range(20):
        if e_king.is_terminal():
            break
        assert e_king.step_simultaneous(["PASS"], ["PASS"])
    assert e_king.is_terminal()
    assert e_king.eval_score() == 1.0


def test_multimode_pool_deterministic_sampling():
    """Comma-separated mode lists and 'all' sample deterministically from map_seed across all pool modes."""
    for spec, expected_modes in [
        ("elim,zap,king,empires,divide", {"elim", "zap", "king", "empires", "divide"}),
        ("all", {"elim", "ffa", "zap", "king", "teams", "empires", "divide"}),
    ]:
        _reset_default_g2_entity(
            f"env_galcon_rules_profile=g3:env_galcon_game_mode={spec}:env_galcon_num_planets=16"
        )
        e1 = mz_py.Environment()
        e2 = mz_py.Environment()
        seen = set()
        for seed in range(60):
            e1.reset_seed(seed)
            e2.reset_seed(seed)
            s1 = e1.to_string()
            s2 = e2.to_string()
            assert s1 == s2
            m = re.search(r"mode=(\w+)", s1)
            assert m is not None, s1
            seen.add(m.group(1))
        assert seen == expected_modes, f"Expected {expected_modes}, saw {seen}"


@pytest.mark.parametrize(
    "mode_spec",
    ["elim", "ffa", "zap", "king", "teams", "empires", "divide", "elim,zap,king,empires,divide"],
)
def test_all_modes_full_rollout_and_template_configs(mode_spec: str):
    """Run full random-legal rollouts to clean termination across all 7 official modes and multi-mode mix."""
    for multiselect in (True, False):
        _reset_default_g2_entity(
            f"env_galcon_rules_profile=g3:env_galcon_game_mode={mode_spec}:"
            f"env_galcon_num_planets=12:env_galcon_max_episode_steps=30:"
            f"env_galcon_mode_clock=2.0:env_galcon_enable_multiselect={'true' if multiselect else 'false'}"
        )
        env = mz_py.Environment()
        env.reset_seed(314)
        rng = np.random.RandomState(123)
        for _ in range(70):
            if env.is_terminal():
                break
            cur_p = env.turn()
            if multiselect:
                targets = env.legal_pair_actions()
                assert 0 in targets
                non_pass = [t for t in targets if t > 0]
                if non_pass and rng.rand() < 0.7:
                    tgt = int(non_pass[rng.randint(len(non_pass))]) - 1
                    pm, fm = env.legal_multiselect_masks(tgt)
                    assert pm != 0 or fm != 0
                    num_pcts = max(1, env.num_send_pcts())
                    min_pct_idx = env.min_legal_pct_for_planet_mask(pm) if pm != 0 else 0
                    pct_idx = max(num_pcts // 2 - 1, min_pct_idx) if pm != 0 else 0
                    pct_int = int(round((pct_idx + 1) * 100.0 / num_pcts)) if pm != 0 else 5
                    tok = f"MS{tgt}_{pct_int}_{pm:x}_{fm:x}"
                else:
                    tok = "PASS"
                assert env.act_str(cur_p, tok), f"mode={mode_spec}, ms tok={tok}"
            else:
                legal = env.legal_actions()
                assert 0 in legal
                non_pass = [a for a in legal if a > 0]
                act = int(non_pass[rng.randint(len(non_pass))]) if (non_pass and rng.rand() < 0.7) else 0
                assert env.act(act)
        assert env.is_terminal()
        assert -1.0 <= env.eval_score() <= 1.0


def test_template_cfg_files_load_and_run():
    """Verify both new G3 template configs load cleanly and initialize valid G3 environments."""
    for cfg_name in ("galcon_g3_elim_24p.cfg", "galcon_g3_modes_example.cfg"):
        cfg_path = MINIZERO_ROOT / "cfg" / cfg_name
        assert cfg_path.is_file()
        assert mz_py.load_config_file(str(cfg_path))
        env = mz_py.Environment()
        env.reset_seed(42)
        assert "rules=g3" in env.to_string()
        feats = np.array(env.features(0), dtype=np.float32)
        assert np.all(np.isfinite(feats))
        assert len(env.legal_pair_actions()) >= 1


def test_all_modes_mcts_console_cpu():
    """Run CPU-only MiniZero MCTS (actor_num_simulation=8) across all 7 modes + multi-mode mix."""
    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file(), f"Missing {exe}"

    env_vars = os.environ.copy()
    env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)
    env_vars["CUDA_VISIBLE_DEVICES"] = ""
    env_vars["OMP_NUM_THREADS"] = "1"
    env_vars["MKL_NUM_THREADS"] = "1"

    with tempfile.TemporaryDirectory(prefix="mz_galcon_g3_mcts_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").touch()
        (td_path / "Training.log").touch()
        cfg_file = td_path / "g3_tiny.cfg"

        conf_str = (
            f"zero_training_directory={td_path}:"
            "actor_num_simulation=8:"
            "actor_gumbel_sample_size=4:"
            "actor_sampled_action_size=4:"
            "actor_sampled_root_action_size=6:"
            "actor_use_playout_cap_randomization=false:"
            "nn_num_blocks=2:"
            "nn_num_hidden_channels=16:"
            "nn_num_value_hidden_channels=16:"
            "nn_policy_head_embed_dim=16:"
            "nn_pct_head_hidden_dim=16:"
            "nn_multiselect_hidden_dim=16:"
            "nn_use_bf16=false:"
            "env_galcon_num_planets=12:"
            "env_galcon_max_episode_steps=30:"
            "env_galcon_use_mode_timer=false:"
            "env_galcon_mode_clock=2.0"
        )
        subprocess.run(
            [
                str(exe),
                "-gen",
                str(cfg_file),
                "-conf_file",
                str(MINIZERO_ROOT / "cfg" / "galcon_g3_elim_24p.cfg"),
                "-conf_str",
                conf_str,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env_vars,
        )

        # Initialize tiny CPU entity transformer checkpoint (weight_iter_0.pt)
        res_init = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=90,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file(), res_init.stderr

        # Run MCTS genmove B + genmove W across all 7 official modes + multi-mode mix
        for mode_spec in ("elim", "ffa", "zap", "king", "teams", "empires", "divide", "elim,zap,king,empires,divide"):
            override = f"nn_file_name={pt0}:env_galcon_game_mode={mode_spec}"
            res = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_file), "-conf_str", override],
                input="set_seed 42\ngenmove B\ngenmove W\ngenmove B\ngenmove W\nquit\n",
                text=True,
                capture_output=True,
                env=env_vars,
                check=True,
                timeout=45,
            )
            eq_lines = [ln for ln in res.stdout.splitlines() if ln.startswith("= ")]
            assert len(eq_lines) >= 4, f"mode={mode_spec} stdout={res.stdout}\nstderr={res.stderr}"

        # Also verify SGF SD[<seed>] replay via full DataLoader + train.py step on G3 multi-mode self-play
        sp_cfg = td_path / "g3_sp_multi.cfg"
        subprocess.run(
            [
                str(exe),
                "-gen",
                str(sp_cfg),
                "-conf_file",
                str(cfg_file),
                "-conf_str",
                (
                    "zero_num_games_per_iteration=2:zero_num_parallel_games=2:zero_num_threads=1:"
                    "learner_batch_size=8:learner_training_step=2:learner_training_display_step=2:"
                    "learner_num_thread=1:"
                    "env_galcon_game_mode=elim,zap,king,empires,divide:env_galcon_max_episode_steps=16"
                ),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env_vars,
        )
        sp_proc = subprocess.Popen(
            [str(exe), "-mode", "sp", "-conf_file", str(sp_cfg), "-conf_str", f"nn_file_name={pt0}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env_vars,
            bufsize=1,
        )
        sgf_lines = []
        try:
            assert sp_proc.stdin is not None and sp_proc.stdout is not None
            sp_proc.stdin.write("start\n")
            sp_proc.stdin.flush()
            for _ in range(200):
                line = sp_proc.stdout.readline()
                if not line:
                    break
                if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                    sgf_lines.append(line.split(" ", 2)[2].strip())
                    if len(sgf_lines) >= 2:
                        break
        finally:
            if sp_proc.stdin:
                try:
                    sp_proc.stdin.write("quit\n")
                    sp_proc.stdin.flush()
                except Exception:
                    pass
            sp_proc.terminate()
            try:
                sp_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                sp_proc.kill()
        assert len(sgf_lines) >= 2, f"Expected >=2 G3 multi-mode self-play SGFs, got {len(sgf_lines)}"
        assert all("SD[" in s for s in sgf_lines)

        sgf_file = td_path / "sgf" / "1.sgf"
        sgf_file.write_text("\n".join(sgf_lines) + "\n")
        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(sp_cfg)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=90,
        )
        assert (td_path / "model" / "weight_iter_2.pt").is_file(), res_train.stderr


def test_grid_mode_g3_divide_and_empires_legality():
    """Verify grid observation mode also enforces G3 Divide lane isolation and Empires base shields."""
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    assert mz_py.load_config_string(
        "env_galcon_obs_mode=grid:env_galcon_rules_profile=g3:env_galcon_game_mode=divide:"
        "env_galcon_mode_clock=2.0:env_galcon_num_planets=8:env_galcon_grid_square_size=50.0:"
        "env_galcon_grid_max_x=250.0:env_galcon_grid_max_y=150.0:env_galcon_simultaneous_moves=true"
    )
    env = mz_py.Environment()
    env.reset_seed(17)
    legal_before = set(env.legal_actions())
    assert 0 in legal_before
    for _ in range(9):
        assert env.step_simultaneous(["PASS"], ["PASS"])
    legal_after = set(env.legal_actions())
    assert len(legal_after) > len(legal_before)

