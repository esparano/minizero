#!/usr/bin/env python3
"""Unit tests for GalconBehaviorTracker surplus-pressure & stalling metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from tools.galcon_behavior_metrics import (
    GalconBehaviorTracker,
    GalconMetricsConfig,
    PLAYER_1,
    PLAYER_2,
    analyze_sgf_file,
)


class _FakeEnv:
    def __init__(self, planets, fleets=None, step=0, done=False, score_p1=1.0):
        self._planets = planets
        self._fleets = fleets or []
        self._step = step
        self._done = done
        self._score_p1 = score_p1

    def get_planets(self):
        return self._planets

    def get_fleets(self):
        return self._fleets

    def step_count(self):
        return self._step

    def is_terminal(self):
        return self._done

    def eval_score(self, _):
        return self._score_p1


def _make_board(p1_ships, p2_ships, p1_prod, p2_prod, p1_atk_ships=0.0, p1_home_ships_in_flight=0.0, opp_has_planet=True):
    planets = [
        {"id": 1, "owner": PLAYER_1, "ships": p1_ships - p1_atk_ships - p1_home_ships_in_flight, "production": p1_prod, "x": -100.0, "y": 0.0},
    ]
    if opp_has_planet:
        planets.append({"id": 2, "owner": PLAYER_2, "ships": p2_ships, "production": p2_prod, "x": 100.0, "y": 0.0})
    fleets = []
    if p1_atk_ships > 0.0:
        fleets.append({"id": 10, "owner": PLAYER_1, "ships": p1_atk_ships, "target_id": 2, "x": 0.0, "y": 0.0})
    if p1_home_ships_in_flight > 0.0:
        fleets.append({"id": 11, "owner": PLAYER_1, "ships": p1_home_ships_in_flight, "target_id": 1, "x": -50.0, "y": 0.0})
    return planets, fleets


def test_surplus_attack_and_trigger_boundaries():
    cfg = GalconMetricsConfig(max_episode_steps=100, tick_seconds=0.25)
    tr = GalconBehaviorTracker(cfg)
    p0, f0 = _make_board(100.0, 100.0, 100.0, 100.0)
    tr.reset(_FakeEnv(p0, f0, step=0))

    # 1. Ship surplus < 10 -> must NOT count (even with v=0.95 and +50 prod)
    tr.record_value(PLAYER_1, 0.95)
    p, f = _make_board(109.0, 100.0, 150.0, 100.0, p1_atk_ships=5.0)
    tr.after_step(_FakeEnv(p, f, step=1))

    # 2. Prod surplus == 0 -> must NOT count (even with v=0.95 and +50 ships)
    tr.record_value(PLAYER_1, 0.95)
    p, f = _make_board(150.0, 100.0, 100.0, 100.0, p1_atk_ships=25.0)
    tr.after_step(_FakeEnv(p, f, step=2))

    # 3. v == 0.50 (not > 0.50) -> counts for obj_* ONLY, NOT belief metrics
    tr.record_value(PLAYER_1, 0.50)
    p, f = _make_board(120.0, 100.0, 101.0, 100.0, p1_atk_ships=10.0)  # surplus=20, prod_surplus=+1, ratio=0.5
    tr.after_step(_FakeEnv(p, f, step=3))

    # 4. v = 0.60, ship_surplus = 20, prod_surplus = +1 (exact boundary!), atk = 10 -> ratio = 0.50
    tr.record_value(PLAYER_1, 0.60)
    p, f = _make_board(120.0, 100.0, 101.0, 100.0, p1_atk_ships=10.0)
    tr.after_step(_FakeEnv(p, f, step=4))

    # 5. Friendly reinforce fleet (not targeting enemy) counts as 0 attack ships!
    tr.record_value(PLAYER_1, 0.80)
    p, f = _make_board(140.0, 100.0, 101.0, 100.0, p1_atk_ships=0.0, p1_home_ships_in_flight=30.0)
    tr.after_step(_FakeEnv(p, f, step=5))

    # 6. Over-surplus attack clamped to 1.0 (surplus=10, atk=25 -> 1.0)
    tr.record_value(PLAYER_1, 0.70)
    p, f = _make_board(110.0, 100.0, 101.0, 100.0, p1_atk_ships=25.0)
    tr.after_step(_FakeEnv(p, f, step=6))

    # 7. Enemy has 0 planets left -> must NOT count or stall
    tr.record_value(PLAYER_1, 0.99)
    p, f = _make_board(150.0, 0.0, 101.0, 0.0, p1_atk_ships=0.0, opp_has_planet=False)
    tr.after_step(_FakeEnv(p, f, step=7, done=True))

    by_p, _ = tr.finalize(_FakeEnv(p, f, step=7, done=True, score_p1=1.0))
    m1 = by_p[PLAYER_1]
    # Belief ticks: steps 4 (0.5), 5 (0.0), 6 (1.0) -> mean = 0.5, zero_atk = 1/3
    assert math.isclose(m1["surplus_attack_frac"], 0.5, abs_tol=1e-6)
    assert math.isclose(m1["win_zero_attack_frac"], 1.0 / 3.0, abs_tol=1e-6)
    # Only 3 consecutive belief ticks (< 4 sustained), so stall/TTC not emitted
    assert "win_stall_game_rate" not in m1
    # Objective ticks: steps 3 (0.5), 4 (0.5), 5 (0.0), 6 (1.0) -> 4 consecutive ticks -> sustained!
    assert math.isclose(m1["obj_surplus_attack_frac"], 0.5, abs_tol=1e-6)
    assert math.isclose(m1["obj_zero_attack_frac"], 0.25, abs_tol=1e-6)
    assert math.isclose(m1["obj_max_zero_attack_streak_s"], 0.25, abs_tol=1e-6)
    assert m1["obj_stall_game_rate"] == 0.0
    assert math.isclose(m1["obj_time_to_convert_s"], (7 - 3) * 0.25, abs_tol=1e-6)


def test_stall_streak_and_timeout_detection():
    cfg = GalconMetricsConfig(max_episode_steps=40, tick_seconds=0.25)
    tr = GalconBehaviorTracker(cfg)
    p0, f0 = _make_board(100.0, 100.0, 100.0, 100.0)
    tr.reset(_FakeEnv(p0, f0, step=0))

    # 24 straight ticks (6.0s) ahead with v=0.85, +30 ships, +1 prod, 0 attack ships -> stall!
    for step in range(1, 29):
        tr.record_value(PLAYER_1, 0.85)
        atk = 20.0 if step <= 4 else 0.0
        p, f = _make_board(130.0, 100.0, 101.0, 100.0, p1_atk_ships=atk)
        tr.after_step(_FakeEnv(p, f, step=step, done=(step == 28)))

    by_p, _ = tr.finalize(_FakeEnv(p, f, step=28, done=True, score_p1=1.0))
    m1 = by_p[PLAYER_1]
    assert math.isclose(m1["win_max_zero_attack_streak_s"], 6.0, abs_tol=1e-6)
    assert m1["win_stall_game_rate"] == 1.0
    assert m1["win_timeout_rate"] == 0.0
    assert math.isclose(m1["win_time_to_convert_s"], (28 - 1) * 0.25, abs_tol=1e-6)
    assert math.isclose(m1["win_zero_attack_frac"], 24.0 / 28.0, abs_tol=1e-6)


def test_sgf_replay_populates_value_gated_metrics(tmp_path):
    """Verify analyze_sgf_file parses V[...] from simultaneous SGFs and records value-gated metrics."""
    from build.galcon import minizero_py as mz_py

    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()
    # Build a tiny 2-tick synthetic simultaneous SGF with explicit V[0.9] / V[-0.9]
    sgf = tmp_path / "tiny.sgf"
    sgf.write_text("(;SD[42];B[PASS]V[0.85];W[PASS]V[-0.85];B[PASS]V[0.85];W[PASS]V[-0.85])\n", encoding="utf-8")
    act0, metrics = analyze_sgf_file(sgf, env, cfg=GalconMetricsConfig.from_cfg_file(cfg_path))
    assert act0 == 1.0
    assert "value_antisym_mae" in metrics
    assert math.isclose(metrics["value_antisym_mae"], 1.7, abs_tol=1e-5)
