#!/usr/bin/env python3
"""Galcon behavioral metrics tracker & SGF replay analyzer for MiniZero.

Zero LightZero dependency — mirrors LightZero's exact Galcon behavioral metric
definitions (zoo/board_games/galcon/envs/galcon_env.py) using only
minizero_py.Environment so MiniZero and LightZero runs overlay directly on the
same TensorBoard charts:
  - async_learner/behavior_*
  - evaluator_iter/behavior_* & evaluator_step/behavior_*
  - elo_iter/behavior_* & elo_step/behavior_*
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PRODUCTION_DIVISOR = 50.0  # production=100 => 2.0 ships/sec
PLAYER_NEUTRAL = 0
PLAYER_1 = 1
PLAYER_2 = 2

_SD_RE = re.compile(r"SD\[(\d+)\]")
_MOVE_RE = re.compile(r";([BW])\[([^\]]+)\]")
_MOVE_VAL_RE = re.compile(r";([BW])\[[^\]]*\](?:P\[[^\]]*\])?V\[([^\]]+)\]")
_MOVE_WITH_VAL_RE = re.compile(r";([BW])\[([^\]]+)\](?:P\[[^\]]*\])?(?:V\[([^\]]+)\])?")


@dataclass(frozen=True)
class GalconMetricsConfig:
    max_episode_steps: int = 100
    tick_seconds: float = 0.25
    grid_square_size: float = 25.0
    grid_max_x: float = 100.0
    grid_max_y: float = 100.0
    send_ratio: float = 0.5
    num_send_pcts: int = 1
    min_send_ships: float = 1.0
    enable_fleet_redirection: bool = False
    obs_mode: str = "grid"
    max_planets: int = 64
    max_fleets_per_side: int = 50

    @property
    def grid_width(self) -> int:
        return int(math.ceil((2.0 * self.grid_max_x) / self.grid_square_size))

    @property
    def grid_height(self) -> int:
        return int(math.ceil((2.0 * self.grid_max_y) / self.grid_square_size))

    @property
    def grid_cells(self) -> int:
        return self.max_planets if self.obs_mode == "entity" else (self.grid_width * self.grid_height)

    @property
    def pair_action_count(self) -> int:
        return self.grid_cells * self.grid_cells

    @property
    def redir_action_count(self) -> int:
        return (self.max_fleets_per_side * self.max_planets) if self.obs_mode == "entity" else self.pair_action_count

    @property
    def total_num_actions(self) -> int:
        return 1 + max(1, self.num_send_pcts) * self.pair_action_count + (self.redir_action_count if self.enable_fleet_redirection else 0)

    @classmethod
    def from_cfg_file(cls, cfg_path: Optional[Path]) -> "GalconMetricsConfig":
        if cfg_path is None or not Path(cfg_path).is_file():
            return cls()
        kv: Dict[str, str] = {}
        for raw in Path(cfg_path).read_text(errors="ignore").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

        def _int(key: str, default: int) -> int:
            return int(kv[key]) if key in kv and kv[key] != "" else default

        def _float(key: str, default: float) -> float:
            return float(kv[key]) if key in kv and kv[key] != "" else default

        def _bool(key: str, default: bool) -> bool:
            if key not in kv or kv[key] == "":
                return default
            return kv[key].lower() in ("1", "true", "yes", "on")

        return cls(
            max_episode_steps=_int("env_galcon_max_episode_steps", 100),
            tick_seconds=_float("env_galcon_tick_seconds", 0.25),
            grid_square_size=_float("env_galcon_grid_square_size", 25.0),
            grid_max_x=_float("env_galcon_grid_max_x", 100.0),
            grid_max_y=_float("env_galcon_grid_max_y", 100.0),
            send_ratio=_float("env_galcon_send_ratio", 0.5),
            num_send_pcts=max(1, _int("env_galcon_num_send_pcts", 1)),
            min_send_ships=_float("env_galcon_min_send_ships", 1.0),
            enable_fleet_redirection=_bool("env_galcon_enable_fleet_redirection", False),
            obs_mode=kv.get("env_galcon_obs_mode", "grid").strip().lower(),
            max_planets=max(2, min(64, _int("env_galcon_max_planets", 64))),
            max_fleets_per_side=max(1, _int("env_galcon_max_fleets_per_side", 50)),
        )


def _world_to_cell(x: float, y: float, cfg: GalconMetricsConfig) -> int:
    gx = int(math.floor((x + cfg.grid_max_x) / cfg.grid_square_size))
    gy = int(math.floor((y + cfg.grid_max_y) / cfg.grid_square_size))
    gx = max(0, min(cfg.grid_width - 1, gx))
    gy = max(0, min(cfg.grid_height - 1, gy))
    return gy * cfg.grid_width + gx


class GalconBehaviorTracker:
    """Tracks per-episode Galcon behavioral diagnostics identically to LightZero."""

    def __init__(self, cfg: Optional[GalconMetricsConfig] = None) -> None:
        self.cfg = cfg or GalconMetricsConfig()
        self._reset_fields()

    def _reset_fields(self) -> None:
        tick_s = max(float(self.cfg.tick_seconds), 1e-6)
        max_sec = max(1, int(self.cfg.max_episode_steps)) * tick_s
        early_t_sec = min(10.0, 0.25 * max_sec)
        early_payback_t_sec = min(15.0, 0.35 * max_sec)
        self._early_steps: int = max(1, int(round(early_t_sec / tick_s)))
        self._early_payback_steps: int = max(self._early_steps, int(round(early_payback_t_sec / tick_s)))
        self._early_snapshot_taken: bool = False

        self._home_id: Dict[int, Optional[int]] = {PLAYER_1: None, PLAYER_2: None}
        self._home_pos: Dict[int, Optional[Tuple[float, float]]] = {PLAYER_1: None, PLAYER_2: None}
        self._neutral_meta: Dict[int, Tuple[float, float, int]] = {}
        self._first_capturer: Dict[int, int] = {}
        self._first_capture_step: Dict[int, int] = {}

        self._early_cheap_left: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._early_home_rush_ships: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._pass_history: Dict[int, List[int]] = {PLAYER_1: [], PLAYER_2: []}
        self._ahead_turns: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._ahead_pass_turns: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}

        self._non_pass: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._target_neutral: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._target_enemy: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._target_reinforce: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._target_defend: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._target_forward_relay: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._redirects: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._planet_sends: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._send_frac_sum: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._planet_aggression_moves: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._fleet_aggression_moves: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._turn_counted_planet_agg: Dict[int, bool] = {PLAYER_1: False, PLAYER_2: False}
        self._turn_counted_fleet_agg: Dict[int, bool] = {PLAYER_1: False, PLAYER_2: False}

        self._rear_share_sum: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._rear_share_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._flight_share_sum: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._flight_share_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._p1_prod_share_hist: List[float] = []

        self._prev_prod: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._prev_ships: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._p1_alive_last: bool = True
        self._p2_alive_last: bool = True

        # Surplus-pressure & stalling diagnostics (unified condition: v > 0.50, ship_surplus >= 10, prod_surplus >= 1)
        self._sustained_ticks: int = max(1, int(round(1.0 / tick_s)))
        self._last_val: Dict[int, Optional[float]] = {PLAYER_1: None, PLAYER_2: None}

        # Belief-triggered (v > 0.50 & ship_surplus >= 10 & prod_surplus >= 1 & opp_planets > 0)
        self._win_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._win_surplus_atk_sum: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._win_zero_atk_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._win_cur_zero_streak: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._win_max_zero_streak: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._win_consec_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._win_first_sustained_step: Dict[int, Optional[int]] = {PLAYER_1: None, PLAYER_2: None}

        # Model-independent objective companion (ship_surplus >= 10 & prod_surplus >= 1 & opp_planets > 0)
        self._obj_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._obj_surplus_atk_sum: Dict[int, float] = {PLAYER_1: 0.0, PLAYER_2: 0.0}
        self._obj_zero_atk_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._obj_cur_zero_streak: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._obj_max_zero_streak: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._obj_consec_ticks: Dict[int, int] = {PLAYER_1: 0, PLAYER_2: 0}
        self._obj_first_sustained_step: Dict[int, Optional[int]] = {PLAYER_1: None, PLAYER_2: None}

    def record_value(self, player: int, value_own: Optional[float]) -> None:
        """Record the player's latest value estimate in ``[-1, +1]`` (own perspective)."""
        if player not in (PLAYER_1, PLAYER_2):
            return
        if value_own is not None and math.isfinite(value_own):
            self._last_val[player] = float(value_own)

    def reset(self, env) -> None:
        """Initialize counters from a freshly-reset minizero_py.Environment."""
        self._reset_fields()
        planets = env.get_planets()
        p1_home = None
        p2_home = None
        p1_prod = 0.0
        p2_prod = 0.0
        p1_ships = 0.0
        p2_ships = 0.0

        for p in planets:
            own = int(p["owner"])
            if own == PLAYER_1:
                if p1_home is None:
                    p1_home = p
                p1_prod += float(p["production"])
                p1_ships += float(p["ships"])
            elif own == PLAYER_2:
                if p2_home is None:
                    p2_home = p
                p2_prod += float(p["production"])
                p2_ships += float(p["ships"])

        self._home_id = {
            PLAYER_1: int(p1_home["id"]) if p1_home is not None else None,
            PLAYER_2: int(p2_home["id"]) if p2_home is not None else None,
        }
        self._home_pos = {
            PLAYER_1: (float(p1_home["x"]), float(p1_home["y"])) if p1_home is not None else None,
            PLAYER_2: (float(p2_home["x"]), float(p2_home["y"])) if p2_home is not None else None,
        }

        h1_pos = self._home_pos[PLAYER_1]
        h2_pos = self._home_pos[PLAYER_2]
        for p in planets:
            if int(p["owner"]) == PLAYER_NEUTRAL:
                pid = int(p["id"])
                prod = float(p["production"])
                rate = prod / PRODUCTION_DIVISOR
                payback = (float(p["ships"]) / rate) if rate > 0.0 else float("inf")
                half_owner = 0
                if h1_pos is not None and h2_pos is not None:
                    px, py = float(p["x"]), float(p["y"])
                    d1 = (px - h1_pos[0]) ** 2 + (py - h1_pos[1]) ** 2
                    d2 = (px - h2_pos[0]) ** 2 + (py - h2_pos[1]) ** 2
                    if d1 < d2 - 1e-6:
                        half_owner = PLAYER_1
                    elif d2 < d1 - 1e-6:
                        half_owner = PLAYER_2
                self._neutral_meta[pid] = (prod, payback, half_owner)
                self._first_capturer[pid] = 0
                self._first_capture_step[pid] = -1

        self._prev_prod = {PLAYER_1: p1_prod, PLAYER_2: p2_prod}
        self._prev_ships = {PLAYER_1: p1_ships, PLAYER_2: p2_ships}

    def _record_turn(self, player: int, is_pass: int) -> None:
        if player not in (PLAYER_1, PLAYER_2):
            return
        self._pass_history[player].append(is_pass)
        self._turn_counted_planet_agg[player] = False
        self._turn_counted_fleet_agg[player] = False

        opp = PLAYER_2 if player == PLAYER_1 else PLAYER_1
        my_prod = self._prev_prod[player]
        tot_prod = my_prod + self._prev_prod[opp]
        my_ships = self._prev_ships[player]
        tot_ships = my_ships + self._prev_ships[opp]
        is_ahead = (
            (tot_prod > 0.0 and (my_prod / tot_prod) >= 0.60)
            or (tot_ships > 0.0 and (my_ships / tot_ships) >= 0.60)
        )
        if is_ahead:
            self._ahead_turns[player] += 1
            if is_pass:
                self._ahead_pass_turns[player] += 1

    def before_action(self, env, player: int, action_id: int) -> None:
        """Record turn & applied-action metrics right before env.act(action_id)."""
        if player not in (PLAYER_1, PLAYER_2):
            return
        act = int(action_id)
        self._record_turn(player, 1 if act == 0 else 0)

        if act <= 0 or act >= self.cfg.total_num_actions:
            return

        offset = act - 1
        pair_count = self.cfg.pair_action_count
        num_pcts = max(1, self.cfg.num_send_pcts)
        send_block = num_pcts * pair_count
        is_redirect = offset >= send_block
        if is_redirect and not self.cfg.enable_fleet_redirection:
            return
        layer = offset // pair_count
        rem = (offset - send_block) if is_redirect else (offset % pair_count)

        cells = self.cfg.grid_cells
        src_cell = rem // cells
        dst_cell = rem % cells

        planets = env.get_planets()
        fleets = env.get_fleets()
        if self.cfg.obs_mode == "entity":
            if dst_cell < 0 or dst_cell >= len(planets):
                return
            target = planets[dst_cell]
            if is_redirect:
                fr_fleets = [fl for fl in fleets if int(fl["owner"]) == player]
                fr_fleets.sort(key=lambda fl: (-float(fl["ships"]), int(fl.get("id", 0))))
                if 0 <= src_cell < len(fr_fleets):
                    self._record_applied_action(
                        player=player,
                        target=target,
                        source=None,
                        ships_sent=float(fr_fleets[src_cell]["ships"]),
                        is_redirect=True,
                        fleets=fleets,
                        step_count=int(env.step_count()),
                    )
                return
            if src_cell < 0 or src_cell >= len(planets):
                return
            source = planets[src_cell]
            if int(source["owner"]) != player or int(source["id"]) == int(target["id"]):
                return
            src_ships = float(source["ships"])
            if src_ships <= 0.0:
                return
            send_ratio = self.cfg.send_ratio if num_pcts <= 1 else (layer + 1) / float(num_pcts)
            scaled = src_ships * send_ratio
            ships_to_send = float(math.floor(src_ships if src_ships < scaled else scaled))
            if ships_to_send < self.cfg.min_send_ships or ships_to_send <= 0.0:
                return
            self._record_applied_action(
                player=player,
                target=target,
                source=source,
                ships_sent=ships_to_send,
                is_redirect=False,
                fleets=fleets,
                step_count=int(env.step_count()),
            )
            return

        target = None
        for p in planets:
            if _world_to_cell(float(p["x"]), float(p["y"]), self.cfg) == dst_cell:
                target = p
                break
        if target is None:
            return

        if is_redirect:
            redirected_count = 0
            redirected_ships = 0.0
            for fl in fleets:
                if int(fl["owner"]) != player:
                    continue
                if _world_to_cell(float(fl["x"]), float(fl["y"]), self.cfg) == src_cell:
                    redirected_count += 1
                    redirected_ships += float(fl["ships"])
            if redirected_count > 0:
                self._record_applied_action(
                    player=player,
                    target=target,
                    source=None,
                    ships_sent=redirected_ships,
                    is_redirect=True,
                    fleets=fleets,
                    step_count=int(env.step_count()),
                )
            return

        # Planet send action
        source = None
        for p in planets:
            if int(p["owner"]) == player and _world_to_cell(float(p["x"]), float(p["y"]), self.cfg) == src_cell:
                source = p
                break
        if source is None or int(source["id"]) == int(target["id"]):
            return
        src_ships = float(source["ships"])
        if src_ships <= 0.0:
            return
        send_ratio = min(1.0, max(0.0, self.cfg.send_ratio if num_pcts <= 1 else (layer + 1) / float(num_pcts)))
        scaled = src_ships * send_ratio
        ships_to_send = float(math.floor(src_ships if src_ships < scaled else scaled))
        if ships_to_send < self.cfg.min_send_ships or ships_to_send <= 0.0:
            return

        self._record_applied_action(
            player=player,
            target=target,
            source=source,
            ships_sent=ships_to_send,
            send_ratio=send_ratio,
            is_redirect=False,
            fleets=fleets,
            step_count=int(env.step_count()),
        )

    def _record_applied_action(
        self,
        player: int,
        target: dict,
        source: Optional[dict],
        ships_sent: float,
        is_redirect: bool,
        fleets: Sequence[dict],
        step_count: int,
        send_ratio: Optional[float] = None,
    ) -> None:
        opp = PLAYER_2 if player == PLAYER_1 else PLAYER_1
        self._non_pass[player] += 1
        if is_redirect:
            self._redirects[player] += 1

        tgt_owner = int(target["owner"])
        tgt_id = int(target["id"])
        if tgt_owner == PLAYER_NEUTRAL:
            self._target_neutral[player] += 1
        elif tgt_owner == opp:
            self._target_enemy[player] += 1
            if is_redirect:
                if not self._turn_counted_fleet_agg[player]:
                    self._turn_counted_fleet_agg[player] = True
                    self._fleet_aggression_moves[player] += 1
            elif source is not None:
                if not self._turn_counted_planet_agg[player]:
                    self._turn_counted_planet_agg[player] = True
                    self._planet_aggression_moves[player] += 1
        elif tgt_owner == player:
            self._target_reinforce[player] += 1
            is_under_attack = any(
                int(fl["owner"]) == opp and int(fl["target_id"]) == tgt_id
                for fl in fleets
            )
            if is_under_attack:
                self._target_defend[player] += 1
            elif source is not None:
                opp_home_pos = self._home_pos.get(opp)
                if opp_home_pos is not None:
                    d_src = (float(source["x"]) - opp_home_pos[0]) ** 2 + (float(source["y"]) - opp_home_pos[1]) ** 2
                    d_tgt = (float(target["x"]) - opp_home_pos[0]) ** 2 + (float(target["y"]) - opp_home_pos[1]) ** 2
                    if d_tgt < d_src - 1e-6:
                        self._target_forward_relay[player] += 1

        if not is_redirect and source is not None:
            self._planet_sends[player] += 1
            if send_ratio is not None:
                self._send_frac_sum[player] += min(1.0, max(0.0, float(send_ratio)))
            else:
                src_ships = float(source["ships"])
                if src_ships > 1e-6:
                    self._send_frac_sum[player] += min(1.0, max(0.0, ships_sent / src_ships))
            if (
                step_count < self._early_steps
                and self._home_id.get(opp) is not None
                and tgt_id == self._home_id[opp]
            ):
                self._early_home_rush_ships[player] += ships_sent

    def after_step(self, env) -> None:
        """Update per-tick counters right after env.act(action_id)."""
        step_count = int(env.step_count())
        done = bool(env.is_terminal())
        planets = env.get_planets()
        fleets = env.get_fleets()

        p1_alive = False
        p2_alive = False
        p1_prod = 0.0
        p2_prod = 0.0
        p1_p_ships = 0.0
        p2_p_ships = 0.0
        p1_planets: List[dict] = []
        p2_planets: List[dict] = []

        first_cap = self._first_capturer
        first_step = self._first_capture_step
        planet_owner: Dict[int, int] = {}
        for p in planets:
            own = int(p["owner"])
            pid = int(p["id"])
            planet_owner[pid] = own
            if own == PLAYER_1:
                p1_alive = True
                p1_prod += float(p["production"])
                p1_p_ships += float(p["ships"])
                p1_planets.append(p)
                if pid in first_cap and first_cap[pid] == 0:
                    first_cap[pid] = PLAYER_1
                    first_step[pid] = step_count
            elif own == PLAYER_2:
                p2_alive = True
                p2_prod += float(p["production"])
                p2_p_ships += float(p["ships"])
                p2_planets.append(p)
                if pid in first_cap and first_cap[pid] == 0:
                    first_cap[pid] = PLAYER_2
                    first_step[pid] = step_count

        p1_f_ships = 0.0
        p2_f_ships = 0.0
        p1_atk_ships = 0.0
        p2_atk_ships = 0.0
        for fl in fleets:
            own = int(fl["owner"])
            sh = float(fl["ships"])
            tgt_own = planet_owner.get(int(fl["target_id"]), PLAYER_NEUTRAL)
            if own == PLAYER_1:
                p1_alive = True
                p1_f_ships += sh
                if tgt_own == PLAYER_2:
                    p1_atk_ships += sh
            elif own == PLAYER_2:
                p2_alive = True
                p2_f_ships += sh
                if tgt_own == PLAYER_1:
                    p2_atk_ships += sh

        self._p1_alive_last = p1_alive
        self._p2_alive_last = p2_alive

        # Snapshot own-half cheap neutrals (payback <= 20s) still uncaptured at early checkpoint
        if (not self._early_snapshot_taken) and (step_count >= self._early_steps or done):
            self._early_snapshot_taken = True
            left_p1 = 0.0
            left_p2 = 0.0
            for pid, (prod, payback, half_owner) in self._neutral_meta.items():
                if first_cap[pid] == 0 and payback <= 20.0:
                    if half_owner == PLAYER_1:
                        left_p1 += prod
                    elif half_owner == PLAYER_2:
                        left_p2 += prod
            self._early_cheap_left[PLAYER_1] = left_p1
            self._early_cheap_left[PLAYER_2] = left_p2

        # Ships-in-flight share
        p1_tot = p1_p_ships + p1_f_ships
        if p1_tot > 1e-6:
            self._flight_share_sum[PLAYER_1] += p1_f_ships / p1_tot
            self._flight_share_ticks[PLAYER_1] += 1
        p2_tot = p2_p_ships + p2_f_ships
        if p2_tot > 1e-6:
            self._flight_share_sum[PLAYER_2] += p2_f_ships / p2_tot
            self._flight_share_ticks[PLAYER_2] += 1

        # Rear-planet ship share
        if p1_planets and p2_planets:
            if len(p1_planets) >= 2 and p1_p_ships > 1e-6:
                dists = [
                    min((float(u["x"]) - float(v["x"])) ** 2 + (float(u["y"]) - float(v["y"])) ** 2 for v in p2_planets)
                    for u in p1_planets
                ]
                s_dists = sorted(dists)
                n = len(s_dists)
                med = 0.5 * (s_dists[n // 2 - 1] + s_dists[n // 2]) if n % 2 == 0 else s_dists[n // 2]
                rear_ships = sum(float(u["ships"]) for u, d in zip(p1_planets, dists) if d > med + 1e-6)
                self._rear_share_sum[PLAYER_1] += rear_ships / p1_p_ships
                self._rear_share_ticks[PLAYER_1] += 1
            if len(p2_planets) >= 2 and p2_p_ships > 1e-6:
                dists = [
                    min((float(u["x"]) - float(v["x"])) ** 2 + (float(u["y"]) - float(v["y"])) ** 2 for v in p1_planets)
                    for u in p2_planets
                ]
                s_dists = sorted(dists)
                n = len(s_dists)
                med = 0.5 * (s_dists[n // 2 - 1] + s_dists[n // 2]) if n % 2 == 0 else s_dists[n // 2]
                rear_ships = sum(float(u["ships"]) for u, d in zip(p2_planets, dists) if d > med + 1e-6)
                self._rear_share_sum[PLAYER_2] += rear_ships / p2_p_ships
                self._rear_share_ticks[PLAYER_2] += 1

        tot_prod = p1_prod + p2_prod
        self._p1_prod_share_hist.append((p1_prod / tot_prod) if tot_prod > 1e-6 else 0.5)
        self._prev_prod[PLAYER_1] = p1_prod
        self._prev_prod[PLAYER_2] = p2_prod
        self._prev_ships[PLAYER_1] = p1_tot
        self._prev_ships[PLAYER_2] = p2_tot

        # Surplus attack utilization & zero-pressure stall tracking
        # Unified trigger: ship_surplus >= 10, prod_surplus >= 1, opp_planets > 0 (plus v > 0.50 for belief metrics)
        for p, my_tot, opp_tot, my_prod, opp_prod, opp_planets, atk_ships in (
            (PLAYER_1, p1_tot, p2_tot, p1_prod, p2_prod, p2_planets, p1_atk_ships),
            (PLAYER_2, p2_tot, p1_tot, p2_prod, p1_prod, p1_planets, p2_atk_ships),
        ):
            if not opp_planets:
                self._win_cur_zero_streak[p] = 0
                self._win_consec_ticks[p] = 0
                self._obj_cur_zero_streak[p] = 0
                self._obj_consec_ticks[p] = 0
                continue

            surplus = my_tot - opp_tot
            prod_surplus = my_prod - opp_prod
            v_own = self._last_val[p]
            obj_ahead = (surplus >= 10.0) and (prod_surplus >= 1.0 - 1e-6)
            win_ahead = obj_ahead and (v_own is not None and v_own > 0.50)
            surplus_ratio = min(1.0, atk_ships / surplus) if obj_ahead else 0.0
            zero_atk = atk_ships <= 1e-6

            if win_ahead:
                self._win_ticks[p] += 1
                self._win_surplus_atk_sum[p] += surplus_ratio
                self._win_consec_ticks[p] += 1
                if self._win_first_sustained_step[p] is None and self._win_consec_ticks[p] >= self._sustained_ticks:
                    self._win_first_sustained_step[p] = max(0, step_count - self._sustained_ticks + 1)
                if zero_atk:
                    self._win_zero_atk_ticks[p] += 1
                    self._win_cur_zero_streak[p] += 1
                    if self._win_cur_zero_streak[p] > self._win_max_zero_streak[p]:
                        self._win_max_zero_streak[p] = self._win_cur_zero_streak[p]
                else:
                    self._win_cur_zero_streak[p] = 0
            else:
                self._win_cur_zero_streak[p] = 0
                self._win_consec_ticks[p] = 0

            if obj_ahead:
                self._obj_ticks[p] += 1
                self._obj_surplus_atk_sum[p] += surplus_ratio
                self._obj_consec_ticks[p] += 1
                if self._obj_first_sustained_step[p] is None and self._obj_consec_ticks[p] >= self._sustained_ticks:
                    self._obj_first_sustained_step[p] = max(0, step_count - self._sustained_ticks + 1)
                if zero_atk:
                    self._obj_zero_atk_ticks[p] += 1
                    self._obj_cur_zero_streak[p] += 1
                    if self._obj_cur_zero_streak[p] > self._obj_max_zero_streak[p]:
                        self._obj_max_zero_streak[p] = self._obj_cur_zero_streak[p]
                else:
                    self._obj_cur_zero_streak[p] = 0
            else:
                self._obj_cur_zero_streak[p] = 0
                self._obj_consec_ticks[p] = 0

    def finalize(self, env) -> Tuple[Dict[int, Dict[str, float]], Dict[str, float]]:
        """Finalize and return (metrics_by_player, selfplay_summary)."""
        final_step = max(1, int(env.step_count()))
        score_p1 = float(env.eval_score(False))
        if score_p1 > 0.0:
            winner = PLAYER_1
        elif score_p1 < 0.0:
            winner = PLAYER_2
        else:
            winner = -1
        ended_by_timeout = (
            self._p1_alive_last
            and self._p2_alive_last
            and int(env.step_count()) >= self.cfg.max_episode_steps
        )

        half_step = final_step // 2
        hist = self._p1_prod_share_hist
        idx_10s = min(len(hist) - 1, max(0, self._early_steps - 1)) if hist else 0
        idx_half = (len(hist) // 2) if hist else 0
        p1_share_10s = float(hist[idx_10s]) if hist else 0.5
        p1_share_half = float(hist[idx_half]) if hist else 0.5

        by_player: Dict[int, Dict[str, float]] = {}
        for p in (PLAYER_1, PLAYER_2):
            opp = PLAYER_2 if p == PLAYER_1 else PLAYER_1
            m: Dict[str, float] = {}

            # A. Opening & Expansion Economy
            early_prod = 0.0
            total_cap_prod = 0.0
            late_cap_prod = 0.0
            stolen_prod = 0.0
            early_paybacks: List[float] = []
            for pid, (prod, payback, half_owner) in self._neutral_meta.items():
                cap_by = self._first_capturer[pid]
                cap_step = self._first_capture_step[pid]
                if cap_by == p:
                    total_cap_prod += prod
                    if cap_step <= self._early_steps:
                        early_prod += prod
                    if cap_step <= self._early_payback_steps and math.isfinite(payback):
                        early_paybacks.append(payback)
                    if cap_step > half_step:
                        late_cap_prod += prod
                elif cap_by == opp and half_owner == p:
                    stolen_prod += prod

            m["early_neutral_prod_taken"] = float(early_prod)
            m["early_cheap_neutrals_left"] = float(self._early_cheap_left[p])
            if early_paybacks:
                m["mean_capture_payback_sec"] = float(sum(early_paybacks) / len(early_paybacks))
            m["early_home_rush_ships"] = float(self._early_home_rush_ships[p])
            m["stolen_own_half_prod"] = float(stolen_prod)
            if total_cap_prod > 1e-6:
                m["late_neutral_capture_share"] = float(late_cap_prod / total_cap_prod)

            # B. Action Mix & Tempo
            ph = self._pass_history[p]
            n_turns = len(ph)
            if n_turns > 0:
                i1 = max(1, int(round(0.25 * n_turns)))
                i2 = max(i1, int(round(0.65 * n_turns)))
                seg_open = ph[:i1]
                seg_mid = ph[i1:i2]
                seg_late = ph[i2:]
                if seg_open:
                    m["pass_rate_opening"] = float(sum(seg_open) / len(seg_open))
                if seg_mid:
                    m["pass_rate_mid"] = float(sum(seg_mid) / len(seg_mid))
                if seg_late:
                    m["pass_rate_late"] = float(sum(seg_late) / len(seg_late))
                m["planet_aggression"] = float(self._planet_aggression_moves[p] / n_turns)
                m["fleet_aggression"] = float(self._fleet_aggression_moves[p] / n_turns)

            if self._ahead_turns[p] > 0:
                m["pass_rate_when_ahead"] = float(self._ahead_pass_turns[p] / self._ahead_turns[p])

            np_cnt = self._non_pass[p]
            if np_cnt > 0:
                m["target_neutral_share"] = float(self._target_neutral[p] / np_cnt)
                m["target_enemy_share"] = float(self._target_enemy[p] / np_cnt)
                m["target_reinforce_share"] = float(self._target_reinforce[p] / np_cnt)
                m["target_defend_share"] = float(self._target_defend[p] / np_cnt)
                m["target_forward_relay_share"] = float(self._target_forward_relay[p] / np_cnt)
                if self.cfg.enable_fleet_redirection:
                    m["redirect_share"] = float(self._redirects[p] / np_cnt)

            if self._planet_sends[p] > 0:
                m["send_fraction_mean"] = float(self._send_frac_sum[p] / self._planet_sends[p])

            # C. Force Allocation & Positional Efficiency
            if self._rear_share_ticks[p] > 0:
                m["rear_planet_ship_share"] = float(self._rear_share_sum[p] / self._rear_share_ticks[p])
            if self._flight_share_ticks[p] > 0:
                m["ships_in_flight_share"] = float(self._flight_share_sum[p] / self._flight_share_ticks[p])
            m["prod_share_at_10s"] = p1_share_10s if p == PLAYER_1 else (1.0 - p1_share_10s)
            m["prod_share_at_half"] = p1_share_half if p == PLAYER_1 else (1.0 - p1_share_half)

            # D. Game Decisiveness & Endgame Pressure / Stalling
            m["timeout_rate"] = 1.0 if ended_by_timeout else 0.0
            if winner == p:
                m["avg_win_steps"] = float(final_step)
            elif winner != -1:
                m["avg_loss_steps"] = float(final_step)

            tick_s = max(float(self.cfg.tick_seconds), 1e-6)
            if self._win_ticks[p] > 0:
                m["surplus_attack_frac"] = float(self._win_surplus_atk_sum[p] / self._win_ticks[p])
                m["win_zero_attack_frac"] = float(self._win_zero_atk_ticks[p] / self._win_ticks[p])
            if self._win_first_sustained_step[p] is not None:
                max_streak_s = float(self._win_max_zero_streak[p]) * tick_s
                m["win_max_zero_attack_streak_s"] = max_streak_s
                m["win_stall_game_rate"] = 1.0 if (max_streak_s >= 6.0 or ended_by_timeout) else 0.0
                m["win_timeout_rate"] = 1.0 if ended_by_timeout else 0.0
                m["win_time_to_convert_s"] = float(max(0, final_step - self._win_first_sustained_step[p])) * tick_s

            if self._obj_ticks[p] > 0:
                m["obj_surplus_attack_frac"] = float(self._obj_surplus_atk_sum[p] / self._obj_ticks[p])
                m["obj_zero_attack_frac"] = float(self._obj_zero_atk_ticks[p] / self._obj_ticks[p])
            if self._obj_first_sustained_step[p] is not None:
                obj_streak_s = float(self._obj_max_zero_streak[p]) * tick_s
                m["obj_max_zero_attack_streak_s"] = obj_streak_s
                m["obj_stall_game_rate"] = 1.0 if (obj_streak_s >= 6.0 or ended_by_timeout) else 0.0
                m["obj_timeout_rate"] = 1.0 if ended_by_timeout else 0.0
                m["obj_time_to_convert_s"] = float(max(0, final_step - self._obj_first_sustained_step[p])) * tick_s

            by_player[p] = m

        # Self-play symmetric summary (exact LightZero convention)
        summary: Dict[str, float] = {}
        all_keys = set(by_player[PLAYER_1].keys()) | set(by_player[PLAYER_2].keys())
        for k in sorted(all_keys):
            vals = [by_player[p][k] for p in (PLAYER_1, PLAYER_2) if k in by_player[p]]
            if vals:
                summary[k] = float(sum(vals) / len(vals))
        if winner == PLAYER_1:
            summary["p1_win_rate"] = 1.0
        elif winner == PLAYER_2:
            summary["p1_win_rate"] = 0.0
        else:
            summary["p1_win_rate"] = 0.5

        return by_player, summary


def compute_sgf_action0_rate(sgf_path: Path) -> Optional[float]:
    """Compute exact action-0 (PASS) taken rate across all moves in an SGF file."""
    if not sgf_path.is_file():
        return None
    total_moves = 0
    action0_moves = 0
    with sgf_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            for m in _MOVE_RE.finditer(line):
                tok = m.group(2).strip()
                total_moves += 1
                if tok == "0" or tok.upper() == "PASS":
                    action0_moves += 1
    if total_moves == 0:
        return None
    return float(action0_moves / total_moves)


def _record_ms_token_in_tracker(tracker: GalconBehaviorTracker, env, player: int, tok: str) -> None:
    """Record a multiselect token ('MS<tgt>_<pct>_<hex_pm>_<hex_fm>' or 'PASS') in GalconBehaviorTracker."""
    s = tok.strip()
    if not s or s == "0" or s.upper() == "PASS":
        tracker.before_action(env, player, 0)
        return
    if len(s) >= 4 and s[:2].upper() == "MS":
        parts = s[2:].split("_")
        if len(parts) == 4:
            try:
                tgt = int(parts[0])
                pct_int = int(parts[1])
                pmask = int(parts[2], 16)
                fmask = int(parts[3], 16)
            except ValueError:
                return
            tracker._record_turn(player, 0)
            planets = env.get_planets()
            fleets = env.get_fleets()
            if 0 <= tgt < len(planets):
                target = planets[tgt]
                step_count = int(env.step_count())
                ratio = max(0.01, min(1.0, float(pct_int) / 100.0))
                for i in range(min(len(planets), 64)):
                    if (pmask & (1 << i)) == 0 or i == tgt:
                        continue
                    src = planets[i]
                    if int(src["owner"]) != player:
                        continue
                    src_ships = float(src["ships"])
                    ships_to_send = float(math.floor(min(src_ships, src_ships * ratio)))
                    if ships_to_send >= tracker.cfg.min_send_ships and ships_to_send > 0.0:
                        tracker._record_applied_action(
                            player=player,
                            target=target,
                            source=src,
                            ships_sent=ships_to_send,
                            is_redirect=False,
                            fleets=fleets,
                            step_count=step_count,
                        )
                if fmask != 0 and tracker.cfg.enable_fleet_redirection:
                    fr_fleets = [fl for fl in fleets if int(fl["owner"]) == player]
                    fr_fleets.sort(key=lambda fl: (-float(fl["ships"]), int(fl.get("id", 0))))
                    for slot in range(min(len(fr_fleets), 64)):
                        if (fmask & (1 << slot)) == 0:
                            continue
                        tracker._record_applied_action(
                            player=player,
                            target=target,
                            source=None,
                            ships_sent=float(fr_fleets[slot]["ships"]),
                            is_redirect=True,
                            fleets=fleets,
                            step_count=step_count,
                        )
            return


def _extract_value_symmetry_from_lines(lines: Sequence[str]) -> Dict[str, float]:
    """Compute B-vs-W value anti-symmetry metrics across simultaneous (B, W) tick pairs.

    In MiniZero simultaneous SGFs, both ``B`` and ``W`` record MCTS root ``V[...]`` in
    P1 (``B``) perspective on the exact same pre-tick board state, so ``B_own = +V_B``
    and ``W_own = -V_W``, giving ``B_own + W_own = V_B - V_W``.
    """
    abs_sum = 0.0
    signed_sum = 0.0
    n_pairs = 0
    mid_abs_sum = 0.0
    n_mid = 0
    for ln in lines:
        mvals = _MOVE_VAL_RE.findall(ln)
        for i in range(0, len(mvals) - 1, 2):
            c1, v1s = mvals[i]
            c2, v2s = mvals[i + 1]
            if c1 != "B" or c2 != "W":
                continue
            try:
                vb = float(v1s)
                vw = float(v2s)
            except ValueError:
                continue
            if not (math.isfinite(vb) and math.isfinite(vw)):
                continue
            diff = vb - vw
            ad = abs(diff)
            abs_sum += ad
            signed_sum += diff
            n_pairs += 1
            if max(abs(vb), abs(vw)) <= 0.85:
                mid_abs_sum += ad
                n_mid += 1
    out: Dict[str, float] = {}
    if n_pairs > 0:
        out["value_antisym_mae"] = float(abs_sum / n_pairs)
        out["value_antisym_bias"] = float(signed_sum / n_pairs)
    if n_mid > 0:
        out["value_antisym_midgame_mae"] = float(mid_abs_sum / n_mid)
    return out


def compute_sgf_value_symmetry(sgf_path: Path) -> Dict[str, float]:
    """Compute cross-perspective MCTS value anti-symmetry metrics directly from an SGF file."""
    if not sgf_path.is_file():
        return {}
    lines = [ln.strip() for ln in sgf_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return {}
    return _extract_value_symmetry_from_lines(lines)


def analyze_sgf_file(
    sgf_path: Path,
    env,
    cfg: Optional[GalconMetricsConfig] = None,
    max_replay_games: int = 32,
) -> Tuple[Optional[float], Dict[str, float]]:
    """Compute exact action0_taken_rate + full self-play Galcon behavioral metrics from an SGF file.

    Action-0 taken rate is computed across 100% of moves in the SGF file.
    Full behavioral metrics are computed by replaying up to ``max_replay_games``
    evenly-strided games with ``SD[<seed>]`` through ``env`` (C++ sim_core).
    """
    if not sgf_path.is_file():
        return None, {}

    lines = [ln.strip() for ln in sgf_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    if not lines:
        return None, {}

    total_moves = 0
    action0_moves = 0
    replayable: List[Tuple[int, List[Tuple[int, str, Optional[float]]]]] = []
    for ln in lines:
        moves: List[Tuple[int, str, Optional[float]]] = []
        for m in _MOVE_WITH_VAL_RE.finditer(ln):
            pl = PLAYER_1 if m.group(1) == "B" else PLAYER_2
            tok = m.group(2).strip()
            val_p1: Optional[float] = None
            if m.group(3) is not None:
                try:
                    vf = float(m.group(3))
                    if math.isfinite(vf):
                        val_p1 = vf
                except ValueError:
                    pass
            moves.append((pl, tok, val_p1))
        total_moves += len(moves)
        action0_moves += sum(1 for _, tok, _ in moves if tok == "0" or tok.upper() == "PASS")
        sd_m = _SD_RE.search(ln)
        if sd_m is not None and moves:
            replayable.append((int(sd_m.group(1)), moves))

    action0_rate = float(action0_moves / total_moves) if total_moves > 0 else None
    val_sym_metrics = _extract_value_symmetry_from_lines(lines)

    if not replayable or env is None:
        return action0_rate, val_sym_metrics

    # Evenly-strided sample if more games than max_replay_games
    if max_replay_games > 0 and len(replayable) > max_replay_games:
        step = len(replayable) / float(max_replay_games)
        selected = [replayable[int(i * step)] for i in range(max_replay_games)]
    else:
        selected = replayable

    tracker = GalconBehaviorTracker(cfg=cfg)
    pools: Dict[str, List[float]] = {}
    for map_seed, moves in selected:
        env.reset_seed(map_seed)
        tracker.reset(env)
        for _player_hint, tok, val_p1 in moves:
            if env.is_terminal():
                break
            cur = int(env.turn())
            if val_p1 is not None:
                tracker.record_value(cur, val_p1 if cur == PLAYER_1 else -val_p1)
            if tok.isdigit():
                act_id = int(tok)
                tracker.before_action(env, cur, act_id)
                if not env.act(act_id):
                    break
            else:
                _record_ms_token_in_tracker(tracker, env, cur, tok)
                if not env.act_str(cur, tok):
                    break
            if not (hasattr(env, "has_pending_action") and env.has_pending_action()):
                tracker.after_step(env)
        _, summary = tracker.finalize(env)
        for k, v in summary.items():
            if math.isfinite(v):
                pools.setdefault(k, []).append(float(v))

    behavior_means = {k: float(sum(vs) / len(vs)) for k, vs in sorted(pools.items()) if vs}
    behavior_means.update(val_sym_metrics)
    return action0_rate, behavior_means
