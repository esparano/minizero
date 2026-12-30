#!/usr/bin/env python3
"""Evaluate a MiniZero Galcon model (.pt) against galcon-bot-arena benchmark bots.

Zero LightZero dependency — uses ONLY MiniZero (build/galcon/minizero_galcon + minizero_py)
and galcon-bot-arena (galcon_bot_arena.bots + galcon_bot_arena.sim).

Usage:
    PYTHONPATH=. python3 tools/eval_galcon_bots.py \
        --model path/to/weight_iter_N.pt \
        --cfg cfg/galcon_gaz.cfg \
        --opponents random,expand,sparky,waffleopt \
        --num-seeds 8 \
        --simulations 50
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.bots import list_bots, make_bot
from galcon_bot_arena.sim.sim import Fleet as ArenaFleet
from galcon_bot_arena.sim.sim import GalconSim, Planet as ArenaPlanet, RedirOrder, SendOrder


@dataclass(frozen=True)
class ArenaSimSpec:
    """Galcon ruleset parameters used to mirror MiniZero's environment into galcon-bot-arena."""

    grid_w: int = 8
    grid_h: int = 8
    grid_square_size: float = 25.0
    max_x: float = 100.0
    max_y: float = 100.0
    fleet_speed: float = 40.0
    tick_dt: float = 0.25
    max_ticks: int = 100
    allow_redirect: bool = False
    simultaneous_moves: bool = True
    physics_substeps: int = 5
    send_ratio: float = 0.5
    num_send_pcts: int = 1
    obs_mode: str = "grid"
    max_planets: int = 64
    max_fleets_per_side: int = 50
    sampled_action_size: int = 8

    @property
    def grid_cells(self) -> int:
        return self.grid_w * self.grid_h

    @property
    def num_slots(self) -> int:
        return self.max_planets if self.obs_mode == "entity" else self.grid_cells

    @property
    def pair_action_count(self) -> int:
        return self.num_slots * self.num_slots

    @classmethod
    def from_cfg(cls, cfg_path: Optional[Path]) -> "ArenaSimSpec":
        if cfg_path is None:
            return cls()
        kv: Dict[str, str] = {}
        for raw in Path(cfg_path).read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()

        def _i(key: str, default: int) -> int:
            return int(round(float(kv[key]))) if key in kv else default

        def _f(key: str, default: float) -> float:
            return float(kv[key]) if key in kv else default

        def _b(key: str, default: bool) -> bool:
            if key not in kv:
                return default
            return kv[key].lower() in ("1", "true", "yes", "on")

        sq = _f("env_galcon_grid_square_size", 25.0)
        max_x = _f("env_galcon_grid_max_x", 100.0)
        max_y = _f("env_galcon_grid_max_y", 100.0)
        if not math.isfinite(sq) or sq <= 0.0:
            raise ValueError(f"env_galcon_grid_square_size must be finite and > 0 (got {sq})")

        def _validated_cells(max_val: float, name: str) -> int:
            if not math.isfinite(max_val) or max_val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0 (got {max_val})")
            exact = (2.0 * max_val) / sq
            rounded = round(exact)
            tol = 1e-5 * max(1.0, abs(rounded))
            if rounded < 1 or abs(exact - rounded) > tol:
                raise ValueError(
                    f"2 * {name} ({2.0 * max_val}) must be an exact positive integer multiple of "
                    f"env_galcon_grid_square_size ({sq}), got ratio {exact}"
                )
            return int(rounded)

        obs_mode = kv.get("env_galcon_obs_mode", "grid").strip().lower()
        max_planets = max(2, min(64, _i("env_galcon_max_planets", 64)))
        max_fleets_per_side = max(1, _i("env_galcon_max_fleets_per_side", 50))
        if obs_mode == "entity":
            grid_w = max(1, int(round((2.0 * max_x) / sq))) if sq > 0.0 else 8
            grid_h = max(1, int(round((2.0 * max_y) / sq))) if sq > 0.0 else 8
        else:
            grid_w = _validated_cells(max_x, "env_galcon_grid_max_x")
            grid_h = _validated_cells(max_y, "env_galcon_grid_max_y")
        return cls(
            grid_w=grid_w,
            grid_h=grid_h,
            grid_square_size=sq,
            max_x=max_x,
            max_y=max_y,
            fleet_speed=_f("env_galcon_fleet_speed", 40.0),
            tick_dt=_f("env_galcon_tick_seconds", 0.25),
            max_ticks=_i("env_galcon_max_episode_steps", 100),
            allow_redirect=_b("env_galcon_enable_fleet_redirection", False),
            simultaneous_moves=_b("env_galcon_simultaneous_moves", True),
            physics_substeps=_i("env_galcon_physics_substeps", 5),
            send_ratio=_f("env_galcon_send_ratio", 0.5),
            num_send_pcts=max(1, _i("env_galcon_num_send_pcts", 1)),
            obs_mode=obs_mode,
            max_planets=max_planets,
            max_fleets_per_side=max_fleets_per_side,
            sampled_action_size=max(1, _i("actor_sampled_action_size", 8)),
        )


def action_id_to_token(act_id: int, spec: ArenaSimSpec) -> str:
    """Format a MiniZero action_id into an explicit cross-ruleset token (always with @<pct> on sends)."""
    if act_id <= 0:
        return "PASS"
    slots = spec.num_slots
    pair_count = spec.pair_action_count
    send_block = spec.num_send_pcts * pair_count
    offset = act_id - 1
    if spec.obs_mode == "entity":
        if offset >= send_block:
            rem = offset - send_block
            return f"PR{rem // slots}->{rem % slots}"
        layer = offset // pair_count
        rem = offset % pair_count
        pct_int = (
            int(round(spec.send_ratio * 100.0))
            if spec.num_send_pcts <= 1
            else int(round((layer + 1) * 100.0 / float(spec.num_send_pcts)))
        )
        return f"PS{rem // slots}->{rem % slots}@{pct_int}"
    layer = offset // pair_count
    rem = offset % pair_count
    src_cell = rem // slots
    dst_cell = rem % slots
    sx, sy = src_cell % spec.grid_w, src_cell // spec.grid_w
    dx, dy = dst_cell % spec.grid_w, dst_cell // spec.grid_w
    if layer >= spec.num_send_pcts:
        return f"R{sx},{sy}->{dx},{dy}"
    if spec.num_send_pcts <= 1:
        pct_int = int(round(spec.send_ratio * 100.0))
    else:
        pct_int = int(round((layer + 1) * 100.0 / float(spec.num_send_pcts)))
    return f"S{sx},{sy}->{dx},{dy}@{pct_int}"


def token_to_action_id(tok: str, spec: ArenaSimSpec) -> int:
    """Parse a console token ('PASS', 'S...', 'R...', 'PS...', 'PR...', 'MS...', or int) into spec's action_id."""
    s = tok.strip()
    if s.upper() == "PASS" or s == "0":
        return 0
    if len(s) >= 4 and s[:2].upper() == "MS":
        return -1
    if len(s) >= 4 and s[0] in ("P", "p") and s[1] in ("S", "s", "R", "r") and "->" in s:
        is_redir = s[1] in ("R", "r")
        src_s, dst_rest = s[2:].split("->", 1)
        pct_val: Optional[float] = None
        if "@" in dst_rest:
            dst_s, pct_s = dst_rest.split("@", 1)
            pct_val = float(pct_s)
        else:
            dst_s = dst_rest
        src_i = int(src_s)
        dst_i = int(dst_s)
        slots = spec.num_slots
        pair_count = spec.pair_action_count
        if is_redir:
            return 1 + spec.num_send_pcts * pair_count + src_i * slots + dst_i
        if spec.num_send_pcts <= 1:
            return 1 + src_i * slots + dst_i
        if pct_val is None:
            pct_val = spec.send_ratio * 100.0
        pct_idx = int(round(pct_val * spec.num_send_pcts / 100.0)) - 1
        pct_idx = max(0, min(spec.num_send_pcts - 1, pct_idx))
        return 1 + pct_idx * pair_count + src_i * slots + dst_i
    if s[0] in ("S", "s", "R", "r") and "->" in s:
        is_redir = s[0] in ("R", "r")
        src_s, dst_rest = s[1:].split("->", 1)
        pct_val: Optional[float] = None
        if "@" in dst_rest:
            dst_s, pct_s = dst_rest.split("@", 1)
            pct_val = float(pct_s)
        else:
            dst_s = dst_rest
        sx, sy = (int(v) for v in src_s.split(","))
        dx, dy = (int(v) for v in dst_s.split(","))
        grid_w = spec.grid_w
        cells = spec.grid_cells
        pair_count = spec.pair_action_count
        src_cell = sy * grid_w + sx
        dst_cell = dy * grid_w + dx
        if is_redir:
            return 1 + spec.num_send_pcts * pair_count + src_cell * cells + dst_cell
        if spec.num_send_pcts <= 1:
            return 1 + src_cell * cells + dst_cell
        if pct_val is None:
            pct_val = spec.send_ratio * 100.0
        pct_idx = int(round(pct_val * spec.num_send_pcts / 100.0)) - 1
        pct_idx = max(0, min(spec.num_send_pcts - 1, pct_idx))
        return 1 + pct_idx * pair_count + src_cell * cells + dst_cell
    return int(s)


def resolve_arena_bots(spec: Optional[str | Sequence[str]] = "all") -> List[str]:
    """Delegate default benchmark bot lists to galcon-bot-arena's registry (list_bots())."""
    if spec is None:
        return list(list_bots())
    if isinstance(spec, str):
        raw = spec.strip()
        if not raw or raw.lower() == "all":
            return list(list_bots())
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip() for tok in spec if str(tok).strip()]
    if not tokens or (len(tokens) == 1 and tokens[0].lower() == "all"):
        return list(list_bots())
    return tokens


def _cell_of(x: float, y: float, grid_w: int = 8, grid_h: int = 8, max_x: float = 100.0, max_y: float = 100.0, sq: float = 25.0) -> int:
    gx = max(0, min(grid_w - 1, int(math.floor((x + max_x) / sq))))
    gy = max(0, min(grid_h - 1, int(math.floor((y + max_y) / sq))))
    return gy * grid_w + gx


def _build_arena_sim(
    env: mz_py.Environment,
    sim_spec: Optional[ArenaSimSpec] = None,
    *,
    max_x: Optional[float] = None,
    max_y: Optional[float] = None,
) -> GalconSim:
    spec = sim_spec or ArenaSimSpec()
    if max_x is None:
        mx = float(env.episode_half_x()) if hasattr(env, "episode_half_x") else spec.max_x
    else:
        mx = float(max_x)
    if max_y is None:
        my = float(env.episode_half_y()) if hasattr(env, "episode_half_y") else spec.max_y
    else:
        my = float(max_y)
    ep_max_ticks = int(env.episode_max_steps()) if hasattr(env, "episode_max_steps") else spec.max_ticks
    planets = [
        ArenaPlanet(
            id=int(p["id"]),
            owner=int(p["owner"]),
            ships=float(p["ships"]),
            x=float(p["x"]) + mx,
            y=float(p["y"]) + my,
            production=float(p["production"]),
            radius=float(p["radius"]),
        )
        for p in env.get_planets()
    ]
    fleets = []
    for f in env.get_fleets():
        raw_units = f.get("units")
        raw_headings = f.get("unit_headings")
        units = [[float(u[0]) + mx, float(u[1]) + my] for u in raw_units] if raw_units else None
        unit_headings = [[float(h[0]), float(h[1])] for h in raw_headings] if raw_headings else None
        fleets.append(
            ArenaFleet(
                id=int(f["id"]),
                owner=int(f["owner"]),
                ships=float(f["ships"]),
                x=float(f["x"]) + mx,
                y=float(f["y"]) + my,
                source=int(f["source"]),
                target=int(f["target_id"]),
                radius=float(f["radius"]),
                num_units=int(f["num_units"]),
                units=units,
                unit_headings=unit_headings,
            )
        )
    return GalconSim(
        planets,
        fleets,
        width=2.0 * mx,
        height=2.0 * my,
        fleet_speed=spec.fleet_speed,
        tick_dt=spec.tick_dt,
        max_ticks=ep_max_ticks,
        tick=int(env.step_count()),
        allow_redirect=spec.allow_redirect,
        physics_substeps=spec.physics_substeps,
        use_cpp=False,
    )


def _bot_pick_action(
    bot,
    bot_name: str,
    env: mz_py.Environment,
    player: int,
    rng: np.random.RandomState,
    sim_spec: Optional[ArenaSimSpec] = None,
) -> int:
    legal = env.legal_actions()
    if len(legal) <= 1:
        return 0
    if bot_name == "pass":
        return 0
    if bot_name == "random":
        non_pass = [a for a in legal if a > 0]
        return int(non_pass[rng.randint(len(non_pass))]) if non_pass else 0

    spec = sim_spec or ArenaSimSpec()
    mx = float(env.episode_half_x()) if hasattr(env, "episode_half_x") else spec.max_x
    my = float(env.episode_half_y()) if hasattr(env, "episode_half_y") else spec.max_y
    sim = _build_arena_sim(env, sim_spec=spec, max_x=mx, max_y=my)
    orders = bot.act(sim, player)
    if not orders:
        return 0

    legal_set = set(legal)
    # Multi-order bots (wafflenn, hivemind, sparkyn) often emit orders in ascending
    # planet/fleet ID order, where depleted home planets (id 0/1, ~1 ship) appear
    # before large staging planets. When projecting onto MiniZero's 1-action/ply
    # interface, pick the legal order that moves the most ships (tie-break: exact
    # requested send %, then original order index).
    best_key: Optional[Tuple[float, int, int]] = None
    best_act = 0

    if spec.obs_mode == "entity":
        slots = spec.max_planets
        pair_count = slots * slots
        pid_to_idx = {pid: idx for idx, pid in enumerate(sorted(sim.planets.keys()))}
        fl_id_to_slot: Optional[Dict[int, int]] = None
        for ord_idx, order in enumerate(orders):
            if isinstance(order, SendOrder):
                src_idx = pid_to_idx.get(order.src_id)
                dst_idx = pid_to_idx.get(order.dst_id)
                src_p = sim.planets.get(order.src_id)
                if src_idx is None or dst_idx is None or src_p is None:
                    continue
                if spec.num_send_pcts > 1:
                    raw_pct = float(getattr(order, "percent", 50.0))
                    pct_idx = int(round(raw_pct * spec.num_send_pcts / 100.0)) - 1
                    pct_idx = max(0, min(spec.num_send_pcts - 1, pct_idx))
                    for k in range(pct_idx, spec.num_send_pcts):
                        act_id = 1 + k * pair_count + src_idx * slots + dst_idx
                        if act_id in legal_set:
                            ratio = float(k + 1) / float(spec.num_send_pcts)
                            ships_sent = float(math.floor(min(src_p.ships, src_p.ships * ratio)))
                            key = (ships_sent, 1 if k == pct_idx else 0, -ord_idx)
                            if best_key is None or key > best_key:
                                best_key = key
                                best_act = act_id
                            break
                else:
                    act_id = 1 + src_idx * slots + dst_idx
                    if act_id in legal_set:
                        ships_sent = float(math.floor(min(src_p.ships, src_p.ships * spec.send_ratio)))
                        key = (ships_sent, 1, -ord_idx)
                        if best_key is None or key > best_key:
                            best_key = key
                            best_act = act_id
            elif isinstance(order, RedirOrder) and spec.allow_redirect:
                dst_idx = pid_to_idx.get(order.dst_id)
                if dst_idx is None:
                    continue
                if fl_id_to_slot is None:
                    fl_ids = env.sorted_friendly_fleet_ids(player)
                    fl_id_to_slot = {int(fid): s for s, fid in enumerate(fl_ids)}
                slot = fl_id_to_slot.get(int(order.fleet_id))
                if slot is None:
                    continue
                act_id = 1 + spec.num_send_pcts * pair_count + slot * slots + dst_idx
                if act_id in legal_set:
                    fl = sim.fleets.get(order.fleet_id)
                    ships_moved = float(fl.ships) if fl is not None else 0.0
                    key = (ships_moved, 1, -ord_idx)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_act = act_id
        return best_act

    grid_cells = spec.grid_cells
    pair_count = grid_cells * grid_cells
    for ord_idx, order in enumerate(orders):
        if isinstance(order, SendOrder):
            src_p = sim.planets.get(order.src_id)
            dst_p = sim.planets.get(order.dst_id)
            if src_p is None or dst_p is None:
                continue
            src_cell = _cell_of(
                src_p.x - mx,
                src_p.y - my,
                grid_w=spec.grid_w,
                grid_h=spec.grid_h,
                max_x=mx,
                max_y=my,
                sq=spec.grid_square_size,
            )
            dst_cell = _cell_of(
                dst_p.x - mx,
                dst_p.y - my,
                grid_w=spec.grid_w,
                grid_h=spec.grid_h,
                max_x=mx,
                max_y=my,
                sq=spec.grid_square_size,
            )
            if spec.num_send_pcts > 1:
                raw_pct = float(getattr(order, "percent", 50.0))
                pct_idx = int(round(raw_pct * spec.num_send_pcts / 100.0)) - 1
                pct_idx = max(0, min(spec.num_send_pcts - 1, pct_idx))
                for k in range(pct_idx, spec.num_send_pcts):
                    act_id = 1 + k * pair_count + src_cell * grid_cells + dst_cell
                    if act_id in legal_set:
                        ratio = float(k + 1) / float(spec.num_send_pcts)
                        ships_sent = float(math.floor(min(src_p.ships, src_p.ships * ratio)))
                        key = (ships_sent, 1 if k == pct_idx else 0, -ord_idx)
                        if best_key is None or key > best_key:
                            best_key = key
                            best_act = act_id
                        break
            else:
                act_id = 1 + src_cell * grid_cells + dst_cell
                if act_id in legal_set:
                    ships_sent = float(math.floor(min(src_p.ships, src_p.ships * spec.send_ratio)))
                    key = (ships_sent, 1, -ord_idx)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_act = act_id
        elif isinstance(order, RedirOrder) and spec.allow_redirect:
            fleet = sim.fleets.get(order.fleet_id)
            dst_p = sim.planets.get(order.dst_id)
            if fleet is None or dst_p is None:
                continue
            fleet_cell = _cell_of(
                fleet.x - mx,
                fleet.y - my,
                grid_w=spec.grid_w,
                grid_h=spec.grid_h,
                max_x=mx,
                max_y=my,
                sq=spec.grid_square_size,
            )
            dst_cell = _cell_of(
                dst_p.x - mx,
                dst_p.y - my,
                grid_w=spec.grid_w,
                grid_h=spec.grid_h,
                max_x=mx,
                max_y=my,
                sq=spec.grid_square_size,
            )
            act_id = 1 + spec.num_send_pcts * pair_count + fleet_cell * grid_cells + dst_cell
            if act_id in legal_set:
                key = (float(fleet.ships), 1, -ord_idx)
                if best_key is None or key > best_key:
                    best_key = key
                    best_act = act_id
    return best_act


def _bot_pick_native_tokens(
    bot,
    bot_name: str,
    env: mz_py.Environment,
    player: int,
    rng: np.random.RandomState,
    sim_spec: Optional[ArenaSimSpec] = None,
) -> List[str]:
    """Query a galcon-bot-arena bot for its full native multi-order list on the current pre-tick state."""
    if bot_name == "pass":
        return []
    spec = sim_spec or ArenaSimSpec()
    if bot_name == "random":
        prev_turn = int(env.turn())
        if prev_turn != player:
            env.set_turn(player)
        legal = env.legal_actions()
        if prev_turn != player:
            env.set_turn(prev_turn)
        non_pass = [a for a in legal if a > 0]
        if not non_pass:
            return []
        act_id = int(non_pass[rng.randint(len(non_pass))])
        return [action_id_to_token(act_id, spec)]

    sim = _build_arena_sim(env, sim_spec=spec)
    orders = bot.act(sim, player)
    if not orders:
        return []

    tokens: List[str] = []
    for order in orders:
        if isinstance(order, SendOrder):
            pct = max(1, min(100, int(round(float(getattr(order, "percent", 50.0))))))
            tokens.append(f"AS{int(order.src_id)}->{int(order.dst_id)}@{pct}")
        elif isinstance(order, RedirOrder) and spec.allow_redirect:
            tokens.append(f"FR{int(order.fleet_id)}->{int(order.dst_id)}")
    return tokens


class MiniZeroConsolePlayer:
    """Persistent C++ LibTorch MiniZero console worker."""

    def __init__(
        self,
        model_pt: Path,
        cfg_path: Path,
        simulations: int,
        gpu_id: int = 0,
        root_use_eq14: Optional[bool] = None,
        sample_k: Optional[int] = None,
        prop_draw_mode: Optional[int] = None,
    ) -> None:
        self.sim_spec = ArenaSimSpec.from_cfg(cfg_path)
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = "" if gpu_id < 0 else str(gpu_id)
        if gpu_id < 0:
            env_vars.setdefault("OMP_NUM_THREADS", "1")
            env_vars.setdefault("MKL_NUM_THREADS", "1")
        use_eq14 = (0 < int(simulations) <= 50) if root_use_eq14 is None else bool(root_use_eq14)
        eff_k = int(sample_k) if sample_k is not None else int(self.sim_spec.sampled_action_size)
        eff_prop_mode = (1 if (0 < int(simulations) and eff_k <= 4) else 0) if prop_draw_mode is None else int(prop_draw_mode)
        k_override = f"actor_sampled_action_size={eff_k}:" if sample_k is not None else ""
        conf_str = (
            f"nn_file_name={model_pt}:"
            f"actor_num_simulation={simulations}:"
            f"{k_override}"
            f"actor_use_gumbel_noise=false:"
            f"actor_use_dirichlet_noise=false:"
            f"actor_gumbel_root_use_eq14={'true' if use_eq14 else 'false'}:"
            f"actor_gumbel_use_non_root_selection=false:"
            f"actor_multiselect_prop_draw_mode={eff_prop_mode}:"
            f"actor_select_action_by_count=true:actor_select_action_by_softmax_count=false:"
            f"actor_resign_threshold=-1.0:program_quiet=true"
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

        self._has_last_value: Optional[bool] = None
        self._has_eval_value: Optional[bool] = None

    def _cmd(self, line: str) -> str:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        out_lines = []
        while True:
            resp = self.proc.stdout.readline()
            if not resp:
                raise RuntimeError(f"MiniZero console exited unexpectedly after: {line}")
            resp = resp.rstrip("\r\n")
            if resp == "":
                if out_lines:
                    break
                continue
            out_lines.append(resp)
            if resp.startswith("?") or (resp.startswith("=") and len(out_lines) >= 1):
                # Consume trailing blank line of GTP response
                _ = self.proc.stdout.readline()
                break
        joined = "\n".join(out_lines)
        if joined.startswith("?"):
            raise RuntimeError(f"MiniZero console error on '{line}': {joined}")
        return joined.lstrip("= ").strip()

    def load_model(self, model_pt: Path) -> None:
        self._cmd(f"load_model {model_pt}")

    def reset_seed(self, seed: int) -> None:
        self._cmd(f"set_seed {seed}")

    def play(self, player: int, action_id: int) -> None:
        color = "B" if player == 1 else "W"
        self._cmd(f"play {color} {action_id}")

    def play_token(self, player: int, token: str) -> None:
        color = "B" if player == 1 else "W"
        self._cmd(f"play {color} {token}")

    def genmove_token(self, player: int) -> str:
        color = "B" if player == 1 else "W"
        tok = self._cmd(f"genmove {color}")
        if tok and "->" in tok and "@" not in tok:
            if tok[0] in ("S", "s") or (len(tok) >= 2 and tok[0] in ("P", "p") and tok[1] in ("S", "s")):
                pct_int = int(round(self.sim_spec.send_ratio * 100.0))
                return f"{tok}@{pct_int}"
        return tok

    def reg_genmove_token(self, player: int) -> str:
        color = "B" if player == 1 else "W"
        tok = self._cmd(f"reg_genmove {color}")
        if tok and "->" in tok and "@" not in tok:
            if tok[0] in ("S", "s") or (len(tok) >= 2 and tok[0] in ("P", "p") and tok[1] in ("S", "s")):
                pct_int = int(round(self.sim_spec.send_ratio * 100.0))
                return f"{tok}@{pct_int}"
        return tok

    def last_value(self) -> Optional[Tuple[float, float]]:
        """Return ``(root_mover_value, selected_action_value)`` in [-1, 1] from the last MCTS think."""
        if self._has_last_value is False:
            return None
        try:
            resp = self._cmd("last_value")
            parts = resp.split()
            if len(parts) >= 2:
                self._has_last_value = True
                return (float(parts[0]), float(parts[1]))
            if len(parts) == 1:
                self._has_last_value = True
                v = float(parts[0])
                return (v, v)
        except Exception:
            self._has_last_value = False
        return None

    def eval_value(self, player: int) -> Optional[float]:
        """Return single-pass NN value in [-1, 1] from ``player``'s own perspective."""
        if self._has_eval_value is False:
            return None
        color = "B" if player == 1 else "W"
        try:
            resp = self._cmd(f"eval_value {color}")
            self._has_eval_value = True
            return float(resp.split()[0])
        except Exception:
            self._has_eval_value = False
        return None

    def step_simultaneous(self, p1_tokens: Sequence[str], p2_tokens: Sequence[str]) -> None:
        s1 = ";".join(t for t in p1_tokens if t and t.upper() != "PASS" and t != "0") or "PASS"
        s2 = ";".join(t for t in p2_tokens if t and t.upper() != "PASS" and t != "0") or "PASS"
        self._cmd(f"step_sim {s1} {s2}")

    def step_simultaneous_dt(
        self,
        p1_tokens: Sequence[str],
        p2_tokens: Sequence[str],
        step_dt: float,
        step_substeps: int,
        advance_step: bool = True,
    ) -> None:
        s1 = ";".join(t for t in p1_tokens if t and t.upper() != "PASS" and t != "0") or "PASS"
        s2 = ";".join(t for t in p2_tokens if t and t.upper() != "PASS" and t != "0") or "PASS"
        adv = 1 if advance_step else 0
        self._cmd(f"step_sim_dt {step_dt:.10g} {int(step_substeps)} {adv} {s1} {s2}")

    def genmove(self, player: int) -> int:
        tok = self.genmove_token(player)
        return token_to_action_id(tok, self.sim_spec)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
                self.proc.wait()


class MiniZeroPolicyPlayer:
    """Fast raw TorchScript policy argmax player (0 MCTS simulations)."""

    def __init__(self, model_pt: Path, gpu_id: int = 0) -> None:
        self.device = torch.device(f"cuda:{gpu_id}" if (gpu_id >= 0 and torch.cuda.is_available()) else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.net = torch.jit.load(str(model_pt), map_location=self.device)
        self.net.eval()
        self.last_value_own: Optional[float] = None

    def _capture_value(self, out: Dict[str, torch.Tensor], player: int) -> None:
        val_t = out.get("value")
        if val_t is not None:
            v_p1 = float(val_t[0].reshape(-1)[0].item())
            self.last_value_own = v_p1 if int(player) == 1 else -v_p1
        else:
            self.last_value_own = None

    def pick_action(self, env: mz_py.Environment) -> int:
        legal = env.legal_actions()
        if len(legal) <= 1:
            self.last_value_own = None
            return legal[0] if legal else 0
        feat = torch.from_numpy(np.array(env.features(0), dtype=np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.net(feat)
            self._capture_value(out, int(env.turn()))
            if "pct_feat" in out:
                pair_logits = out["policy_logit"][0]
                pct_feat = out["pct_feat"]
                legal_pairs = env.legal_pair_actions()
                num_pcts = env.num_send_pcts()
                if hasattr(env, "is_entity_mode") and env.is_entity_mode():
                    cells = env.max_planets()
                else:
                    grid_h, grid_w = feat.shape[-2], feat.shape[-1]
                    cells = grid_h * grid_w
                pair_count = cells * cells
                pair_idx_t = torch.tensor(legal_pairs, dtype=torch.long, device=self.device)
                log_pi_pair = torch.log_softmax(pair_logits.index_select(0, pair_idx_t), dim=0).cpu().numpy()

                send_pairs = [(i, pid) for i, pid in enumerate(legal_pairs) if 1 <= pid <= pair_count]
                best_a = 0
                best_score = -1e30
                for i, pid in enumerate(legal_pairs):
                    if pid == 0:
                        if float(log_pi_pair[i]) > best_score:
                            best_score = float(log_pi_pair[i])
                            best_a = 0
                    elif pid > pair_count:
                        rem = pid - 1 - pair_count
                        if float(log_pi_pair[i]) > best_score:
                            best_score = float(log_pi_pair[i])
                            best_a = 1 + num_pcts * pair_count + rem
                if send_pairs:
                    src_list = [(pid - 1) // cells for _, pid in send_pairs]
                    dst_list = [(pid - 1) % cells for _, pid in send_pairs]
                    src_t = torch.tensor([src_list], dtype=torch.long, device=self.device)
                    dst_t = torch.tensor([dst_list], dtype=torch.long, device=self.device)
                    pct_logits = self.net.score_pct(pct_feat, src_t, dst_t)[0].cpu().numpy()
                    for idx_in_send, (i, pid) in enumerate(send_pairs):
                        rem = pid - 1
                        src_c = rem // cells
                        min_pct = env.min_legal_pct_idx(src_c)
                        if min_pct < 0:
                            continue
                        sub = pct_logits[idx_in_send, min_pct:num_pcts]
                        sub_max = float(np.max(sub))
                        log_z = sub_max + math.log(float(np.sum(np.exp(sub - sub_max))))
                        best_off = int(np.argmax(sub))
                        score = float(log_pi_pair[i]) + float(sub[best_off]) - log_z
                        if score > best_score:
                            best_score = score
                            best_a = 1 + (min_pct + best_off) * pair_count + rem
                return int(best_a)
            logits = out["policy_logit"][0].cpu().numpy()
        best_a = max(legal, key=lambda a: float(logits[a]))
        return int(best_a)

    def pick_token(self, env: mz_py.Environment, sim_spec: ArenaSimSpec) -> str:
        if hasattr(env, "is_multiselect") and env.is_multiselect():
            legal_targets = env.legal_pair_actions()
            if len(legal_targets) <= 1:
                self.last_value_own = None
                return "PASS"
            feat = torch.from_numpy(np.array(env.features(0), dtype=np.float32)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                out = self.net(feat)
                self._capture_value(out, int(env.turn()))
                tgt_logits = out["policy_logit"][0].cpu().numpy()
                best_tid = max(legal_targets, key=lambda tid: float(tgt_logits[tid]))
                if best_tid == 0:
                    return "PASS"
                t = best_tid - 1
                legal_pm, legal_fm = env.legal_multiselect_masks(t)
                ms_feat = out["ms_feat"]
                p_max = env.max_planets()
                f_side = env.max_fleets_per_side()
                tgt_t = torch.tensor([[t]], dtype=torch.long, device=self.device)
                sel_logits = self.net.score_multiselect_sel(ms_feat, tgt_t, p_max, f_side)[0, 0].cpu().numpy()
                pmask = 0
                fmask = 0
                best_l = -1e30
                best_is_f = False
                best_idx = -1
                for i in range(min(p_max, 64)):
                    if (legal_pm & (1 << i)) == 0:
                        continue
                    v = float(sel_logits[i])
                    if v > 0.0:
                        pmask |= (1 << i)
                    if v > best_l:
                        best_l = v
                        best_is_f = False
                        best_idx = i
                for s in range(min(f_side, 64)):
                    if (legal_fm & (1 << s)) == 0:
                        continue
                    v = float(sel_logits[p_max + s])
                    if v > 0.0:
                        fmask |= (1 << s)
                    if v > best_l:
                        best_l = v
                        best_is_f = True
                        best_idx = s
                if (
                    hasattr(env, "is_multiselect_allow_joint")
                    and not env.is_multiselect_allow_joint()
                    and pmask != 0
                    and fmask != 0
                ):
                    best_p = max(float(sel_logits[i]) for i in range(min(p_max, 64)) if (pmask & (1 << i)))
                    best_f = max(float(sel_logits[p_max + s]) for s in range(min(f_side, 64)) if (fmask & (1 << s)))
                    if best_f > best_p:
                        pmask = 0
                    else:
                        fmask = 0
                if pmask == 0 and fmask == 0 and best_idx >= 0:
                    if best_is_f:
                        fmask |= (1 << best_idx)
                    else:
                        pmask |= (1 << best_idx)
                num_pcts = env.num_send_pcts()
                pct_idx = 0
                if pmask != 0 and num_pcts > 1:
                    min_pct = env.min_legal_pct_for_planet_mask(pmask)
                    pm_bits = np.array([[[1.0 if (pmask & (1 << i)) else 0.0 for i in range(p_max)]]], dtype=np.float32)
                    pm_t = torch.from_numpy(pm_bits).to(self.device)
                    pct_logits = self.net.score_multiselect_pct(ms_feat, tgt_t, pm_t)[0, 0].cpu().numpy()
                    pct_idx = min_pct + int(np.argmax(pct_logits[min_pct:num_pcts]))
                pct_int = (
                    int(round(sim_spec.send_ratio * 100.0))
                    if num_pcts <= 1
                    else int(round((pct_idx + 1) * 100.0 / float(num_pcts)))
                )
                return f"MS{t}_{pct_int}_{pmask:x}_{fmask:x}"
        return action_id_to_token(self.pick_action(env), sim_spec)


def evaluate(
    model_pt: Path,
    cfg_path: Path,
    opponents: List[str],
    num_seeds: int,
    simulations: int,
    gpu_id: int,
    base_seed: int,
) -> Dict[str, Dict[str, float]]:
    assert mz_py.load_config_file(str(cfg_path))
    env = mz_py.Environment()
    sim_spec = ArenaSimSpec.from_cfg(cfg_path)
    from tools.galcon_behavior_metrics import (
        GalconBehaviorTracker,
        GalconMetricsConfig,
        _record_ms_token_in_tracker,
    )
    tracker = GalconBehaviorTracker(GalconMetricsConfig.from_cfg_file(cfg_path))

    console_player: Optional[MiniZeroConsolePlayer] = None
    policy_player: Optional[MiniZeroPolicyPlayer] = None
    if simulations > 0:
        console_player = MiniZeroConsolePlayer(model_pt, cfg_path, simulations=simulations, gpu_id=gpu_id)
    else:
        policy_player = MiniZeroPolicyPlayer(model_pt, gpu_id=gpu_id)

    results: Dict[str, Dict[str, float]] = {}
    try:
        for opp_name in opponents:
            wins = draws = losses = 0
            total_steps = 0
            behavior_pools: Dict[str, List[float]] = {}
            for s_idx in range(num_seeds):
                map_seed = base_seed + s_idx
                for mz_player in (1, 2):
                    bot = make_bot(opp_name) if opp_name not in ("random", "pass") else None
                    if bot is not None and hasattr(bot, "reset"):
                        bot.reset()
                    rng = np.random.RandomState(map_seed * 17 + mz_player)

                    env.reset_seed(map_seed)
                    tracker.reset(env)
                    if console_player is not None:
                        console_player.reset_seed(map_seed)

                    while not env.is_terminal():
                        if sim_spec.simultaneous_moves:
                            if console_player is not None:
                                mz_tok = console_player.reg_genmove_token(mz_player)
                                lv = console_player.last_value()
                                if lv is not None:
                                    tracker.record_value(mz_player, lv[0])
                            else:
                                assert policy_player is not None
                                env.set_turn(mz_player)
                                mz_tok = policy_player.pick_token(env, sim_spec)
                                tracker.record_value(mz_player, policy_player.last_value_own)
                            opp_player = 2 if mz_player == 1 else 1
                            opp_toks = _bot_pick_native_tokens(bot, opp_name, env, opp_player, rng, sim_spec=sim_spec)
                            mz_toks = [] if (not mz_tok or mz_tok.upper() == "PASS" or mz_tok == "0") else [mz_tok]
                            if mz_toks and mz_toks[0][:2].upper() == "MS":
                                _record_ms_token_in_tracker(tracker, env, mz_player, mz_toks[0])
                            else:
                                tracker.before_action(
                                    env, mz_player, 0 if not mz_toks else token_to_action_id(mz_toks[0], sim_spec)
                                )
                            p1_toks, p2_toks = (mz_toks, opp_toks) if mz_player == 1 else (opp_toks, mz_toks)
                            if console_player is not None:
                                console_player.step_simultaneous(p1_toks, p2_toks)
                            assert env.step_simultaneous(p1_toks, p2_toks), (
                                f"Failed simultaneous step p1={p1_toks} p2={p2_toks}"
                            )
                            tracker.after_step(env)
                        else:
                            cur = env.turn()
                            if cur == mz_player:
                                if console_player is not None:
                                    act_id = console_player.genmove(cur)
                                    lv = console_player.last_value()
                                    if lv is not None:
                                        tracker.record_value(cur, lv[0])
                                else:
                                    assert policy_player is not None
                                    act_id = policy_player.pick_action(env)
                                    tracker.record_value(cur, policy_player.last_value_own)
                            else:
                                act_id = _bot_pick_action(bot, opp_name, env, cur, rng, sim_spec=sim_spec)
                                if console_player is not None:
                                    console_player.play(cur, act_id)
                            tracker.before_action(env, cur, act_id)
                            assert env.act(act_id), f"Illegal action {act_id} by player {cur}"
                            tracker.after_step(env)

                    by_player, _ = tracker.finalize(env)
                    for bk, bv in by_player.get(mz_player, {}).items():
                        if math.isfinite(bv):
                            behavior_pools.setdefault(bk, []).append(float(bv))

                    score_p1 = float(env.eval_score(False))
                    mz_score = score_p1 if mz_player == 1 else -score_p1
                    if mz_score > 0.0:
                        wins += 1
                    elif mz_score < 0.0:
                        losses += 1
                    else:
                        draws += 1
                    total_steps += env.step_count()

            n_games = wins + draws + losses
            mean_ret = (wins - losses) / max(1, n_games)
            win_rate = (wins + 0.5 * draws) / max(1, n_games)
            beh_means = {k: float(sum(vs) / len(vs)) for k, vs in behavior_pools.items() if vs}
            results[opp_name] = {
                "games": n_games,
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "win_rate": win_rate,
                "mean_return": mean_ret,
                "avg_steps": total_steps / max(1, n_games),
                **beh_means,
            }
            extra_parts = []
            if "surplus_attack_frac" in beh_means:
                extra_parts.append(f"surplus_atk={beh_means['surplus_attack_frac'] * 100:4.1f}%")
            if "win_zero_attack_frac" in beh_means:
                extra_parts.append(f"zero_atk={beh_means['win_zero_attack_frac'] * 100:4.1f}%")
            if "win_max_zero_attack_streak_s" in beh_means:
                extra_parts.append(f"max_streak={beh_means['win_max_zero_attack_streak_s']:4.1f}s")
            if "win_stall_game_rate" in beh_means:
                extra_parts.append(f"stall={beh_means['win_stall_game_rate'] * 100:4.1f}%")
            if "win_time_to_convert_s" in beh_means:
                extra_parts.append(f"ttc={beh_means['win_time_to_convert_s']:4.1f}s")
            extra_s = ("  " + " ".join(extra_parts)) if extra_parts else ""
            print(
                f"[vs {opp_name:10s}] {wins}W/{draws}D/{losses}L  "
                f"win_rate={win_rate * 100:5.1f}%  mean_return={mean_ret:+.3f}  "
                f"avg_steps={total_steps / max(1, n_games):.1f}{extra_s}",
                flush=True,
            )
    finally:
        if console_player is not None:
            console_player.close()

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MiniZero Galcon checkpoint against galcon-bot-arena bots")
    parser.add_argument("--model", required=True, type=Path, help="Path to TorchScript .pt checkpoint")
    parser.add_argument("--cfg", default=MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg", type=Path)
    parser.add_argument("--opponents", default="all", type=str, help="Comma-separated bot names or 'all' (default: all from galcon-bot-arena)")
    parser.add_argument("--num-seeds", default=8, type=int, help="Paired side-swapped seeds (2*num_seeds games/bot)")
    parser.add_argument("--simulations", default=50, type=int, help="MCTS simulations (0 = raw policy argmax)")
    parser.add_argument("--gpu", default=0, type=int)
    parser.add_argument("--base-seed", default=100000, type=int)
    args = parser.parse_args()

    opps = resolve_arena_bots(args.opponents)
    evaluate(
        model_pt=args.model,
        cfg_path=args.cfg,
        opponents=opps,
        num_seeds=args.num_seeds,
        simulations=args.simulations,
        gpu_id=args.gpu,
        base_seed=args.base_seed,
    )


if __name__ == "__main__":
    main()
