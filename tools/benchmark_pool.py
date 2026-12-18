#!/usr/bin/env python3
"""Frozen external benchmark pool for drift-free, cross-run comparable Elo evaluation.

Solves two failure modes of independent per-run self-play Elo ladders:
  1. Anchor-bot calibration drift (re-calibrating bots per run shifts the entire scale +/-100 Elo).
  2. Self-play ladder inflation (smaller replay buffers adapt faster to their own recent checkpoints
     and inflate internal Elo without actually beating external opponents).

Every run evaluates checkpoints against the SAME frozen, pre-calibrated external rungs (bots +
style-diverse neural checkpoints) using fixed deterministic held-out map seeds, and fits a 1D
Bradley-Terry MLE rating against those locked opponent ratings.

CLI usage:
    # Build the initial frozen pool from the 3,540-game calibrated replay-buffer sweep tournament:
    PYTHONPATH=. python3 tools/benchmark_pool.py build-default

    # Inspect an existing frozen pool:
    PYTHONPATH=. python3 tools/benchmark_pool.py show

    # Calibrate and append a new stronger champion rung without modifying existing ratings:
    PYTHONPATH=. python3 tools/benchmark_pool.py add-rung \
        --id ref:v2_big_net_150k \
        --model /path/to/weight_iter_150000.pt \
        --cfg /path/to/run.cfg \
        --games 60
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

DEFAULT_BENCHMARK_POOL_DIR = Path("/home/evan/minizero_runs/benchmark_pool")
DEFAULT_BENCHMARK_POOL_PATH = DEFAULT_BENCHMARK_POOL_DIR / "6p_8x8_noredir_t100" / "benchmark_pool.json"
DEFAULT_TOURNAMENT_JSON = Path("/home/evan/minizero_runs/sweep_rb_tournament_results.json")

_LN10_OVER_400 = math.log(10.0) / 400.0


def _parse_cfg_kv(cfg_path: Path) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for raw in cfg_path.read_text(errors="ignore").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def env_signature_from_cfg(cfg_path: Path) -> Dict[str, object]:
    """Extract the canonical Galcon ruleset signature that determines Elo scale compatibility."""
    kv = _parse_cfg_kv(cfg_path)

    def _int(k: str, default: int) -> int:
        return int(float(kv[k])) if k in kv else default

    def _float(k: str, default: float) -> float:
        return round(float(kv[k]), 4) if k in kv else default

    def _bool(k: str, default: bool) -> bool:
        if k not in kv:
            return default
        return kv[k].lower() in ("1", "true", "yes", "on")

    return {
        "num_planets": _int("env_galcon_num_planets", 6),
        "board_size": _int("env_board_size", 8),
        "enable_fleet_redirection": _bool("env_galcon_enable_fleet_redirection", False),
        "simultaneous_moves": _bool("env_galcon_simultaneous_moves", True),
        "max_episode_steps": _int("env_galcon_max_episode_steps", 100),
        "send_ratio": _float("env_galcon_send_ratio", 0.5),
        "map_seed": _int("env_galcon_map_seed", -1),
    }


def env_signature_slug(sig: Dict[str, object]) -> str:
    """Short filesystem-safe slug for a Galcon ruleset (e.g., '6p_8x8_noredir_t100' or '6p_8x8_redir_t100')."""
    np_ = int(sig.get("num_planets", 6))
    bs = int(sig.get("board_size", 8))
    redir = "redir" if bool(sig.get("enable_fleet_redirection", False)) else "noredir"
    steps = int(sig.get("max_episode_steps", 100))
    slug = f"{np_}p_{bs}x{bs}_{redir}_t{steps}"
    if bool(sig.get("simultaneous_moves", False)):
        slug += "_sim"
    sr = round(float(sig.get("send_ratio", 0.5)), 4)
    if abs(sr - 0.5) > 1e-4:
        slug += f"_sr{int(round(sr * 100))}"
    ms = int(sig.get("map_seed", -1))
    if ms >= 0:
        slug += f"_seed{ms}"
    return slug


def _apply_eval_tick_dt(sim_cfg: Dict[str, object], eval_tick_dt: Optional[float]) -> Dict[str, object]:
    """Optionally remap (tick_dt, max_ticks) to a finer evaluation tick_dt preserving match duration."""
    if eval_tick_dt is None or float(eval_tick_dt) <= 0.0:
        return sim_cfg
    target_dt = float(eval_tick_dt)
    cur_dt = float(sim_cfg.get("tick_dt", 0.25))
    if abs(cur_dt - target_dt) <= 1e-9:
        return sim_cfg
    out = dict(sim_cfg)
    cur_ticks = int(sim_cfg.get("max_ticks", 100))
    out["tick_dt"] = target_dt
    out["max_ticks"] = max(1, int(round(cur_ticks * cur_dt / target_dt)))
    return out


def _normalize_run_sim_cfg(sim_cfg: Dict[str, object]) -> Dict[str, object]:
    """Normalize MiniZero-generated sim_config aliases (e.g. map_generator='auto'/'legacy' -> 'default' on g2_classic)."""
    from galcon_bot_arena.ladders import normalize_sim_config

    out = normalize_sim_config(sim_cfg)
    if out.get("rules_profile") == "g2_classic" and out.get("map_generator") in ("auto", "legacy"):
        out["map_generator"] = "default"
    return out


def find_canonical_arena_ladder_for_cfg(
    cfg_path: Path,
    eval_tick_dt: Optional[float] = None,
) -> Optional[Path]:
    """Return the exact ruleset-matched canonical ``galcon-bot-arena`` ladder JSON, or None."""
    try:
        from galcon_bot_arena.ladders import find_ladder_for_config, sim_config_from_minizero_cfg
    except Exception:
        return None
    sim_cfg = _normalize_run_sim_cfg(_apply_eval_tick_dt(sim_config_from_minizero_cfg(cfg_path), eval_tick_dt))
    exact = find_ladder_for_config(sim_cfg)
    if exact is not None:
        return exact
    # For long-horizon draw-timeout training configs (e.g. t=600 with env_galcon_timeout_is_draw=true),
    # fall back to the canonical arena ladder with identical map/physics/rules at standard max_ticks.
    kv = _parse_cfg_kv(cfg_path)
    if kv.get("env_galcon_timeout_is_draw", "false").lower() in ("1", "true", "yes", "on"):
        cur_ticks = int(sim_cfg.get("max_ticks", 0))
        for cand_ticks in (240, 100):
            if cur_ticks > cand_ticks:
                alt = dict(sim_cfg)
                alt["max_ticks"] = cand_ticks
                found = find_ladder_for_config(alt)
                if found is not None:
                    return found
    return None


def default_canonical_6p_ladder_path() -> Optional[Path]:
    """Return the canonical 6p no-redirect ``galcon-bot-arena`` ladder JSON if present."""
    try:
        from galcon_bot_arena.ladders import find_ladder_for_config, sim_config_from_minizero_cfg
    except Exception:
        return None
    return find_ladder_for_config(sim_config_from_minizero_cfg({}))


def default_pool_path_for_cfg(
    cfg_path: Path,
    pool_root: Path = DEFAULT_BENCHMARK_POOL_DIR,
    eval_tick_dt: Optional[float] = None,
) -> Path:
    """Return the canonical ladder / benchmark pool JSON path keyed by the cfg's Galcon ruleset.

    Always prefers ``galcon-bot-arena/ladders/`` as the single non-overridable source of truth
    when using the default pool root, falling back to ``pool_root/<slug>/benchmark_pool.json``
    only when no canonical arena ladder exists or an explicit custom ``pool_root`` is passed.
    """
    if Path(pool_root).resolve() == DEFAULT_BENCHMARK_POOL_DIR.resolve():
        arena_ladder = find_canonical_arena_ladder_for_cfg(cfg_path, eval_tick_dt=eval_tick_dt)
        if arena_ladder is not None:
            return arena_ladder
    sig = env_signature_from_cfg(cfg_path)
    return (pool_root / env_signature_slug(sig) / "benchmark_pool.json").resolve()


@dataclass(frozen=True)
class BenchmarkRung:
    rung_id: str
    kind: str  # "bot" or "minizero"
    elo: float
    elo_std: float = 0.0
    bot_type: Optional[str] = None
    model_path: Optional[str] = None  # Relative to pool_dir (portable) or absolute
    cfg_path: Optional[str] = None  # Relative to pool_dir (portable) or absolute
    simulations: int = 50
    notes: str = ""

    def resolved_model_path(self, pool_dir: Path) -> Optional[Path]:
        if not self.model_path:
            return None
        p = Path(self.model_path)
        return p if p.is_absolute() else (pool_dir / p).resolve()

    def resolved_cfg_path(self, pool_dir: Path) -> Optional[Path]:
        if not self.cfg_path:
            return None
        p = Path(self.cfg_path)
        return p if p.is_absolute() else (pool_dir / p).resolve()


def rung_family(rung: BenchmarkRung) -> str:
    """Classify a benchmark rung into its coarse bot family for family-stratified selection & Fisher weighting."""
    rid = str(rung.rung_id).strip().lower()
    raw = str(rung.bot_type or rid.removeprefix("bot:")).strip().lower()
    if rung.kind in ("minizero", "lightzero") or raw.startswith(("gz_", "galconzero_", "minizero_")) or rid.startswith("ref:"):
        return "galconzero"
    if raw.startswith("wafflenn"):
        return "wafflenn"
    if raw.startswith(("gen8", "aclaybrook")):
        return "aclaybrook"
    if raw.startswith("hivemind"):
        return "hivemind"
    if raw in ("waffle", "waffleopt", "counter"):
        return "waffle_classic"
    if raw in ("sparky", "sparkyn"):
        return "sparky"
    if raw == "mcts" or raw.startswith("mcts:"):
        return "mcts"
    return raw or "other"


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def fit_1d_elo_against_fixed_rungs(
    results: Sequence[Tuple[float, int, int, int]],
    prior_sigma: float = 500.0,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> Tuple[float, float]:
    """Exact 1D Bradley-Terry MLE for a candidate against fixed-rating opponents.

    Args:
        results: Sequence of (opponent_elo, wins, draws, losses) tuples.
        prior_sigma: Weak Gaussian prior std (Elo) centered at the game-weighted mean
            opponent Elo to keep 100%/0% sweeps finite while shifting interior win rates
            by <3 Elo. Set <= 0 to disable prior.
        max_iter: Maximum Newton-Raphson iterations.
        tol: Convergence tolerance in Elo points.

    Returns:
        (elo, elo_std) where elo_std = 1 / sqrt(-d^2 ell / dR^2) is the asymptotic SE.
    """
    valid = [(float(r), int(w), int(d), int(l)) for r, w, d, l in results if (w + d + l) > 0]
    if not valid:
        return 0.0, float("inf")

    total_games = sum(w + d + l for _, w, d, l in valid)
    mean_opp_elo = sum(r * (w + d + l) for r, w, d, l in valid) / float(total_games)
    inv_var_prior = (1.0 / (prior_sigma * prior_sigma)) if prior_sigma > 0.0 else 0.0

    # Strictly concave objective in R -> Newton-Raphson converges globally with step damping.
    theta = mean_opp_elo
    c = _LN10_OVER_400
    c2 = c * c

    for _ in range(max_iter):
        grad = -inv_var_prior * (theta - mean_opp_elo)
        hess = -inv_var_prior  # negative definite
        for opp_r, w, d, l in valid:
            n = float(w + d + l)
            s = float(w) + 0.5 * float(d)
            p = _sigmoid(c * (theta - opp_r))
            grad += c * (s - n * p)
            hess -= c2 * n * p * (1.0 - p)

        if abs(hess) < 1e-18:
            break
        step = -grad / hess  # hess < 0, so -grad/hess moves uphill
        # Damp large jumps on extreme 100%/0% sweeps for guaranteed monotonic convergence
        if abs(step) > 250.0:
            step = math.copysign(250.0, step)
        theta += step
        if abs(step) < tol:
            break

    # Final curvature for exact asymptotic standard error
    neg_hess = inv_var_prior
    for opp_r, w, d, l in valid:
        n = float(w + d + l)
        p = _sigmoid(c * (theta - opp_r))
        neg_hess += c2 * n * p * (1.0 - p)
    elo_std = 1.0 / math.sqrt(max(neg_hess, 1e-12))
    return float(theta), float(elo_std)


class FrozenBenchmarkPool:
    """Immutable external benchmark pool with adaptive bracketing opponent selection."""

    def __init__(
        self,
        pool_path: Path,
        rungs: Sequence[BenchmarkRung],
        anchor_id: str = "bot:random",
        anchor_elo: float = 0.0,
        eval_seed_base: int = 800000,
        description: str = "",
        version: int = 1,
        env_signature: Optional[Dict[str, object]] = None,
        arena_sim_config: Optional[Dict[str, object]] = None,
        is_canonical_arena_ladder: bool = False,
        source_pool_path: Optional[str] = None,
    ) -> None:
        self.pool_path = pool_path.resolve()
        self.pool_dir = self.pool_path.parent
        self.rungs: List[BenchmarkRung] = sorted(rungs, key=lambda r: (r.elo, r.rung_id))
        self.rung_map: Dict[str, BenchmarkRung] = {r.rung_id: r for r in self.rungs}
        self.anchor_id = anchor_id
        self.anchor_elo = float(anchor_elo)
        self.eval_seed_base = int(eval_seed_base)
        self.description = description
        self.version = int(version)
        self.env_signature: Optional[Dict[str, object]] = dict(env_signature) if env_signature is not None else None
        self.env_slug: Optional[str] = env_signature_slug(self.env_signature) if self.env_signature is not None else None
        self.arena_sim_config: Optional[Dict[str, object]] = (
            dict(arena_sim_config) if arena_sim_config is not None else None
        )
        self.is_canonical_arena_ladder: bool = bool(is_canonical_arena_ladder)
        self.source_pool_path: Optional[str] = str(source_pool_path) if source_pool_path else None

    def validate_compatible(self, cfg_path: Path, eval_tick_dt: Optional[float] = None) -> None:
        """Verify that a run's .cfg matches this pool's Galcon ruleset (redirect, planets, grid, ticks)."""
        if self.arena_sim_config is not None:
            from galcon_bot_arena.ladders import normalize_sim_config, sim_config_from_minizero_cfg

            expected_cfg = _normalize_run_sim_cfg(self.arena_sim_config)
            run_cfg = _normalize_run_sim_cfg(_apply_eval_tick_dt(sim_config_from_minizero_cfg(cfg_path), eval_tick_dt))
            is_draw_timeout = _parse_cfg_kv(cfg_path).get("env_galcon_timeout_is_draw", "false").lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            mismatches = [
                f"{k}: arena={expected_cfg[k]!r} vs run={run_cfg[k]!r}"
                for k in expected_cfg
                if expected_cfg[k] != run_cfg.get(k)
                and not (
                    k == "max_ticks"
                    and is_draw_timeout
                    and int(run_cfg.get("max_ticks", 0)) >= int(expected_cfg["max_ticks"])
                )
            ]
            if mismatches:
                raise ValueError(
                    f"Canonical galcon-bot-arena ladder '{self.pool_path}' is incompatible with "
                    f"run config '{cfg_path}': " + "; ".join(mismatches)
                )
            return
        if self.env_signature is None:
            return
        run_sig = env_signature_from_cfg(cfg_path)
        mismatches = []
        for k, expected in self.env_signature.items():
            actual = run_sig.get(k)
            if actual != expected:
                mismatches.append(f"{k}: pool={expected!r} vs run={actual!r}")
        if mismatches:
            raise ValueError(
                f"Benchmark pool '{self.pool_path}' (env={self.env_slug}) is incompatible with "
                f"run config '{cfg_path}' (env={env_signature_slug(run_sig)}): "
                + "; ".join(mismatches)
                + ". Use a ruleset-matched canonical galcon-bot-arena ladder."
            )

    @property
    def top_rung(self) -> BenchmarkRung:
        return self.rungs[-1]

    @property
    def bottom_rung(self) -> BenchmarkRung:
        return self.rungs[0]

    def get(self, rung_id: str) -> BenchmarkRung:
        return self.rung_map[rung_id]

    def select_opponents(
        self,
        target_elo: Optional[float],
        k: int = 4,
        exclude_ids: Optional[Set[str]] = None,
        *,
        max_per_family: int = 2,
        family_window: float = 350.0,
    ) -> List[BenchmarkRung]:
        """Select up to k frozen rungs closest to target_elo with family-stratified coverage.

        1. Always brackets ``target_elo`` with the closest rung below and closest rung above.
        2. Guarantees at least 1 representative from every distinct bot family (e.g. WaffleNN,
           AClaybrook Gen 8, GalconZero, HiveMind) that has a rung within ``family_window`` Elo
           of ``target_elo``, prioritizing closer and more tightly calibrated rungs.
        3. Fills any remaining slots by proximity to ``target_elo`` (preferring ``<= max_per_family``
           rungs per family before relaxing if the pool is small).
        """
        excluded = exclude_ids or set()
        candidates = [r for r in self.rungs if r.rung_id not in excluded]
        if not candidates:
            return []
        k = max(1, min(int(k), len(candidates)))

        if target_elo is None or not math.isfinite(target_elo):
            # Initial evaluation (e.g., iter 0): pick k evenly spaced bot rungs from random upward
            # (matches galcon-bot-arena's spaced initial opponent selection).
            bot_rungs = [r for r in candidates if r.kind == "bot" and r.elo >= self.anchor_elo - 1e-6]
            span = bot_rungs if len(bot_rungs) >= k else candidates
            if len(span) <= k:
                return span
            if k == 1:
                return [span[0]]
            indices = sorted({int(round(i * (len(span) - 1) / (k - 1))) for i in range(k)})
            return [span[i] for i in indices]

        def _prox_key(r: BenchmarkRung) -> Tuple[float, float, float, str]:
            se = float(r.elo_std) if (math.isfinite(r.elo_std) and r.elo_std > 0.0) else 0.0
            return (abs(r.elo - target_elo), se, r.elo, r.rung_id)

        below = [r for r in candidates if r.elo <= target_elo]
        above = [r for r in candidates if r.elo > target_elo]
        chosen: List[BenchmarkRung] = []
        fam_counts: Dict[str, int] = {}

        def _add(r: BenchmarkRung) -> None:
            chosen.append(r)
            fam = rung_family(r)
            fam_counts[fam] = fam_counts.get(fam, 0) + 1

        # 1. Bracket target_elo: closest below and closest above first
        if below:
            _add(below[-1])
        if above and len(chosen) < k:
            _add(above[0])

        chosen_ids = {r.rung_id for r in chosen}

        # 2. Guarantee >= 1 rung per distinct family within family_window Elo of target_elo
        if len(chosen) < k and family_window > 0.0:
            best_by_missing_fam: Dict[str, BenchmarkRung] = {}
            for r in candidates:
                if r.rung_id in chosen_ids:
                    continue
                if abs(r.elo - target_elo) > family_window:
                    continue
                fam = rung_family(r)
                if fam_counts.get(fam, 0) > 0:
                    continue
                prev = best_by_missing_fam.get(fam)
                if prev is None or _prox_key(r) < _prox_key(prev):
                    best_by_missing_fam[fam] = r
            for r in sorted(best_by_missing_fam.values(), key=_prox_key):
                if len(chosen) >= k:
                    break
                _add(r)
                chosen_ids.add(r.rung_id)

        # 3. Fill remaining slots by proximity, respecting max_per_family first
        if len(chosen) < k:
            remaining = [r for r in candidates if r.rung_id not in chosen_ids]
            remaining.sort(key=_prox_key)
            for r in remaining:
                if len(chosen) >= k:
                    break
                fam = rung_family(r)
                if max_per_family > 0 and fam_counts.get(fam, 0) >= max_per_family:
                    continue
                _add(r)
                chosen_ids.add(r.rung_id)

        # 4. Relax max_per_family if still under k (e.g. tiny or single-family pool)
        if len(chosen) < k:
            remaining = [r for r in candidates if r.rung_id not in chosen_ids]
            remaining.sort(key=_prox_key)
            for r in remaining:
                if len(chosen) >= k:
                    break
                _add(r)
                chosen_ids.add(r.rung_id)

        chosen.sort(key=lambda r: (r.elo, r.rung_id))
        return chosen

    def select_expansion_opponents(
        self,
        played_ids: Set[str],
        direction: int,
        max_extra: int = 2,
    ) -> List[BenchmarkRung]:
        """Pick 1-2 step-up (direction > 0) or step-down (direction < 0) unplayed rungs.

        Used when a candidate scores >=90% (or <=10%) against its initial bracket so it
        snaps onto the right Elo neighborhood in a single eval round.
        """
        if not played_ids or max_extra <= 0:
            return []
        played_elos = [self.rung_map[rid].elo for rid in played_ids if rid in self.rung_map]
        if not played_elos:
            return []

        if direction > 0:
            hi = max(played_elos)
            higher = [r for r in self.rungs if r.rung_id not in played_ids and r.elo > hi]
            if not higher:
                return []
            if len(higher) <= max_extra:
                return higher
            # Include a mid step-up rung plus the strongest rung to bracket fast jumps cleanly
            picks = [higher[len(higher) // 2], higher[-1]]
            return picks[:max_extra]
        else:
            lo = min(played_elos)
            lower = [r for r in self.rungs if r.rung_id not in played_ids and r.elo < lo]
            if not lower:
                return []
            if len(lower) <= max_extra:
                return lower
            picks = [lower[0], lower[len(lower) // 2]]
            return picks[:max_extra]

    def seeds_for_rung(self, rung_id: str, num_pairs: int) -> List[int]:
        """Deterministic held-out map seeds fixed per rung so every run sees identical maps."""
        idx = next((i for i, r in enumerate(self.rungs) if r.rung_id == rung_id), 0)
        start = self.eval_seed_base + idx * 1000
        return list(range(start, start + max(1, int(num_pairs))))

    def format_table(self) -> str:
        env_part = f", env={self.env_slug}" if self.env_slug else ""
        lines = [
            f"Frozen Benchmark Pool: {self.pool_path} ({len(self.rungs)} rungs{env_part}, seed_base={self.eval_seed_base})",
            f"{'Rank':>4}  {'Rung ID':22s}  {'Kind':8s}  {'Frozen Elo':>10s}  {'Calib ±SE':>9s}  {'Sims':>4s}  Notes",
            "-" * 96,
        ]
        for rank, r in enumerate(reversed(self.rungs), 1):
            sims_s = str(r.simulations) if r.kind == "minizero" else "-"
            lines.append(
                f"{rank:4d}  {r.rung_id:22s}  {r.kind:8s}  {r.elo:10.1f}  {r.elo_std:9.1f}  {sims_s:>4s}  {r.notes}"
            )
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        out: Dict[str, object] = {
            "version": self.version,
            "env_slug": self.env_slug,
            "env_signature": self.env_signature,
            "description": self.description,
            "anchor_id": self.anchor_id,
            "anchor_elo": self.anchor_elo,
            "eval_seed_base": self.eval_seed_base,
            "rungs": [asdict(r) for r in self.rungs],
        }
        if self.arena_sim_config is not None:
            out["arena_sim_config"] = dict(self.arena_sim_config)
        if self.source_pool_path is not None:
            out["source_pool_path"] = self.source_pool_path
        return out

    def snapshot_to(self, target_path: Path) -> "FrozenBenchmarkPool":
        """Write a self-contained static copy of this benchmark pool to ``target_path``.

        Resolves any relative checkpoint model/config paths to absolute paths so that
        future edits or republishes in ``galcon-bot-arena/ladders/`` never alter an
        existing training run's Elo benchmark mid-run or across restarts.
        """
        target = target_path.resolve()
        resolved_rungs: List[BenchmarkRung] = []
        for r in self.rungs:
            mp = r.resolved_model_path(self.pool_dir)
            cp = r.resolved_cfg_path(self.pool_dir)
            resolved_rungs.append(
                BenchmarkRung(
                    rung_id=r.rung_id,
                    kind=r.kind,
                    elo=float(r.elo),
                    elo_std=float(r.elo_std),
                    bot_type=r.bot_type,
                    model_path=str(mp) if mp is not None else r.model_path,
                    cfg_path=str(cp) if cp is not None else r.cfg_path,
                    simulations=int(r.simulations),
                    notes=r.notes,
                )
            )
        snap = FrozenBenchmarkPool(
            pool_path=target,
            rungs=resolved_rungs,
            anchor_id=self.anchor_id,
            anchor_elo=self.anchor_elo,
            eval_seed_base=self.eval_seed_base,
            description=self.description,
            version=self.version,
            env_signature=self.env_signature,
            arena_sim_config=self.arena_sim_config,
            is_canonical_arena_ladder=False,
            source_pool_path=self.source_pool_path or str(self.pool_path),
        )
        snap.save(target)
        return snap

    def save(self, path: Optional[Path] = None) -> Path:
        if self.is_canonical_arena_ladder and (path is None or Path(path).resolve() == self.pool_path):
            raise RuntimeError(
                f"Refusing to overwrite canonical galcon-bot-arena ladder '{self.pool_path}'. "
                "Bot ratings are owned strictly by galcon-bot-arena; register external neural "
                "checkpoints via galcon_bot_arena.ladders.register_external_checkpoint()."
            )
        target = (path or self.pool_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        tmp.replace(target)
        return target

    @classmethod
    def load(cls, path: Path, *, curate: bool = True) -> "FrozenBenchmarkPool":
        p = path.resolve()
        data = json.loads(p.read_text())
        if isinstance(data, dict) and (
            data.get("schema") == "galcon_bot_arena_ladder_v1" or ("ladder" in data and "rungs" not in data)
        ):
            from galcon_bot_arena.ladders import load_canonical_ladder

            canon = load_canonical_ladder(p)
            if curate and hasattr(canon, "curate_benchmark_rungs"):
                selected_rungs = canon.curate_benchmark_rungs(kinds=("bot", "minizero"))
            else:
                selected_rungs = [r for r in canon.rungs if r.active and r.kind in ("bot", "minizero")]
            rungs = [
                BenchmarkRung(
                    rung_id=r.player_id,
                    kind=r.kind,
                    elo=round(float(r.elo), 2),
                    elo_std=round(float(r.elo_std), 2) if math.isfinite(r.elo_std) else 0.0,
                    bot_type=r.bot_type,
                    model_path=r.model_path,
                    cfg_path=r.config_path,
                    simulations=int(r.simulations),
                    notes=r.notes or r.version,
                )
                for r in selected_rungs
            ]
            return cls(
                pool_path=p,
                rungs=rungs,
                anchor_id=canon.anchor_id,
                anchor_elo=canon.anchor_elo,
                eval_seed_base=800000,
                description=f"Canonical galcon-bot-arena ladder ({p.name})",
                version=1,
                env_signature=None,
                arena_sim_config=canon.sim_config,
                is_canonical_arena_ladder=True,
            )
        rungs = [BenchmarkRung(**r) for r in data["rungs"]]
        return cls(
            pool_path=p,
            rungs=rungs,
            anchor_id=data.get("anchor_id", "bot:random"),
            anchor_elo=float(data.get("anchor_elo", 0.0)),
            eval_seed_base=int(data.get("eval_seed_base", 800000)),
            description=data.get("description", ""),
            version=int(data.get("version", 1)),
            env_signature=data.get("env_signature"),
            arena_sim_config=data.get("arena_sim_config"),
            source_pool_path=data.get("source_pool_path"),
        )


def allocate_fisher_pairs(
    rungs: Sequence[BenchmarkRung],
    target_elo: Optional[float],
    total_pairs: int,
    min_pairs: int = 2,
    power: float = 2.0,
    *,
    balance_families: bool = True,
) -> Dict[str, int]:
    """Allocate a fixed pair budget across rungs weighted by family-balanced Bradley-Terry Fisher info.

    Each rung receives raw weight ``(p_i * (1 - p_i) / (1 + (c * elo_std_i)^2)) ** power``,
    where ``p_i`` is the expected win probability of ``target_elo`` against ``rung.elo`` and the
    denominator gently discounts noisily calibrated anchors.

    When ``balance_families=True`` (default), rungs sharing a bot family (via :func:`rung_family`)
    are normalized so the family's combined weight equals its highest-information rung (``max_w``)
    rather than scaling linearly with the number of sibling checkpoints — preventing multi-checkpoint
    families from dominating the Elo estimate while still allocating more games to closer siblings.

    Water-filling enforces a floor of ``min_pairs`` per rung (capped at ``total_pairs // len(rungs)``)
    so distant rungs still provide regression coverage. Falls back to uniform allocation when
    ``target_elo`` is None/non-finite (e.g. iter 0).
    """
    k = len(rungs)
    if k == 0:
        return {}
    budget = max(k, int(total_pairs))
    if k == 1:
        return {rungs[0].rung_id: budget}

    eff_min = max(1, min(int(min_pairs), budget // k))

    if target_elo is None or not math.isfinite(target_elo):
        base = budget // k
        rem = budget - base * k
        return {r.rung_id: base + (1 if idx < rem else 0) for idx, r in enumerate(rungs)}

    raw_weights: List[float] = []
    for r in rungs:
        diff = float(r.elo) - float(target_elo)
        p = 1.0 / (1.0 + math.pow(10.0, max(-60.0, min(60.0, diff / 400.0))))
        se = float(r.elo_std) if (math.isfinite(r.elo_std) and r.elo_std > 0.0) else 0.0
        se_discount = 1.0 / (1.0 + (_LN10_OVER_400 * se) ** 2)
        fisher = max(p * (1.0 - p) * se_discount, 1e-9)
        raw_weights.append(math.pow(fisher, float(power)))

    if balance_families:
        fam_indices: Dict[str, List[int]] = {}
        for idx, r in enumerate(rungs):
            fam_indices.setdefault(rung_family(r), []).append(idx)
        weights = list(raw_weights)
        for idxs in fam_indices.values():
            if len(idxs) <= 1:
                continue
            fam_sum = sum(raw_weights[i] for i in idxs)
            fam_max = max(raw_weights[i] for i in idxs)
            if fam_sum > 0.0:
                scale = fam_max / fam_sum
                for i in idxs:
                    weights[i] = raw_weights[i] * scale
    else:
        weights = raw_weights

    alloc = [0] * k
    active = list(range(k))
    rem_pairs = budget

    while active:
        w_sum = sum(weights[i] for i in active)
        if w_sum <= 0.0:
            break
        clamped = [i for i in active if (rem_pairs * weights[i] / w_sum) < eff_min]
        if not clamped:
            break
        for i in clamped:
            alloc[i] = eff_min
            rem_pairs -= eff_min
        clamped_set = set(clamped)
        active = [i for i in active if i not in clamped_set]

    if active and rem_pairs > 0:
        w_sum = sum(weights[i] for i in active)
        if w_sum <= 0.0:
            base = rem_pairs // len(active)
            leftover = rem_pairs - base * len(active)
            for pos, i in enumerate(active):
                alloc[i] = base + (1 if pos < leftover else 0)
        else:
            raw = [(i, rem_pairs * weights[i] / w_sum) for i in active]
            floors = {i: int(math.floor(val)) for i, val in raw}
            for i, fl in floors.items():
                alloc[i] = fl
            leftover = rem_pairs - sum(floors.values())
            order = sorted(raw, key=lambda kv: (kv[1] - floors[kv[0]], weights[kv[0]]), reverse=True)
            for idx in range(leftover):
                alloc[order[idx % len(order)][0]] += 1

    return {rungs[i].rung_id: alloc[i] for i in range(k)}


def build_default_pool(
    tournament_json: Path = DEFAULT_TOURNAMENT_JSON,
    pool_root: Path = DEFAULT_BENCHMARK_POOL_DIR,
) -> FrozenBenchmarkPool:
    """Build and freeze the canonical Galcon 6p no-redirect benchmark pool from the 3,540-game tournament."""
    data = json.loads(tournament_json.read_text())
    est = data["estimates"]

    ref_cfg = Path("/home/evan/minizero_runs/sweep_rb_20/sweep_rb_20.cfg")
    env_sig = env_signature_from_cfg(ref_cfg)
    slug = env_signature_slug(env_sig)
    pool_dir = (pool_root / slug).resolve()
    models_dir = pool_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    rungs: List[BenchmarkRung] = []

    # 1. Fixed heuristic anchor bots (calibrated from 3,540-game unified tournament)
    bot_notes = {
        "random": "Uniform random legal move anchor (pinned 0.0)",
        "expand": "galcon-bot-arena ExpandBot",
        "sparky": "galcon-bot-arena SparkyBot",
        "waffleopt": "galcon-bot-arena WaffleOptBot",
    }
    for b in ("random", "expand", "sparky", "waffleopt"):
        e = est[f"bot:{b}"]
        rungs.append(
            BenchmarkRung(
                rung_id=f"bot:{b}",
                kind="bot",
                elo=round(float(e["elo"]), 2),
                elo_std=round(float(e["elo_std"]), 2),
                bot_type=b,
                notes=bot_notes[b],
            )
        )

    # 2. Style-diverse frozen neural checkpoints spanning ~980 -> ~1227 Elo
    neural_specs = [
        (
            "ref:sgaz_rb20_30k",
            "rb20@30k",
            Path("/home/evan/minizero_runs/sweep_rb_20/model/weight_iter_30000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_20/sweep_rb_20.cfg"),
            "Sampled GAZ 73k (rb=20, 30k steps) - early mid-tier rung",
        ),
        (
            "ref:sgaz_rb10_30k",
            "rb10@30k",
            Path("/home/evan/minizero_runs/sweep_rb_10/model/weight_iter_30000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_10/sweep_rb_10.cfg"),
            "Sampled GAZ 73k (rb=10, 30k steps) - ~1050 bridge rung",
        ),
        (
            "ref:sgaz_rb40_60k",
            "rb40@60k",
            Path("/home/evan/minizero_runs/sweep_rb_40/model/weight_iter_60000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_40/sweep_rb_40.cfg"),
            "Sampled GAZ 73k (rb=40, 60k steps) - ~1105 mid-tier rung",
        ),
        (
            "ref:sgaz_rb5_90k",
            "rb5@90k",
            Path("/home/evan/minizero_runs/sweep_rb_5/model/weight_iter_90000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_5/sweep_rb_5.cfg"),
            "Sampled GAZ 73k (rb=5, 90k steps) - aggressive narrow-buffer style",
        ),
        (
            "ref:gaz_120k",
            "ref_gaz@120k",
            Path("/home/evan/minizero_runs/mz_gaz_matched_cpu/model/weight_iter_120000.pt"),
            Path("/home/evan/minizero_runs/mz_gaz_matched_cpu/mz_gaz_matched_cpu.cfg"),
            "Regular full-expansion GAZ 73k (120k steps) - style diversity anchor",
        ),
        (
            "ref:sgaz_rb80_120k",
            "rb80@120k",
            Path("/home/evan/minizero_runs/sweep_rb_80/model/weight_iter_120000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_80/sweep_rb_80.cfg"),
            "Sampled GAZ 73k (rb=80, 120k steps, 40-0 vs waffleopt) - wide-buffer style",
        ),
        (
            "ref:sgaz_rb20_120k",
            "rb20@120k",
            Path("/home/evan/minizero_runs/sweep_rb_20/model/weight_iter_120000.pt"),
            Path("/home/evan/minizero_runs/sweep_rb_20/sweep_rb_20.cfg"),
            "Sampled GAZ 73k (rb=20, 120k steps) - #1 calibrated champion",
        ),
    ]

    for rung_id, tourney_key, src_pt, src_cfg, notes in neural_specs:
        assert src_pt.is_file(), f"Missing model checkpoint: {src_pt}"
        assert src_cfg.is_file(), f"Missing cfg file: {src_cfg}"
        safe = rung_id.replace(":", "_")
        dst_pt = models_dir / f"{safe}.pt"
        dst_cfg = models_dir / f"{safe}.cfg"
        shutil.copy2(src_pt, dst_pt)
        shutil.copy2(src_cfg, dst_cfg)
        e = est[tourney_key]
        rungs.append(
            BenchmarkRung(
                rung_id=rung_id,
                kind="minizero",
                elo=round(float(e["elo"]), 2),
                elo_std=round(float(e["elo_std"]), 2),
                model_path=f"models/{dst_pt.name}",
                cfg_path=f"models/{dst_cfg.name}",
                simulations=50,
                notes=notes,
            )
        )

    pool = FrozenBenchmarkPool(
        pool_path=pool_dir / "benchmark_pool.json",
        rungs=rungs,
        anchor_id="bot:random",
        anchor_elo=0.0,
        eval_seed_base=800000,
        description=(
            f"Frozen Galcon benchmark pool ({slug}) calibrated from 3,540 paired side-swapped "
            "Bradley-Terry tournament games (2026-12-01, bot:random=0.0, 50-sim noise-free eval)."
        ),
        version=1,
        env_signature=env_sig,
    )
    pool.save()
    return pool


def _bot_pair_worker(args: Tuple[str, str, str, List[int]]) -> Tuple[str, str, int, int, int]:
    """Worker to play paired bot-vs-bot calibration games for init-bots."""
    cfg_str, ba, bb, seeds = args
    from build.galcon import minizero_py as mz_py
    from galcon_bot_arena.bots import make_bot
    from tools.elo_ladder_galcon import play_paired_match
    from tools.eval_galcon_bots import ArenaSimSpec

    assert mz_py.load_config_file(cfg_str), f"Failed to load cfg {cfg_str}"
    env = mz_py.Environment()
    sim_spec = ArenaSimSpec.from_cfg(Path(cfg_str))
    obj_a = make_bot(ba) if ba not in ("random", "pass") else None
    obj_b = make_bot(bb) if bb not in ("random", "pass") else None
    res = play_paired_match(env, seeds, "bot", obj_a, ba, "bot", obj_b, bb, sim_spec=sim_spec)
    return ba, bb, int(res["wins_a"]), int(res["draws"]), int(res["losses_a"])


def init_bot_pool(
    cfg_path: Path,
    pool_root: Path = DEFAULT_BENCHMARK_POOL_DIR,
    games_per_pair: int = 40,
    bots: Optional[Sequence[str]] = None,
    workers: int = 12,
) -> FrozenBenchmarkPool:
    """Calibrate and freeze a fresh bot-only benchmark pool for any Galcon ruleset (.cfg).

    Defaults to galcon-bot-arena's full registered bot list (``list_bots()``).
    """
    from galcon_bot_arena.bots import get_bot_version
    from galcon_bot_arena.elo.elo_rating import EloLadder
    from tools.eval_galcon_bots import resolve_arena_bots

    bot_list = resolve_arena_bots(bots)
    cfg_path = cfg_path.resolve()
    env_sig = env_signature_from_cfg(cfg_path)
    slug = env_signature_slug(env_sig)
    pool_dir = (pool_root / slug).resolve()
    pool_path = pool_dir / "benchmark_pool.json"

    ladder = EloLadder(anchor_bots=tuple(bot_list), anchor_elo=0.0, prior_draws=0.1, l2_reg=1e-4)
    num_pairs = max(1, int(games_per_pair) // 2)
    seed_cursor = 880000
    jobs = []
    for i in range(len(bot_list)):
        for j in range(i + 1, len(bot_list)):
            seeds = list(range(seed_cursor, seed_cursor + num_pairs))
            seed_cursor += num_pairs
            jobs.append((str(cfg_path), bot_list[i], bot_list[j], seeds))

    print(
        f"Calibrating bot-only frozen pool for env '{slug}' "
        f"({len(bot_list)} galcon-bot-arena bots, {len(jobs)} pairs, {2 * num_pairs} games/pair)...",
        flush=True,
    )
    t0 = time.time()
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for ba, bb, wa, dr, la in [f.result() for f in as_completed([ex.submit(_bot_pair_worker, j) for j in jobs])]:
                ladder.record_match(f"bot:{ba}", f"bot:{bb}", wa, dr, la)
    else:
        for j in jobs:
            ba, bb, wa, dr, la = _bot_pair_worker(j)
            ladder.record_match(f"bot:{ba}", f"bot:{bb}", wa, dr, la)
    est = ladder.fit_ratings()
    print(f"Finished calibrating {len(bot_list)} bots in {time.time() - t0:.1f}s.", flush=True)

    rungs = []
    for b in bot_list:
        ver = get_bot_version(b)
        note_ver = f" ({ver})" if ver else ""
        rungs.append(
            BenchmarkRung(
                rung_id=f"bot:{b}",
                kind="bot",
                elo=round(float(est[f"bot:{b}"].elo), 2),
                elo_std=round(float(est[f"bot:{b}"].elo_std), 2),
                bot_type=b,
                notes=f"galcon-bot-arena {b}{note_ver} — calibrated under {slug} ({2 * num_pairs}g/pair)",
            )
        )
    pool = FrozenBenchmarkPool(
        pool_path=pool_path,
        rungs=rungs,
        anchor_id="bot:random",
        anchor_elo=0.0,
        eval_seed_base=800000,
        description=f"Frozen Galcon bot-only benchmark pool for ruleset '{slug}' ({len(bot_list)} arena bots, {2 * num_pairs}g/pair).",
        version=1,
        env_signature=env_sig,
    )
    pool.save()
    return pool


def _calib_bot_chunk_worker(args: Tuple[str, str, Dict, List[int]]) -> Tuple[str, int, int, int]:
    """Worker to play paired calibration games for a bot candidate against a frozen rung (bot or minizero)."""
    cand_bot_name, cfg_str, opp_dict, seeds = args
    from build.galcon import minizero_py as mz_py
    from galcon_bot_arena.bots import make_bot
    from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, _bot_pick_action
    import numpy as np

    assert mz_py.load_config_file(cfg_str), f"Failed to load cfg {cfg_str}"
    env = mz_py.Environment()
    sim_spec = ArenaSimSpec.from_cfg(Path(cfg_str))
    cand_bot = None if cand_bot_name in ("random", "pass") else make_bot(cand_bot_name)
    opp_c = None
    opp_bot = None
    if opp_dict["kind"] == "minizero":
        opp_c = MiniZeroConsolePlayer(
            Path(opp_dict["model_abs"]),
            Path(opp_dict["cfg_abs"]),
            simulations=int(opp_dict["simulations"]),
            gpu_id=-1,
        )
    else:
        bname = opp_dict["bot_type"]
        opp_bot = None if bname in ("random", "pass") else make_bot(bname)

    wins = draws = losses = 0
    try:
        for s in seeds:
            for cand_side in (1, 2):
                env.reset_seed(s)
                if cand_bot is not None and hasattr(cand_bot, "reset"):
                    cand_bot.reset()
                if opp_c is not None:
                    opp_c.reset_seed(s)
                if opp_bot is not None and hasattr(opp_bot, "reset"):
                    opp_bot.reset()
                rng_c = np.random.RandomState(s * 31 + cand_side)
                rng_o = np.random.RandomState(s * 37 + (3 - cand_side))
                while not env.is_terminal():
                    turn = env.turn()
                    if turn == cand_side:
                        act = _bot_pick_action(cand_bot, cand_bot_name, env, turn, rng_c, sim_spec=sim_spec)
                        if opp_c is not None:
                            opp_c.play(turn, act)
                    else:
                        if opp_c is not None:
                            act = opp_c.genmove(turn)
                        else:
                            act = _bot_pick_action(opp_bot, opp_dict["bot_type"], env, turn, rng_o, sim_spec=sim_spec)
                    assert env.act(act)
                sc_p1 = float(env.eval_score(False))
                sc = sc_p1 if cand_side == 1 else -sc_p1
                if sc > 0.0:
                    wins += 1
                elif sc < 0.0:
                    losses += 1
                else:
                    draws += 1
    finally:
        if opp_c is not None:
            opp_c.close()
    return opp_dict["rung_id"], wins, draws, losses


def sync_arena_bots(
    pool_path: Path,
    cfg_path: Path,
    bots: Optional[Sequence[str]] = None,
    games_per_opponent: int = 60,
    num_opponents: int = 5,
    workers: int = 12,
) -> List[BenchmarkRung]:
    """Calibrate and append any missing galcon-bot-arena bots into an existing frozen pool without shifting existing ratings."""
    from galcon_bot_arena.bots import get_bot_version
    from tools.eval_galcon_bots import resolve_arena_bots

    pool = FrozenBenchmarkPool.load(pool_path)
    pool.validate_compatible(cfg_path)
    if pool.is_canonical_arena_ladder:
        raise RuntimeError(
            f"'{pool_path}' is a canonical galcon-bot-arena ladder. Arena bots and their Elo "
            "ratings are inherited read-only from galcon-bot-arena and must NEVER be re-calibrated "
            "or overridden by MiniZero. Update bots via 'python -m galcon_bot_arena ladder calibrate'."
        )
    target_bots = resolve_arena_bots(bots)
    missing = [b for b in target_bots if f"bot:{b}" not in pool.rung_map]
    if not missing:
        print(f"All {len(target_bots)} galcon-bot-arena bots are already present in {pool_path}.", flush=True)
        return []

    print(f"Syncing {len(missing)} missing galcon-bot-arena bots into {pool_path}: {missing}", flush=True)
    added: List[BenchmarkRung] = []
    cfg_str = str(cfg_path.resolve())
    num_pairs = max(1, int(games_per_opponent) // 2)

    # Probe against the pre-existing frozen bot rungs first to estimate each bot's neighborhood accurately
    base_bot_rungs = [r for r in pool.rungs if r.kind == "bot"]
    if not base_bot_rungs:
        base_bot_rungs = pool.rungs[: min(4, len(pool.rungs))]

    for b_idx, bname in enumerate(missing):
        t0 = time.time()
        # Stage A: fast 20-game/opp probe vs existing bot rungs to find optimal calibration bracket
        probe_pairs = 10
        probe_seed_base = 870000 + b_idx * 500
        probe_jobs = []
        for o_idx, opp in enumerate(base_bot_rungs):
            opp_dict = {
                "rung_id": opp.rung_id,
                "kind": opp.kind,
                "bot_type": opp.bot_type,
                "simulations": opp.simulations,
                "model_abs": str(opp.resolved_model_path(pool.pool_dir)) if opp.model_path else None,
                "cfg_abs": str(opp.resolved_cfg_path(pool.pool_dir)) if opp.cfg_path else None,
            }
            seeds = list(range(probe_seed_base + o_idx * probe_pairs, probe_seed_base + (o_idx + 1) * probe_pairs))
            probe_jobs.append((bname, cfg_str, opp_dict, seeds))

        probe_agg: Dict[str, List[int]] = {o.rung_id: [0, 0, 0] for o in base_bot_rungs}
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(probe_jobs)))) as ex:
            for rid, w, d, l in [f.result() for f in as_completed([ex.submit(_calib_bot_chunk_worker, j) for j in probe_jobs])]:
                probe_agg[rid][0] += w
                probe_agg[rid][1] += d
                probe_agg[rid][2] += l
        probe_est, _ = fit_1d_elo_against_fixed_rungs([(o.elo, *probe_agg[o.rung_id]) for o in base_bot_rungs])

        # Stage B: full calibration against the closest k frozen rungs (spanning bots + neural rungs!)
        opps = pool.select_opponents(probe_est, k=num_opponents)
        calib_seed_base = 895000 + (len(pool.rungs) + b_idx) * 1000
        jobs = []
        for o_idx, opp in enumerate(opps):
            opp_dict = {
                "rung_id": opp.rung_id,
                "kind": opp.kind,
                "bot_type": opp.bot_type,
                "simulations": opp.simulations,
                "model_abs": str(opp.resolved_model_path(pool.pool_dir)) if opp.model_path else None,
                "cfg_abs": str(opp.resolved_cfg_path(pool.pool_dir)) if opp.cfg_path else None,
            }
            seeds = list(range(calib_seed_base + o_idx * num_pairs, calib_seed_base + (o_idx + 1) * num_pairs))
            chunk = max(1, math.ceil(len(seeds) / max(1, workers // max(1, len(opps)) + 1)))
            for c in range(0, len(seeds), chunk):
                jobs.append((bname, cfg_str, opp_dict, seeds[c : c + chunk]))

        agg: Dict[str, List[int]] = {o.rung_id: [0, 0, 0] for o in opps}
        with ProcessPoolExecutor(max_workers=min(workers, max(1, len(jobs)))) as ex:
            for rid, w, d, l in [f.result() for f in as_completed([ex.submit(_calib_bot_chunk_worker, j) for j in jobs])]:
                agg[rid][0] += w
                agg[rid][1] += d
                agg[rid][2] += l

        bt_inputs = [(o.elo, *agg[o.rung_id]) for o in opps]
        elo, elo_std = fit_1d_elo_against_fixed_rungs(bt_inputs)
        ver = get_bot_version(bname)
        note_ver = f" ({ver})" if ver else ""
        rung = BenchmarkRung(
            rung_id=f"bot:{bname}",
            kind="bot",
            elo=round(elo, 2),
            elo_std=round(elo_std, 2),
            bot_type=bname,
            notes=f"galcon-bot-arena {bname}{note_ver} — calibrated vs {[o.rung_id for o in opps]} ({2 * num_pairs}g/opp)",
        )
        print(
            f"  + bot:{bname:14s} | probe={probe_est:6.1f} -> Elo={elo:6.1f} ± {elo_std:4.1f} "
            f"| vs {[f'{o.rung_id}:{agg[o.rung_id][0]}-{agg[o.rung_id][2]}' for o in opps]} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        added.append(rung)

        # Save incrementally against the updated pool (existing ratings remain locked!)
        pool = FrozenBenchmarkPool(
            pool_path=pool.pool_path,
            rungs=[*pool.rungs, rung],
            anchor_id=pool.anchor_id,
            anchor_elo=pool.anchor_elo,
            eval_seed_base=pool.eval_seed_base,
            description=pool.description,
            version=pool.version,
            env_signature=pool.env_signature,
        )
        pool.save()

    return added


def _calib_chunk_worker(args: Tuple[str, str, int, Dict, List[int]]) -> Tuple[str, int, int, int]:
    """Worker to play paired calibration games for add-rung."""
    cand_model, cand_cfg, cand_sims, opp_dict, seeds = args
    from build.galcon import minizero_py as mz_py
    from galcon_bot_arena.bots import make_bot
    from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, _bot_pick_action
    import numpy as np

    mz_py.load_config_file(cand_cfg)
    env = mz_py.Environment()
    sim_spec = ArenaSimSpec.from_cfg(Path(cand_cfg))
    cand_c = MiniZeroConsolePlayer(Path(cand_model), Path(cand_cfg), simulations=cand_sims, gpu_id=-1)
    opp_c = None
    opp_bot = None
    if opp_dict["kind"] == "minizero":
        opp_c = MiniZeroConsolePlayer(
            Path(opp_dict["model_abs"]),
            Path(opp_dict["cfg_abs"]),
            simulations=int(opp_dict["simulations"]),
            gpu_id=-1,
        )
    else:
        bname = opp_dict["bot_type"]
        opp_bot = None if bname in ("random", "pass") else make_bot(bname)

    wins = draws = losses = 0
    try:
        for s in seeds:
            for cand_side in (1, 2):
                env.reset_seed(s)
                cand_c.reset_seed(s)
                if opp_c is not None:
                    opp_c.reset_seed(s)
                if opp_bot is not None and hasattr(opp_bot, "reset"):
                    opp_bot.reset()
                rng = np.random.RandomState(s * 31 + cand_side)
                while not env.is_terminal():
                    turn = env.turn()
                    if turn == cand_side:
                        act = cand_c.genmove(turn)
                        if opp_c is not None:
                            opp_c.play(turn, act)
                    else:
                        if opp_c is not None:
                            act = opp_c.genmove(turn)
                        else:
                            act = _bot_pick_action(opp_bot, opp_dict["bot_type"], env, turn, rng, sim_spec=sim_spec)
                        cand_c.play(turn, act)
                    assert env.act(act)
                sc_p1 = float(env.eval_score(False))
                sc = sc_p1 if cand_side == 1 else -sc_p1
                if sc > 0.0:
                    wins += 1
                elif sc < 0.0:
                    losses += 1
                else:
                    draws += 1
    finally:
        cand_c.close()
        if opp_c is not None:
            opp_c.close()
    return opp_dict["rung_id"], wins, draws, losses


def add_calibrated_rung(
    pool_path: Path,
    rung_id: str,
    model_pt: Path,
    cfg_path: Path,
    simulations: int = 50,
    games_per_opponent: int = 60,
    num_opponents: int = 4,
    workers: int = 12,
    notes: str = "",
) -> BenchmarkRung:
    """Calibrate a new champion against the top existing frozen rungs and append it."""
    pool = FrozenBenchmarkPool.load(pool_path)
    full_pool = FrozenBenchmarkPool.load(pool_path, curate=False)
    pool.validate_compatible(cfg_path)
    if rung_id in full_pool.rung_map:
        raise ValueError(f"Rung '{rung_id}' already exists in {pool_path}")

    opps = pool.rungs[-max(1, min(num_opponents, len(pool.rungs))) :]
    num_pairs = max(1, games_per_opponent // 2)
    calib_seed_base = 890000 + len(pool.rungs) * 1000
    jobs = []
    for idx, opp in enumerate(opps):
        opp_dict = {
            "rung_id": opp.rung_id,
            "kind": opp.kind,
            "bot_type": opp.bot_type,
            "simulations": opp.simulations,
            "model_abs": str(opp.resolved_model_path(pool.pool_dir)) if opp.model_path else None,
            "cfg_abs": str(opp.resolved_cfg_path(pool.pool_dir)) if opp.cfg_path else None,
        }
        seeds = list(range(calib_seed_base + idx * num_pairs, calib_seed_base + (idx + 1) * num_pairs))
        chunk = max(1, math.ceil(len(seeds) / max(1, workers // len(opps) + 1)))
        for c in range(0, len(seeds), chunk):
            jobs.append((str(model_pt.resolve()), str(cfg_path.resolve()), simulations, opp_dict, seeds[c : c + chunk]))

    agg: Dict[str, List[int]] = {o.rung_id: [0, 0, 0] for o in opps}
    t0 = time.time()
    print(f"Calibrating {rung_id} vs {[o.rung_id for o in opps]} ({2 * num_pairs} games/opp)...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rid, w, d, l in [f.result() for f in as_completed([ex.submit(_calib_chunk_worker, j) for j in jobs])]:
            agg[rid][0] += w
            agg[rid][1] += d
            agg[rid][2] += l

    bt_inputs = []
    for o in opps:
        w, d, l = agg[o.rung_id]
        n = w + d + l
        print(f"  vs {o.rung_id:22s} (Elo {o.elo:6.1f}): {w}W/{d}D/{l}L ({(w + 0.5*d)/max(1, n)*100:5.1f}%)", flush=True)
        bt_inputs.append((o.elo, w, d, l))

    elo, elo_std = fit_1d_elo_against_fixed_rungs(bt_inputs)
    print(f"Calibrated {rung_id}: Elo={elo:.1f} ± {elo_std:.1f} ({time.time() - t0:.1f}s)", flush=True)

    note_text = notes or f"Calibrated against {[o.rung_id for o in opps]} ({games_per_opponent}g/opp)"
    if pool.is_canonical_arena_ladder:
        from galcon_bot_arena.ladders import register_external_checkpoint

        reg = register_external_checkpoint(
            pool.pool_path,
            player_id=rung_id,
            kind="minizero",
            elo=elo,
            elo_std=elo_std,
            model_path=model_pt,
            config_path=cfg_path,
            simulations=simulations,
            notes=note_text,
            copy_artifacts=True,
            overwrite=False,
        )
        return BenchmarkRung(
            rung_id=reg.player_id,
            kind="minizero",
            elo=reg.elo,
            elo_std=reg.elo_std,
            model_path=reg.model_path,
            cfg_path=reg.config_path,
            simulations=reg.simulations,
            notes=reg.notes,
        )

    models_dir = pool.pool_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    safe = rung_id.replace(":", "_")
    dst_pt = models_dir / f"{safe}.pt"
    dst_cfg = models_dir / f"{safe}.cfg"
    shutil.copy2(model_pt, dst_pt)
    shutil.copy2(cfg_path, dst_cfg)

    new_rung = BenchmarkRung(
        rung_id=rung_id,
        kind="minizero",
        elo=round(elo, 2),
        elo_std=round(elo_std, 2),
        model_path=f"models/{dst_pt.name}",
        cfg_path=f"models/{dst_cfg.name}",
        simulations=simulations,
        notes=note_text,
    )
    updated = FrozenBenchmarkPool(
        pool_path=pool.pool_path,
        rungs=[*pool.rungs, new_rung],
        anchor_id=pool.anchor_id,
        anchor_elo=pool.anchor_elo,
        eval_seed_base=pool.eval_seed_base,
        description=pool.description,
        version=pool.version,
        env_signature=pool.env_signature,
    )
    updated.save()
    return new_rung


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage ruleset-keyed frozen Galcon Elo benchmark pools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-default", help="Build default 6p no-redirect pool from calibrated tournament JSON")
    p_build.add_argument("--tournament-json", type=Path, default=DEFAULT_TOURNAMENT_JSON)
    p_build.add_argument("--pool-root", type=Path, default=DEFAULT_BENCHMARK_POOL_DIR)

    p_init = sub.add_parser("init-bots", help="Calibrate a fresh bot-only frozen pool for any Galcon ruleset (.cfg)")
    p_init.add_argument("--cfg", required=True, type=Path)
    p_init.add_argument("--pool-root", type=Path, default=DEFAULT_BENCHMARK_POOL_DIR)
    p_init.add_argument("--games", type=int, default=40, help="Paired games per bot pair")
    p_init.add_argument("--bots", type=str, default="all", help="Comma-separated bot names or 'all' (default: all from galcon-bot-arena)")
    p_init.add_argument("--workers", type=int, default=12)

    p_sync = sub.add_parser("sync-bots", help="Calibrate and append any missing galcon-bot-arena bots into an existing frozen pool")
    p_sync.add_argument("--pool", type=Path, default=None, help="Pool JSON (auto-resolved from --cfg ruleset if omitted)")
    p_sync.add_argument("--cfg", required=True, type=Path)
    p_sync.add_argument("--bots", type=str, default="all", help="Comma-separated bot names or 'all' (default: all from galcon-bot-arena)")
    p_sync.add_argument("--games", type=int, default=60, help="Paired games per calibration opponent")
    p_sync.add_argument("--opponents", type=int, default=5, help="Number of nearest frozen rungs to bracket against")
    p_sync.add_argument("--workers", type=int, default=12)

    p_show = sub.add_parser("show", help="Display a frozen benchmark pool")
    p_show.add_argument("--pool", type=Path, default=None)
    p_show.add_argument("--cfg", type=Path, default=None, help="Auto-resolve pool for this cfg's ruleset")
    p_show.add_argument("--all-rungs", action="store_true", help="Show all raw calibrated rungs (bypass deduplication)")

    p_add = sub.add_parser("add-rung", help="Calibrate and append a new frozen checkpoint rung")
    p_add.add_argument("--pool", type=Path, default=None, help="Pool JSON (auto-resolved from --cfg ruleset if omitted)")
    p_add.add_argument("--id", required=True, type=str)
    p_add.add_argument("--model", required=True, type=Path)
    p_add.add_argument("--cfg", required=True, type=Path)
    p_add.add_argument("--simulations", type=int, default=50)
    p_add.add_argument("--games", type=int, default=60)
    p_add.add_argument("--opponents", type=int, default=4)
    p_add.add_argument("--workers", type=int, default=12)
    p_add.add_argument("--notes", type=str, default="")

    args = parser.parse_args()
    if args.cmd == "build-default":
        pool = build_default_pool(args.tournament_json, args.pool_root)
        print(pool.format_table())
    elif args.cmd == "init-bots":
        from tools.eval_galcon_bots import resolve_arena_bots

        bots = resolve_arena_bots(args.bots)
        pool = init_bot_pool(args.cfg, args.pool_root, games_per_pair=args.games, bots=bots, workers=args.workers)
        print(pool.format_table())
    elif args.cmd == "sync-bots":
        from tools.eval_galcon_bots import resolve_arena_bots

        target = args.pool or default_pool_path_for_cfg(args.cfg)
        bots = resolve_arena_bots(args.bots)
        sync_arena_bots(
            pool_path=target,
            cfg_path=args.cfg,
            bots=bots,
            games_per_opponent=args.games,
            num_opponents=args.opponents,
            workers=args.workers,
        )
        print(FrozenBenchmarkPool.load(target).format_table())
    elif args.cmd == "show":
        target = args.pool or (
            default_pool_path_for_cfg(args.cfg)
            if args.cfg
            else (default_canonical_6p_ladder_path() or DEFAULT_BENCHMARK_POOL_PATH)
        )
        pool = FrozenBenchmarkPool.load(target, curate=not bool(args.all_rungs))
        print(pool.format_table())
    elif args.cmd == "add-rung":
        target = args.pool or default_pool_path_for_cfg(args.cfg)
        add_calibrated_rung(
            pool_path=target,
            rung_id=args.id,
            model_pt=args.model,
            cfg_path=args.cfg,
            simulations=args.simulations,
            games_per_opponent=args.games,
            num_opponents=args.opponents,
            workers=args.workers,
            notes=args.notes,
        )
        print(FrozenBenchmarkPool.load(target).format_table())


if __name__ == "__main__":
    main()
