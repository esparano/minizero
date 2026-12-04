#!/usr/bin/env python3
"""Multi-size canonical ladder Elo evaluator + learner TensorBoard mirror for Phase 2 universal Galcon models.

Evaluates synced checkpoints from a universal multi-size Entity Transformer run across multiple
fixed-size canonical galcon-bot-arena ladders (e.g. 6p, 16p, 26p, 48p redir) on CPU and logs:
  - Per-size Elo ratings: elo_6p/rating, elo_16p/rating, elo_26p/rating, elo_48p/rating
  - Aggregate mean Elo:   elo_iter/rating, elo_iter/best_rating
  - Mirrored learner metrics in <run_dir>/log/learner (Training.log + op.log)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from torch.utils.tensorboard import SummaryWriter

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.bots import make_bot
from tools.benchmark_pool import FrozenBenchmarkPool, fit_1d_elo_against_fixed_rungs
from tools.elo_ladder_galcon import (
    list_checkpoints,
    parse_op_log,
    parse_training_log,
    play_paired_match,
)
from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, MiniZeroPolicyPlayer

_DEFAULT_LADDERS = (
    ("6p", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena/ladders/g2_200x200_6p_sym_ns0-10_np15-100_t100_redir.json"),
    ("16p", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena/ladders/g2_480x320_16p_sym_ns0-45_np15-100_t240_redir.json"),
    ("26p", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena/ladders/g2_618x412_26p_sym_ns0-45_np15-100_t240_redir.json"),
    ("48p", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena/ladders/g2_840x560_48p_sym_ns0-45_np15-100_t360_redir.json"),
)


def _find_run_cfg(run_dir: Path) -> Optional[Path]:
    direct = run_dir / f"{run_dir.name}.cfg"
    if direct.is_file():
        return direct
    cfgs = sorted(run_dir.glob("*.cfg"))
    return cfgs[0] if cfgs else None


def _build_size_eval_cfg(base_cfg_path: Path, ladder_json: Path, out_cfg_path: Path) -> Path:
    data = json.loads(ladder_json.read_text(encoding="utf-8"))
    sc = data.get("sim_config", {})
    overrides = {
        "env_galcon_num_planets": str(int(sc.get("num_planets", 16))),
        "env_galcon_grid_max_x": str(float(sc.get("width", 480.0)) * 0.5),
        "env_galcon_grid_max_y": str(float(sc.get("height", 320.0)) * 0.5),
        "env_galcon_max_episode_steps": str(int(sc.get("max_ticks", 240))),
        "env_galcon_tick_seconds": str(float(sc.get("tick_dt", 0.25))),
        "env_galcon_fleet_speed": str(float(sc.get("fleet_speed", 40.0))),
        "env_galcon_neutral_min_cost": str(float(sc.get("neutral_ships_min", 0.0))),
        "env_galcon_neutral_max_cost": str(float(sc.get("neutral_ships_max", 45.0))),
        "env_galcon_neutral_min_production": str(float(sc.get("neutral_prod_min", 15.0))),
        "env_galcon_neutral_max_production": str(float(sc.get("neutral_prod_max", 100.0))),
        "env_galcon_enable_fleet_redirection": "true" if bool(sc.get("allow_redirect", True)) else "false",
        "env_galcon_min_planets": "0",
        "env_galcon_max_planets_gen": "0",
        "env_galcon_min_density": "0.0",
        "env_galcon_max_density": "0.0",
        "env_galcon_min_aspect_ratio": "0.0",
        "env_galcon_max_aspect_ratio": "0.0",
        "env_galcon_dynamic_horizon": "false",
        "env_galcon_dynamic_gamma": "false",
    }
    lines: List[str] = []
    seen = set()
    for raw in base_cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        stripped = raw.split("#", 1)[0].strip()
        if "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in overrides:
                lines.append(f"{key}={overrides[key]}")
                seen.add(key)
                continue
        lines.append(raw)
    for k, v in overrides.items():
        if k not in seen:
            lines.append(f"{k}={v}")
    out_cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_cfg_path


def _snapshot_pt(ckpt_path: Path, snap_dir: Path) -> Path:
    prev = -1
    for _ in range(10):
        cur = ckpt_path.stat().st_size if ckpt_path.is_file() else -1
        if cur > 0 and cur == prev:
            break
        prev = cur
        time.sleep(0.2)
    dst = snap_dir / ckpt_path.name
    shutil.copy2(ckpt_path, dst)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-ladder Elo evaluator for Phase 2 universal Galcon runs.")
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--cfg", type=Path, default=None, help="Fallback base config if run_dir/*.cfg not synced yet.")
    ap.add_argument("--simulations", type=int, default=50)
    ap.add_argument("--gpu", type=int, default=-1)
    ap.add_argument("--min-step-gap", type=int, default=12000)
    ap.add_argument("--games-per-opponent", type=int, default=8)
    ap.add_argument("--opponents-per-eval", type=int, default=4)
    ap.add_argument("--poll-interval", type=float, default=30.0)
    ap.add_argument("--ladders", type=str, default="", help="Optional comma-separated tag=path overrides.")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_dir / "elo_ladder"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "multi_state.json"

    def resolve_ladders() -> List[Tuple[str, Path]]:
        if args.ladders.strip():
            out: List[Tuple[str, Path]] = []
            for tok in args.ladders.split(","):
                tag, path_s = tok.split("=", 1)
                p = Path(path_s.strip())
                if p.is_file():
                    out.append((tag.strip(), p))
            return out
        return [(tag, Path(path_s)) for tag, path_s in _DEFAULT_LADDERS if Path(path_s).is_file()]

    state: Dict[str, object] = {
        "last_mirrored_op_step": -1,
        "last_eval_step": -1,
        "best_mean_elo": -1e9,
        "per_size_last_elo": {},
        "per_size_best_elo": {},
        "history": [],
    }
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            state.update(loaded)
        except Exception:
            pass

    learner_tb = SummaryWriter(log_dir=str(run_dir / "log" / "learner"))
    elo_tb = SummaryWriter(log_dir=str(run_dir / "log" / "elo_evaluator"))

    def save_state() -> None:
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, state_path)

    def mirror_learner_logs() -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
        sp_iters = parse_training_log(run_dir / "Training.log")
        op_rows = parse_op_log(run_dir / "op.log")
        iter_sp_map = {int(r["iteration"]): r for r in sp_iters}
        latest_timed_sp = None
        for r in reversed(sp_iters):
            if "actor_learner_balance" in r:
                latest_timed_sp = r
                break

        wrote = False
        last_step = int(state.get("last_mirrored_op_step", -1))
        for row in op_rows:
            step = int(row["step"])
            if step <= last_step:
                continue
            if "loss_policy" in row:
                learner_tb.add_scalar("learner_iter/policy_loss_avg", row["loss_policy"], step)
            if "loss_value" in row:
                learner_tb.add_scalar("learner_iter/value_loss_avg", row["loss_value"], step)
            if "loss_policy" in row and "loss_value" in row:
                learner_tb.add_scalar("learner_iter/total_loss_avg", row["loss_policy"] + row["loss_value"], step)
            if "policy_entropy" in row:
                learner_tb.add_scalar("learner_iter/policy_entropy_avg", row["policy_entropy"], step)
            if "target_policy_entropy" in row:
                learner_tb.add_scalar("learner_iter/target_policy_entropy_avg", row["target_policy_entropy"], step)
            if "policy_action0_prob" in row:
                learner_tb.add_scalar("learner_iter/policy_action0_prob_avg", row["policy_action0_prob"], step)
            if "target_action0_prob" in row:
                learner_tb.add_scalar("learner_iter/action0_taken_rate_avg", row["target_action0_prob"], step)
            if "total_grad_norm_before_clip" in row:
                learner_tb.add_scalar("learner_iter/total_grad_norm_before_clip_avg", row["total_grad_norm_before_clip"], step)
            if "predicted_values" in row:
                learner_tb.add_scalar("learner_iter/predicted_values_avg", row["predicted_values"], step)
            if "target_value" in row:
                learner_tb.add_scalar("learner_iter/target_value_avg", row["target_value"], step)
            if "lr" in row:
                learner_tb.add_scalar("learner_iter/cur_lr_avg", row["lr"], step)

            it = int(row["iteration"])
            sp = iter_sp_map.get(it) or (sp_iters[-1] if sp_iters else None)
            if sp is not None:
                cum_env = float(sp["cum_envsteps"])
                learner_tb.add_scalar("async_learner/ingested_envsteps", cum_env, step)
                if "cum_episodes" in sp:
                    learner_tb.add_scalar("async_learner/ingested_episodes", float(sp["cum_episodes"]), step)
                if cum_env > 0:
                    learner_tb.add_scalar("async_learner/replay_ratio", step / cum_env, step)
                if "avg_len" in sp:
                    learner_tb.add_scalar("async_learner/avg_game_length", sp["avg_len"], step)
                if "avg_ret" in sp:
                    learner_tb.add_scalar("async_learner/behavior_p1_win_rate", 0.5 * (sp["avg_ret"] + 1.0), step)
                timing_src = sp if "actor_learner_balance" in sp else latest_timed_sp
                if timing_src is not None and "actor_learner_balance" in timing_src:
                    learner_tb.add_scalar("async_learner/actor_learner_balance", timing_src["actor_learner_balance"], step)
                    learner_tb.add_scalar("async_learner/sp_time_sec", timing_src["sp_time_sec"], step)
                    learner_tb.add_scalar("async_learner/op_time_sec", timing_src["op_time_sec"], step)
            last_step = step
            wrote = True

        if wrote:
            state["last_mirrored_op_step"] = last_step
            learner_tb.flush()
            save_state()
        return sp_iters, op_rows

    def eval_checkpoint_all_sizes(step: int, ckpt_path: Path, base_cfg: Path) -> None:
        ladder_specs = resolve_ladders()
        if not ladder_specs:
            return
        print(f"[multi-elo] Evaluating {run_dir.name} step={step} across {[t for t, _ in ladder_specs]} ...", flush=True)
        num_pairs = max(1, args.games_per_opponent // 2)
        per_size_last: Dict[str, float] = dict(state.get("per_size_last_elo", {}))
        per_size_best: Dict[str, float] = dict(state.get("per_size_best_elo", {}))
        results_this_step: Dict[str, Dict[str, float]] = {}

        with tempfile.TemporaryDirectory(prefix=f"mz_multi_elo_{step}_") as td:
            td_path = Path(td)
            snap_pt = _snapshot_pt(ckpt_path, td_path)

            for tag, ladder_path in ladder_specs:
                if not ladder_path.is_file():
                    continue
                t0 = time.perf_counter()
                eval_cfg = _build_size_eval_cfg(base_cfg, ladder_path, td_path / f"eval_{tag}.cfg")
                pool = FrozenBenchmarkPool.load(ladder_path)
                sim_spec = ArenaSimSpec.from_cfg(eval_cfg)
                assert mz_py.load_config_file(str(eval_cfg))
                env = mz_py.Environment()

                cur_est = float(per_size_last.get(tag, 400.0))
                rungs = pool.select_opponents(cur_est, k=args.opponents_per_eval)
                # Keep bot-only rungs on non-6p ladders (or all curated rungs if cfg exists)
                valid_rungs = []
                for rg in rungs:
                    if rg.kind == "bot":
                        valid_rungs.append(rg)
                    else:
                        opp_pt = rg.resolved_model_path(pool.pool_dir)
                        opp_cfg = rg.resolved_cfg_path(pool.pool_dir)
                        if opp_pt and opp_pt.is_file() and opp_cfg and opp_cfg.is_file():
                            valid_rungs.append(rg)
                if not valid_rungs:
                    continue

                if args.simulations > 0:
                    cand_kind = "console"
                    cand_obj = MiniZeroConsolePlayer(snap_pt, eval_cfg, simulations=args.simulations, gpu_id=args.gpu)
                else:
                    cand_kind = "policy"
                    cand_obj = MiniZeroPolicyPlayer(snap_pt, gpu_id=args.gpu)

                bt_inputs: List[Tuple[float, int, int, int]] = []
                tot_w = tot_d = tot_l = 0
                try:
                    for rg in valid_rungs:
                        seeds = pool.seeds_for_rung(rg.rung_id, num_pairs)
                        if rg.kind == "bot":
                            bot_name = rg.bot_type or rg.rung_id.replace("bot:", "")
                            opp_obj = make_bot(bot_name) if bot_name not in ("random", "pass") else None
                            res = play_paired_match(
                                env, seeds, cand_kind, cand_obj, f"iter_{step}",
                                "bot", opp_obj, bot_name, sim_spec=sim_spec,
                            )
                        else:
                            opp_pt = rg.resolved_model_path(pool.pool_dir)
                            opp_cfg = rg.resolved_cfg_path(pool.pool_dir)
                            assert opp_pt is not None and opp_cfg is not None
                            opp_player = MiniZeroConsolePlayer(opp_pt, opp_cfg, simulations=rg.simulations, gpu_id=args.gpu)
                            try:
                                res = play_paired_match(
                                    env, seeds, cand_kind, cand_obj, f"iter_{step}",
                                    "console", opp_player, rg.rung_id, sim_spec=sim_spec,
                                )
                            finally:
                                opp_player.close()
                        w, d, l = int(res["wins_a"]), int(res["draws"]), int(res["losses_a"])
                        tot_w += w
                        tot_d += d
                        tot_l += l
                        bt_inputs.append((float(rg.elo), w, d, l))
                finally:
                    if cand_kind == "console":
                        cand_obj.close()

                elo, elo_std = fit_1d_elo_against_fixed_rungs(bt_inputs)
                per_size_last[tag] = float(elo)
                prev_best = float(per_size_best.get(tag, -1e9))
                if elo > prev_best:
                    per_size_best[tag] = float(elo)
                wr = (tot_w + 0.5 * tot_d) / max(1, tot_w + tot_d + tot_l)
                dt = time.perf_counter() - t0
                elo_tb.add_scalar(f"elo_{tag}/rating", float(elo), step)
                elo_tb.add_scalar(f"elo_{tag}/best_rating", float(per_size_best[tag]), step)
                elo_tb.add_scalar(f"elo_{tag}/win_rate", float(wr), step)
                results_this_step[tag] = {"elo": round(float(elo), 2), "std": round(float(elo_std), 2), "wr": round(wr, 4)}
                print(
                    f"  [{run_dir.name} step={step}] {tag:3s}: Elo={elo:7.1f} (+/-{elo_std:4.1f}) "
                    f"WR={wr*100:5.1f}% ({tot_w}W/{tot_d}D/{tot_l}L) in {dt:.1f}s",
                    flush=True,
                )

        if results_this_step:
            mean_elo = sum(v["elo"] for v in results_this_step.values()) / float(len(results_this_step))
            best_mean = max(float(state.get("best_mean_elo", -1e9)), mean_elo)
            state["best_mean_elo"] = best_mean
            state["last_eval_step"] = step
            state["per_size_last_elo"] = per_size_last
            state["per_size_best_elo"] = per_size_best
            hist = list(state.get("history", []))
            hist.append({"step": step, "mean_elo": round(mean_elo, 2), "sizes": results_this_step, "ts": time.strftime("%Y-%m-%d %H:%M:%S")})
            state["history"] = hist
            elo_tb.add_scalar("elo_iter/rating", mean_elo, step)
            elo_tb.add_scalar("elo_iter/best_rating", best_mean, step)
            elo_tb.flush()
            save_state()
            print(f"  [{run_dir.name} step={step}] MEAN Elo across {len(results_this_step)} sizes = {mean_elo:.1f}", flush=True)

    try:
        while True:
            mirror_learner_logs()
            base_cfg = _find_run_cfg(run_dir) or args.cfg
            if base_cfg is not None and base_cfg.is_file():
                ckpts = list_checkpoints(run_dir / "model")
                last_eval = int(state.get("last_eval_step", -1))
                picked: Optional[Tuple[int, Path]] = None
                for step, pt_path in ckpts:
                    if last_eval < 0 and step == 0:
                        picked = (step, pt_path)
                        break
                    if step >= last_eval + args.min_step_gap:
                        picked = (step, pt_path)
                if picked is not None:
                    eval_checkpoint_all_sizes(picked[0], picked[1], base_cfg)
            if args.once:
                break
            time.sleep(args.poll_interval)
    finally:
        learner_tb.close()
        elo_tb.close()


if __name__ == "__main__":
    main()
