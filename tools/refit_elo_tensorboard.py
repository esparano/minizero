#!/usr/bin/env python3
"""Refit historical MiniZero Galcon Elo evaluations onto the current canonical ladders.

Reads each run's ``elo_ladder/state.json`` (which preserves per-opponent W/D/L counts
for every evaluated checkpoint), maps each opponent ``rung_id`` to its current rating
in the matching canonical ``galcon-bot-arena/ladders/*.json`` file via
``load_canonical_ladder()``, re-runs 1D Bradley-Terry MLE
(``fit_1d_elo_against_fixed_rungs``), and rewrites ONLY the Elo rating scalar tags in
``<run_dir>/log/elo_evaluator/`` while preserving all other events (behavior metrics,
per-opponent win rates, wall times, etc.).

Backups are written OUTSIDE ``--runs-dir`` (default: ``<runs-dir>_elo_backup_<ts>``)
so TensorBoard never discovers duplicate backup event files.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import glob
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

DEFAULT_ARENA_DIR = Path(
    os.environ.get("GALCON_BOT_ARENA_DIR", "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena")
)
if str(DEFAULT_ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(DEFAULT_ARENA_DIR))

from galcon_bot_arena.ladders import load_canonical_ladder
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto import event_pb2
from tensorboard.summary.writer.record_writer import RecordWriter
from tools.benchmark_pool import fit_1d_elo_against_fixed_rungs

RUNG_ALIASES: Dict[str, str] = {
    "bot:gen8_search": "bot:gen8_5_search",
    "bot:wafflenn_main": "bot:wafflenn",
}

ITER_TAGS = {
    "elo_iter/rating": "elo",
    "elo_iter/rating_std": "elo_std",
    "elo_iter/best_rating": "best_elo",
}
STEP_TAGS = {
    "elo_step/rating": "elo",
    "elo_step/rating_std": "elo_std",
    "elo_step/best_rating": "best_elo",
}


def resolve_canonical_ladder_path(
    pool_path_str: Optional[str], ladder_dir: Path
) -> Optional[Path]:
    if not pool_path_str:
        return None
    p = Path(pool_path_str)
    if p.name == "benchmark_pool_snapshot.json" and p.is_file():
        try:
            snap = json.loads(p.read_text())
            src = snap.get("source_pool_path")
            if src:
                p = Path(src)
        except Exception:
            return None
    try:
        p_res = p.resolve()
        lad_res = ladder_dir.resolve()
    except Exception:
        return None
    if str(p_res).startswith(str(lad_res)) and p_res.is_file():
        return p_res
    return None


def _set_scalar_value(val_proto, new_val: float) -> bool:
    which = val_proto.WhichOneof("value")
    if which == "simple_value":
        val_proto.simple_value = float(new_val)
        return True
    if which == "tensor":
        t = val_proto.tensor
        if len(t.float_val) > 0:
            t.float_val[0] = float(new_val)
            return True
        if t.tensor_content:
            t.tensor_content = struct.pack("<f", float(new_val))
            return True
        t.float_val.append(float(new_val))
        return True
    return False


def refit_history(
    history: List[dict], ratings: Dict[str, float]
) -> Tuple[List[dict], List[float], List[str]]:
    """Return (updated_history, deltas, unmatched_rungs)."""
    new_hist: List[dict] = []
    deltas: List[float] = []
    unmatched: List[str] = []
    best_elo = -float("inf")

    for entry in history:
        opps = entry.get("opponents", [])
        if not opps:
            new_hist.append(dict(entry))
            deltas.append(0.0)
            continue

        pairs: List[Tuple[float, int, int, int]] = []
        new_opps: List[dict] = []
        for o in opps:
            raw_rid = o["rung_id"]
            rid = RUNG_ALIASES.get(raw_rid, raw_rid)
            elo = ratings.get(rid)
            if elo is None:
                elo = ratings.get(f"bot:{rid}")
            if elo is None:
                if raw_rid not in unmatched:
                    unmatched.append(raw_rid)
                elo = float(o["elo"])
            pairs.append((elo, int(o["wins"]), int(o["draws"]), int(o["losses"])))
            o_copy = dict(o)
            o_copy["elo"] = round(float(elo), 2)
            new_opps.append(o_copy)

        new_elo, new_std = fit_1d_elo_against_fixed_rungs(pairs)
        if new_elo > best_elo:
            best_elo = new_elo

        old_elo = float(entry["elo"])
        deltas.append(new_elo - old_elo)

        updated = dict(entry)
        updated["elo"] = round(float(new_elo), 2)
        updated["elo_std"] = round(float(new_std), 2)
        updated["best_elo"] = round(float(best_elo), 2)
        updated["opponents"] = new_opps
        new_hist.append(updated)

    return new_hist, deltas, unmatched


def rewrite_elo_evaluator_tb(
    elo_eval_dir: Path,
    refit_hist: Sequence[dict],
) -> Tuple[int, int]:
    """Rewrite all event files in ``elo_eval_dir`` into one clean rescaled file.

    Returns ``(total_events, updated_scalar_values)``.
    """
    event_files = sorted(elo_eval_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return 0, 0

    by_step: Dict[int, dict] = {int(h["step"]): h for h in refit_hist}
    by_envsteps: Dict[int, dict] = {int(h["envsteps"]): h for h in refit_hist}

    out_name = f"events.out.tfevents.{int(time.time())}.rescaled.{os.getpid()}.0"
    tmp_path = elo_eval_dir / f".tmp_{out_name}"
    final_path = elo_eval_dir / out_name

    total_events = 0
    updated_values = 0
    wrote_header = False

    with open(tmp_path, "wb") as fp:
        writer = RecordWriter(fp)
        for ef in event_files:
            for raw_bytes in RawEventFileLoader(str(ef)).Load():
                ev = event_pb2.Event.FromString(raw_bytes)
                if ev.WhichOneof("what") == "file_version":
                    if wrote_header:
                        continue
                    wrote_header = True
                elif ev.HasField("summary"):
                    step_val = int(ev.step)
                    for v in ev.summary.value:
                        if v.tag in ITER_TAGS and step_val in by_step:
                            field = ITER_TAGS[v.tag]
                            if _set_scalar_value(v, float(by_step[step_val][field])):
                                updated_values += 1
                        elif v.tag in STEP_TAGS and step_val in by_envsteps:
                            field = STEP_TAGS[v.tag]
                            if _set_scalar_value(v, float(by_envsteps[step_val][field])):
                                updated_values += 1
                writer.write(ev.SerializeToString())
                total_events += 1
        writer.flush()

    # Replace old event files with the single clean rescaled file.
    os.replace(str(tmp_path), str(final_path))
    for ef in event_files:
        if ef != final_path and ef.exists():
            ef.unlink()

    return total_events, updated_values


def process_runs(
    runs_dir: Path,
    ladder_dir: Path,
    *,
    apply: bool,
    backup_dir: Optional[Path],
    min_delta: float,
    only_runs: Optional[Sequence[str]] = None,
) -> int:
    ladder_cache: Dict[Path, Dict[str, float]] = {}
    state_files = sorted(runs_dir.glob("*/elo_ladder/state.json"))
    only_set = set(only_runs) if only_runs else None

    changed_count = 0
    unchanged_count = 0
    skipped_count = 0
    total_tb_scalars = 0

    for sf in state_files:
        run_dir = sf.parent.parent
        run_name = run_dir.name
        if only_set is not None and run_name not in only_set:
            continue

        state = json.loads(sf.read_text())
        bench = state.get("benchmark", {})
        hist = bench.get("history", [])
        if not hist:
            skipped_count += 1
            continue

        pool_path_str = bench.get("pool_path") or state.get("mode", {}).get("benchmark_pool")
        canon_path = resolve_canonical_ladder_path(pool_path_str, ladder_dir)
        if canon_path is None:
            skipped_count += 1
            continue

        if canon_path not in ladder_cache:
            canon = load_canonical_ladder(canon_path)
            ladder_cache[canon_path] = {r.player_id: float(r.elo) for r in canon.rungs}
        ratings = ladder_cache[canon_path]

        new_hist, deltas, unmatched = refit_history(hist, ratings)
        max_abs = max((abs(d) for d in deltas), default=0.0)
        if max_abs <= min_delta:
            unchanged_count += 1
            continue

        changed_count += 1
        tb_dir = run_dir / "log" / "elo_evaluator"
        mode_tag = "APPLY" if apply else "DRY  "
        unm_str = f" unmatched={unmatched}" if unmatched else ""
        print(
            f"[{mode_tag}] {run_name:54s} | {canon_path.name[:16]:16s} | "
            f"n={len(hist):3d} | min={min(deltas):+6.1f} max={max(deltas):+6.1f} last={deltas[-1]:+6.1f}{unm_str}"
        )

        if not apply:
            continue

        # 1. Back up state.json and log/elo_evaluator outside runs_dir
        if backup_dir is not None:
            run_bak = backup_dir / run_name
            run_bak.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sf, run_bak / "state.json")
            if tb_dir.is_dir():
                shutil.copytree(tb_dir, run_bak / "elo_evaluator", dirs_exist_ok=True)

        # 2. Update state.json atomically
        best_entry = max(new_hist, key=lambda x: float(x["elo"]))
        bench["history"] = new_hist
        bench["last_elo"] = float(new_hist[-1]["elo"])
        bench["best_elo"] = float(best_entry["elo"])
        bench["best_step"] = int(best_entry["step"])
        state["benchmark"] = bench
        tmp_sf = sf.with_suffix(".json.tmp")
        tmp_sf.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(str(tmp_sf), str(sf))

        # 3. Rewrite TensorBoard log/elo_evaluator/
        if tb_dir.is_dir():
            _, n_upd = rewrite_elo_evaluator_tb(tb_dir, new_hist)
            total_tb_scalars += n_upd

    print(
        f"\nSummary ({'APPLIED' if apply else 'DRY-RUN'}): "
        f"changed={changed_count}, unchanged={unchanged_count}, skipped={skipped_count}"
        + (f", tb_scalars_updated={total_tb_scalars}" if apply else "")
        + (f", backup_dir={backup_dir}" if apply and backup_dir else "")
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("/home/evan/minizero_runs"),
        help="Root directory containing MiniZero run folders.",
    )
    parser.add_argument(
        "--ladder-dir",
        type=Path,
        default=DEFAULT_ARENA_DIR / "ladders",
        help="Directory containing canonical galcon-bot-arena ladder JSON files.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually update state.json and TensorBoard logs (default is dry-run).",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="External directory to store pre-modification backups (default: <runs-dir>_elo_backup_<ts>).",
    )
    parser.add_argument(
        "--min-delta",
        type=float,
        default=0.15,
        help="Minimum max |new_elo - old_elo| to trigger a rewrite (default: 0.15).",
    )
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Optional list of specific run names to process.",
    )
    args = parser.parse_args()

    backup_dir = args.backup_dir
    if args.apply and backup_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = args.runs_dir.parent / f"{args.runs_dir.name}_elo_backup_{ts}"

    return process_runs(
        args.runs_dir,
        args.ladder_dir,
        apply=args.apply,
        backup_dir=backup_dir,
        min_delta=args.min_delta,
        only_runs=args.runs,
    )


if __name__ == "__main__":
    raise SystemExit(main())
