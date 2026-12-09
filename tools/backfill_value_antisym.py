#!/usr/bin/env python3
"""Backfill value anti-symmetry scalars into TensorBoard logs from existing SGFs.

Reads ``sgf/<iter>.sgf`` files and maps each iteration to its optimizer step via
``op.log`` (falling back to ``iter * training_step`` from the run's ``.cfg``).
Writes into a dedicated ``*.backfill_value_antisym`` tfevents file inside:
  - ``<run_dir>/log/learner``:
      ``async_learner/behavior_value_antisym_mae``
      ``async_learner/behavior_value_antisym_midgame_mae``
      ``async_learner/behavior_value_antisym_bias``
  - ``<run_dir>/tensorboard`` (if present):
      ``selfplay/value_antisym_*`` (x = iter)
      ``train/value_antisym_*`` (x = step)

Safe to run alongside live training / ``elo_ladder_galcon.py`` processes: it never
modifies existing tfevents files and atomically replaces only its own previous
``*.backfill_value_antisym`` file on re-runs.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Ensure CPU-only operation (never open a CUDA context alongside live training).
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.elo_ladder_galcon import parse_op_log  # noqa: E402
from tools.galcon_behavior_metrics import compute_sgf_value_symmetry  # noqa: E402

BACKFILL_SUFFIX = ".backfill_value_antisym"


def _eval_one_sgf(args: Tuple[int, str]) -> Tuple[int, float, Dict[str, float]]:
    it, path_str = args
    p = Path(path_str)
    try:
        mtime = float(p.stat().st_mtime)
    except OSError:
        mtime = 0.0
    metrics = compute_sgf_value_symmetry(p)
    return it, mtime, metrics


def _read_training_step_from_cfg(run_dir: Path) -> int:
    for cfg_path in sorted(run_dir.glob("*.cfg")):
        for raw in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line.startswith("learner_training_step="):
                try:
                    return max(1, int(line.split("=", 1)[1].strip()))
                except ValueError:
                    pass
    return 300


def _build_iter_to_step(run_dir: Path) -> Dict[int, int]:
    op_rows = parse_op_log(run_dir / "op.log")
    it_to_step: Dict[int, int] = {}
    for row in op_rows:
        if "iteration" not in row or "step" not in row:
            continue
        it = int(row["iteration"])
        step = int(row["step"])
        if it not in it_to_step or step > it_to_step[it]:
            it_to_step[it] = step
    return it_to_step


def _clean_old_backfill_files(tb_dir: Path) -> int:
    removed = 0
    if not tb_dir.is_dir():
        return 0
    for old in tb_dir.glob(f"events.out.tfevents.*{BACKFILL_SUFFIX}"):
        try:
            old.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def backfill_run(
    run_dir: Path,
    workers: int = 4,
    write_tensorboard_dir: bool = True,
    dry_run: bool = False,
) -> Dict[str, object]:
    from torch.utils.tensorboard import SummaryWriter

    sgf_dir = run_dir / "sgf"
    if not sgf_dir.is_dir():
        return {"run": run_dir.name, "status": "no_sgf_dir", "points": 0}

    sgf_items: List[Tuple[int, str]] = []
    for p in sgf_dir.glob("*.sgf"):
        if p.stem.isdigit():
            sgf_items.append((int(p.stem), str(p)))
    sgf_items.sort(key=lambda x: x[0])
    if not sgf_items:
        return {"run": run_dir.name, "status": "no_sgfs", "points": 0}

    it_to_step = _build_iter_to_step(run_dir)
    fallback_step_per_iter = _read_training_step_from_cfg(run_dir)

    if workers > 1 and len(sgf_items) > 16:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_eval_one_sgf, sgf_items, chunksize=16))
    else:
        results = [_eval_one_sgf(item) for item in sgf_items]

    rows: List[Tuple[int, int, float, Dict[str, float]]] = []
    for it, mtime, metrics in results:
        if not metrics:
            continue
        # Only backfill iterations that have completed OP training if op.log exists
        if it_to_step:
            if it not in it_to_step:
                continue
            step = it_to_step[it]
        else:
            step = it * fallback_step_per_iter
        rows.append((it, step, mtime, metrics))

    rows.sort(key=lambda r: r[1])
    if not rows:
        return {"run": run_dir.name, "status": "no_value_pairs", "points": 0}

    if not dry_run:
        learner_dir = run_dir / "log" / "learner"
        learner_dir.mkdir(parents=True, exist_ok=True)
        _clean_old_backfill_files(learner_dir)
        lw = SummaryWriter(log_dir=str(learner_dir), filename_suffix=BACKFILL_SUFFIX)
        try:
            for _it, step, mtime, metrics in rows:
                wt = mtime if mtime > 0 else None
                for k, v in metrics.items():
                    lw.add_scalar(f"async_learner/behavior_{k}", float(v), step, walltime=wt)
            lw.flush()
        finally:
            lw.close()

        tb_dir = run_dir / "tensorboard"
        if write_tensorboard_dir and tb_dir.is_dir():
            _clean_old_backfill_files(tb_dir)
            tw = SummaryWriter(log_dir=str(tb_dir), filename_suffix=BACKFILL_SUFFIX)
            try:
                for it, step, mtime, metrics in rows:
                    wt = mtime if mtime > 0 else None
                    for k, v in metrics.items():
                        tw.add_scalar(f"selfplay/{k}", float(v), it, walltime=wt)
                        tw.add_scalar(f"train/{k}", float(v), step, walltime=wt)
                tw.flush()
            finally:
                tw.close()

    first_it, first_step, _, first_m = rows[0]
    last_it, last_step, _, last_m = rows[-1]
    return {
        "run": run_dir.name,
        "status": "dry_run" if dry_run else "ok",
        "points": len(rows),
        "iter_range": f"{first_it}..{last_it}",
        "step_range": f"{first_step}..{last_step}",
        "first_mae": round(first_m.get("value_antisym_mae", float("nan")), 4),
        "last_mae": round(last_m.get("value_antisym_mae", float("nan")), 4),
        "last_mid_mae": round(last_m.get("value_antisym_midgame_mae", float("nan")), 4),
        "last_bias": round(last_m.get("value_antisym_bias", float("nan")), 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="One or more MiniZero run directories.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel CPU workers (default: 4).")
    parser.add_argument("--no-tensorboard-dir", action="store_true", help="Skip writing <run_dir>/tensorboard.")
    parser.add_argument("--dry-run", action="store_true", help="Parse SGFs and print stats without writing tfevents.")
    args = parser.parse_args(argv)

    for rdir in args.run_dirs:
        info = backfill_run(
            rdir,
            workers=max(1, int(args.workers)),
            write_tensorboard_dir=(not args.no_tensorboard_dir),
            dry_run=bool(args.dry_run),
        )
        print(info, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
