"""Automatic Elo-plateau learning-rate cooldown state machine for SP Cluster Hub.

Implements the validated 3-stage cooldown schedule from ``docs/Training_Playbook.md``:
    Stage 0: 3e-4  --[iter >= min_iter & 5 stale evals]-->  Stage 1: 1e-4
    Stage 1: 1e-4  --[+200 iters & 5 stale evals]-------->  Stage 2: 3e-5
    Stage 2: 3e-5  --[+200 iters & 5 stale evals]-------->  cooldown_complete = True

Guards against false triggers from canonical ladder anchor recalibrations by
comparing shared opponent frozen Elos across consecutive evaluations and resetting
the plateau window whenever any shared anchor shifts by > ``anchor_shift_tol``.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_COOLDOWN_STAGES: Tuple[float, ...] = (3e-4, 1e-4, 3e-5)
DEFAULT_PATIENCE_EVALS: int = 5
DEFAULT_MIN_ELO_GAIN: float = 20.0
DEFAULT_STAGE0_MIN_ITER: int = 1000
DEFAULT_STAGE0_BOOT_MIN_ITER: int = 400
DEFAULT_STAGE_MIN_ITERS: int = 200
DEFAULT_ANCHOR_SHIFT_TOL: float = 2.0


def _stage_index_for_lr(lr: float, stages: Sequence[float]) -> int:
    idx = 0
    for i, s_lr in enumerate(stages):
        if lr <= float(s_lr) * 1.05:
            idx = i
    return idx


def _extract_anchors(entry: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for opp in entry.get('opponents') or []:
        rid = opp.get('rung_id')
        elo = opp.get('elo')
        if rid is not None and elo is not None:
            try:
                val = float(elo)
                if math.isfinite(val):
                    out[str(rid)] = val
            except (TypeError, ValueError):
                pass
    return out


def _anchors_shifted(prev: Dict[str, float], cur: Dict[str, float], tol: float) -> bool:
    if not prev or not cur:
        return False
    for rid, cur_elo in cur.items():
        if rid in prev and abs(cur_elo - prev[rid]) > tol:
            return True
    return False


def make_manual_lr_state(
    prev_state: Optional[Dict[str, Any]],
    *,
    new_lr: float,
    current_iter: int,
    latest_eval_step: int,
    stages: Sequence[float] = DEFAULT_COOLDOWN_STAGES,
) -> Dict[str, Any]:
    """Reset plateau tracking cleanly after a manual ``set_lr`` override."""
    st = dict(prev_state or {})
    st_list = [float(x) for x in (st.get('stages') or stages)]
    idx = _stage_index_for_lr(float(new_lr), st_list)
    transitions = list(st.get('transitions') or [])
    transitions.append({
        'ts': round(time.time(), 1),
        'kind': 'manual',
        'iter': int(current_iter),
        'step': int(latest_eval_step),
        'new_lr': float(new_lr),
        'stage_idx': idx,
    })
    st.update({
        'stages': st_list,
        'stage_idx': idx,
        'stage_start_iter': int(current_iter),
        'stage_start_step': int(latest_eval_step) + 1 if latest_eval_step >= 0 else 0,
        'stage_best_elo': None,
        'stale_evals': 0,
        'last_seen_step': int(latest_eval_step),
        'cooldown_complete': False,
        'transitions': transitions[-16:],
    })
    return st


def evaluate_auto_lr_cooldown(
    state: Optional[Dict[str, Any]],
    *,
    history: Sequence[Dict[str, Any]],
    current_iter: int,
    current_lr: float,
    bootstrapped: bool = False,
    stages: Sequence[float] = DEFAULT_COOLDOWN_STAGES,
    patience_evals: int = DEFAULT_PATIENCE_EVALS,
    min_elo_gain: float = DEFAULT_MIN_ELO_GAIN,
    stage0_min_iter: int = DEFAULT_STAGE0_MIN_ITER,
    stage0_boot_min_iter: int = DEFAULT_STAGE0_BOOT_MIN_ITER,
    stage_min_iters: int = DEFAULT_STAGE_MIN_ITERS,
    anchor_shift_tol: float = DEFAULT_ANCHOR_SHIFT_TOL,
) -> Tuple[Dict[str, Any], Optional[float], Optional[str]]:
    """Advance the Elo-plateau cooldown state machine.

    Returns ``(new_state, recommended_lr_or_none, reason_or_none)``.
    """
    st: Dict[str, Any] = dict(state or {})
    st_list = [float(x) for x in (st.get('stages') or stages)]

    if 'stage_idx' not in st:
        init_idx = _stage_index_for_lr(float(current_lr), st_list)
        st = {
            'stages': st_list,
            'stage_idx': init_idx,
            'stage_start_iter': 0 if init_idx == 0 else int(current_iter),
            'stage_start_step': 0 if init_idx == 0 else (
                (max(int(e.get('step', -1)) for e in history) + 1) if history else 0
            ),
            'stage_best_elo': None,
            'stale_evals': 0,
            'last_seen_step': -1,
            'prev_anchors': {},
            'anchor_resets': 0,
            'cooldown_complete': False,
            'transitions': [],
        }

    stage_idx = int(st['stage_idx'])
    stage_start_iter = int(st.get('stage_start_iter', 0))
    stage_start_step = int(st.get('stage_start_step', 0))
    stage_best_elo = st.get('stage_best_elo')
    if stage_best_elo is not None:
        stage_best_elo = float(stage_best_elo)
    stale_evals = int(st.get('stale_evals', 0))
    last_seen_step = int(st.get('last_seen_step', -1))
    prev_anchors: Dict[str, float] = dict(st.get('prev_anchors') or {})
    anchor_resets = int(st.get('anchor_resets', 0))
    cooldown_complete = bool(st.get('cooldown_complete', False))
    transitions: List[Dict[str, Any]] = list(st.get('transitions') or [])

    sorted_hist = sorted(history, key=lambda e: int(e.get('step', -1)))
    for entry in sorted_hist:
        step = int(entry.get('step', -1))
        if step <= last_seen_step:
            continue
        raw_elo = entry.get('elo')
        if raw_elo is None:
            continue
        try:
            elo = float(raw_elo)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(elo):
            continue

        anchors = _extract_anchors(entry)
        shifted = _anchors_shifted(prev_anchors, anchors, anchor_shift_tol)
        if anchors:
            prev_anchors = anchors
        last_seen_step = step

        if step < stage_start_step:
            continue

        if shifted:
            stage_best_elo = elo
            stale_evals = 0
            anchor_resets += 1
        elif stage_best_elo is None or elo >= stage_best_elo + float(min_elo_gain):
            stage_best_elo = elo
            stale_evals = 0
        else:
            stale_evals += 1

    iters_in_stage = int(current_iter) - stage_start_iter
    req_iters = (
        int(stage0_boot_min_iter) if bootstrapped else int(stage0_min_iter)
    ) if stage_idx == 0 else int(stage_min_iters)

    recommended_lr: Optional[float] = None
    reason: Optional[str] = None

    if (not cooldown_complete) and stale_evals >= int(patience_evals) and iters_in_stage >= req_iters:
        if stage_idx + 1 < len(st_list):
            old_lr = st_list[stage_idx]
            stage_idx += 1
            recommended_lr = float(st_list[stage_idx])
            reason = (
                f'plateau ({stale_evals} consecutive stale evals < best+={min_elo_gain:.0f}, '
                f'iters_in_stage={iters_in_stage} >= {req_iters}): {old_lr:g} -> {recommended_lr:g}'
            )
            transitions.append({
                'ts': round(time.time(), 1),
                'kind': 'auto',
                'iter': int(current_iter),
                'step': int(last_seen_step),
                'old_lr': old_lr,
                'new_lr': recommended_lr,
                'stage_idx': stage_idx,
                'stage_best_elo': round(stage_best_elo, 1) if stage_best_elo is not None else None,
                'stale_evals': stale_evals,
            })
            stage_start_iter = int(current_iter)
            stage_start_step = int(last_seen_step) + 1
            stage_best_elo = None
            stale_evals = 0
        else:
            cooldown_complete = True
            reason = (
                f'cooldown_complete at final lr={st_list[stage_idx]:g} '
                f'({stale_evals} stale evals, iters_in_stage={iters_in_stage})'
            )

    new_state = {
        'stages': st_list,
        'stage_idx': stage_idx,
        'current_stage_lr': st_list[stage_idx],
        'stage_start_iter': stage_start_iter,
        'stage_start_step': stage_start_step,
        'stage_best_elo': round(stage_best_elo, 2) if stage_best_elo is not None else None,
        'stale_evals': stale_evals,
        'patience_evals': int(patience_evals),
        'last_seen_step': last_seen_step,
        'prev_anchors': prev_anchors,
        'anchor_resets': anchor_resets,
        'cooldown_complete': cooldown_complete,
        'transitions': transitions[-16:],
    }
    return new_state, recommended_lr, reason


def load_benchmark_history(run_dir: Path) -> Tuple[List[Dict[str, Any]], float]:
    """Load ``benchmark.history`` and file mtime from ``<run_dir>/elo_ladder/state.json``."""
    state_path = run_dir / 'elo_ladder' / 'state.json'
    if not state_path.is_file():
        return [], 0.0
    try:
        mtime = state_path.stat().st_mtime
        data = json.loads(state_path.read_text(encoding='utf-8'))
    except Exception:
        return [], 0.0
    bench = data.get('benchmark') or {}
    hist = bench.get('history') or []
    return (hist if isinstance(hist, list) else []), mtime
