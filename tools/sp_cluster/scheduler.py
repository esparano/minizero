"""Deficit- and backpressure-aware dynamic slot scheduler for MiniZero SP workers.

Pure-function core (``compute_slot_assignments``) makes scheduling policies
deterministic and thoroughly unit-testable.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence


# Relative self-play throughput weights per single worker slot by accelerator class.
GPU_SLOT_WEIGHT: Dict[str, float] = {
    'L4': 1.0,
    'RTX5080': 1.5,
    'LOCAL_GPU': 1.2,
    'T4': 0.55,
    'CPU': 0.15,
}


def slot_speed_weight(accelerator: str) -> float:
    key = (accelerator or 'CPU').upper().replace(' ', '')
    for prefix, weight in GPU_SLOT_WEIGHT.items():
        if prefix in key:
            return weight
    return 0.8 if 'GPU' in key or 'RTX' in key or 'NVIDIA' in key else 0.2


@dataclasses.dataclass(frozen=True)
class ExperimentDemand:
    """Live SP demand snapshot for one active or attached experiment."""

    exp_id: str
    priority: float = 1.0
    accepting_sp: bool = True        # True when ZeroServer is connected & SP is running (not paused/stopped)
    op_in_flight: bool = False       # True when local learner is currently executing an OP step
    last_sp_time_s: Optional[float] = None
    last_op_time_s: Optional[float] = None
    sp_collected: int = 0
    sp_target: int = 50
    heavy_model: bool = False        # Hint to prefer faster GPUs (e.g. L4 over T4/CPU)
    max_slots: Optional[int] = None  # Optional cap (e.g., 1 during fresh-run warmup iters 1..3)

    def sp_urgency(self) -> float:
        """Compute stable urgency multiplier (priority-driven; avoids per-iteration sp_time oscillation)."""
        if not self.accepting_sp:
            return 0.0
        return 1.0


@dataclasses.dataclass(frozen=True)
class WorkerSlotState:
    """State of one schedulable SP worker slot."""

    slot_id: str                     # Unique key: "<worker_id>:<slot_idx>"
    worker_id: str
    accelerator: str                 # e.g., "L4", "T4", "CPU"
    current_exp_id: Optional[str] = None
    assigned_since: float = 0.0      # Unix timestamp when current_exp_id was assigned
    draining: bool = False           # True if parent VM is recycling/shutting down


@dataclasses.dataclass(frozen=True)
class SchedulerConfig:
    min_lease_s: float = 900.0       # Sticky 15m lease so multi-minute SP waves finish before any preemption
    switch_hysteresis: float = 1.50  # Challenger score must beat incumbent by >=50% to trigger switch


def compute_slot_assignments(
    experiments: Sequence[ExperimentDemand],
    slots: Sequence[WorkerSlotState],
    now: float,
    config: SchedulerConfig = SchedulerConfig(),
) -> Dict[str, Optional[str]]:
    """Assign each worker slot to an ``exp_id`` (or ``None`` if idle/draining).

    Guarantees:
    - Draining slots always get ``None``.
    - Slots currently assigned to an experiment that is no longer accepting SP
      (paused, completed, disconnected, or OP-backpressured ``stop``) are
      **immediately** freed and reassigned with zero lease wait.
    - Slots whose incumbent experiment is still accepting SP keep their
      assignment while ``now - assigned_since < min_lease_s`` (preventing
      subprocess restart thrashing).
    - Expired leases and free slots are assigned greedily (fastest GPUs first)
      using weighted fair-share scoring ``priority * urgency / (assigned_weight + 1)``,
      with a ``switch_hysteresis`` margin favoring incumbents on ties.
    """
    exp_map: Dict[str, ExperimentDemand] = {e.exp_id: e for e in experiments}
    active_exps = [e for e in experiments if e.accepting_sp and e.priority > 0]

    assignments: Dict[str, Optional[str]] = {}
    assigned_weight: Dict[str, float] = {e.exp_id: 0.0 for e in active_exps}
    assigned_count: Dict[str, int] = {e.exp_id: 0 for e in active_exps}

    if not active_exps:
        return {s.slot_id: None for s in slots}

    def _has_capacity(exp: ExperimentDemand) -> bool:
        return exp.max_slots is None or assigned_count[exp.exp_id] < exp.max_slots

    # Pass 1: Lock in draining slots (None) and active sticky leases whose experiment still needs SP.
    mutable_slots: List[WorkerSlotState] = []
    for s in slots:
        if s.draining:
            assignments[s.slot_id] = None
            continue
        incumbent = exp_map.get(s.current_exp_id) if s.current_exp_id else None
        lease_age = max(0.0, now - s.assigned_since) if s.assigned_since > 0 else float('inf')
        if (
            incumbent is not None
            and incumbent.accepting_sp
            and incumbent.priority > 0
            and _has_capacity(incumbent)
            and lease_age < config.min_lease_s
        ):
            assignments[s.slot_id] = incumbent.exp_id
            assigned_weight[incumbent.exp_id] += slot_speed_weight(s.accelerator)
            assigned_count[incumbent.exp_id] += 1
        else:
            mutable_slots.append(s)

    # Pass 2: Assign free & lease-expired slots, strongest accelerators first so heavy
    # models naturally land on L4s before T4/CPU slots fill in.
    mutable_slots.sort(key=lambda s: (-slot_speed_weight(s.accelerator), s.slot_id))

    for s in mutable_slots:
        w = slot_speed_weight(s.accelerator)
        incumbent_id = (
            s.current_exp_id
            if (s.current_exp_id in assigned_weight and _has_capacity(exp_map[s.current_exp_id]))
            else None
        )

        def score_for(exp: ExperimentDemand) -> float:
            sc = exp.priority * exp.sp_urgency() / (assigned_weight[exp.exp_id] + 1.0)
            # Mild hardware affinity: heavy models get +15% preference on fast GPU slots
            if exp.heavy_model and w >= 0.9:
                sc *= 1.15
            return sc

        best_exp: Optional[ExperimentDemand] = None
        best_score = -1.0
        for exp in active_exps:
            if not _has_capacity(exp):
                continue
            sc = score_for(exp)
            if sc > best_score:
                best_score = sc
                best_exp = exp

        if best_exp is None:
            assignments[s.slot_id] = None
            continue
        chosen_id = best_exp.exp_id

        # Apply hysteresis if slot already has a valid active incumbent
        if incumbent_id is not None and incumbent_id != chosen_id:
            inc_score = score_for(exp_map[incumbent_id])
            if best_score < inc_score * config.switch_hysteresis:
                chosen_id = incumbent_id

        assignments[s.slot_id] = chosen_id
        assigned_weight[chosen_id] += w
        assigned_count[chosen_id] += 1

    return assignments
