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
    wave_elapsed_s: Optional[float] = None   # Active running seconds elapsed in the current wave
    measured_wave_s: Optional[float] = None  # Measured wave duration (available after >=1 wave completes)
    estimated_wave_s: Optional[float] = None # Optional explicit input estimate for expected wave duration
    sp_batch: Optional[int] = None           # Parallel games per wave on this slot


@dataclasses.dataclass(frozen=True)
class SchedulerConfig:
    min_lease_s: float = 60.0            # Short anti-thrash debounce for brand-new leases
    switch_hysteresis: float = 1.50      # Challenger score must beat incumbent by >=50% to trigger switch
    default_wave_duration_s: float = 600.0  # Fallback expected wave duration when unmeasured
    wave_commit_fraction: float = 0.30   # Never preempt a wave once >30% of its expected duration has elapsed
    max_wave_protect_s: float = 5400.0   # Safety ceiling (90m) so a wedged process cannot pin a slot forever


def resolve_wave_duration_s(
    slot: WorkerSlotState,
    incumbent: Optional[ExperimentDemand],
    config: SchedulerConfig,
) -> float:
    """Return the best expected wave duration (seconds) for ``slot`` on ``incumbent``.

    Priority:
    1. ``slot.measured_wave_s`` (measured from completed wave(s) past iteration 1).
    2. ``slot.estimated_wave_s`` (explicit input parameter or peer-slot measurement).
    3. Estimate derived from ``incumbent.last_sp_time_s`` (scaled by ``sp_batch / sp_target`` when known).
    4. ``config.default_wave_duration_s``.
    """
    if slot.measured_wave_s is not None and slot.measured_wave_s > 0.0:
        return float(slot.measured_wave_s)
    if slot.estimated_wave_s is not None and slot.estimated_wave_s > 0.0:
        return float(slot.estimated_wave_s)
    if incumbent is not None and incumbent.last_sp_time_s is not None and incumbent.last_sp_time_s > 0.0:
        est = float(incumbent.last_sp_time_s)
        if slot.sp_batch and incumbent.sp_target > 0:
            est = est * (float(slot.sp_batch) / float(incumbent.sp_target))
        return max(30.0, min(float(config.max_wave_protect_s), est))
    return float(config.default_wave_duration_s)


def is_wave_committed(
    slot: WorkerSlotState,
    incumbent: Optional[ExperimentDemand],
    lease_age: float,
    config: SchedulerConfig,
) -> bool:
    """True when ``slot`` is > ``wave_commit_fraction`` (default 30%) through its current wave.

    Once a wave crosses the 30% commit threshold, it stays protected until the wave
    completes (which resets ``wave_elapsed_s`` to 0) or hits ``max_wave_protect_s``.
    """
    if slot.wave_elapsed_s is not None:
        elapsed = max(0.0, float(slot.wave_elapsed_s))
    elif slot.measured_wave_s is not None or slot.estimated_wave_s is not None:
        elapsed = max(0.0, float(lease_age))
    else:
        return False

    wave_dur = resolve_wave_duration_s(slot, incumbent, config)
    if wave_dur <= 0.0:
        return False
    commit_cutoff_s = wave_dur * float(config.wave_commit_fraction)
    return elapsed > commit_cutoff_s and elapsed < float(config.max_wave_protect_s)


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
      assignment if ``lease_age < min_lease_s`` OR if their current wave is
      more than ``wave_commit_fraction`` (default 30%) through its measured or
      estimated duration (preventing mid-wave game loss).
    - Cuttable slots (<=30% into wave and past ``min_lease_s``) and free slots
      are assigned greedily (fastest GPUs first) using weighted fair-share
      scoring ``priority * urgency / (assigned_weight + 1)``, with a
      ``switch_hysteresis`` margin favoring incumbents on ties.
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

    # Pass 1: Lock in draining slots (None), short anti-jitter leases, and committed (>30%) waves.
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
            and (lease_age < config.min_lease_s or is_wave_committed(s, incumbent, lease_age, config))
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
