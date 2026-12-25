"""Central Flask Hub server: worker registry, dynamic scheduler, artifact server, and dashboard API."""

from __future__ import annotations

import collections
import dataclasses
import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from flask import Flask, Response, jsonify, request, send_file

try:
    import psutil  # type: ignore
    psutil.cpu_percent(interval=None)  # prime non-blocking sampler
except Exception:
    psutil = None  # type: ignore

from .colab_fleet import ColabFleetManager, DEFAULT_GALCON_DIR, DEFAULT_MINIZERO_DIR
from .experiment_manager import DEFAULT_PYTHON, ExperimentManager
from .op_arbiter import OpArbiter
from .scheduler import SchedulerConfig, WorkerSlotState, compute_slot_assignments
from .store import ClusterStore, DEFAULT_STATE_DIR


PINNED_TENSORBOARD_URL = (
    'http://127.0.0.1:6006/?pinnedCards=%5B'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22elo_iter/rating%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22elo_iter/self_rating%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22evaluator_iter/eval/episode_length%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_mean_send_pct_avg%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/value_loss_avg%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_loss_avg%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_entropy_avg%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/behavior_value_antisym_mae%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/behavior_value_antisym_midgame_mae%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/behavior_value_antisym_bias%22%7D%2C'
    '%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/actor_learner_balance%22%7D'
    '%5D#timeseries'
)


_LOCAL_GPU_CACHE_LOCK = threading.Lock()
_LOCAL_GPU_CACHE_TS: float = 0.0
_LOCAL_GPU_CACHE_VAL: Dict[str, Any] = {'name': None, 'util': None, 'vram_used_mb': None, 'vram_total_mb': None}
_LOCAL_GPU_CACHE_TTL_S: float = 15.0
_LOCAL_GPU_SAMPLER_STARTED: bool = False

_OP_THROTTLE_PATH = Path.home() / '.local' / 'share' / 'minizero_cluster' / 'op_throttle.json'
_OP_THROTTLE_PRESETS: Dict[str, Dict[str, Any]] = {
    'fast_safe': {'preset': 'fast_safe', 'step_sleep_ms': 15, 'max_gpu_duty': 0.85, 'pause_op': False},
    'smooth': {'preset': 'smooth', 'step_sleep_ms': 25, 'max_gpu_duty': 0.65, 'pause_op': False},
    'gentle': {'preset': 'gentle', 'step_sleep_ms': 50, 'max_gpu_duty': 0.45, 'pause_op': False},
    'ultra_gentle': {'preset': 'ultra_gentle', 'step_sleep_ms': 100, 'max_gpu_duty': 0.25, 'pause_op': False},
    'full': {'preset': 'full', 'step_sleep_ms': 0, 'max_gpu_duty': 1.0, 'pause_op': False},
}


def _resolve_nvidia_smi_cmd() -> Optional[str]:
    """On WSL2, ALWAYS prefer Windows host nvidia-smi.exe to avoid WSL2 dxgkrnl VMBus hangs."""
    win_nv = '/mnt/c/Windows/System32/nvidia-smi.exe'
    if os.path.exists(win_nv):
        return win_nv
    win_nvsmi = '/mnt/c/Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe'
    if os.path.exists(win_nvsmi):
        return win_nvsmi
    nv = shutil.which('nvidia-smi')
    if nv:
        return nv
    if os.path.exists('/usr/lib/wsl/lib/nvidia-smi'):
        return '/usr/lib/wsl/lib/nvidia-smi'
    return None


def _wsl_interop_env(nv_cmd: str) -> Optional[Dict[str, str]]:
    """Ensure Windows .exe calls from detached WSL2 daemons use a live WSL_INTEROP socket."""
    if not nv_cmd.lower().endswith('.exe'):
        return None
    env = os.environ.copy()
    if os.path.exists('/run/WSL/1_interop'):
        env['WSL_INTEROP'] = '/run/WSL/1_interop'
        return env
    # Fallback: find any interop socket whose owning PID is still alive
    try:
        for name in sorted(os.listdir('/run/WSL')):
            if name.endswith('_interop'):
                pid_str = name[:-len('_interop')]
                if pid_str.isdigit() and os.path.isdir(f'/proc/{pid_str}'):
                    env['WSL_INTEROP'] = f'/run/WSL/{name}'
                    return env
    except OSError:
        pass
    return env


def _poll_local_gpu_once() -> Dict[str, Any]:
    out: Dict[str, Any] = {'name': None, 'util': None, 'vram_used_mb': None, 'vram_total_mb': None}
    nv = _resolve_nvidia_smi_cmd()
    if not nv:
        return out
    try:
        raw = subprocess.check_output(
            [nv, '--query-gpu=name,utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
            text=True,
            timeout=10.0,
            stderr=subprocess.DEVNULL,
            env=_wsl_interop_env(nv),
        ).strip()
        if raw:
            parts = [p.strip() for p in raw.splitlines()[0].split(',')]
            if len(parts) >= 4:
                out['name'] = parts[0]
                out['util'] = int(float(parts[1]))
                out['vram_used_mb'] = int(float(parts[2]))
                out['vram_total_mb'] = int(float(parts[3]))
    except Exception:
        return {}
    return out


def _gpu_sampler_bg_loop() -> None:
    global _LOCAL_GPU_CACHE_TS, _LOCAL_GPU_CACHE_VAL
    while True:
        sample = _poll_local_gpu_once()
        if sample:
            with _LOCAL_GPU_CACHE_LOCK:
                _LOCAL_GPU_CACHE_VAL = sample
                _LOCAL_GPU_CACHE_TS = time.monotonic()
        time.sleep(_LOCAL_GPU_CACHE_TTL_S)


def _sample_local_gpu() -> Dict[str, Any]:
    """Non-blocking cached GPU stats read (background thread runs nvidia-smi.exe on WSL2)."""
    global _LOCAL_GPU_SAMPLER_STARTED
    with _LOCAL_GPU_CACHE_LOCK:
        if not _LOCAL_GPU_SAMPLER_STARTED:
            _LOCAL_GPU_SAMPLER_STARTED = True
            threading.Thread(target=_gpu_sampler_bg_loop, name='LocalGpuSampler', daemon=True).start()
        return dict(_LOCAL_GPU_CACHE_VAL)


def _read_op_throttle() -> Dict[str, Any]:
    default = dict(_OP_THROTTLE_PRESETS['fast_safe'])
    try:
        if _OP_THROTTLE_PATH.is_file():
            data = json.loads(_OP_THROTTLE_PATH.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                default.update(data)
    except Exception:
        pass
    return default


def _write_op_throttle(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cur = _read_op_throttle()
    preset = cfg.get('preset')
    if isinstance(preset, str) and preset in _OP_THROTTLE_PRESETS:
        cur.update(_OP_THROTTLE_PRESETS[preset])
    if 'step_sleep_ms' in cfg and cfg['step_sleep_ms'] is not None:
        cur['step_sleep_ms'] = max(0, min(500, int(cfg['step_sleep_ms'])))
    if 'max_gpu_duty' in cfg and cfg['max_gpu_duty'] is not None:
        cur['max_gpu_duty'] = max(0.1, min(1.0, float(cfg['max_gpu_duty'])))
    if 'pause_op' in cfg and cfg['pause_op'] is not None:
        cur['pause_op'] = bool(cfg['pause_op'])
    _OP_THROTTLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = _OP_THROTTLE_PATH.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(cur, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, _OP_THROTTLE_PATH)
    return cur


def _sample_local_cpu() -> Dict[str, Any]:
    cores = os.cpu_count() or 1
    out: Dict[str, Any] = {
        'cpu_pct': None,
        'cores': cores,
        'physical_cores': None,
        'load_1m': None,
        'ram_used_gb': None,
        'ram_total_gb': None,
        'ram_pct': None,
    }
    try:
        out['load_1m'] = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    if psutil is not None:
        try:
            out['cpu_pct'] = round(float(psutil.cpu_percent(interval=None)), 1)
            out['physical_cores'] = psutil.cpu_count(logical=False)
            vm = psutil.virtual_memory()
            out['ram_used_gb'] = round(vm.used / (1024 ** 3), 1)
            out['ram_total_gb'] = round(vm.total / (1024 ** 3), 1)
            out['ram_pct'] = round(float(vm.percent), 1)
        except Exception:
            pass
    elif out['load_1m'] is not None:
        out['cpu_pct'] = round(min(100.0, 100.0 * out['load_1m'] / max(1, cores)), 1)
    return out


SLOT_GPM_WINDOW_S = 1200.0  # 20-minute rolling window (covers ~1 full Colab/local GPU wave)
SLOT_GPM_MIN_SPAN_S = 120.0  # require >=2m of hub-side history before overriding worker-reported g/m


@dataclasses.dataclass
class RegisteredWorker:
    worker_id: str
    hostname: str
    session_name: Optional[str]
    accelerator: str
    gpu_name: str
    cpu_count: int
    num_slots: int
    registered_at: float
    last_heartbeat_at: float
    sp_threads: Optional[int] = None
    sp_batch: Optional[int] = None
    uptime_s: float = 0.0
    games_uploaded: int = 0
    upload_errors: int = 0
    sys_stats: Dict[str, Any] = dataclasses.field(default_factory=dict)
    reported_slots: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    # Hub's desired assignment per slot_idx: (exp_id, assigned_since)
    slot_leases: Dict[int, tuple] = dataclasses.field(default_factory=dict)
    # Hub-side rolling (ts, games_produced) samples per slot_idx for smoothed g/m
    slot_game_history: Dict[int, Deque[tuple]] = dataclasses.field(default_factory=dict)
    has_received_heartbeat: bool = False
    shutdown_requested: bool = False


class ClusterHub:
    """Core runtime wiring together Store, ExperimentManager, OpArbiter, Scheduler, and ColabFleet."""

    def __init__(
        self,
        *,
        host: str = '0.0.0.0',
        port: int = 8788,
        state_dir: Path = DEFAULT_STATE_DIR,
        repo_dir: str = DEFAULT_MINIZERO_DIR,
        galcon_dir: str = DEFAULT_GALCON_DIR,
        python_bin: str = DEFAULT_PYTHON,
        local_gpu: str = '0',
        max_concurrent_ops: int = 2,
        max_local_gpu_workers: int = 4,
        pause_local_sp_during_op: bool = False,
        max_vms: int = 4,
        target_vms: int = 0,
        auto_scale: bool = False,
        worker_ttl_s: float = 120.0,
        scheduler_cfg: SchedulerConfig = SchedulerConfig(),
        start_background: bool = True,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.hub_url = f'http://127.0.0.1:{self.port}'
        self.state_dir = Path(state_dir)
        self.repo_dir = str(Path(repo_dir).expanduser().resolve())
        self.galcon_dir = str(Path(galcon_dir).expanduser().resolve())
        self.worker_ttl_s = float(worker_ttl_s)
        self.scheduler_cfg = scheduler_cfg

        self.store = ClusterStore(self.state_dir / 'cluster.db')
        saved_max_ops = self.store.get_setting('max_concurrent_ops', max_concurrent_ops)
        self.op_arbiter = OpArbiter(max_concurrent=int(saved_max_ops))
        self.experiments = ExperimentManager(
            self.store,
            hub_url=self.hub_url,
            default_repo_dir=self.repo_dir,
            python_bin=python_bin,
            local_gpu=local_gpu,
        )

        saved_max_vms = self.store.get_setting('max_vms', max_vms)
        saved_target_vms = self.store.get_setting('target_vms', target_vms)
        saved_auto_scale = self.store.get_setting('auto_scale', auto_scale)
        saved_t4 = self.store.get_setting('allow_t4_fallback', True)
        self.fleet = ColabFleetManager(
            local_hub_port=self.port,
            has_sp_demand_fn=self._has_any_sp_demand,
            minizero_dir=self.repo_dir,
            galcon_dir=self.galcon_dir,
            max_vms=int(saved_max_vms),
            target_vms=int(saved_target_vms),
            auto_scale=bool(saved_auto_scale),
            allow_t4_fallback=bool(saved_t4),
        )

        self._lock = threading.RLock()
        self._workers: Dict[str, RegisteredWorker] = {}
        self._local_worker_procs: Dict[str, subprocess.Popen] = {}
        self._local_worker_counter: int = 0
        self._target_local_cpu_workers: int = int(self.store.get_setting('target_local_cpu_workers', 0))
        self._local_cpu_threads: int = int(self.store.get_setting('local_cpu_threads', 4))
        self._local_cpu_batch: int = int(self.store.get_setting('local_cpu_batch', 16))
        self._max_local_gpu_workers: int = max(1, int(self.store.get_setting('max_local_gpu_workers', max_local_gpu_workers)))
        self._pause_local_sp_during_op: bool = bool(self.store.get_setting('pause_local_sp_during_op', pause_local_sp_during_op))
        # Shared measured wave duration cache keyed by (exp_id, accelerator, sp_batch)
        self._peer_wave_durations: Dict[tuple, float] = {}
        self._cumulative_games: int = self.store.get_last_cumulative_games()
        self._started_mono: float = time.monotonic()
        self._reattach_grace_s: float = 10.0
        self._last_history_sample_at: float = time.time()
        self._history_sample_interval_s: float = 10.0
        self._stopped: bool = False
        self._stop = threading.Event()
        self._sched_thread: Optional[threading.Thread] = None

        if start_background:
            self.start()

    def start(self) -> None:
        # Let reattached running experiment relays complete their localhost ZeroServer handshake
        # before the scheduler loop / HTTP server begins answering surviving worker heartbeats.
        self.experiments.wait_relays_ready(timeout_s=3.0)
        self.fleet.start()
        if self._sched_thread is None or not self._sched_thread.is_alive():
            self._stop.clear()
            self._sched_thread = threading.Thread(target=self._scheduler_loop, name='HubScheduler', daemon=True)
            self._sched_thread.start()

    def stop(self, *, stop_colab_vms: bool = False, stop_workers: bool = False) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        self._stop.set()
        if self._sched_thread is not None:
            self._sched_thread.join(timeout=3.0)
        self.fleet.stop(stop_vms=stop_colab_vms)
        if stop_workers:
            with self._lock:
                for p in self._local_worker_procs.values():
                    if p.poll() is None:
                        try:
                            p.terminate()
                        except OSError:
                            pass
                self._local_worker_procs.clear()
            self.experiments.shutdown_all()
        else:
            # Zero-downtime detach: leave detached local worker_agents and managed
            # ZeroServer/OP/Elo processes running so the next Hub instance reattaches cleanly.
            with self._lock:
                self._local_worker_procs.clear()
            self.experiments.detach_all()
        self.store.close()

    def _has_any_sp_demand(self) -> bool:
        # True if any experiment is in running state (even briefly paused on OP),
        # so Colab VMs stay warm across iterations and only shut down after true idleness.
        for exp in self.store.list_experiments():
            if exp['status'] == 'running':
                return True
        return False

    def _prune_stale_workers_locked(self, now: float) -> None:
        stale = [wid for wid, w in self._workers.items() if (now - w.last_heartbeat_at) > self.worker_ttl_s]
        for wid in stale:
            del self._workers[wid]

    def _seed_leases_from_reported_slots_locked(self, w: RegisteredWorker, now: float) -> None:
        """Preserve live in-flight slot assignments reported by a surviving/reattaching worker."""
        running_exps = {e['exp_id'] for e in self.store.list_experiments() if e['status'] == 'running'}
        for rep in w.reported_slots:
            if not (rep.get('alive') or rep.get('running')):
                continue
            rep_exp = rep.get('exp_id')
            if not rep_exp or str(rep_exp) not in running_exps:
                continue
            try:
                sidx = int(rep.get('slot_idx', -1))
            except (TypeError, ValueError):
                continue
            if 0 <= sidx < w.num_slots:
                w.slot_leases[sidx] = (str(rep_exp), now)

    def register_worker(self, data: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        wid = str(data['worker_id'])
        with self._lock:
            existing = self._workers.get(wid)
            reported_slots = list(data.get('slots') or (existing.reported_slots if existing else []))
            w = RegisteredWorker(
                worker_id=wid,
                hostname=str(data.get('hostname') or 'unknown'),
                session_name=data.get('session_name'),
                accelerator=str(data.get('accelerator') or 'CPU'),
                gpu_name=str(data.get('gpu_name') or 'CPU'),
                cpu_count=int(data.get('cpu_count') or 1),
                num_slots=max(1, int(data.get('num_slots') or 1)),
                sp_threads=int(data['sp_threads']) if data.get('sp_threads') is not None else None,
                sp_batch=int(data['sp_batch']) if data.get('sp_batch') is not None else None,
                registered_at=existing.registered_at if existing else now,
                last_heartbeat_at=now,
                reported_slots=reported_slots,
                slot_leases=existing.slot_leases if existing else {},
                slot_game_history=existing.slot_game_history if existing else {},
                has_received_heartbeat=existing.has_received_heartbeat if existing else False,
            )
            if reported_slots:
                self._record_slot_game_history_locked(w, now)
                if not existing:
                    self._seed_leases_from_reported_slots_locked(w, now)
            self._workers[wid] = w
        self.reconcile_schedule()
        return {'ok': True, 'worker_id': wid}

    def reconcile_schedule(self) -> None:
        """Run the pure scheduler across all live workers and active experiments."""
        now = time.time()
        demands = self.experiments.get_demands()
        with self._lock:
            self._prune_stale_workers_locked(now)
            slot_states: List[WorkerSlotState] = []
            for wid, w in self._workers.items():
                draining = w.shutdown_requested or self.fleet.is_worker_draining(wid)
                rep_by_idx = {int(s.get('slot_idx', -1)): s for s in w.reported_slots}
                for sidx in range(w.num_slots):
                    cur_exp, since = w.slot_leases.get(sidx, (None, 0.0))
                    rep = rep_by_idx.get(sidx, {})
                    same_exp = bool(cur_exp) and (rep.get('exp_id') == cur_exp)
                    slot_batch = rep.get('sp_batch') if rep.get('sp_batch') is not None else w.sp_batch
                    wave_elapsed_s = (
                        float(rep['wave_elapsed_s'])
                        if (same_exp and rep.get('wave_elapsed_s') is not None)
                        else None
                    )
                    measured_wave_s = (
                        float(rep['measured_wave_s'])
                        if (same_exp and rep.get('measured_wave_s') is not None)
                        else None
                    )
                    estimated_wave_s = (
                        self._peer_wave_durations.get((cur_exp, w.accelerator, slot_batch))
                        if cur_exp else None
                    )
                    slot_states.append(
                        WorkerSlotState(
                            slot_id=f'{wid}:{sidx}',
                            worker_id=wid,
                            accelerator=w.accelerator,
                            current_exp_id=cur_exp,
                            assigned_since=since,
                            draining=draining,
                            wave_elapsed_s=wave_elapsed_s,
                            measured_wave_s=measured_wave_s,
                            estimated_wave_s=estimated_wave_s,
                            sp_batch=int(slot_batch) if slot_batch is not None else None,
                        )
                    )
            new_assignments = compute_slot_assignments(demands, slot_states, now=now, config=self.scheduler_cfg)
            # If no experiment is currently accepting SP (e.g., sole experiment briefly paused on OP),
            # preserve existing warm slot leases on connected, still-running experiments so workers
            # pause in-place instead of killing subprocesses and discarding in-progress games!
            exp_status_map = {e['exp_id']: e['status'] for e in self.store.list_experiments()}
            in_reattach_grace = (time.monotonic() - self._started_mono) < self._reattach_grace_s
            for wid, w in self._workers.items():
                draining = w.shutdown_requested or self.fleet.is_worker_draining(wid)
                for sidx in range(w.num_slots):
                    chosen = new_assignments.get(f'{wid}:{sidx}')
                    prev_exp, prev_since = w.slot_leases.get(sidx, (None, 0.0))
                    if chosen is None and not draining and prev_exp and exp_status_map.get(prev_exp) == 'running':
                        relay = self.experiments.get_relay(prev_exp)
                        rsnap = relay.snapshot() if relay else {}
                        if not rsnap.get('server_finished') and (rsnap.get('connected') or in_reattach_grace):
                            chosen = prev_exp
                    if chosen != prev_exp:
                        w.slot_leases[sidx] = (chosen, now if chosen is not None else 0.0)
                    elif chosen is not None and prev_since <= 0.0:
                        w.slot_leases[sidx] = (chosen, now)

    def record_accepted_games(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            self._cumulative_games += int(count)

    def _record_slot_game_history_locked(self, w: RegisteredWorker, now: float) -> None:
        cutoff = now - SLOT_GPM_WINDOW_S
        for rep in w.reported_slots:
            sidx = int(rep.get('slot_idx', -1))
            if sidx < 0:
                continue
            gp = int(rep.get('games_produced') or 0)
            hist = w.slot_game_history.setdefault(sidx, collections.deque())
            if hist and gp < hist[-1][1]:
                hist.clear()
            if not hist or (gp != hist[-1][1] and (now - hist[-1][0]) >= 1.0) or (now - hist[-1][0]) >= 10.0:
                hist.append((now, gp))
            while len(hist) >= 2 and hist[1][0] <= cutoff:
                hist.popleft()

    def _slot_games_per_min_locked(
        self,
        w: RegisteredWorker,
        sidx: int,
        rep: Dict[str, Any],
        now: float,
    ) -> float:
        hist = w.slot_game_history.get(sidx)
        if hist and len(hist) >= 2:
            t0, g0 = hist[0]
            dt = now - t0
            if dt >= SLOT_GPM_MIN_SPAN_S:
                gp_now = int(rep.get('games_produced') if rep.get('games_produced') is not None else hist[-1][1])
                if gp_now >= g0:
                    return (gp_now - g0) * (60.0 / dt)
        return float(rep.get('games_per_min') or 0.0)

    def sample_sp_rate_history(self, *, force: bool = False) -> None:
        now = time.time()
        with self._lock:
            if not force and (now - self._last_history_sample_at) < self._history_sample_interval_s:
                return
            self._last_history_sample_at = now
            self._prune_stale_workers_locked(now)
            colab_gpm = 0.0
            local_gpm = 0.0
            active_slots = 0
            for w in self._workers.values():
                wgpm = sum(
                    self._slot_games_per_min_locked(w, int(s.get('slot_idx', -1)), s, now)
                    for s in w.reported_slots
                )
                active_slots += sum(1 for s in w.reported_slots if s.get('running'))
                if w.session_name:
                    colab_gpm += wgpm
                else:
                    local_gpm += wgpm
            cum = self._cumulative_games
        colab_vms = len(self.fleet.snapshot().get('vms') or [])
        self.store.append_sp_rate_sample(
            ts=now,
            total_gpm=colab_gpm + local_gpm,
            colab_gpm=colab_gpm,
            local_gpm=local_gpm,
            cumulative_games=cum,
            active_slots=active_slots,
            colab_vms=colab_vms,
        )
        cpu = _sample_local_cpu()
        gpu = _sample_local_gpu()
        vram_used = float(gpu.get('vram_used_mb') or 0.0)
        vram_total = float(gpu.get('vram_total_mb') or 0.0)
        vram_pct = (100.0 * vram_used / vram_total) if vram_total > 0.0 else 0.0
        self.store.append_sys_resource_sample(
            ts=now,
            cpu_pct=float(cpu.get('cpu_pct') or 0.0),
            ram_pct=float(cpu.get('ram_pct') or 0.0),
            ram_used_gb=float(cpu.get('ram_used_gb') or 0.0),
            ram_total_gb=float(cpu.get('ram_total_gb') or 0.0),
            gpu_pct=float(gpu.get('util') or 0.0),
            vram_pct=vram_pct,
            vram_used_mb=vram_used,
            vram_total_mb=vram_total,
        )

    def _scheduler_loop(self) -> None:
        while not self._stop.is_set():
            try:
                if (time.monotonic() - self._started_mono) >= self._reattach_grace_s:
                    self.reconcile_local_cpu_workers()
                self.reconcile_schedule()
                self.sample_sp_rate_history()
            except Exception:
                pass
            self._stop.wait(2.0)

    def handle_heartbeat(self, worker_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            w = self._workers.get(worker_id)
            if w is None:
                return {'ok': False, 'reregister': True}
            w.last_heartbeat_at = now
            w.uptime_s = float(data.get('uptime_s') or 0.0)
            w.games_uploaded = int(data.get('games_uploaded') or 0)
            w.upload_errors = int(data.get('upload_errors') or 0)
            w.sys_stats = dict(data.get('sys') or {})
            w.reported_slots = list(data.get('slots') or [])
            self._record_slot_game_history_locked(w, now)
            if not w.has_received_heartbeat:
                w.has_received_heartbeat = True
                if w.reported_slots:
                    self._seed_leases_from_reported_slots_locked(w, now)
            for rep in w.reported_slots:
                rep_exp = rep.get('exp_id')
                rep_mw = rep.get('measured_wave_s')
                if rep_exp and rep_mw is not None and float(rep_mw) > 0.0:
                    sb = rep.get('sp_batch') if rep.get('sp_batch') is not None else w.sp_batch
                    key = (str(rep_exp), w.accelerator, int(sb) if sb is not None else None)
                    prev = self._peer_wave_durations.get(key)
                    self._peer_wave_durations[key] = float(rep_mw) if prev is None else (0.5 * prev + 0.5 * float(rep_mw))
            shutdown = w.shutdown_requested

        # Recompute fresh assignments before replying so newly started/stopped runs react immediately
        self.reconcile_schedule()

        assignments: Dict[str, Optional[Dict[str, Any]]] = {}
        local_op_active = self.is_local_op_active()
        in_reattach_grace = (time.monotonic() - self._started_mono) < self._reattach_grace_s
        exp_status_map = {e['exp_id']: e['status'] for e in self.store.list_experiments()}
        with self._lock:
            w = self._workers.get(worker_id)
            if w is None:
                return {'ok': False, 'reregister': True}
            is_local_gpu = (w.session_name is None and w.accelerator != 'CPU')
            rep_by_idx = {int(s.get('slot_idx', -1)): s for s in w.reported_slots}
            for sidx in range(w.num_slots):
                exp_id, _ = w.slot_leases.get(sidx, (None, 0.0))
                if not exp_id:
                    assignments[str(sidx)] = None
                    continue
                relay = self.experiments.get_relay(exp_id)
                rsnap = relay.snapshot() if relay else {}
                if not rsnap.get('connected') or rsnap.get('server_finished') or rsnap.get('model_iter') is None:
                    rep = rep_by_idx.get(sidx, {})
                    if (
                        in_reattach_grace
                        and exp_status_map.get(exp_id) == 'running'
                        and not rsnap.get('server_finished')
                        and rep.get('exp_id') == exp_id
                        and (rep.get('alive') or rep.get('running'))
                    ):
                        # Hold slot untouched (model_iter=None is a no-op in worker_agent.apply_assignment)
                        # while the reattached ZeroServerRelay finishes its initial handshake.
                        assignments[str(sidx)] = {
                            'exp_id': exp_id,
                            'model_iter': None,
                            'paused': False,
                        }
                    else:
                        assignments[str(sidx)] = None
                    continue
                assignments[str(sidx)] = {
                    'exp_id': exp_id,
                    'model_iter': rsnap['model_iter'],
                    'model_sha256': rsnap.get('model_sha256'),
                    'updated_conf_str': rsnap.get('updated_conf_str') or '',
                    'reset_seq': rsnap.get('reset_seq') or 0,
                    'paused': (not bool(rsnap.get('sp_running'))) or (self._pause_local_sp_during_op and is_local_gpu and local_op_active),
                }
        return {'ok': True, 'shutdown': shutdown, 'assignments': assignments}

    def is_local_op_active(self) -> bool:
        if int(self.op_arbiter.snapshot().get('active_count') or 0) > 0:
            return True
        # Brief 0.6s cooldown after OP releases so train.py finishes CUDA flush before local GPU SP resumes
        last_rel = getattr(self, '_last_op_released_at', 0.0)
        return (time.monotonic() - last_rel) < 0.6

    def wait_for_local_gpu_sp_paused(self, timeout_s: float = 3.0) -> bool:
        """Wait briefly for local GPU SP workers to pause before launching local GPU OP.

        On Windows/WSL2 WDDM, running two concurrent CUDA contexts (local GPU SP +
        train.py OP) on the same GPU can lock the Windows display driver for 20-40s.
        Because local GPU SP workers heartbeat every 0.5s and support in-place stdin
        ``stop``/``start``, pausing them during the ~20s OP window keeps the GPU at
        full speed with zero concurrent-context lockups.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() < deadline:
            with self._lock:
                any_running = False
                for w in self._workers.values():
                    if w.session_name is None and w.accelerator != 'CPU' and not w.shutdown_requested:
                        if any(bool(s.get('running')) for s in w.reported_slots):
                            any_running = True
                            break
            if not any_running:
                return True
            time.sleep(0.15)
        return False

    def spawn_local_worker(
        self,
        *,
        gpu: str = 'cpu',
        num_slots: int = 1,
        sp_batch: int = 16,
        sp_threads: int = 4,
    ) -> Dict[str, Any]:
        is_gpu = str(gpu).lower() not in ('cpu', '-1', 'none', '')
        with self._lock:
            if is_gpu:
                # Guardrail: cap local GPU SP workers (default 2, serialized via cross-process
                # /dev/shm/minizero_gpu<id>.lock in C++ forward() and train.py to prevent WDDM TDR).
                dead = [k for k, p in self._local_worker_procs.items() if p.poll() is not None]
                for k in dead:
                    self._local_worker_procs.pop(k, None)
                active_gpu_ids = {k for k in self._local_worker_procs if not k.startswith('local_cpu_')}
                for wid, w in self._workers.items():
                    if w.session_name is None and w.accelerator != 'CPU' and not w.shutdown_requested:
                        active_gpu_ids.add(wid)
                if len(active_gpu_ids) >= self._max_local_gpu_workers:
                    raise RuntimeError(
                        f'Max {self._max_local_gpu_workers} local GPU SP worker(s) allowed '
                        '(active: ' + ', '.join(sorted(active_gpu_ids)) + '). '
                        'Stop an existing local GPU worker or raise --max-local-gpu-workers.'
                    )
            self._local_worker_counter += 1
            seq = self._local_worker_counter
        wid = f'local_{gpu}_{seq}_{int(time.time()) % 10000}'
        sp_exec = str(Path(self.repo_dir) / 'build' / 'galcon' / 'minizero_galcon')
        if not Path(sp_exec).is_file():
            raise FileNotFoundError(f'Local binary not found: {sp_exec}')
        env = os.environ.copy()
        cluster_root = str(Path(__file__).resolve().parents[2])
        env['PYTHONPATH'] = f'{cluster_root}:{self.repo_dir}'
        cmd = [
            'nice', '-n', '10',
            self.experiments.python_bin,
            '-m', 'tools.sp_cluster.worker_agent',
            '--hub-url', self.hub_url,
            '--worker-id', wid,
            '--sp-exec', sp_exec,
            '--slots', str(num_slots),
            '--gpu', str(gpu),
            '--sp-batch', str(sp_batch),
            '--sp-threads', str(sp_threads),
            '--cache-dir', str(self.state_dir / 'local_worker_cache' / wid),
        ]
        if str(gpu).lower() not in ('cpu', '-1', 'none', ''):
            # Fast 0.5s heartbeat so local GPU SP pauses cleanly before local GPU OP starts
            cmd.extend(['--heartbeat', '0.5'])
        log_dir = self.state_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        lf = open(log_dir / f'{wid}.log', 'ab')
        proc = subprocess.Popen(cmd, cwd=self.repo_dir, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        with self._lock:
            self._local_worker_procs[wid] = proc
        return {'ok': True, 'worker_id': wid, 'pid': proc.pid}

    def _active_local_cpu_worker_ids_locked(self) -> List[str]:
        # Prune exited local subprocesses
        dead = [wid for wid, p in self._local_worker_procs.items() if p.poll() is not None]
        for wid in dead:
            self._local_worker_procs.pop(wid, None)

        active: set = set()
        for wid in self._local_worker_procs:
            if wid.startswith('local_cpu_'):
                w = self._workers.get(wid)
                if w is None or not w.shutdown_requested:
                    active.add(wid)
        for wid, w in self._workers.items():
            if not w.session_name and w.accelerator == 'CPU' and not w.shutdown_requested:
                active.add(wid)
        return sorted(active)

    def configure_local_cpu(
        self,
        *,
        target_workers: Optional[int] = None,
        sp_threads: Optional[int] = None,
        sp_batch: Optional[int] = None,
    ) -> Dict[str, Any]:
        max_w = max(1, min(8, (os.cpu_count() or 8) // 2))
        with self._lock:
            if target_workers is not None:
                self._target_local_cpu_workers = max(0, min(max_w, int(target_workers)))
                self.store.set_setting('target_local_cpu_workers', self._target_local_cpu_workers)
            if sp_threads is not None:
                self._local_cpu_threads = max(1, min(16, int(sp_threads)))
                self.store.set_setting('local_cpu_threads', self._local_cpu_threads)
            if sp_batch is not None:
                self._local_cpu_batch = max(4, min(64, int(sp_batch)))
                self.store.set_setting('local_cpu_batch', self._local_cpu_batch)
        self.reconcile_local_cpu_workers()
        return self.local_cpu_pool_snapshot()

    def local_cpu_pool_snapshot(self) -> Dict[str, Any]:
        max_w = max(1, min(8, (os.cpu_count() or 8) // 2))
        with self._lock:
            active_ids = self._active_local_cpu_worker_ids_locked()
            return {
                'target_workers': self._target_local_cpu_workers,
                'active_workers': len(active_ids),
                'max_workers': max_w,
                'sp_threads': self._local_cpu_threads,
                'sp_batch': self._local_cpu_batch,
                'worker_ids': active_ids,
            }

    def reconcile_local_cpu_workers(self) -> Dict[str, Any]:
        """Automatically spin up or intelligently turn down local CPU workers to match target."""
        demands = {d.exp_id: d for d in self.experiments.get_demands()}
        has_demand = self._has_any_sp_demand()
        to_spawn = 0
        to_stop: List[str] = []

        with self._lock:
            now = time.time()
            self._prune_stale_workers_locked(now)
            active_ids = self._active_local_cpu_worker_ids_locked()
            target = self._target_local_cpu_workers
            sp_threads = self._local_cpu_threads
            sp_batch = self._local_cpu_batch

            if len(active_ids) < target and has_demand:
                to_spawn = target - len(active_ids)
            elif len(active_ids) > target:
                # Choose least impactful workers to turn down first:
                # 1. Idle / unassigned workers
                # 2. Workers on lowest-priority / least SP-starved experiments
                # 3. Lowest throughput or youngest (least in-progress work disrupted)
                def _evict_key(wid: str) -> tuple:
                    w = self._workers.get(wid)
                    if w is None:
                        return (0, 0.0, 0.0, 0.0, 0.0, wid)
                    exp_ids = [eid for (eid, _since) in w.slot_leases.values() if eid]
                    if not exp_ids:
                        return (0, 0.0, 0.0, 0.0, w.uptime_s, wid)
                    best_prio = max((demands[e].priority if e in demands else 0.0) for e in exp_ids)
                    best_urg = max((demands[e].sp_urgency() if e in demands else 0.0) for e in exp_ids)
                    gpm = sum(
                        self._slot_games_per_min_locked(w, int(s.get('slot_idx', -1)), s, now)
                        for s in w.reported_slots
                    )
                    return (1, best_prio, best_urg, gpm, w.uptime_s, wid)

                ranked = sorted(active_ids, key=_evict_key)
                to_stop = ranked[: len(active_ids) - target]

        for _ in range(to_spawn):
            try:
                self.spawn_local_worker(gpu='cpu', num_slots=1, sp_batch=sp_batch, sp_threads=sp_threads)
            except Exception:
                break

        for wid in to_stop:
            self._stop_worker_internal(wid, adjust_target=False)

        return {'spawned': to_spawn, 'stopped': to_stop}

    def _stop_worker_internal(self, worker_id: str, *, adjust_target: bool) -> bool:
        with self._lock:
            w = self._workers.get(worker_id)
            is_local_cpu = (
                (w is not None and not w.session_name and w.accelerator == 'CPU')
                or worker_id.startswith('local_cpu_')
            )
            if w is not None:
                w.shutdown_requested = True
            proc = self._local_worker_procs.pop(worker_id, None)
            if adjust_target and is_local_cpu and self._target_local_cpu_workers > 0:
                self._target_local_cpu_workers -= 1
                self.store.set_setting('target_local_cpu_workers', self._target_local_cpu_workers)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            return True
        if w is not None and w.session_name:
            return self.fleet.stop_vm(w.session_name)
        return w is not None

    def stop_worker(self, worker_id: str) -> bool:
        return self._stop_worker_internal(worker_id, adjust_target=True)

    def discover_configs(self) -> List[str]:
        candidates: List[str] = []
        for d in (Path(self.repo_dir) / 'cfg', Path('/home/evan/minizero_runs/cfgs')):
            if d.is_dir():
                for p in sorted(d.glob('galcon*.cfg')):
                    candidates.append(str(p))
        return candidates

    def full_state_snapshot(self) -> Dict[str, Any]:
        now = time.time()
        exps = self.experiments.list_enriched()
        slot_counts_by_exp: Dict[str, int] = {}
        workers_list: List[Dict[str, Any]] = []
        total_gpm = 0.0
        total_slots = 0

        with self._lock:
            self._prune_stale_workers_locked(now)
            for wid, w in self._workers.items():
                total_slots += w.num_slots
                slots_out = []
                rep_by_idx = {int(s.get('slot_idx', -1)): s for s in w.reported_slots}
                for sidx in range(w.num_slots):
                    leased_exp, leased_since = w.slot_leases.get(sidx, (None, 0.0))
                    if leased_exp:
                        slot_counts_by_exp[leased_exp] = slot_counts_by_exp.get(leased_exp, 0) + 1
                    rep = rep_by_idx.get(sidx, {})
                    gpm = self._slot_games_per_min_locked(w, sidx, rep, now)
                    total_gpm += gpm
                    slots_out.append({
                        'slot_idx': sidx,
                        'leased_exp_id': leased_exp,
                        'lease_age_s': round(now - leased_since, 1) if leased_exp and leased_since else 0.0,
                        'actual_exp_id': rep.get('exp_id'),
                        'model_iter': rep.get('model_iter'),
                        'running': bool(rep.get('running')),
                        'games_produced': int(rep.get('games_produced') or 0),
                        'games_per_min': round(gpm, 2),
                        'wave_elapsed_s': rep.get('wave_elapsed_s'),
                        'wave_games': rep.get('wave_games'),
                        'measured_wave_s': rep.get('measured_wave_s'),
                        'last_error': rep.get('last_error'),
                    })
                workers_list.append({
                    'worker_id': wid,
                    'hostname': w.hostname,
                    'session_name': w.session_name,
                    'is_colab': bool(w.session_name),
                    'accelerator': w.accelerator,
                    'gpu_name': w.gpu_name,
                    'cpu_count': w.cpu_count,
                    'sp_threads': w.sp_threads,
                    'sp_batch': w.sp_batch,
                    'num_slots': w.num_slots,
                    'uptime_s': w.uptime_s,
                    'last_seen_s': round(now - w.last_heartbeat_at, 1),
                    'games_uploaded': w.games_uploaded,
                    'upload_errors': w.upload_errors,
                    'sys': w.sys_stats,
                    'slots': slots_out,
                    'draining': w.shutdown_requested or self.fleet.is_worker_draining(wid),
                })

        for e in exps:
            e['assigned_slots'] = slot_counts_by_exp.get(e['exp_id'], 0)

        with self._lock:
            cum_games = self._cumulative_games

        return {
            'timestamp': now,
            'hub_url': self.hub_url,
            'tensorboard_url': PINNED_TENSORBOARD_URL,
            'local_gpu': _sample_local_gpu(),
            'local_cpu': _sample_local_cpu(),
            'local_cpu_pool': self.local_cpu_pool_snapshot(),
            'op_arbiter': {
                **self.op_arbiter.snapshot(),
                'pause_local_sp_during_op': self._pause_local_sp_during_op,
                'max_local_gpu_workers': self._max_local_gpu_workers,
            },
            'op_throttle': _read_op_throttle(),
            'fleet': self.fleet.snapshot(),
            'workers': workers_list,
            'experiments': exps,
            'totals': {
                'workers': len(workers_list),
                'slots': total_slots,
                'games_per_min': round(total_gpm, 2),
                'cumulative_games': cum_games,
                'running_experiments': sum(1 for e in exps if e['status'] == 'running'),
            },
            'available_configs': self.discover_configs(),
        }


def create_app(hub: ClusterHub) -> Flask:
    app = Flask(__name__)
    dashboard_path = Path(__file__).resolve().parent / 'dashboard.html'

    @app.route('/')
    def index() -> Response:
        return Response(dashboard_path.read_text(encoding='utf-8'), mimetype='text/html')

    @app.route('/api/state', methods=['GET'])
    def api_state():
        return jsonify(hub.full_state_snapshot())

    @app.route('/api/history', methods=['GET'])
    def api_history():
        window_s = float(request.args.get('window_s', '3600'))
        window_s = max(60.0, min(48.0 * 3600.0, window_s))
        since_ts = time.time() - window_s
        pts = hub.store.get_sp_rate_history(since_ts=since_ts, max_points=360)
        return jsonify({'ok': True, 'window_s': window_s, 'points': pts})

    @app.route('/api/sys_history', methods=['GET'])
    def api_sys_history():
        window_s = float(request.args.get('window_s', '3600'))
        window_s = max(60.0, min(48.0 * 3600.0, window_s))
        since_ts = time.time() - window_s
        pts = hub.store.get_sys_resource_history(since_ts=since_ts, max_points=360)
        return jsonify({'ok': True, 'window_s': window_s, 'points': pts})

    # --- Worker protocol endpoints ---

    @app.route('/api/workers/register', methods=['POST'])
    def api_register_worker():
        data = request.get_json(force=True, silent=True) or {}
        if not data.get('worker_id'):
            return jsonify({'ok': False, 'error': 'missing worker_id'}), 400
        return jsonify(hub.register_worker(data))

    @app.route('/api/workers/<worker_id>/heartbeat', methods=['POST'])
    def api_heartbeat(worker_id: str):
        data = request.get_json(force=True, silent=True) or {}
        return jsonify(hub.handle_heartbeat(worker_id, data))

    @app.route('/api/workers/<worker_id>/stop', methods=['POST'])
    def api_stop_worker(worker_id: str):
        ok = hub.stop_worker(worker_id)
        return jsonify({'ok': ok})

    @app.route('/api/workers/local', methods=['POST'])
    def api_spawn_local_worker():
        data = request.get_json(force=True, silent=True) or {}
        try:
            res = hub.spawn_local_worker(
                gpu=str(data.get('gpu', 'cpu')),
                num_slots=int(data.get('slots', 1)),
                sp_batch=int(data.get('sp_batch', 16)),
                sp_threads=int(data.get('sp_threads', 4)),
            )
            return jsonify(res)
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400

    @app.route('/api/local_cpu/config', methods=['POST'])
    def api_local_cpu_config():
        data = request.get_json(force=True, silent=True) or {}
        try:
            snap = hub.configure_local_cpu(
                target_workers=data.get('target_workers'),
                sp_threads=data.get('sp_threads'),
                sp_batch=data.get('sp_batch'),
            )
            return jsonify({'ok': True, 'local_cpu_pool': snap})
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400

    # --- Artifact & game ingestion endpoints ---

    @app.route('/api/experiments/<exp_id>/config', methods=['GET'])
    def api_get_config(exp_id: str):
        relay = hub.experiments.get_relay(exp_id)
        cfg = relay.resolve_cfg_path() if relay else None
        if cfg is None or not cfg.is_file():
            return jsonify({'ok': False, 'error': 'config not found'}), 404
        return send_file(str(cfg), mimetype='text/plain')

    @app.route('/api/experiments/<exp_id>/model/<int:model_iter>', methods=['GET'])
    def api_get_model(exp_id: str, model_iter: int):
        relay = hub.experiments.get_relay(exp_id)
        model_path = relay.resolve_model_file(model_iter) if relay else None
        if model_path is None or not model_path.is_file():
            return jsonify({'ok': False, 'error': 'model not found'}), 404
        return send_file(str(model_path), mimetype='application/octet-stream')

    @app.route('/api/experiments/<exp_id>/games', methods=['POST'])
    def api_submit_games(exp_id: str):
        relay = hub.experiments.get_relay(exp_id)
        if relay is None:
            return jsonify({'ok': False, 'error': 'unknown experiment'}), 404
        raw = request.get_data()
        if request.headers.get('Content-Encoding', '').lower() == 'gzip':
            try:
                raw = gzip.decompress(raw)
            except OSError:
                return jsonify({'ok': False, 'error': 'invalid gzip payload'}), 400
        try:
            payload = json.loads(raw.decode('utf-8'))
        except Exception:
            return jsonify({'ok': False, 'error': 'invalid json'}), 400

        games = payload.get('games') or []
        accepted = 0
        rejected = 0
        for line in games:
            ok, _reason = relay.submit_game(str(line))
            if ok:
                accepted += 1
            else:
                rejected += 1
        if accepted > 0:
            hub.record_accepted_games(accepted)
        return jsonify({'ok': True, 'accepted': accepted, 'rejected': rejected})

    # --- Local OP Arbiter endpoints ---

    @app.route('/api/op_gate/acquire', methods=['POST'])
    def api_op_acquire():
        data = request.get_json(force=True, silent=True) or {}
        exp_id = str(data.get('exp_id') or 'unknown')
        timeout_s = float(data.get('timeout_s') or 20.0)
        exp = hub.store.get_experiment(exp_id)
        priority = float(exp['priority']) if exp else 1.0
        token = hub.op_arbiter.acquire(exp_id, priority=priority, timeout_s=timeout_s)
        if token is not None and hub._pause_local_sp_during_op:
            hub.wait_for_local_gpu_sp_paused(timeout_s=3.0)
        lr_override = exp.get('learner_lr_override') if exp else None
        return jsonify({'ok': token is not None, 'token': token, 'learner_lr': lr_override})

    @app.route('/api/op_gate/release', methods=['POST'])
    def api_op_release():
        data = request.get_json(force=True, silent=True) or {}
        tok = str(data.get('token') or '')
        released = hub.op_arbiter.release(tok)
        if released:
            hub._last_op_released_at = time.monotonic()
        return jsonify({'ok': released})

    @app.route('/api/op_gate/config', methods=['POST'])
    def api_op_config():
        data = request.get_json(force=True, silent=True) or {}
        if 'max_concurrent' in data:
            val = hub.op_arbiter.set_max_concurrent(int(data['max_concurrent']))
            hub.store.set_setting('max_concurrent_ops', val)
        if 'pause_local_sp_during_op' in data:
            hub._pause_local_sp_during_op = bool(data['pause_local_sp_during_op'])
            hub.store.set_setting('pause_local_sp_during_op', hub._pause_local_sp_during_op)
        if 'max_local_gpu_workers' in data:
            hub._max_local_gpu_workers = max(1, min(8, int(data['max_local_gpu_workers'])))
            hub.store.set_setting('max_local_gpu_workers', hub._max_local_gpu_workers)
        return jsonify({
            'ok': True,
            'op_arbiter': {
                **hub.op_arbiter.snapshot(),
                'pause_local_sp_during_op': hub._pause_local_sp_during_op,
                'max_local_gpu_workers': hub._max_local_gpu_workers,
            },
        })

    @app.route('/api/op_throttle', methods=['GET', 'POST'])
    def api_op_throttle():
        if request.method == 'POST':
            data = request.get_json(force=True, silent=True) or {}
            cfg = _write_op_throttle(data)
            return jsonify({'ok': True, 'op_throttle': cfg})
        return jsonify({'ok': True, 'op_throttle': _read_op_throttle()})

    # --- Experiment management endpoints ---

    @app.route('/api/experiments', methods=['POST'])
    def api_create_experiment():
        data = request.get_json(force=True, silent=True) or {}
        mode = str(data.get('mode') or 'managed')
        try:
            if mode == 'external':
                exp = hub.experiments.attach_external(
                    exp_id=str(data['exp_id']),
                    run_dir=str(data['run_dir']),
                    port=int(data['port']),
                    priority=float(data.get('priority', 1.0)),
                    end_iter=int(data.get('end_iter', 1500)),
                    repo_dir=data.get('repo_dir'),
                )
            else:
                exp = hub.experiments.create_managed(
                    exp_id=str(data['exp_id']),
                    run_dir=str(data['run_dir']),
                    cfg_path=str(data['cfg_path']),
                    end_iter=int(data.get('end_iter', 500)),
                    priority=float(data.get('priority', 1.0)),
                    repo_dir=data.get('repo_dir'),
                    port=int(data['port']) if data.get('port') else None,
                    enable_elo=bool(data.get('enable_elo', True)),
                    elo_min_step_gap=int(data.get('elo_min_step_gap', 3000)),
                    elo_estimate_elo=(
                        float(data['elo_estimate_elo'])
                        if data.get('elo_estimate_elo') is not None
                        else None
                    ),
                    extra_conf=str(data.get('extra_conf', '')),
                    auto_lr_cooldown=bool(data.get('auto_lr_cooldown', False)),
                    auto_start=bool(data.get('auto_start', True)),
                )
            hub.reconcile_schedule()
            return jsonify({'ok': True, 'experiment': exp})
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400

    @app.route('/api/experiments/<exp_id>/action', methods=['POST'])
    def api_experiment_action(exp_id: str):
        data = request.get_json(force=True, silent=True) or {}
        action = str(data.get('action') or '')
        try:
            if action in ('start', 'resume'):
                exp = hub.experiments.start_experiment(exp_id)
            elif action == 'pause':
                exp = hub.experiments.pause_experiment(exp_id)
            elif action == 'priority':
                exp = hub.experiments.set_priority(exp_id, float(data['priority']))
            elif action == 'set_lr':
                exp = hub.experiments.set_learning_rate(exp_id, float(data['lr']))
            elif action == 'auto_lr_cooldown':
                exp = hub.experiments.set_auto_lr_cooldown(exp_id, bool(data.get('enabled', True)))
            elif action == 'delete':
                hub.experiments.stop_and_remove(exp_id)
                hub.reconcile_schedule()
                return jsonify({'ok': True})
            else:
                return jsonify({'ok': False, 'error': f'unknown action {action!r}'}), 400
            hub.reconcile_schedule()
            return jsonify({'ok': True, 'experiment': exp})
        except Exception as exc:
            return jsonify({'ok': False, 'error': str(exc)}), 400

    # --- Colab fleet control endpoints ---

    @app.route('/api/fleet/config', methods=['POST'])
    def api_fleet_config():
        data = request.get_json(force=True, silent=True) or {}
        snap = hub.fleet.configure(
            target_vms=data.get('target_vms'),
            max_vms=data.get('max_vms'),
            auto_scale=data.get('auto_scale'),
            allow_t4_fallback=data.get('allow_t4_fallback'),
            idle_shutdown_s=data.get('idle_shutdown_s'),
        )
        hub.store.set_setting('max_vms', snap['max_vms'])
        hub.store.set_setting('target_vms', snap['target_vms'])
        hub.store.set_setting('auto_scale', snap['auto_scale'])
        hub.store.set_setting('allow_t4_fallback', snap['allow_t4_fallback'])
        return jsonify({'ok': True, 'fleet': snap})

    @app.route('/api/fleet/stop_all', methods=['POST'])
    def api_fleet_stop_all():
        hub.fleet.configure(target_vms=0, auto_scale=False)
        hub.store.set_setting('target_vms', 0)
        hub.store.set_setting('auto_scale', False)
        stopped = hub.fleet.stop_all_vms()
        return jsonify({'ok': True, 'stopped': stopped})

    @app.route('/api/fleet/vm/<session_name>/stop', methods=['POST'])
    def api_fleet_stop_vm(session_name: str):
        ok = hub.fleet.stop_vm(session_name)
        return jsonify({'ok': ok})

    return app
