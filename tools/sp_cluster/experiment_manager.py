"""Experiment lifecycle manager for managed and attached local MiniZero runs.

Supports two experiment modes seamlessly:
1. ``managed``: Hub spawns and supervises local ``zero-server.sh`` + OP-gated
   ``train.py`` (through ``op_gated_worker.py``) + optional local
   ``elo_ladder_galcon.py`` + optional local SP worker.
2. ``external`` (``attach``): Hub attaches a ``ZeroServerRelay`` to an
   already-running local ``ZeroServer`` (e.g. launched via ``train-galcon.sh``)
   so Colab workers can immediately contribute games without restarting it.
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .lr_cooldown import (
    evaluate_auto_lr_cooldown,
    load_benchmark_history,
    make_manual_lr_state,
    read_cfg_effective_replay_buffer,
)
from .scheduler import ExperimentDemand
from .store import ClusterStore
from .zero_relay import ZeroServerRelay, read_run_telemetry


DEFAULT_PYTHON = '/home/evan/miniconda3/envs/lightzero/bin/python3'
DEFAULT_REPO_DIR = '/home/evan/MiniZero'


def _is_port_free(port: int, host: str = '127.0.0.1') -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((host, port)) != 0


def _read_cfg_learning_rate(cfg_path: Path, default: float = 3e-4) -> float:
    try:
        text = cfg_path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return default
    m = re.search(r'^learner_learning_rate\s*=\s*([^\s#]+)', text, flags=re.MULTILINE)
    if not m:
        return default
    try:
        return float(m.group(1))
    except ValueError:
        return default


def _update_run_dir_cfg_lr(run_dir: Path, new_lr: float) -> None:
    """Persist updated learner_learning_rate into run-private *.cfg files under run_dir."""
    if not run_dir.is_dir():
        return
    pat = re.compile(r'^(learner_learning_rate\s*=\s*)([^\s#]+)(.*)$', flags=re.MULTILINE)
    lr_str = f'{float(new_lr):g}'
    for p in run_dir.iterdir():
        if not (p.is_file() and p.name.endswith('.cfg')):
            continue
        try:
            txt = p.read_text(encoding='utf-8')
            if pat.search(txt):
                new_txt = pat.sub(rf'\g<1>{lr_str}\g<3>', txt, count=1)
                p.write_text(new_txt, encoding='utf-8')
        except OSError:
            pass


def _detect_heavy_model(cfg_path: Path) -> bool:
    """Heuristic hint so heavier models/searches get first pick of L4 slots."""
    try:
        text = cfg_path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return False
    m_sims = re.search(r'^\s*actor_num_simulation\s*=\s*(\d+)', text, re.MULTILINE)
    if m_sims and int(m_sims.group(1)) >= 80:
        return True
    m_dim = re.search(r'^\s*nn_entity_hidden_dim\s*=\s*(\d+)', text, re.MULTILINE)
    if m_dim and int(m_dim.group(1)) >= 112:
        return True
    m_ch = re.search(r'^\s*nn_num_hidden_channels\s*=\s*(\d+)', text, re.MULTILINE)
    if m_ch and int(m_ch.group(1)) >= 96:
        return True
    return False


def _is_pid_alive(pid: Optional[int]) -> bool:
    if pid is None or pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_matches_markers(pid: Optional[int], markers: Sequence[str]) -> bool:
    """Verify PID is alive and its /proc cmdline matches expected markers (guards against PID reuse)."""
    if not _is_pid_alive(pid):
        return False
    assert pid is not None
    try:
        raw = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\x00', b' ').decode('utf-8', errors='replace')
    except OSError:
        return False
    if not raw.strip():
        return False
    return any(m in raw for m in markers)


def _terminate_pid_group(pid: int, timeout_s: float = 10.0) -> None:
    """Cleanly terminate an adopted process group (or single PID) with SIGTERM -> SIGKILL."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except OSError:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            return
    deadline = time.monotonic() + max(0.2, timeout_s)
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


_MANAGED_PIDS_FILENAME = '.hub_managed_pids.json'


class ManagedExperimentProcs:
    """Subprocess handles (or adopted PIDs from a prior Hub) for a hub-managed local experiment."""

    def __init__(self, pid_file: Optional[Path] = None) -> None:
        self.server_proc: Optional[subprocess.Popen] = None
        self.op_proc: Optional[subprocess.Popen] = None
        self.elo_proc: Optional[subprocess.Popen] = None
        self.server_pid: Optional[int] = None
        self.op_pid: Optional[int] = None
        self.elo_pid: Optional[int] = None
        self.port: Optional[int] = None
        self.pid_file: Optional[Path] = pid_file
        self.log_handles: List[Any] = []

    def is_server_alive(self) -> bool:
        if self.server_proc is not None and self.server_proc.poll() is None:
            return True
        if _pid_matches_markers(self.server_pid, ('minizero_galcon', 'zero-server')):
            return True
        if self.port is not None and not _is_port_free(int(self.port)):
            return True
        return False

    def save_pids(self, exp_id: str, port: int) -> None:
        self.port = int(port)
        if self.server_proc is not None:
            self.server_pid = int(self.server_proc.pid)
        if self.op_proc is not None:
            self.op_pid = int(self.op_proc.pid)
        if self.elo_proc is not None:
            self.elo_pid = int(self.elo_proc.pid)
        if self.pid_file is None:
            return
        try:
            self.pid_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.pid_file.with_suffix('.tmp')
            payload = {
                'exp_id': exp_id,
                'port': self.port,
                'server_pid': self.server_pid,
                'op_pid': self.op_pid,
                'elo_pid': self.elo_pid,
            }
            tmp.write_text(json.dumps(payload), encoding='utf-8')
            os.replace(tmp, self.pid_file)
        except OSError:
            pass

    @classmethod
    def adopt_from_pid_file(cls, pid_file: Path, expected_port: int) -> 'ManagedExperimentProcs':
        procs = cls(pid_file=pid_file)
        procs.port = int(expected_port)
        if pid_file.is_file():
            try:
                data = json.loads(pid_file.read_text(encoding='utf-8'))
                if int(data.get('port') or -1) == int(expected_port):
                    sp = data.get('server_pid')
                    op = data.get('op_pid')
                    ep = data.get('elo_pid')
                    if sp is not None and _pid_matches_markers(int(sp), ('minizero_galcon', 'zero-server')):
                        procs.server_pid = int(sp)
                    if op is not None and _pid_matches_markers(int(op), ('op_gated_worker',)):
                        procs.op_pid = int(op)
                    if ep is not None and _pid_matches_markers(int(ep), ('elo_ladder_galcon',)):
                        procs.elo_pid = int(ep)
            except Exception:
                pass
        return procs

    def detach_all(self) -> None:
        """Detach Hub handles without terminating running experiment processes."""
        for fh in self.log_handles:
            try:
                fh.close()
            except OSError:
                pass
        self.log_handles.clear()
        self.server_proc = None
        self.op_proc = None
        self.elo_proc = None

    def terminate_all(self, timeout_s: float = 10.0) -> None:
        procs = [p for p in (self.elo_proc, self.op_proc, self.server_proc) if p is not None and p.poll() is None]
        handled_pids = {p.pid for p in procs}
        for p in procs:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + timeout_s
        for p in procs:
            rem = max(0.1, deadline - time.monotonic())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    try:
                        p.kill()
                    except OSError:
                        pass

        # Also terminate any adopted PIDs from a prior Hub instance
        adopted_checks = (
            (self.elo_pid, ('elo_ladder_galcon',)),
            (self.op_pid, ('op_gated_worker',)),
            (self.server_pid, ('minizero_galcon', 'zero-server')),
        )
        for pid, markers in adopted_checks:
            if pid is not None and pid not in handled_pids and _pid_matches_markers(pid, markers):
                _terminate_pid_group(pid, timeout_s=max(0.5, deadline - time.monotonic()))

        for fh in self.log_handles:
            try:
                fh.close()
            except OSError:
                pass
        self.log_handles.clear()
        self.server_proc = None
        self.op_proc = None
        self.elo_proc = None
        self.server_pid = None
        self.op_pid = None
        self.elo_pid = None
        if self.pid_file is not None and self.pid_file.is_file():
            try:
                self.pid_file.unlink()
            except OSError:
                pass


class ExperimentManager:
    """Tracks all experiments, their ZeroServerRelays, and managed local processes."""

    def __init__(
        self,
        store: ClusterStore,
        *,
        hub_url: str,
        default_repo_dir: str = DEFAULT_REPO_DIR,
        python_bin: str = DEFAULT_PYTHON,
        local_gpu: str = '0',
        base_port: int = 9900,
    ) -> None:
        self.store = store
        self.hub_url = hub_url
        self.default_repo_dir = default_repo_dir
        self.python_bin = python_bin if Path(python_bin).exists() else sys.executable
        self.local_gpu = local_gpu
        self.base_port = base_port

        self._lock = threading.RLock()
        self._relays: Dict[str, ZeroServerRelay] = {}
        self._procs: Dict[str, ManagedExperimentProcs] = {}
        self._heavy_cache: Dict[str, bool] = {}
        self._cooldown_mtime_cache: Dict[str, float] = {}

        # Restore previously active/attached experiments on restart.
        # For managed experiments, if ZeroServer is still listening on its port (surviving
        # a zero-downtime Hub restart), hot-reattach the relay and adopt its saved PIDs!
        for exp in self.store.list_experiments():
            if exp['mode'] == 'external' and exp['status'] == 'running':
                self._ensure_relay_locked(exp)
            elif exp['mode'] == 'managed' and exp['status'] == 'running':
                port = int(exp['port'])
                pid_file = Path(exp['run_dir']) / _MANAGED_PIDS_FILENAME
                if not _is_port_free(port):
                    self._procs[exp['exp_id']] = ManagedExperimentProcs.adopt_from_pid_file(pid_file, port)
                    if exp.get('cfg_path') and Path(exp['cfg_path']).is_file():
                        self._heavy_cache[exp['exp_id']] = _detect_heavy_model(Path(exp['cfg_path']))
                    self._ensure_relay_locked(exp)
                else:
                    if pid_file.is_file():
                        try:
                            pid_file.unlink()
                        except OSError:
                            pass
                    # Mark as paused on cold boot unless user explicitly resumes (avoids unexpected relaunches)
                    self.store.update_experiment_fields(exp['exp_id'], status='paused')

    def allocate_port(self) -> int:
        with self._lock:
            used = {int(e['port']) for e in self.store.list_experiments()}
            port = self.base_port
            while port in used or not _is_port_free(port):
                port += 1
                if port > 65000:
                    raise RuntimeError('No free TCP ports available for ZeroServer.')
            return port

    def attach_external(
        self,
        *,
        exp_id: str,
        run_dir: str,
        port: int,
        priority: float = 1.0,
        end_iter: int = 1500,
        repo_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        run_path = Path(run_dir).expanduser().resolve()
        cfgs = sorted(run_path.glob('*.cfg')) if run_path.is_dir() else []
        cfg_path = str(cfgs[0]) if cfgs else ''
        exp = {
            'exp_id': exp_id,
            'run_dir': str(run_path),
            'cfg_path': cfg_path,
            'repo_dir': repo_dir or self.default_repo_dir,
            'port': int(port),
            'end_iter': int(end_iter),
            'priority': float(priority),
            'mode': 'external',
            'status': 'running',
            'enable_elo': False,
            'elo_min_step_gap': 3000,
            'elo_estimate_elo': None,
            'local_sp_slots': 0,
            'extra_conf': '',
        }
        with self._lock:
            self.store.upsert_experiment(exp)
            if cfg_path:
                self._heavy_cache[exp_id] = _detect_heavy_model(Path(cfg_path))
            self._ensure_relay_locked(exp)
        return exp

    def create_managed(
        self,
        *,
        exp_id: str,
        run_dir: str,
        cfg_path: str,
        end_iter: int = 500,
        priority: float = 1.0,
        repo_dir: Optional[str] = None,
        port: Optional[int] = None,
        enable_elo: bool = True,
        elo_min_step_gap: int = 3000,
        elo_estimate_elo: Optional[float] = None,
        extra_conf: str = '',
        auto_lr_cooldown: bool = False,
        auto_start: bool = True,
    ) -> Dict[str, Any]:
        if not re.match(r'^[A-Za-z0-9_-]+$', exp_id):
            raise ValueError(f'Invalid exp_id {exp_id!r}; use alphanumeric, dash, or underscore.')
        cfg_p = Path(cfg_path).expanduser().resolve()
        if not cfg_p.is_file():
            raise FileNotFoundError(f'Config file not found: {cfg_p}')
        run_p = Path(run_dir).expanduser().resolve()
        rdir = str(Path(repo_dir or self.default_repo_dir).expanduser().resolve())
        assigned_port = int(port) if port else self.allocate_port()

        exp = {
            'exp_id': exp_id,
            'run_dir': str(run_p),
            'cfg_path': str(cfg_p),
            'repo_dir': rdir,
            'port': assigned_port,
            'end_iter': int(end_iter),
            'priority': float(priority),
            'mode': 'managed',
            'status': 'queued',
            'enable_elo': bool(enable_elo),
            'elo_min_step_gap': int(elo_min_step_gap),
            'elo_estimate_elo': float(elo_estimate_elo) if elo_estimate_elo is not None else None,
            'local_sp_slots': 0,
            'extra_conf': extra_conf.strip(),
            'learner_lr_override': None,
            'auto_lr_cooldown': bool(auto_lr_cooldown),
            'lr_cooldown_state': {},
        }
        with self._lock:
            self.store.upsert_experiment(exp)
            self._heavy_cache[exp_id] = _detect_heavy_model(cfg_p)
        if auto_start:
            self.start_experiment(exp_id)
        return self.store.get_experiment(exp_id) or exp

    def _ensure_relay_locked(self, exp: Dict[str, Any]) -> ZeroServerRelay:
        exp_id = exp['exp_id']
        relay = self._relays.get(exp_id)
        if relay is None:
            relay = ZeroServerRelay(
                exp_id=exp_id,
                host='127.0.0.1',
                port=int(exp['port']),
                run_dir=Path(exp['run_dir']),
                cfg_path=Path(exp['cfg_path']) if exp.get('cfg_path') else None,
            )
            self._relays[exp_id] = relay
        relay.start()
        return relay

    def start_experiment(self, exp_id: str) -> Dict[str, Any]:
        with self._lock:
            exp = self.store.get_experiment(exp_id)
            if exp is None:
                raise KeyError(f'Unknown experiment: {exp_id}')
            if exp['mode'] == 'external':
                self.store.update_experiment_fields(exp_id, status='running')
                self._ensure_relay_locked(exp)
                return self.store.get_experiment(exp_id) or exp

            existing = self._procs.get(exp_id)
            if existing is not None and existing.is_server_alive():
                self.store.update_experiment_fields(exp_id, status='running')
                self._ensure_relay_locked(exp)
                return self.store.get_experiment(exp_id) or exp

            repo_dir = Path(exp['repo_dir'])
            run_dir = Path(exp['run_dir'])
            cfg_path = Path(exp['cfg_path'])
            port = int(exp['port'])
            end_iter = int(exp['end_iter'])
            extra_conf = str(exp.get('extra_conf') or '')

            # Auto-resume if run_dir already has checkpoints
            has_ckpts = (run_dir / 'model').is_dir() and any((run_dir / 'model').glob('weight_iter_*.pt'))
            resume = has_ckpts

            conf_parts = [f'zero_server_port={port}']
            if resume and 'zero_start_iteration=' not in extra_conf:
                conf_parts.append('zero_start_iteration=0')
            lr_override = exp.get('learner_lr_override')
            if lr_override is not None and 'learner_learning_rate=' not in extra_conf:
                conf_parts.append(f'learner_learning_rate={float(lr_override):g}')
            if extra_conf:
                conf_parts.append(extra_conf)
            conf_str = ':'.join(conf_parts)

            env = os.environ.copy()
            py_bin_dir = str(Path(self.python_bin).parent)
            env['PATH'] = f'{py_bin_dir}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib'
            env['ZERO_SERVER_CONTINUE'] = '1' if resume else '0'

            procs = ManagedExperimentProcs(pid_file=run_dir / _MANAGED_PIDS_FILENAME)
            if not resume and run_dir.is_dir():
                # Avoid triggering zero-server.sh's interactive "(R)estart/(C)ontinue" prompt on an empty dir
                try:
                    for stale in list(run_dir.iterdir()):
                        if stale.is_file() and stale.name.startswith('cluster_'):
                            stale.unlink()
                    run_dir.rmdir()
                except OSError:
                    pass
            log_dir = run_dir.parent / 'logs'
            log_dir.mkdir(parents=True, exist_ok=True)
            srv_log = open(log_dir / f'{exp_id}_server.log', 'ab')
            procs.log_handles.append(srv_log)

            server_cmd = [
                '/bin/bash',
                str(repo_dir / 'scripts' / 'zero-server.sh'),
                'galcon',
                str(cfg_path),
                str(end_iter),
                '-n', str(run_dir),
                '-g', str(self.local_gpu),
                '-conf_str', conf_str,
            ]
            procs.server_proc = subprocess.Popen(
                server_cmd,
                cwd=str(repo_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=srv_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            # Wait up to 30s for ZeroServer to open its TCP port
            port_ready = False
            for _ in range(150):
                if not _is_port_free(port):
                    port_ready = True
                    break
                if procs.server_proc.poll() is not None:
                    break
                time.sleep(0.2)
            if not port_ready:
                procs.terminate_all()
                raise RuntimeError(
                    f'ZeroServer for {exp_id} failed to open port {port}. '
                    f'Check {run_dir / "cluster_server.log"}.'
                )

            # Launch OP-gated local learner
            op_log = open(run_dir / 'op_worker.log', 'ab')
            procs.log_handles.append(op_log)
            op_env = env.copy()
            op_env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2])
            op_cmd = [
                self.python_bin,
                '-m', 'tools.sp_cluster.op_gated_worker',
                '--exp-id', exp_id,
                '--host', '127.0.0.1',
                '--port', str(port),
                '--hub-url', self.hub_url,
                '--repo-dir', str(repo_dir),
                '--gpu', str(self.local_gpu),
                '--python', self.python_bin,
            ]
            procs.op_proc = subprocess.Popen(
                op_cmd,
                cwd=str(repo_dir),
                env=op_env,
                stdin=subprocess.DEVNULL,
                stdout=op_log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

            # Optional local CPU Elo ladder daemon
            if exp.get('enable_elo', True):
                elo_script = repo_dir / 'tools' / 'elo_ladder_galcon.py'
                if elo_script.is_file():
                    elo_log = open(run_dir / 'elo.log', 'ab')
                    procs.log_handles.append(elo_log)
                    elo_env = env.copy()
                    elo_env['PYTHONPATH'] = str(repo_dir)
                    elo_cmd = [
                        self.python_bin,
                        str(elo_script),
                        '--run-dir', str(run_dir),
                        '--simulations', '50',
                        '--gpu', '-1',
                        '--benchmark-pool', 'auto',
                        '--min-step-gap', str(exp.get('elo_min_step_gap', 3000)),
                        '--games-per-opponent', '24',
                        '--opponents-per-eval', '4',
                        '--allocation-mode', 'fisher',
                        '--poll-interval', '15',
                    ]
                    if exp.get('elo_estimate_elo') is not None:
                        elo_cmd.extend(['--estimate-elo', str(float(exp['elo_estimate_elo']))])
                    procs.elo_proc = subprocess.Popen(
                        elo_cmd,
                        cwd=str(repo_dir),
                        env=elo_env,
                        stdin=subprocess.DEVNULL,
                        stdout=elo_log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        preexec_fn=lambda: os.nice(12),
                    )

            procs.save_pids(exp_id, port)
            self._procs[exp_id] = procs
            self.store.update_experiment_fields(exp_id, status='running')
            self._ensure_relay_locked(exp)
            return self.store.get_experiment(exp_id) or exp

    def pause_experiment(self, exp_id: str) -> Dict[str, Any]:
        """Pause SP allocation (and stop managed processes cleanly so resume continues seamlessly)."""
        with self._lock:
            exp = self.store.get_experiment(exp_id)
            if exp is None:
                raise KeyError(f'Unknown experiment: {exp_id}')
            if exp['mode'] == 'managed':
                procs = self._procs.pop(exp_id, None)
                if procs is not None:
                    procs.terminate_all()
                relay = self._relays.pop(exp_id, None)
                if relay is not None:
                    relay.stop()
            self.store.update_experiment_fields(exp_id, status='paused')
            return self.store.get_experiment(exp_id) or exp

    def stop_and_remove(self, exp_id: str) -> bool:
        with self._lock:
            procs = self._procs.pop(exp_id, None)
            if procs is not None:
                procs.terminate_all()
            relay = self._relays.pop(exp_id, None)
            if relay is not None:
                relay.stop()
            return self.store.delete_experiment(exp_id)

    def set_priority(self, exp_id: str, priority: float) -> Dict[str, Any]:
        p = max(0.1, min(10.0, float(priority)))
        with self._lock:
            if not self.store.update_experiment_fields(exp_id, priority=p):
                raise KeyError(f'Unknown experiment: {exp_id}')
            return self.store.get_experiment(exp_id) or {}

    def set_learning_rate(self, exp_id: str, new_lr: float) -> Dict[str, Any]:
        """Set live learner LR override (pushed zero-restart via op_gated_worker + persisted)."""
        lr_val = float(new_lr)
        if not (1e-7 <= lr_val <= 1.0):
            raise ValueError(f'Invalid learning rate {new_lr!r}; expected 1e-7 <= lr <= 1.0.')
        with self._lock:
            exp = self.store.get_experiment(exp_id)
            if exp is None:
                raise KeyError(f'Unknown experiment: {exp_id}')
            run_dir = Path(exp['run_dir'])
            tel = read_run_telemetry(run_dir)
            hist, _ = load_benchmark_history(run_dir)
            latest_step = max((int(e.get('step', -1)) for e in hist), default=-1)
            new_cd_state = make_manual_lr_state(
                exp.get('lr_cooldown_state') or {},
                new_lr=lr_val,
                current_iter=int(tel.current_iteration or 0),
                latest_eval_step=latest_step,
            )
            _update_run_dir_cfg_lr(run_dir, lr_val)
            self.store.update_experiment_fields(
                exp_id,
                learner_lr_override=lr_val,
                lr_cooldown_state=new_cd_state,
            )
            self._cooldown_mtime_cache.pop(exp_id, None)
            print(
                f'[LR] {exp_id}: manual set_lr -> {lr_val:g} (iter={int(tel.current_iteration or 0)})',
                flush=True,
            )
            return self.store.get_experiment(exp_id) or {}

    def set_auto_lr_cooldown(self, exp_id: str, enabled: bool) -> Dict[str, Any]:
        """Enable or disable opt-in 8-eval rolling-3 Elo-plateau automatic LR cooldown."""
        with self._lock:
            if not self.store.update_experiment_fields(exp_id, auto_lr_cooldown=bool(enabled)):
                raise KeyError(f'Unknown experiment: {exp_id}')
            self._cooldown_mtime_cache.pop(exp_id, None)
            return self.store.get_experiment(exp_id) or {}

    def _poll_auto_lr_cooldown_locked(self, exp: Dict[str, Any]) -> None:
        if not exp.get('auto_lr_cooldown'):
            return
        exp_id = exp['exp_id']
        run_dir = Path(exp['run_dir'])
        state_path = run_dir / 'elo_ladder' / 'state.json'
        if not state_path.is_file():
            return
        try:
            mtime = state_path.stat().st_mtime
        except OSError:
            return
        if self._cooldown_mtime_cache.get(exp_id) == mtime:
            return
        hist, mtime = load_benchmark_history(run_dir)
        self._cooldown_mtime_cache[exp_id] = mtime
        if not hist:
            return
        tel = read_run_telemetry(run_dir)
        cur_iter = int(tel.current_iteration or 0)
        cur_lr = (
            float(exp['learner_lr_override'])
            if exp.get('learner_lr_override') is not None
            else _read_cfg_learning_rate(Path(exp['cfg_path'])) if exp.get('cfg_path') else 3e-4
        )
        bootstrapped = exp.get('elo_estimate_elo') is not None
        run_cfg_path = run_dir / f'{run_dir.name}.cfg'
        effective_rb = read_cfg_effective_replay_buffer(
            run_cfg_path if run_cfg_path.is_file() else (Path(exp['cfg_path']) if exp.get('cfg_path') else None),
            cur_iter,
        )
        prev_state = exp.get('lr_cooldown_state') or {}
        new_state, rec_lr, reason = evaluate_auto_lr_cooldown(
            prev_state,
            history=hist,
            current_iter=cur_iter,
            current_lr=cur_lr,
            bootstrapped=bootstrapped,
            effective_replay_buffer=effective_rb,
        )
        fields: Dict[str, Any] = {}
        if new_state != prev_state:
            fields['lr_cooldown_state'] = new_state
        if rec_lr is not None:
            fields['learner_lr_override'] = float(rec_lr)
            _update_run_dir_cfg_lr(run_dir, float(rec_lr))
            print(f'[AutoLR] {exp_id} (iter={cur_iter}): {reason}', flush=True)
        elif reason == 'cooldown_complete' or (reason and 'cooldown_complete' in reason):
            print(f'[AutoLR] {exp_id} (iter={cur_iter}): {reason}', flush=True)
        if fields:
            self.store.update_experiment_fields(exp_id, **fields)

    def get_relay(self, exp_id: str) -> Optional[ZeroServerRelay]:
        with self._lock:
            return self._relays.get(exp_id)

    def poll_statuses(self) -> None:
        """Detect completed managed/external experiments and update registry."""
        with self._lock:
            for exp in self.store.list_experiments():
                exp_id = exp['exp_id']
                if exp['status'] != 'running':
                    continue
                relay = self._relays.get(exp_id)
                rsnap = relay.snapshot() if relay else {}
                if rsnap.get('server_finished'):
                    self.store.update_experiment_fields(exp_id, status='completed')
                    procs = self._procs.pop(exp_id, None)
                    if procs is not None:
                        procs.terminate_all()
                elif exp['mode'] == 'managed':
                    procs = self._procs.get(exp_id)
                    if procs is not None and not procs.is_server_alive():
                        tel = read_run_telemetry(Path(exp['run_dir']))
                        new_status = 'completed' if tel.current_iteration >= int(exp['end_iter']) else 'stopped'
                        self.store.update_experiment_fields(exp_id, status=new_status)
                        procs.terminate_all()
                        self._procs.pop(exp_id, None)
                    else:
                        self._poll_auto_lr_cooldown_locked(exp)
                else:
                    self._poll_auto_lr_cooldown_locked(exp)

    def get_demands(self) -> List[ExperimentDemand]:
        self.poll_statuses()
        demands: List[ExperimentDemand] = []
        with self._lock:
            for exp in self.store.list_experiments():
                exp_id = exp['exp_id']
                relay = self._relays.get(exp_id)
                rsnap = relay.snapshot() if relay else {}
                tel = read_run_telemetry(Path(exp['run_dir']))
                # Keep slots assigned across brief OP-backpressure pauses (sp_running=False):
                # worker_agent already pauses/resumes minizero_galcon gracefully via heartbeat
                # `paused` without killing in-flight games. Dropping accepting_sp on transient
                # sp_running=False causes catastrophic slot thrashing between peer experiments.
                accepting = (
                    exp['status'] == 'running'
                    and bool(rsnap.get('connected'))
                    and not bool(rsnap.get('server_finished'))
                )
                heavy = self._heavy_cache.get(exp_id)
                if heavy is None and exp.get('cfg_path'):
                    heavy = _detect_heavy_model(Path(exp['cfg_path']))
                    self._heavy_cache[exp_id] = heavy
                # Warmup cap: keep fresh runs (iters 0..2) on at most 1 SP slot so
                # random iter-0 weights don't flood the replay buffer with hundreds of
                # low-quality games before the first 3 OP updates land.
                warmup_max_slots = 1 if (int(tel.current_iteration or 0) < 3) else None
                demands.append(
                    ExperimentDemand(
                        exp_id=exp_id,
                        priority=float(exp['priority']),
                        accepting_sp=accepting,
                        op_in_flight=tel.op_in_flight,
                        last_sp_time_s=tel.last_sp_time_s,
                        last_op_time_s=tel.last_op_time_s,
                        sp_collected=tel.sp_collected,
                        sp_target=tel.sp_target,
                        heavy_model=bool(heavy),
                        max_slots=warmup_max_slots,
                    )
                )
        return demands

    def list_enriched(self) -> List[Dict[str, Any]]:
        self.poll_statuses()
        out: List[Dict[str, Any]] = []
        with self._lock:
            for exp in self.store.list_experiments():
                exp_id = exp['exp_id']
                relay = self._relays.get(exp_id)
                rsnap = relay.snapshot() if relay else {
                    'connected': False,
                    'sp_running': False,
                    'server_finished': False,
                    'model_iter': None,
                    'games_injected': 0,
                    'games_rejected': 0,
                    'games_per_min': 0.0,
                    'last_error': None,
                }
                tel = read_run_telemetry(Path(exp['run_dir']))
                out.append({
                    **exp,
                    'relay': rsnap,
                    'telemetry': {
                        'current_iteration': tel.current_iteration,
                        'model_step': tel.model_step,
                        'sp_collected': tel.sp_collected,
                        'sp_target': tel.sp_target,
                        'op_in_flight': tel.op_in_flight,
                        'last_sp_time_s': tel.last_sp_time_s,
                        'last_op_time_s': tel.last_op_time_s,
                        'actor_learner_balance': (
                            round(tel.actor_learner_balance, 3)
                            if tel.actor_learner_balance is not None else None
                        ),
                        'avg_game_length': tel.avg_game_length,
                        'elo_rating': tel.elo_rating,
                        'elo_step': tel.elo_step,
                    },
                })
        return out

    def wait_relays_ready(self, timeout_s: float = 3.0) -> None:
        """Wait briefly for reattached running experiment relays to finish initial ZeroServer handshake."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while time.monotonic() < deadline:
            with self._lock:
                running_relays = [
                    self._relays.get(exp['exp_id'])
                    for exp in self.store.list_experiments()
                    if exp['status'] == 'running'
                ]
            active = [r for r in running_relays if r is not None]
            if not active:
                return
            if all(
                bool(r.snapshot().get('connected')) and r.snapshot().get('model_iter') is not None
                for r in active
            ):
                return
            time.sleep(0.05)

    def detach_all(self) -> None:
        """Stop Hub relays cleanly while leaving managed ZeroServer/OP/Elo processes running."""
        with self._lock:
            for relay in self._relays.values():
                relay.stop()
            self._relays.clear()
            for procs in self._procs.values():
                procs.detach_all()
            self._procs.clear()

    def shutdown_all(self) -> None:
        with self._lock:
            for relay in self._relays.values():
                relay.stop()
            self._relays.clear()
            for procs in self._procs.values():
                procs.terminate_all()
            self._procs.clear()
