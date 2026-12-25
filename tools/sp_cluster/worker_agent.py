#!/usr/bin/env python3
"""Standalone, zero-dependency MiniZero self-play worker agent (Colab & local).

Runs on any Colab VM (connecting over an ``ssh -R`` reverse tunnel to the local
Hub) or on a local machine (GPU or CPU). Uses only the Python 3 standard
library so it can be uploaded directly to fresh VMs without extra installs.

Key features:
- Manages ``K`` independent ``minizero_galcon -mode sp`` slots per machine
  (default 2 on GPUs to interleave ActorGroup's CPU MCTS and GPU forward phases).
- Per-VM shared model & config cache (``/tmp/mz_sp_cache``) with download
  deduplication, atomic writes, SHA-256 verification, and LRU pruning.
- Hot-reloads new model weights (``load_model``) and config updates
  (``update_config``) in-place without restarting the subprocess.
- Streams finished ``SelfPlay ... #`` games in gzipped micro-batches with retry.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import queue
import random
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_nvidia_smi() -> str:
    """Prefer Windows host nvidia-smi.exe on WSL2 to avoid WSL2 dxgkrnl VMBus deadlocks."""
    for win_nv in ('/mnt/c/Windows/System32/nvidia-smi.exe', '/mnt/c/Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe'):
        if os.path.exists(win_nv):
            return win_nv
    return shutil.which('nvidia-smi') or ('/usr/lib/wsl/lib/nvidia-smi' if os.path.exists('/usr/lib/wsl/lib/nvidia-smi') else 'nvidia-smi')


def _wsl_interop_env(nv_cmd: str) -> Optional[Dict[str, str]]:
    if not nv_cmd.lower().endswith('.exe'):
        return None
    env = os.environ.copy()
    if os.path.exists('/run/WSL/1_interop'):
        env['WSL_INTEROP'] = '/run/WSL/1_interop'
        return env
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


def _detect_hardware(gpu_arg: str) -> Tuple[str, str, int]:
    """Return ``(accelerator_tag, gpu_name, cpu_count)``."""
    cpus = os.cpu_count() or 1
    if gpu_arg.lower() in ('cpu', '-1', 'none', ''):
        return 'CPU', 'CPU', cpus
    try:
        nv = _resolve_nvidia_smi()
        out = subprocess.check_output(
            [nv, '--query-gpu=name', '--format=csv,noheader'],
            text=True,
            timeout=10.0,
            stderr=subprocess.DEVNULL,
            env=_wsl_interop_env(nv),
        ).strip()
        gpu_name = out.splitlines()[0].strip() if out else 'GPU'
        upper = gpu_name.upper()
        if 'L4' in upper:
            tag = 'L4'
        elif 'T4' in upper:
            tag = 'T4'
        elif '5080' in upper:
            tag = 'RTX5080'
        else:
            tag = 'LOCAL_GPU'
        return tag, gpu_name, cpus
    except Exception:
        return 'CPU', 'CPU', cpus


def _read_proc_rss_mb(pid: int) -> float:
    try:
        with open(f'/proc/{pid}/status', 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        pass
    return 0.0


def _sample_proc_cpu_pct() -> Optional[float]:
    """Non-blocking delta CPU% from /proc/stat (zero external dependencies)."""
    try:
        with open('/proc/stat', 'r', encoding='utf-8') as f:
            parts = f.readline().split()
        if len(parts) < 5 or parts[0] != 'cpu':
            return None
        vals = [int(x) for x in parts[1:]]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
        prev = getattr(_sample_proc_cpu_pct, '_prev', None)
        _sample_proc_cpu_pct._prev = (total, idle)
        if prev is None:
            return None
        dt = total - prev[0]
        di = idle - prev[1]
        if dt <= 0:
            return None
        return round(max(0.0, min(100.0, 100.0 * (dt - di) / dt)), 1)
    except OSError:
        return None


def _sample_system_stats(gpu_arg: str, pids: Optional[List[int]] = None) -> Dict[str, Any]:
    stats: Dict[str, Any] = {'gpu_util': None, 'vram_used_mb': None, 'vram_total_mb': None, 'cpu_pct': None, 'cpu_load_1m': None, 'rss_mb': None}
    if pids:
        total_rss = sum(_read_proc_rss_mb(p) for p in pids)
        if total_rss > 0:
            stats['rss_mb'] = round(total_rss, 1)
    stats['cpu_pct'] = _sample_proc_cpu_pct()
    try:
        stats['cpu_load_1m'] = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    if gpu_arg.lower() not in ('cpu', '-1', 'none', ''):
        now = time.monotonic()
        cache = getattr(_sample_system_stats, '_gpu_cache', None)
        if cache is not None and (now - cache[0]) < 15.0:
            stats.update(cache[1])
        else:
            gpu_out: Dict[str, Any] = {}
            try:
                nv = _resolve_nvidia_smi()
                out = subprocess.check_output(
                    [nv, '--query-gpu=utilization.gpu,memory.used,memory.total', '--format=csv,noheader,nounits'],
                    text=True,
                    timeout=10.0,
                    stderr=subprocess.DEVNULL,
                    env=_wsl_interop_env(nv),
                ).strip()
                if out:
                    parts = [p.strip() for p in out.splitlines()[0].split(',')]
                    if len(parts) >= 3:
                        gpu_out['gpu_util'] = int(float(parts[0]))
                        gpu_out['vram_used_mb'] = int(float(parts[1]))
                        gpu_out['vram_total_mb'] = int(float(parts[2]))
            except Exception:
                if cache is not None:
                    gpu_out = dict(cache[1])
            _sample_system_stats._gpu_cache = (now, gpu_out)
            stats.update(gpu_out)
    return stats


class ModelCache:
    """Thread-safe per-VM cache for experiment ``.cfg`` and ``weight_iter_*.pt`` files."""

    def __init__(self, cache_dir: Path, hub_url: str, max_models_per_exp: int = 6) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hub_url = hub_url.rstrip('/')
        self.max_models_per_exp = max(2, int(max_models_per_exp))
        self._guard_lock = threading.Lock()
        self._key_locks: Dict[str, threading.Lock] = {}

    def _lock_for(self, key: str) -> threading.Lock:
        with self._guard_lock:
            lk = self._key_locks.get(key)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[key] = lk
            return lk

    def _download_atomic(self, url: str, dest: Path, expected_sha256: Optional[str] = None) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / f'.{dest.name}.tmp.{os.getpid()}.{threading.get_ident()}'
        try:
            req = urllib.request.Request(url, method='GET')
            with urllib.request.urlopen(req, timeout=120.0) as resp, open(tmp, 'wb') as out:
                shutil.copyfileobj(resp, out, length=1 << 18)
            if expected_sha256:
                actual = _sha256_file(tmp)
                if actual != expected_sha256:
                    raise RuntimeError(f'SHA256 mismatch for {dest.name}: expected {expected_sha256[:12]}, got {actual[:12]}')
            os.replace(tmp, dest)
            return dest
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def ensure_cfg(self, exp_id: str, *, force: bool = False) -> Path:
        dest = self.cache_dir / exp_id / f'{exp_id}.cfg'
        with self._lock_for(f'cfg:{exp_id}'):
            if dest.is_file() and not force:
                return dest
            url = f'{self.hub_url}/api/experiments/{exp_id}/config'
            return self._download_atomic(url, dest)

    def ensure_model(self, exp_id: str, model_iter: int, expected_sha256: Optional[str] = None) -> Path:
        model_dir = self.cache_dir / exp_id / 'model'
        dest = model_dir / f'weight_iter_{model_iter}.pt'
        with self._lock_for(f'model:{exp_id}:{model_iter}'):
            if dest.is_file():
                if not expected_sha256 or _sha256_file(dest) == expected_sha256:
                    return dest
            url = f'{self.hub_url}/api/experiments/{exp_id}/model/{model_iter}'
            path = self._download_atomic(url, dest, expected_sha256=expected_sha256)
            self._prune_old_models(model_dir, keep_name=dest.name)
            return path

    def _prune_old_models(self, model_dir: Path, *, keep_name: str) -> None:
        try:
            pts = sorted(model_dir.glob('weight_iter_*.pt'), key=lambda p: p.stat().st_mtime)
            excess = len(pts) - self.max_models_per_exp
            for p in pts[:max(0, excess)]:
                if p.name != keep_name:
                    try:
                        p.unlink()
                    except OSError:
                        pass
        except OSError:
            pass


class GameUploader:
    """Micro-batching gzipped HTTP uploader for finished ``SelfPlay ... #`` lines."""

    def __init__(
        self,
        hub_url: str,
        worker_id: str,
        *,
        max_batch: int = 16,
        flush_interval_s: float = 0.25,
    ) -> None:
        self.hub_url = hub_url.rstrip('/')
        self.worker_id = worker_id
        self.max_batch = max(1, int(max_batch))
        self.flush_interval_s = float(flush_interval_s)
        self._queue: 'queue.Queue[Tuple[str, int, str]]' = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.games_uploaded: int = 0
        self.games_dropped: int = 0
        self.upload_errors: int = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name='GameUploader', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def enqueue(self, exp_id: str, slot_idx: int, game_line: str) -> None:
        try:
            self._queue.put_nowait((exp_id, slot_idx, game_line))
        except queue.Full:
            # Drop oldest to avoid blocking stdout reader
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((exp_id, slot_idx, game_line))
            except queue.Full:
                pass

    def _post_batch(self, exp_id: str, items: List[Tuple[int, str]]) -> str:
        """POST a batch of games to the Hub.

        Returns:
            'ok'    : accepted (HTTP 2xx)
            'drop'  : permanent client error (HTTP 4xx, e.g. 404 paused/removed exp) — do not retry
            'retry' : transient network/server error (5xx, timeout, URLError) — retry with per-exp backoff
        """
        url = f'{self.hub_url}/api/experiments/{exp_id}/games'
        payload = json.dumps({
            'worker_id': self.worker_id,
            'games': [line for _, line in items],
            'slots': [sidx for sidx, _ in items],
        }).encode('utf-8')
        compressed = gzip.compress(payload, compresslevel=4)
        req = urllib.request.Request(
            url,
            data=compressed,
            headers={
                'Content-Type': 'application/json',
                'Content-Encoding': 'gzip',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                resp.read()
                if 200 <= resp.status < 300:
                    with self._lock:
                        self.games_uploaded += len(items)
                    return 'ok'
                if 400 <= resp.status < 500:
                    with self._lock:
                        self.games_dropped += len(items)
                    return 'drop'
        except urllib.error.HTTPError as exc:
            try:
                exc.read()
            except Exception:
                pass
            if 400 <= exc.code < 500:
                with self._lock:
                    self.games_dropped += len(items)
                return 'drop'
            with self._lock:
                self.upload_errors += 1
        except Exception:
            with self._lock:
                self.upload_errors += 1
        return 'retry'

    def _loop(self) -> None:
        pending: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
        fail_counts: Dict[str, int] = {}
        next_retry_at: Dict[str, float] = {}
        max_consecutive_retries = 30
        last_flush = time.monotonic()

        while not self._stop.is_set() or not self._queue.empty() or any(pending.values()):
            timeout = max(0.02, self.flush_interval_s - (time.monotonic() - last_flush))
            try:
                exp_id, slot_idx, line = self._queue.get(timeout=timeout)
                pending[exp_id].append((slot_idx, line))
            except queue.Empty:
                pass

            if self._stop.is_set() and self._queue.empty():
                for eid in list(pending.keys()):
                    while pending.get(eid):
                        batch = pending[eid][:self.max_batch]
                        if self._post_batch(eid, batch) == 'ok':
                            del pending[eid][:len(batch)]
                        else:
                            with self._lock:
                                self.games_dropped += len(pending[eid])
                            del pending[eid]
                            break
                    pending.pop(eid, None)
                break

            now = time.monotonic()
            ready_eids = [
                eid for eid, items in pending.items()
                if items and now >= next_retry_at.get(eid, 0.0)
            ]
            should_flush = bool(ready_eids) and (
                (now - last_flush) >= self.flush_interval_s
                or any(len(pending[eid]) >= self.max_batch for eid in ready_eids)
            )
            if should_flush:
                for eid in ready_eids:
                    batch = pending[eid][:self.max_batch]
                    if not batch:
                        del pending[eid]
                        fail_counts.pop(eid, None)
                        next_retry_at.pop(eid, None)
                        continue
                    status = self._post_batch(eid, batch)
                    if status == 'ok':
                        del pending[eid][:len(batch)]
                        fail_counts.pop(eid, None)
                        next_retry_at.pop(eid, None)
                        if not pending[eid]:
                            del pending[eid]
                    elif status == 'drop':
                        # Permanent 4xx (e.g., paused/removed experiment): discard entire backlog for eid
                        extra_dropped = max(0, len(pending[eid]) - len(batch))
                        if extra_dropped:
                            with self._lock:
                                self.games_dropped += extra_dropped
                        del pending[eid]
                        fail_counts.pop(eid, None)
                        next_retry_at.pop(eid, None)
                    else:
                        # Transient failure: per-exp exponential backoff without blocking other experiments
                        fails = fail_counts.get(eid, 0) + 1
                        if fails >= max_consecutive_retries:
                            with self._lock:
                                self.games_dropped += len(pending[eid])
                            del pending[eid]
                            fail_counts.pop(eid, None)
                            next_retry_at.pop(eid, None)
                        else:
                            if len(pending[eid]) > 128:
                                overflow = len(pending[eid]) - 128
                                with self._lock:
                                    self.games_dropped += overflow
                                pending[eid] = pending[eid][-128:]
                            fail_counts[eid] = fails
                            backoff_s = min(10.0, 0.5 * (2 ** min(fails - 1, 5)))
                            next_retry_at[eid] = time.monotonic() + backoff_s
                last_flush = time.monotonic()


SLOT_GPM_WINDOW_S = 1200.0  # 20-minute rolling window (covers ~1 full Colab/local GPU wave)
SLOT_GPM_MIN_WINDOW_S = 120.0  # warmup floor so brand-new slots don't spike


class SlotRunner:
    """Supervises one ``minizero_galcon -mode sp`` subprocess slot."""

    def __init__(
        self,
        *,
        slot_idx: int,
        sp_executable: str,
        cache: ModelCache,
        uploader: GameUploader,
        gpu: str,
        sp_batch: int,
        sp_threads: int,
        extra_conf: str = '',
    ) -> None:
        self.slot_idx = int(slot_idx)
        self.sp_executable = sp_executable
        self.cache = cache
        self.uploader = uploader
        self.gpu = gpu
        self.sp_batch = int(sp_batch)
        self.sp_threads = int(sp_threads)
        self.extra_conf = extra_conf

        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._stderr_tail: Deque[str] = collections.deque(maxlen=20)

        self.exp_id: Optional[str] = None
        self.model_iter: Optional[int] = None
        self.updated_conf_str: str = ''
        self.reset_seq: int = 0
        self.running: bool = False
        self.last_error: Optional[str] = None
        self.games_produced: int = 0
        self._game_times: Deque[float] = collections.deque()
        self._first_active_at: Optional[float] = None
        self.wave_active_s: float = 0.0
        self._wave_run_since: Optional[float] = None
        self.wave_games: int = 0
        self.measured_wave_s: Optional[float] = None
        self._measured_wave_by_exp: Dict[str, float] = {}

    def _flush_wave_timer_locked(self, mono_now: float) -> None:
        if self.running and self._wave_run_since is not None:
            self.wave_active_s += max(0.0, mono_now - self._wave_run_since)
            self._wave_run_since = mono_now

    def _send_stdin_locked(self, cmd: str) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            return
        try:
            self._proc.stdin.write((cmd.rstrip('\n') + '\n').encode('utf-8'))
            self._proc.stdin.flush()
        except OSError as exc:
            self.last_error = f'stdin write failed: {exc}'

    def stop_process(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self.running = False
            self.exp_id = None
            self.model_iter = None
            self.updated_conf_str = ''
            self.wave_active_s = 0.0
            self._wave_run_since = None
            self.wave_games = 0
            self.measured_wave_s = None
        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b'quit\n')
                    proc.stdin.flush()
            except OSError:
                pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass

    def apply_assignment(self, assignment: Optional[Dict[str, Any]]) -> None:
        """Apply desired assignment from Hub heartbeat (start, hot-reload, switch, or idle)."""
        if not assignment or not assignment.get('exp_id'):
            with self._lock:
                if self._proc is not None:
                    self.stop_process()
            return

        target_exp = str(assignment['exp_id'])
        target_model = assignment.get('model_iter')
        target_sha = assignment.get('model_sha256')
        target_conf = str(assignment.get('updated_conf_str') or '')
        target_paused = bool(assignment.get('paused', False))
        if target_model is None:
            return
        target_model_int = int(target_model)

        # Download outside lock so parallel heartbeats don't stall
        try:
            need_cfg = (self.exp_id != target_exp)
            cfg_path = self.cache.ensure_cfg(target_exp, force=need_cfg)
            model_path = self.cache.ensure_model(target_exp, target_model_int, expected_sha256=target_sha)
        except Exception as exc:
            with self._lock:
                self.last_error = f'artifact fetch failed ({target_exp}@{target_model_int}): {exc}'
            return

        with self._lock:
            proc_alive = self._proc is not None and self._proc.poll() is None

            # Case 1: Same experiment and subprocess healthy -> hot-reload weights/config in place!
            # Never call reset_actors mid-run on OP pause/resume so in-progress games aren't discarded.
            if proc_alive and self.exp_id == target_exp:
                if target_conf and target_conf != self.updated_conf_str:
                    self._send_stdin_locked(f'update_config {target_conf}')
                    self.updated_conf_str = target_conf
                if self.model_iter != target_model_int:
                    self._send_stdin_locked(f'load_model {model_path}')
                    self.model_iter = target_model_int
                if target_paused:
                    if self.running:
                        self._flush_wave_timer_locked(time.monotonic())
                        self._wave_run_since = None
                        self._send_stdin_locked('stop')
                        self.running = False
                else:
                    if not self.running:
                        self._send_stdin_locked('start')
                        self.running = True
                        if self._first_active_at is None:
                            self._first_active_at = time.time()
                        self._wave_run_since = time.monotonic()
                self.last_error = None
                return

            # Case 2: Different experiment or dead subprocess -> clean restart on target_exp
            if self._proc is not None:
                self.stop_process()

            seed = random.SystemRandom().randint(1, 2_000_000_000)
            work_dir = self.cache.cache_dir / target_exp
            conf_parts = [
                f'nn_file_name={model_path}',
                'program_auto_seed=false',
                f'program_seed={seed}',
                f'zero_training_directory={work_dir}',
                f'zero_num_threads={self.sp_threads}',
                f'zero_num_parallel_games={self.sp_batch}',
            ]
            if self.extra_conf:
                conf_parts.append(self.extra_conf)
            conf_str = ':'.join(conf_parts)

            env = os.environ.copy()
            env['OMP_NUM_THREADS'] = '1'
            env['MKL_NUM_THREADS'] = '1'
            if self.gpu.lower() in ('cpu', '-1', 'none', ''):
                env['CUDA_VISIBLE_DEVICES'] = ''
            else:
                env['CUDA_VISIBLE_DEVICES'] = self.gpu

            cmd = [
                self.sp_executable,
                '-conf_file', str(cfg_path),
                '-conf_str', conf_str,
                '-mode', 'sp',
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
            except Exception as exc:
                self.last_error = f'failed to spawn {self.sp_executable}: {exc}'
                return

            self._proc = proc
            self.exp_id = target_exp
            self.model_iter = target_model_int
            self.updated_conf_str = target_conf
            self.running = not target_paused
            if self.running and self._first_active_at is None:
                self._first_active_at = time.time()
            self.last_error = None
            self.wave_active_s = 0.0
            self.wave_games = 0
            self.measured_wave_s = self._measured_wave_by_exp.get(target_exp)
            self._wave_run_since = time.monotonic() if self.running else None

            self._reader_thread = threading.Thread(
                target=self._read_stdout,
                args=(proc, target_exp),
                name=f'SlotStdout-{self.slot_idx}',
                daemon=True,
            )
            self._reader_thread.start()
            threading.Thread(
                target=self._read_stderr,
                args=(proc,),
                name=f'SlotStderr-{self.slot_idx}',
                daemon=True,
            ).start()

            if target_conf:
                self._send_stdin_locked(f'update_config {target_conf}')
            self._send_stdin_locked(f'load_model {model_path}')
            self._send_stdin_locked('reset_actors')
            if not target_paused:
                self._send_stdin_locked('start')

    def _read_stdout(self, proc: subprocess.Popen, exp_id: str) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.decode('utf-8', errors='replace').strip()
            if line.startswith('SelfPlay ') and line.endswith('#'):
                now = time.time()
                mono = time.monotonic()
                with self._lock:
                    self.games_produced += 1
                    if self._first_active_at is None:
                        self._first_active_at = now
                    self._game_times.append(now)
                    cutoff = now - SLOT_GPM_WINDOW_S
                    while self._game_times and self._game_times[0] < cutoff:
                        self._game_times.popleft()
                    self._flush_wave_timer_locked(mono)
                    self.wave_games += 1
                    wave_target = max(1, int(self.sp_batch))
                    if self.wave_games >= wave_target:
                        dur = self.wave_active_s
                        if dur > 1.0:
                            prev = self._measured_wave_by_exp.get(exp_id)
                            meas = dur if prev is None else (0.5 * prev + 0.5 * dur)
                            self._measured_wave_by_exp[exp_id] = meas
                            self.measured_wave_s = meas
                        self.wave_active_s = 0.0
                        self.wave_games = 0
                        self._wave_run_since = mono if self.running else None
                self.uploader.enqueue(exp_id, self.slot_idx, line)

    def _read_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode('utf-8', errors='replace').rstrip()
            if line:
                with self._lock:
                    self._stderr_tail.append(line[-200:])

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        mono = time.monotonic()
        with self._lock:
            cutoff = now - SLOT_GPM_WINDOW_S
            while self._game_times and self._game_times[0] < cutoff:
                self._game_times.popleft()
            if self._first_active_at is None:
                window_s = SLOT_GPM_MIN_WINDOW_S
            else:
                window_s = min(SLOT_GPM_WINDOW_S, max(SLOT_GPM_MIN_WINDOW_S, now - self._first_active_at))
            gpm = len(self._game_times) * (60.0 / window_s)
            alive = self._proc is not None and self._proc.poll() is None
            if alive:
                self._flush_wave_timer_locked(mono)
            return {
                'slot_idx': self.slot_idx,
                'exp_id': self.exp_id,
                'model_iter': self.model_iter,
                'alive': alive,
                'running': self.running and alive,
                'games_produced': self.games_produced,
                'games_per_min': round(gpm, 2),
                'wave_elapsed_s': round(self.wave_active_s, 1),
                'wave_games': self.wave_games,
                'measured_wave_s': round(self.measured_wave_s, 1) if self.measured_wave_s is not None else None,
                'sp_batch': self.sp_batch,
                'last_error': self.last_error,
            }


class SpoolModelCache:
    """File-spool counterpart to ModelCache (reads artifacts uploaded by ColabSpoolBridge)."""

    def __init__(self, spool_dir: Path) -> None:
        self.spool_dir = Path(spool_dir)
        self.cache_dir = self.spool_dir / 'models'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def ensure_cfg(self, exp_id: str, *, force: bool = False) -> Path:
        dest = self.cache_dir / exp_id / f'{exp_id}.cfg'
        if not dest.is_file():
            raise FileNotFoundError(f'Waiting for cfg upload: {dest}')
        return dest

    def ensure_model(self, exp_id: str, model_iter: int, expected_sha256: Optional[str] = None) -> Path:
        dest = self.cache_dir / exp_id / 'model' / f'weight_iter_{model_iter}.pt'
        if not dest.is_file():
            raise FileNotFoundError(f'Waiting for model upload: {dest}')
        if expected_sha256 and _sha256_file(dest) != expected_sha256:
            raise RuntimeError(f'SHA256 mismatch on spooled {dest.name}')
        return dest


class SpoolGameUploader:
    """Writes gzipped game batches to ``<spool_dir>/outbox/`` for ColabSpoolBridge pickup."""

    def __init__(self, spool_dir: Path, worker_id: str, *, max_batch: int = 32, flush_interval_s: float = 0.5) -> None:
        self.outbox_dir = Path(spool_dir) / 'outbox'
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        self.worker_id = worker_id
        self.max_batch = max(1, int(max_batch))
        self.flush_interval_s = float(flush_interval_s)
        self._queue: 'queue.Queue[Tuple[str, int, str]]' = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._seq = 0
        self.games_uploaded: int = 0
        self.upload_errors: int = 0

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name='SpoolGameUploader', daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def enqueue(self, exp_id: str, slot_idx: int, game_line: str) -> None:
        try:
            self._queue.put_nowait((exp_id, slot_idx, game_line))
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((exp_id, slot_idx, game_line))
            except queue.Full:
                pass

    def _write_batch(self, exp_id: str, items: List[Tuple[int, str]]) -> None:
        self._seq += 1
        fname = f'{time.time_ns()}_{self._seq:06d}.json.gz'
        dest = self.outbox_dir / fname
        tmp = self.outbox_dir / f'.{fname}.tmp'
        payload = json.dumps({
            'worker_id': self.worker_id,
            'exp_id': exp_id,
            'games': [line for _, line in items],
            'slots': [sidx for sidx, _ in items],
        }).encode('utf-8')
        with open(tmp, 'wb') as f:
            f.write(gzip.compress(payload, compresslevel=4))
        os.replace(tmp, dest)
        with self._lock:
            self.games_uploaded += len(items)

    def _loop(self) -> None:
        pending: Dict[str, List[Tuple[int, str]]] = collections.defaultdict(list)
        last_flush = time.monotonic()
        while not self._stop.is_set() or not self._queue.empty() or any(pending.values()):
            timeout = max(0.05, self.flush_interval_s - (time.monotonic() - last_flush))
            try:
                exp_id, slot_idx, line = self._queue.get(timeout=timeout)
                pending[exp_id].append((slot_idx, line))
            except queue.Empty:
                pass
            now = time.monotonic()
            if (now - last_flush) >= self.flush_interval_s or any(len(v) >= self.max_batch for v in pending.values()) or self._stop.is_set():
                for eid in list(pending.keys()):
                    batch = pending[eid][:self.max_batch]
                    if batch:
                        try:
                            self._write_batch(eid, batch)
                            del pending[eid][:len(batch)]
                        except Exception:
                            with self._lock:
                                self.upload_errors += 1
                    if not pending[eid]:
                        del pending[eid]
                last_flush = time.monotonic()


class WorkerAgent:
    """Top-level agent coordinating heartbeats, model caching, uploads, and SP slots."""

    def __init__(
        self,
        *,
        hub_url: Optional[str] = None,
        spool_dir: Optional[str] = None,
        worker_id: str,
        sp_executable: str,
        num_slots: int = 2,
        gpu: str = '0',
        sp_batch: int = 192,
        sp_threads: int = 5,
        cache_dir: str = '/tmp/mz_sp_cache',
        heartbeat_interval_s: float = 2.5,
        session_name: Optional[str] = None,
        extra_conf: str = '',
    ) -> None:
        if not hub_url and not spool_dir:
            raise ValueError('Either hub_url or spool_dir must be specified.')
        self.hub_url = hub_url.rstrip('/') if hub_url else ''
        self.spool_dir = Path(spool_dir) if spool_dir else None
        self.worker_id = worker_id
        self.sp_executable = sp_executable
        self.gpu = gpu
        self.sp_batch = int(sp_batch)
        self.sp_threads = int(sp_threads)
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        self.session_name = session_name
        self.started_at = time.time()

        self.accelerator, self.gpu_name, self.cpu_count = _detect_hardware(gpu)
        if self.spool_dir is not None:
            self.spool_dir.mkdir(parents=True, exist_ok=True)
            self.cache: Any = SpoolModelCache(self.spool_dir)
            self.uploader: Any = SpoolGameUploader(self.spool_dir, self.worker_id)
        else:
            self.cache = ModelCache(Path(cache_dir), self.hub_url)
            self.uploader = GameUploader(self.hub_url, self.worker_id)
        self.slots: List[SlotRunner] = [
            SlotRunner(
                slot_idx=i,
                sp_executable=sp_executable,
                cache=self.cache,
                uploader=self.uploader,
                gpu=gpu,
                sp_batch=sp_batch,
                sp_threads=sp_threads,
                extra_conf=extra_conf,
            )
            for i in range(max(1, int(num_slots)))
        ]
        self._stop = threading.Event()
        self._registered = False

    def stop(self) -> None:
        self._stop.set()

    def _post_json(self, path: str, payload: Dict[str, Any], timeout_s: float = 15.0) -> Optional[Dict[str, Any]]:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(
            f'{self.hub_url}{path}',
            data=data,
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except Exception as exc:
            print(f'[worker:{self.worker_id}] POST {path} failed: {exc}', file=sys.stderr, flush=True)
            return None

    def _write_json_atomic(self, dest: Path, payload: Dict[str, Any]) -> None:
        tmp = dest.parent / f'.{dest.name}.tmp.{os.getpid()}'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f)
        os.replace(tmp, dest)

    def _register(self) -> bool:
        reg_payload = {
            'worker_id': self.worker_id,
            'hostname': socket.gethostname(),
            'session_name': self.session_name,
            'accelerator': self.accelerator,
            'gpu_name': self.gpu_name,
            'cpu_count': self.cpu_count,
            'sp_threads': self.sp_threads,
            'sp_batch': self.sp_batch,
            'num_slots': len(self.slots),
            'started_at': self.started_at,
        }
        if self.spool_dir is not None:
            self._write_json_atomic(self.spool_dir / 'register.json', reg_payload)
            self._registered = True
            return True
        resp = self._post_json('/api/workers/register', reg_payload)
        if resp and resp.get('ok'):
            self._registered = True
            return True
        return False

    def run(self) -> int:
        def _on_sig(_signum, _frame):
            self._stop.set()

        if threading.current_thread() is threading.main_thread():
            signal.signal(signal.SIGINT, _on_sig)
            signal.signal(signal.SIGTERM, _on_sig)

        self.uploader.start()
        try:
            while not self._stop.is_set():
                if not self._registered:
                    if not self._register():
                        self._stop.wait(2.0)
                        continue

                pids = [os.getpid()]
                for s in self.slots:
                    p = s._proc
                    if p is not None and p.poll() is None:
                        pids.append(p.pid)
                hb_payload = {
                    'worker_id': self.worker_id,
                    'uptime_s': round(time.time() - self.started_at, 1),
                    'games_uploaded': self.uploader.games_uploaded,
                    'upload_errors': self.uploader.upload_errors,
                    'sys': _sample_system_stats(self.gpu, pids=pids),
                    'slots': [s.snapshot() for s in self.slots],
                }
                if self.spool_dir is not None:
                    self._write_json_atomic(self.spool_dir / 'heartbeat.json', hb_payload)
                    asgn_path = self.spool_dir / 'assignments.json'
                    resp = None
                    if asgn_path.is_file():
                        try:
                            resp = json.loads(asgn_path.read_text(encoding='utf-8'))
                        except Exception:
                            resp = None
                else:
                    resp = self._post_json(f'/api/workers/{self.worker_id}/heartbeat', hb_payload)
                if resp is None:
                    self._stop.wait(self.heartbeat_interval_s)
                    continue
                if resp.get('reregister'):
                    self._registered = False
                    continue
                if resp.get('shutdown'):
                    break

                assignments = resp.get('assignments') or {}
                # Apply assignments across slots (in parallel if multiple slots need downloads)
                threads: List[threading.Thread] = []
                for slot in self.slots:
                    asgn = assignments.get(str(slot.slot_idx))
                    t = threading.Thread(target=slot.apply_assignment, args=(asgn,), daemon=True)
                    t.start()
                    threads.append(t)
                for t in threads:
                    t.join(timeout=130.0)

                self._stop.wait(self.heartbeat_interval_s)
        finally:
            for slot in self.slots:
                slot.stop_process()
            self.uploader.stop()
        return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description='MiniZero stateless self-play worker agent')
    parser.add_argument('--hub-url', default=None, help='Base URL of central Hub (e.g. http://127.0.0.1:8788)')
    parser.add_argument('--spool-dir', default=None, help='Local file-spool dir for Colab bridge mode (no SSH/HTTP)')
    parser.add_argument('--worker-id', default=None, help='Unique worker ID (default: hostname_pid)')
    parser.add_argument('--sp-exec', default='/content/MiniZero/build/galcon/minizero_galcon')
    parser.add_argument('--slots', type=int, default=2, help='Number of concurrent SP slots on this host')
    parser.add_argument('--gpu', default='0', help='CUDA device index (e.g. 0) or cpu')
    parser.add_argument('--sp-batch', type=int, default=192, help='Parallel games per slot')
    parser.add_argument('--sp-threads', type=int, default=5, help='ActorGroup CPU threads per slot')
    parser.add_argument('--cache-dir', default='/tmp/mz_sp_cache')
    parser.add_argument('--heartbeat', type=float, default=2.5)
    parser.add_argument('--session-name', default=None)
    parser.add_argument('--extra-conf', default='')
    args = parser.parse_args(argv)

    wid = args.worker_id or f'{socket.gethostname()}_{os.getpid()}'
    agent = WorkerAgent(
        hub_url=args.hub_url,
        spool_dir=args.spool_dir,
        worker_id=wid,
        sp_executable=args.sp_exec,
        num_slots=args.slots,
        gpu=args.gpu,
        sp_batch=args.sp_batch,
        sp_threads=args.sp_threads,
        cache_dir=args.cache_dir,
        heartbeat_interval_s=args.heartbeat,
        session_name=args.session_name,
        extra_conf=args.extra_conf,
    )
    return agent.run()


if __name__ == '__main__':
    raise SystemExit(main())
