"""ZeroServer virtual-SP TCP relay and live run telemetry reader.

Connects to a local MiniZero ``ZeroServer`` over localhost TCP as a standard
``sp`` worker (``Info <name> sp``), intercepts ``Job_SelfPlay``, ``load_model``,
``update_config``, ``start``, ``stop``, ``reset_actors``, and ``quit``, and
injects remote ``SelfPlay ... #`` game records directly into the server with
zero changes to MiniZero's C++ code.
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import os
import re
import socket
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple


_MODEL_ITER_RE = re.compile(r'weight_iter_(\d+)\.pt$')
_LOG_TS_RE = re.compile(r'^\[(\d{4}/\d{2}/\d{2}_\d{2}:\d{2}:\d{2}\.\d+)\]\s*(.*)$')
_ITER_RE = re.compile(r'\[Iteration\]\s*=+(\d+)=+')
_SP_START_RE = re.compile(r'\[SelfPlay\]\s*Start\s+(\d+)')
_SP_PROG_RE = re.compile(r'\[SelfPlay Progress\]\s*(\d+)\s*/\s*(\d+)')
_SP_AVG_LEN_RE = re.compile(r'\[SelfPlay Avg\. Game Lengths\]\s*([0-9.]+)')


def parse_model_iter(path_str: str) -> Optional[int]:
    m = _MODEL_ITER_RE.search(path_str.strip())
    return int(m.group(1)) if m else None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclasses.dataclass
class RunTelemetry:
    """Lightweight metrics scraped from ``Training.log`` and ``elo_ladder/state.json``."""

    current_iteration: int = 0
    model_step: int = 0
    sp_collected: int = 0
    sp_target: int = 50
    op_in_flight: bool = False
    last_sp_time_s: Optional[float] = None
    last_op_time_s: Optional[float] = None
    avg_game_length: Optional[float] = None
    elo_rating: Optional[float] = None
    elo_step: Optional[int] = None
    elo_updated_at: Optional[float] = None

    @property
    def actor_learner_balance(self) -> Optional[float]:
        """Positive = SP faster than OP; negative = SP starved (matches LightZero convention)."""
        if self.last_sp_time_s and self.last_op_time_s and self.last_sp_time_s > 0:
            return (self.last_op_time_s - self.last_sp_time_s) / max(self.last_op_time_s, self.last_sp_time_s)
        return None


def _parse_ts(ts_str: str) -> Optional[float]:
    try:
        return datetime.strptime(ts_str, '%Y/%m/%d_%H:%M:%S.%f').timestamp()
    except ValueError:
        return None


def read_run_telemetry(run_dir: Path, *, max_tail_bytes: int = 65536) -> RunTelemetry:
    """Tail ``Training.log`` and ``elo_ladder/state.json`` cheaply without scanning whole logs."""
    tel = RunTelemetry()
    run_path = Path(run_dir)
    tlog = run_path / 'Training.log'
    if tlog.is_file():
        try:
            size = tlog.stat().st_size
            with open(tlog, 'rb') as f:
                if size > max_tail_bytes:
                    f.seek(size - max_tail_bytes)
                    f.readline()  # discard partial first line
                lines = f.read().decode('utf-8', errors='replace').splitlines()
        except OSError:
            lines = []

        sp_start_ts: Optional[float] = None
        op_start_ts: Optional[float] = None
        for line in lines:
            m = _LOG_TS_RE.match(line)
            if not m:
                continue
            ts = _parse_ts(m.group(1))
            body = m.group(2)
            mi = _ITER_RE.search(body)
            if mi:
                tel.current_iteration = int(mi.group(1))
                tel.sp_collected = 0
                continue
            ms = _SP_START_RE.search(body)
            if ms:
                tel.model_step = int(ms.group(1))
                sp_start_ts = ts
                continue
            mp = _SP_PROG_RE.search(body)
            if mp:
                tel.sp_collected = int(mp.group(1))
                tel.sp_target = int(mp.group(2))
                continue
            if '[SelfPlay] Finished.' in body:
                if sp_start_ts is not None and ts is not None and ts >= sp_start_ts:
                    tel.last_sp_time_s = round(ts - sp_start_ts, 2)
                tel.sp_collected = tel.sp_target
                continue
            ml = _SP_AVG_LEN_RE.search(body)
            if ml:
                tel.avg_game_length = round(float(ml.group(1)), 1)
                continue
            if '[Optimization] Start.' in body:
                tel.op_in_flight = True
                op_start_ts = ts
                continue
            if '[Optimization] Finished.' in body:
                tel.op_in_flight = False
                if op_start_ts is not None and ts is not None and ts >= op_start_ts:
                    tel.last_op_time_s = round(ts - op_start_ts, 2)
                continue

    elo_state = run_path / 'elo_ladder' / 'state.json'
    if elo_state.is_file():
        try:
            st = elo_state.stat()
            tel.elo_updated_at = st.st_mtime
            data = json.loads(elo_state.read_text(encoding='utf-8'))
            # Real elo_ladder_galcon.py schema: data['benchmark']['last_elo'] / data['benchmark']['history']
            bench_obj = data.get('benchmark') if isinstance(data.get('benchmark'), dict) else None
            if bench_obj is not None:
                if bench_obj.get('last_elo') is not None:
                    tel.elo_rating = round(float(bench_obj['last_elo']), 1)
                if data.get('last_eval_step') is not None:
                    tel.elo_step = int(data['last_eval_step'])
                bhist = bench_obj.get('history')
                if isinstance(bhist, list) and bhist:
                    last = bhist[-1]
                    if tel.elo_rating is None and last.get('elo') is not None:
                        tel.elo_rating = round(float(last['elo']), 1)
                    if tel.elo_step is None and last.get('step') is not None:
                        tel.elo_step = int(last['step'])
            else:
                bench_hist = data.get('benchmark_history') or data.get('history') or []
                if isinstance(bench_hist, list) and bench_hist:
                    last = bench_hist[-1]
                    for k in ('rating', 'elo', 'benchmark_elo'):
                        if k in last and last[k] is not None:
                            tel.elo_rating = round(float(last[k]), 1)
                            break
                    for k in ('step', 'model_step', 'iteration'):
                        if k in last and last[k] is not None:
                            tel.elo_step = int(last[k])
                            break
            if tel.elo_rating is None and isinstance(data.get('ratings'), dict):
                # Fallback: pick highest-step checkpoint rating
                best_step = -1
                best_rating = None
                for k, v in data['ratings'].items():
                    m_step = re.search(r'(\d+)', str(k))
                    if m_step:
                        s = int(m_step.group(1))
                        if s > best_step:
                            best_step = s
                            best_rating = float(v)
                if best_rating is not None:
                    tel.elo_rating = round(best_rating, 1)
                    tel.elo_step = best_step
        except (OSError, ValueError, TypeError):
            pass

    return tel


class ZeroServerRelay:
    """Persistent virtual ``sp`` worker connected to a local MiniZero ``ZeroServer``.

    Maintains a background reader thread that tracks the exact server state
    (running vs stopped, active model path/step, updated config string) and
    exposes ``submit_game()`` so remote Colab or local workers can stream
    finished games straight into the server's ``sp_data_queue_``.
    """

    def __init__(
        self,
        exp_id: str,
        host: str,
        port: int,
        run_dir: Path,
        *,
        cfg_path: Optional[Path] = None,
        worker_name: Optional[str] = None,
        reconnect_interval_s: float = 2.0,
        rate_window_s: float = 120.0,
    ) -> None:
        self.exp_id = exp_id
        self.host = host
        self.port = int(port)
        self.run_dir = Path(run_dir)
        self.cfg_path = Path(cfg_path) if cfg_path else None
        self.worker_name = worker_name or f'hub_relay_{exp_id}'
        self.reconnect_interval_s = reconnect_interval_s
        self.rate_window_s = rate_window_s

        self._lock = threading.RLock()
        self._send_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None

        # Live server protocol state
        self._connected: bool = False
        self._sp_running: bool = False
        self._server_finished: bool = False
        self._train_dir_from_server: Optional[str] = None
        self._job_conf_str: str = ''
        self._updated_conf_str: str = ''
        self._model_path: Optional[Path] = None
        self._model_iter: Optional[int] = None
        self._model_sha256: Optional[str] = None
        self._model_hash_cache: Dict[Tuple[str, int, int], str] = {}
        self._reset_seq: int = 0
        self._last_server_msg_ts: float = 0.0
        self._last_error: Optional[str] = None

        # Game delivery accounting
        self._games_injected: int = 0
        self._games_rejected: int = 0
        self._game_timestamps: Deque[float] = collections.deque()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f'ZeroRelay-{self.exp_id}',
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._close_socket()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def _close_socket(self) -> None:
        with self._send_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        with self._lock:
            self._connected = False
            self._sp_running = False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.host, self.port), timeout=5.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(2.0)
                with self._send_lock:
                    self._sock = sock
                    sock.sendall(f'Info {self.worker_name} sp\n'.encode('utf-8'))
                with self._lock:
                    self._connected = True
                    self._last_error = None
                    self._last_server_msg_ts = time.time()

                buf = b''
                while not self._stop_event.is_set():
                    try:
                        chunk = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not chunk:
                        break
                    buf += chunk
                    while b'\n' in buf:
                        raw_line, buf = buf.split(b'\n', 1)
                        line = raw_line.decode('utf-8', errors='replace').strip()
                        if line:
                            self._handle_server_line(line)
            except OSError as exc:
                with self._lock:
                    self._last_error = str(exc)
            finally:
                self._close_socket()

            if self._server_finished:
                break
            self._stop_event.wait(self.reconnect_interval_s)

    def _resolve_model_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            return p
        # Try relative to run_dir/model or run_dir parent
        cand1 = self.run_dir / 'model' / p.name
        if cand1.exists():
            return cand1
        return p

    def _set_model_locked(self, raw_path: str) -> None:
        p = self._resolve_model_path(raw_path)
        self._model_path = p
        step = parse_model_iter(p.name)
        if step is not None:
            self._model_iter = step
        if p.is_file():
            try:
                st = p.stat()
                key = (str(p), st.st_size, st.st_mtime_ns)
                digest = self._model_hash_cache.get(key)
                if digest is None:
                    digest = sha256_file(p)
                    if len(self._model_hash_cache) > 64:
                        self._model_hash_cache.clear()
                    self._model_hash_cache[key] = digest
                self._model_sha256 = digest
            except OSError:
                self._model_sha256 = None

    def _handle_server_line(self, line: str) -> None:
        with self._lock:
            self._last_server_msg_ts = time.time()
            if line == 'keep_alive':
                return
            if line.startswith('Job_SelfPlay '):
                parts = line.split()
                if len(parts) >= 2:
                    self._train_dir_from_server = parts[1]
                if len(parts) >= 3:
                    self._job_conf_str = parts[2]
                    for tok in parts[2].split(':'):
                        if tok.startswith('nn_file_name='):
                            self._set_model_locked(tok.split('=', 1)[1])
                return
            if line.startswith('load_model '):
                raw_path = line.split(' ', 1)[1].strip()
                self._set_model_locked(raw_path)
                return
            if line.startswith('update_config '):
                self._updated_conf_str = line.split(' ', 1)[1].strip()
                return
            if line == 'reset_actors':
                self._reset_seq += 1
                return
            if line == 'start':
                self._sp_running = True
                return
            if line == 'stop':
                self._sp_running = False
                return
            if line == 'quit':
                self._sp_running = False
                self._server_finished = True
                return

    def resolve_cfg_path(self) -> Optional[Path]:
        if self.cfg_path and self.cfg_path.is_file():
            return self.cfg_path
        if self.run_dir.is_dir():
            cfgs = sorted(self.run_dir.glob('*.cfg'))
            if cfgs:
                return cfgs[0]
        return None

    def resolve_model_file(self, model_iter: Optional[int] = None) -> Optional[Path]:
        with self._lock:
            if model_iter is None:
                if self._model_path and self._model_path.is_file():
                    return self._model_path
            else:
                cand = self.run_dir / 'model' / f'weight_iter_{model_iter}.pt'
                if cand.is_file():
                    return cand
                if self._model_path and self._model_iter == model_iter and self._model_path.is_file():
                    return self._model_path
        # Fallback: scan run_dir/model for latest .pt
        model_dir = self.run_dir / 'model'
        if model_dir.is_dir():
            best_step = -1
            best_path: Optional[Path] = None
            for p in model_dir.glob('weight_iter_*.pt'):
                s = parse_model_iter(p.name)
                if s is not None and s > best_step:
                    best_step = s
                    best_path = p
            return best_path
        return None

    def submit_game(self, game_line: str, *, max_model_lag_steps: Optional[int] = None) -> Tuple[bool, str]:
        """Forward a ``SelfPlay ... #`` line to the connected ``ZeroServer``."""
        line = game_line.strip()
        if not line.startswith('SelfPlay ') or not line.endswith('#'):
            with self._lock:
                self._games_rejected += 1
            return False, 'invalid_format'
        if 'SelfPlay' in line[8:]:
            with self._lock:
                self._games_rejected += 1
            return False, 'merged_records'

        if max_model_lag_steps is not None:
            m_game = re.search(r'weight_iter_(\d+)\.pt', line)
            with self._lock:
                cur_step = self._model_iter
            if m_game and cur_step is not None:
                game_step = int(m_game.group(1))
                if cur_step - game_step > max_model_lag_steps:
                    with self._lock:
                        self._games_rejected += 1
                    return False, f'stale_model({game_step}<{cur_step})'

        payload = (line + '\n').encode('utf-8')
        with self._send_lock:
            sock = self._sock
            if sock is None:
                return False, 'not_connected'
            try:
                sock.sendall(payload)
            except OSError as exc:
                self._last_error = str(exc)
                return False, f'send_failed:{exc}'

        now = time.time()
        with self._lock:
            self._games_injected += 1
            self._game_timestamps.append(now)
            self._prune_rate_window_locked(now)
        return True, 'ok'

    def _prune_rate_window_locked(self, now: float) -> None:
        cutoff = now - self.rate_window_s
        while self._game_timestamps and self._game_timestamps[0] < cutoff:
            self._game_timestamps.popleft()

    def snapshot(self) -> Dict[str, object]:
        now = time.time()
        with self._lock:
            self._prune_rate_window_locked(now)
            gpm = len(self._game_timestamps) * (60.0 / max(1.0, self.rate_window_s))
            return {
                'connected': self._connected,
                'sp_running': self._sp_running,
                'server_finished': self._server_finished,
                'model_iter': self._model_iter,
                'model_path': str(self._model_path) if self._model_path else None,
                'model_sha256': self._model_sha256,
                'updated_conf_str': self._updated_conf_str,
                'reset_seq': self._reset_seq,
                'games_injected': self._games_injected,
                'games_rejected': self._games_rejected,
                'games_per_min': round(gpm, 2),
                'last_error': self._last_error,
            }
