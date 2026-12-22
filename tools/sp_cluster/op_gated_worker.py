"""Gated OP worker wrapper connecting a local ``ZeroServer`` to ``train.py``.

Sits transparently between ``ZeroServer`` and ``minizero/learner/train.py``
(with zero edits to either): before forwarding each ``train ...`` line to
``train.py``, it acquires a local GPU OP slot from the Hub's ``OpArbiter``,
and releases the slot as soon as ``train.py`` outputs ``Optimization_Done``.

Usage:
    python3 -m tools.sp_cluster.op_gated_worker \
        --exp-id exp_a --host 127.0.0.1 --port 9999 \
        --hub-url http://127.0.0.1:8788 \
        --repo-dir /home/evan/MiniZero --gpu 0
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional


def _http_json(url: str, payload: dict, timeout_s: float = 35.0) -> Optional[dict]:
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        url,
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode('utf-8'))
    except Exception:
        return None


def _acquire_gate(hub_url: Optional[str], exp_id: str, stop_ev: threading.Event) -> tuple[Optional[str], Optional[float]]:
    if not hub_url:
        return None, None
    url = hub_url.rstrip('/') + '/api/op_gate/acquire'
    while not stop_ev.is_set():
        res = _http_json(url, {'exp_id': exp_id, 'timeout_s': 20.0}, timeout_s=25.0)
        if res is None:
            # Hub unreachable: fall through after brief wait so training isn't deadlocked if hub restarts
            return None, None
        token = res.get('token')
        if token:
            raw_lr = res.get('learner_lr')
            lr_val = float(raw_lr) if raw_lr is not None else None
            return str(token), lr_val
        time.sleep(0.5)
    return None, None


def _release_gate(hub_url: Optional[str], token: Optional[str]) -> None:
    if not hub_url or not token:
        return
    url = hub_url.rstrip('/') + '/api/op_gate/release'
    _http_json(url, {'token': token}, timeout_s=5.0)


def run_gated_op_worker(
    *,
    exp_id: str,
    host: str,
    port: int,
    hub_url: Optional[str],
    repo_dir: Path,
    gpu: str,
    python_bin: str,
    game_type: str = 'galcon',
) -> int:
    stop_ev = threading.Event()

    def _on_sig(_signum, _frame):
        stop_ev.set()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    while not stop_ev.is_set():
        sock: Optional[socket.socket] = None
        proc: Optional[subprocess.Popen] = None
        op_log_fh = None
        active_token: Optional[str] = None
        last_applied_lr: Optional[float] = None
        token_lock = threading.Lock()

        try:
            sock = socket.create_connection((host, port), timeout=10.0)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(2.0)
            worker_name = f'{os.uname().nodename}_gated_op_{gpu}'
            sock.sendall(f'Info {worker_name} op\n'.encode('utf-8'))

            send_lock = threading.Lock()

            def send_server(line: str) -> None:
                with send_lock:
                    if sock is not None:
                        sock.sendall((line.rstrip('\n') + '\n').encode('utf-8'))

            def pump_proc_stdout(p: subprocess.Popen) -> None:
                nonlocal active_token
                assert p.stdout is not None
                for raw in p.stdout:
                    line = raw.decode('utf-8', errors='replace').rstrip('\r\n')
                    if not line:
                        continue
                    if line.startswith('Optimization_Done'):
                        with token_lock:
                            tok = active_token
                            active_token = None
                        _release_gate(hub_url, tok)
                    try:
                        send_server(line)
                    except OSError:
                        break

            buf = b''
            while not stop_ev.is_set():
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    if proc is not None and proc.poll() is not None:
                        break
                    continue
                if not chunk:
                    break
                buf += chunk
                while b'\n' in buf:
                    raw_line, buf = buf.split(b'\n', 1)
                    line = raw_line.decode('utf-8', errors='replace').strip()
                    if not line or line == 'keep_alive':
                        continue

                    if line.startswith('Job_Optimization '):
                        train_dir = line.split()[1]
                        cfgs = sorted(Path(train_dir).glob('*.cfg'))
                        if not cfgs:
                            raise RuntimeError(f'No .cfg found in {train_dir}')
                        cfg_file = str(cfgs[0])
                        env = os.environ.copy()
                        env['PYTHONPATH'] = str(repo_dir)
                        env['CUDA_VISIBLE_DEVICES'] = '' if gpu.lower() in ('cpu', '-1', '') else gpu
                        op_log_fh = open(Path(train_dir) / 'op.log', 'ab')
                        op_script = str(repo_dir / 'minizero' / 'learner' / 'train.py')
                        proc = subprocess.Popen(
                            [python_bin, op_script, game_type, train_dir, cfg_file],
                            cwd=str(repo_dir),
                            env=env,
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            stderr=op_log_fh,
                            preexec_fn=lambda: os.nice(10),
                        )
                        t = threading.Thread(target=pump_proc_stdout, args=(proc,), daemon=True)
                        t.start()
                        continue

                    if proc is None or proc.stdin is None:
                        continue

                    if line.startswith('train '):
                        tok, lr_override = _acquire_gate(hub_url, exp_id, stop_ev)
                        if stop_ev.is_set():
                            _release_gate(hub_url, tok)
                            break
                        with token_lock:
                            active_token = tok
                        if lr_override is not None and lr_override != last_applied_lr:
                            proc.stdin.write(f'update_config learner_learning_rate={lr_override:g}\n'.encode('utf-8'))
                            last_applied_lr = lr_override
                        proc.stdin.write((line + '\n').encode('utf-8'))
                        proc.stdin.flush()
                    elif line == 'quit':
                        try:
                            proc.stdin.write(b'quit\n')
                            proc.stdin.flush()
                        except OSError:
                            pass
                        stop_ev.set()
                        break
                    else:
                        proc.stdin.write((line + '\n').encode('utf-8'))
                        proc.stdin.flush()

        except OSError:
            if stop_ev.is_set():
                break
            stop_ev.wait(3.0)
        finally:
            with token_lock:
                tok = active_token
                active_token = None
            _release_gate(hub_url, tok)
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            if op_log_fh is not None:
                try:
                    op_log_fh.close()
                except OSError:
                    pass
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    return 0


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description='OP-gated MiniZero optimization worker')
    parser.add_argument('--exp-id', required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--hub-url', default=None)
    parser.add_argument('--repo-dir', default='/home/evan/MiniZero')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--python', default=sys.executable)
    parser.add_argument('--game-type', default='galcon')
    args = parser.parse_args(argv)
    return run_gated_op_worker(
        exp_id=args.exp_id,
        host=args.host,
        port=args.port,
        hub_url=args.hub_url,
        repo_dir=Path(args.repo_dir),
        gpu=args.gpu,
        python_bin=args.python,
        game_type=args.game_type,
    )


if __name__ == '__main__':
    raise SystemExit(main())
