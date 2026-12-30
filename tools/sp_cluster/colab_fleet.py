"""Automated Google Colab stateless SP fleet manager.

Manages a pool of stateless Colab self-play VMs up to ``max_vms`` (default 4,
automatically settling at whatever concurrent-VM limit Colab allows with clean
backoff), strictly enforcing the cost-efficient ``L4 -> T4 --high-mem`` GPU
policy, prebuilt binary caching (~20-30s cold-start after first build),
supervised ``colab ssh --proxy-mode`` reverse tunnels, 22h rolling replacement,
and automatic scale-to-zero when no experiments need SP.
"""

from __future__ import annotations

import base64
import dataclasses
import gzip
import hashlib
import json
import os
import re
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


DEFAULT_COLAB_BIN = '/home/evan/.local/bin/colab'
DEFAULT_MINIZERO_DIR = '/home/evan/MiniZero'
DEFAULT_GALCON_DIR = '/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena'
DEFAULT_BIN_CACHE_DIR = Path.home() / '.cache' / 'minizero_cluster' / 'colab_bins'

# Guardrail: never allocate expensive high-tier GPUs unless user explicitly overrides.
FORBIDDEN_GPUS = frozenset({'A100', 'H100', 'G4', 'V100'})
ALLOWED_TIERS = (
    ('L4', False),   # 2.73 CU/hr, 12 vCPUs, 24 GB VRAM (preferred)
    ('T4', True),    # 2.17 CU/hr, 8 vCPUs, 16 GB VRAM (fallback on L4 503)
)

# Per-tier SP slot tuning (5 slots on L4 hides GPU-wait stalls across 12 vCPUs;
# 4x64x3 on T4 --high-mem saturates 8 vCPUs + 70W T4 at +34% throughput over 2x64x3).
TIER_SLOT_DEFAULTS: Dict[str, Tuple[int, int, int]] = {
    # accelerator: (num_slots, sp_batch_per_slot, sp_threads_per_slot)
    'L4': (5, 48, 4),
    'T4': (4, 64, 3),
}

# Reap a Colab VM from SpoolBridge only after BOTH thresholds are exceeded:
# at least 100 consecutive bridge errors AND at least 30 minutes without hearing from the VM.
BRIDGE_MAX_CONSECUTIVE_ERRORS = 100
BRIDGE_MAX_SILENT_SECONDS = 30.0 * 60.0


def _should_reap_bridge_vm(
    consecutive_errors: int,
    silent_s: float,
    *,
    max_consecutive_errors: int = BRIDGE_MAX_CONSECUTIVE_ERRORS,
    max_silent_seconds: float = BRIDGE_MAX_SILENT_SECONDS,
) -> bool:
    return consecutive_errors >= max_consecutive_errors and silent_s >= max_silent_seconds

_SOURCE_EXCLUDE_DIRS = frozenset({
    '.git', '__pycache__', 'build', 'dist', '.pytest_cache', 'video', 'replays',
})
_SOURCE_EXCLUDE_SUFFIXES = ('.pyc', '.pyo', '.so')


def ensure_ssh_key(key_path: Optional[Path] = None) -> Path:
    """Ensure an Ed25519 SSH keypair exists for ``colab ssh --proxy-mode``."""
    kp = Path(key_path) if key_path else (Path.home() / '.ssh' / 'id_ed25519')
    if kp.is_file() and kp.with_suffix('.pub').is_file():
        return kp
    kp.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(kp.parent, 0o700)
    subprocess.run(
        ['ssh-keygen', '-t', 'ed25519', '-N', '', '-f', str(kp), '-C', 'minizero-sp-cluster'],
        check=True,
        capture_output=True,
        text=True,
    )
    return kp


def compute_source_fingerprint(minizero_dir: Path, galcon_dir: Path) -> str:
    """Short stable hash of MiniZero + galcon-bot-arena C++ build inputs for binary caching."""
    parts: List[str] = []
    for d in (minizero_dir, galcon_dir):
        try:
            rev = subprocess.check_output(
                ['git', '-C', str(d), 'rev-parse', '--short=10', 'HEAD'],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            dirty = subprocess.check_output(
                ['git', '-C', str(d), 'status', '--porcelain', '--', 'minizero', 'CMakeLists.txt', 'galcon_bot_arena'],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            parts.append(f'{d.name}:{rev}:{hashlib.sha256(dirty.encode()).hexdigest()[:8]}')
        except Exception:
            parts.append(f'{d.name}:nogit')
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:12]


def _pack_tar_gz(root: Path, include_roots: Sequence[str], out_tar: Path) -> None:
    def _filter(ti: tarfile.TarInfo) -> Optional[tarfile.TarInfo]:
        parts = Path(ti.name).parts
        if any(p in _SOURCE_EXCLUDE_DIRS for p in parts):
            return None
        if ti.name.endswith(_SOURCE_EXCLUDE_SUFFIXES):
            return None
        return ti

    with tarfile.open(out_tar, 'w:gz') as tf:
        for rel in include_roots:
            src = root / rel
            if src.exists():
                tf.add(src, arcname=rel, filter=_filter)


def parse_colab_usage(raw_text: str) -> Dict[str, Any]:
    """Parse ``colab usage`` stdout into structured CU metrics."""
    out: Dict[str, Any] = {'balance': None, 'rate_per_hr': None, 'active_assignments': None, 'raw': raw_text.strip()}
    m_bal = re.search(r'Current balance:\s*([0-9.]+)', raw_text)
    if m_bal:
        out['balance'] = float(m_bal.group(1))
    m_rate = re.search(r'Usage rate:\s*([0-9.]+)', raw_text)
    if m_rate:
        out['rate_per_hr'] = float(m_rate.group(1))
    m_act = re.search(r'Active assignments:\s*(\d+)', raw_text)
    if m_act:
        out['active_assignments'] = int(m_act.group(1))
    return out


def parse_colab_sessions(raw_text: str) -> List[Tuple[str, str, bool]]:
    """Parse ``colab sessions`` stdout into ``[(session_name, gpu, high_mem), ...]``."""
    out: List[Tuple[str, str, bool]] = []
    for line in raw_text.splitlines():
        m = re.match(r'^\[([^\]]+)\].*Hardware:\s*([A-Za-z0-9_-]+)', line.strip())
        if m:
            sess = m.group(1).strip()
            gpu = m.group(2).strip().upper()
            high_mem = 'High-RAM' in line or 'HIGH_RAM' in line
            out.append((sess, gpu, high_mem))
    return out


class ColabCLIClient:
    """Thin resilient wrapper around ``google-colab-cli``."""

    def __init__(
        self,
        colab_bin: str = DEFAULT_COLAB_BIN,
        runner: Optional[Callable[..., subprocess.CompletedProcess]] = None,
    ) -> None:
        self.colab_bin = colab_bin
        self._run = runner or subprocess.run

    def invoke(
        self,
        args: Sequence[str],
        *,
        timeout_s: float = 120.0,
        input_text: Optional[str] = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        cmd = [self.colab_bin, *args]
        proc = self._run(
            cmd,
            input=input_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if check and proc.returncode != 0:
            raise RuntimeError(
                f'colab failed (rc={proc.returncode}): {" ".join(cmd)}\n'
                f'STDOUT: {(proc.stdout or "")[-600:]}\nSTDERR: {(proc.stderr or "")[-600:]}'
            )
        return proc

    def new_session(self, session: str, gpu: str, high_mem: bool = False) -> str:
        gpu_u = gpu.strip().upper()
        if gpu_u in FORBIDDEN_GPUS:
            raise ValueError(f'GPU tier {gpu_u!r} is blocked by Compute Unit guardrail (allowed: L4, T4 --high-mem).')
        args = ['new', '-s', session, '--gpu', gpu_u]
        if high_mem:
            args.append('--high-mem')
        return self.invoke(args, timeout_s=240.0).stdout

    def stop_session(self, session: str) -> str:
        return self.invoke(['stop', '-s', session], timeout_s=60.0, check=False).stdout

    def usage(self) -> Dict[str, Any]:
        p = self.invoke(['usage'], timeout_s=30.0, check=False)
        return parse_colab_usage((p.stdout or '') + '\n' + (p.stderr or ''))

    def sessions(self) -> str:
        return self.invoke(['sessions'], timeout_s=30.0, check=False).stdout

    def upload(self, session: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                self.invoke(['upload', '-s', session, str(local_path), remote_path], timeout_s=300.0)
                return
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        raise RuntimeError(f'upload failed: {last_err}')

    def download(self, session: str, remote_path: str, local_path: Path, retries: int = 3) -> None:
        local_path.parent.mkdir(parents=True, exist_ok=True)
        last_err: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                self.invoke(['download', '-s', session, remote_path, str(local_path)], timeout_s=300.0)
                return
            except Exception as exc:
                last_err = exc
                if attempt < retries:
                    time.sleep(2.0 * attempt)
        raise RuntimeError(f'download failed: {last_err}')

    def exec_python(self, session: str, code: str, *, timeout_s: float = 600.0) -> Dict[str, Any]:
        """Execute Python on Colab via stdin and fast-return as soon as ``COLAB_JSON_RESULT:`` arrives.

        Streaming stdout/stderr prevents ``colab exec``'s upstream Jupyter websocket-close
        hang from stalling the bridge for 60s after the remote script has already finished.
        """
        if self._run is not subprocess.run:
            proc = self.invoke(
                ['exec', '-s', session, '--timeout', '0'],
                input_text=code,
                timeout_s=timeout_s,
                check=False,
            )
            combined = (proc.stdout or '') + '\n' + (proc.stderr or '')
            for line in reversed(combined.splitlines()):
                if 'COLAB_JSON_RESULT:' in line:
                    raw = line.split('COLAB_JSON_RESULT:', 1)[1].strip()
                    try:
                        return json.loads(raw)
                    except json.JSONDecodeError:
                        pass
            raise RuntimeError(f'colab exec missing COLAB_JSON_RESULT (rc={proc.returncode}): {combined[-1200:]}')

        cmd = [self.colab_bin, 'exec', '-s', session, '--timeout', '0']
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(code)
            proc.stdin.close()
        except OSError:
            pass

        result_box: List[Dict[str, Any]] = []
        tail_lines: List[str] = []
        done_ev = threading.Event()
        fail_markers = ('Connection was lost.', 'Timeout waiting for output')

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                s = line.rstrip('\r\n')
                if s:
                    tail_lines.append(s)
                    if len(tail_lines) > 80:
                        del tail_lines[:-80]
                if 'COLAB_JSON_RESULT:' in s:
                    raw = s.split('COLAB_JSON_RESULT:', 1)[1].strip()
                    try:
                        result_box.append(json.loads(raw))
                        done_ev.set()
                        return
                    except json.JSONDecodeError:
                        pass
                if any(m in s for m in fail_markers):
                    done_ev.set()
                    return
            done_ev.set()

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        finished = done_ev.wait(timeout=timeout_s)
        if proc.poll() is None:
            # Give colab-cli up to 5s to finish writing sessions.json and exit cleanly
            # before terminating (prevents non-atomic truncate/write corruption).
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        t.join(timeout=1.5)
        self._guard_sessions_file()
        if result_box:
            return result_box[0]
        tail_txt = '\n'.join(tail_lines)[-1200:]
        if not finished:
            raise RuntimeError(f'colab exec timed out after {timeout_s:.1f}s: {tail_txt}')
        raise RuntimeError(f'colab exec missing COLAB_JSON_RESULT (rc={proc.returncode}): {tail_txt}')

    @staticmethod
    def _guard_sessions_file() -> None:
        """Maintain an atomic backup of colab-cli's sessions.json and restore if truncated."""
        sess_path = Path.home() / '.config' / 'colab-cli' / 'sessions.json'
        bak_path = Path.home() / '.config' / 'colab-cli' / 'sessions.json.mz_bak'
        try:
            if sess_path.is_file() and sess_path.stat().st_size > 2:
                raw = sess_path.read_text(encoding='utf-8')
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and parsed:
                    tmp = bak_path.with_suffix('.tmp')
                    tmp.write_text(raw, encoding='utf-8')
                    os.replace(tmp, bak_path)
                    return
            if bak_path.is_file() and bak_path.stat().st_size > 2:
                if not sess_path.is_file() or sess_path.stat().st_size == 0:
                    tmp = sess_path.with_suffix('.restore.tmp')
                    tmp.write_text(bak_path.read_text(encoding='utf-8'), encoding='utf-8')
                    os.replace(tmp, sess_path)
        except Exception:
            pass


_REMOTE_PROBE_CODE = r"""
import hashlib, json, os, pathlib, re, torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
site = str(pathlib.Path(torch.__file__).resolve().parent.parent)
lib_dirs = [
    f'{site}/torch/lib',
    f'{site}/nvidia/cu13/lib',
    f'{site}/nvidia/cudnn/lib',
    f'{site}/nvidia/cusparselt/lib',
    f'{site}/nvidia/nccl/lib',
    f'{site}/nvidia/nvshmem/lib',
    '/usr/local/cuda/lib64',
]
ld_path = ':'.join(p for p in lib_dirs if os.path.exists(p))
fp_path = '/content/MiniZero/build/galcon/.src_fingerprint'
binary_fp = ''
if os.path.isfile(fp_path):
    try:
        binary_fp = open(fp_path, 'r', encoding='utf-8').read().strip()
    except OSError:
        binary_fp = ''
agent_alive = False
agent_pid = None
try:
    pid_txt = open('/content/sp_worker/agent.pid', 'r', encoding='utf-8').read().strip()
    pid = int(pid_txt)
    os.kill(pid, 0)
    cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\x00', b' ').decode('utf-8', errors='replace')
    if 'worker_agent.py' in cmd:
        agent_alive = True
        agent_pid = pid
except Exception:
    pass
agent_sha256 = ''
agent_path = '/content/sp_worker/worker_agent.py'
if os.path.isfile(agent_path):
    try:
        agent_sha256 = hashlib.sha256(open(agent_path, 'rb').read()).hexdigest()
    except OSError:
        agent_sha256 = ''
agent_register = None
reg_path = '/content/sp_spool/register.json'
if os.path.isfile(reg_path):
    try:
        agent_register = json.loads(open(reg_path, 'r', encoding='utf-8').read())
    except Exception:
        agent_register = None
existing_cfgs = []
existing_models = []
models_root = '/content/sp_spool/models'
if os.path.isdir(models_root):
    try:
        for eid in sorted(os.listdir(models_root)):
            edir = os.path.join(models_root, eid)
            if not os.path.isdir(edir):
                continue
            if os.path.isfile(os.path.join(edir, f'{eid}.cfg')):
                existing_cfgs.append(eid)
            mdir = os.path.join(edir, 'model')
            if os.path.isdir(mdir):
                for fn in sorted(os.listdir(mdir)):
                    m = re.match(r'^weight_iter_(\d+)\.pt$', fn)
                    if m and os.path.getsize(os.path.join(mdir, fn)) > 0:
                        existing_models.append([eid, int(m.group(1))])
    except OSError:
        pass
print('COLAB_JSON_RESULT:' + json.dumps({
    'torch_version': torch.__version__,
    'cuda_version': torch.version.cuda,
    'gpu': gpu,
    'cpus': os.cpu_count(),
    'has_binary': os.path.isfile('/content/MiniZero/build/galcon/minizero_galcon'),
    'binary_fp': binary_fp,
    'ld_path': ld_path,
    'agent_alive': agent_alive,
    'agent_pid': agent_pid,
    'agent_sha256': agent_sha256,
    'agent_register': agent_register,
    'existing_cfgs': existing_cfgs,
    'existing_models': existing_models,
}), flush=True)
"""


def _can_hot_reattach_colab_agent(
    probe: Dict[str, Any],
    *,
    expected_worker_id: str,
    local_agent_sha256: str,
    num_slots: int,
    sp_batch: int,
    sp_threads: int,
) -> bool:
    """Return True when a live Colab worker_agent matches current script & tuning and can be reattached in place."""
    if not probe.get('agent_alive'):
        return False
    if not local_agent_sha256 or str(probe.get('agent_sha256') or '') != local_agent_sha256:
        return False
    reg = probe.get('agent_register')
    if not isinstance(reg, dict):
        return False
    if str(reg.get('worker_id') or '') != expected_worker_id:
        return False
    try:
        if int(reg.get('num_slots') or 0) != int(num_slots):
            return False
        if int(reg.get('sp_batch') or 0) != int(sp_batch):
            return False
        if int(reg.get('sp_threads') or 0) != int(sp_threads):
            return False
    except (TypeError, ValueError):
        return False
    return True

_REMOTE_FAST_INSTALL_CODE = r"""
import json, os, pathlib, subprocess, time, torch

def sh(cmd):
    p = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'cmd failed: {cmd}\n{p.stdout[-500:]}\n{p.stderr[-800:]}')

t0 = time.time()
sh('mkdir -p /content/MiniZero/build/galcon /content/sp_worker')
sh('rm -f /content/MiniZero/build/galcon/minizero_galcon')
sh('apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libboost-system-dev libboost-thread-dev libboost-iostreams-dev')
sh('tar -xzf /content/minizero_prebuilt.tar.gz -C /content/MiniZero/build/galcon')
sh('chmod +x /content/MiniZero/build/galcon/minizero_galcon')

# Verify shared libraries resolve cleanly before launching worker
site = str(pathlib.Path(torch.__file__).resolve().parent.parent)
lib_dirs = [
    f'{site}/torch/lib',
    f'{site}/nvidia/cu13/lib',
    f'{site}/nvidia/cudnn/lib',
    f'{site}/nvidia/cusparselt/lib',
    f'{site}/nvidia/nccl/lib',
    f'{site}/nvidia/nvshmem/lib',
    '/usr/local/cuda/lib64',
]
ld_path = ':'.join(p for p in lib_dirs if os.path.exists(p))
env = os.environ.copy()
env['LD_LIBRARY_PATH'] = ld_path + (':' + env.get('LD_LIBRARY_PATH', '') if env.get('LD_LIBRARY_PATH') else '')
p = subprocess.run(
    ['/content/MiniZero/build/galcon/minizero_galcon', '-h'],
    env=env, text=True, capture_output=True, timeout=15
)
print('COLAB_JSON_RESULT:' + json.dumps({
    'ok': True,
    'elapsed_s': round(time.time() - t0, 1),
    'ld_path': ld_path,
    'binary_check_rc': p.returncode,
}), flush=True)
"""

_REMOTE_SOURCE_BUILD_CODE = r"""
import json, os, pathlib, subprocess, sys, time

def sh(cmd, cwd=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f'cmd failed ({p.returncode}): {cmd}\n{p.stdout[-600:]}\n{p.stderr[-1000:]}')

t0 = time.time()
sh('mkdir -p /content/galcon-bot-arena /content/MiniZero /content/sp_worker')
sh('rm -f /content/MiniZero/build/galcon/minizero_galcon')
sh('tar -xzf /content/galcon_src.tar.gz -C /content/galcon-bot-arena')
sh('tar -xzf /content/repo_src.tar.gz -C /content/MiniZero')
sh('apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libboost-system-dev libboost-thread-dev libboost-iostreams-dev')
sh('uv pip install --system pybind11')

import pybind11, torch
torch_cmake = torch.utils.cmake_prefix_path
pybind_cmake = pybind11.get_cmake_dir()
site = str(pathlib.Path(torch.__file__).resolve().parent.parent)
rpath_parts = [
    f'{site}/torch/lib',
    f'{site}/nvidia/cu13/lib',
    f'{site}/nvidia/cudnn/lib',
    f'{site}/nvidia/cusparselt/lib',
    f'{site}/nvidia/nccl/lib',
    f'{site}/nvidia/nvshmem/lib',
    '/usr/local/cuda/lib64',
]
rpath = ':'.join(p for p in rpath_parts if os.path.exists(p))

build_dir = '/content/MiniZero/build/galcon'
git_info_dir = os.path.join(build_dir, 'git_info')
os.makedirs(git_info_dir, exist_ok=True)
with open(os.path.join(git_info_dir, 'git_info.h'), 'w') as gf:
    gf.write('#pragma once\n\n#define GIT_HASH "colab"\n#define GIT_SHORT_HASH "colab"\n')

torch_ver = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
if torch_ver >= (2, 13):
    cm_path = '/content/MiniZero/CMakeLists.txt'
    cm_txt = open(cm_path).read().replace('set(CMAKE_CXX_STANDARD 17)', 'set(CMAKE_CXX_STANDARD 20)')
    open(cm_path, 'w').write(cm_txt)

cmake_cmd = (
    f'cmake /content/MiniZero '
    f'-DCMAKE_BUILD_TYPE=Release '
    f'-DGAME_TYPE=GALCON '
    f'-DCMAKE_PREFIX_PATH="{torch_cmake};{pybind_cmake}" '
    f'-DPython_EXECUTABLE={sys.executable} '
    f'-DGALCON_BOT_ARENA_DIR=/content/galcon-bot-arena '
    f'-DCMAKE_BUILD_RPATH="{rpath}"'
)
sh(cmake_cmd, cwd=build_dir)
jobs = max(1, os.cpu_count() or 4)
sh(f'make -j{jobs}', cwd=build_dir)
if not os.path.isfile('/content/MiniZero/build/galcon/minizero_galcon'):
    raise RuntimeError('minizero_galcon binary missing after make!')
sh('tar -czf /content/minizero_prebuilt.tar.gz -C /content/MiniZero/build/galcon minizero_galcon')

print('COLAB_JSON_RESULT:' + json.dumps({
    'ok': True,
    'elapsed_s': round(time.time() - t0, 1),
    'ld_path': rpath,
}), flush=True)
"""


def _build_launch_worker_code(
    *,
    worker_id: str,
    session_name: str,
    spool_dir: str,
    num_slots: int,
    sp_batch: int,
    sp_threads: int,
    ld_path: str,
) -> str:
    return f"""
import json, os, subprocess

log_path = '/content/sp_worker/agent.log'
pid_path = '/content/sp_worker/agent.pid'
os.makedirs('/content/sp_worker', exist_ok=True)
os.makedirs({spool_dir!r} + '/outbox', exist_ok=True)
os.makedirs({spool_dir!r} + '/models', exist_ok=True)
env = os.environ.copy()
if {ld_path!r}:
    env['LD_LIBRARY_PATH'] = {ld_path!r} + (':' + env.get('LD_LIBRARY_PATH', '') if env.get('LD_LIBRARY_PATH') else '')

argv = [
    '/usr/bin/python3',
    '/content/sp_worker/worker_agent.py',
    '--spool-dir', {spool_dir!r},
    '--worker-id', {worker_id!r},
    '--session-name', {session_name!r},
    '--sp-exec', '/content/MiniZero/build/galcon/minizero_galcon',
    '--slots', '{int(num_slots)}',
    '--gpu', '0',
    '--sp-batch', '{int(sp_batch)}',
    '--sp-threads', '{int(sp_threads)}',
]
fh = open(log_path, 'ab')
proc = subprocess.Popen(
    argv,
    cwd='/content/sp_worker',
    env=env,
    stdin=subprocess.DEVNULL,
    stdout=fh,
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
with open(pid_path, 'w') as pf:
    pf.write(str(proc.pid) + '\\n')
print('COLAB_JSON_RESULT:' + json.dumps({{'pid': proc.pid, 'worker_id': {worker_id!r}}}), flush=True)
"""


def _build_spool_sync_code(
    *,
    spool_dir: str,
    ack_files: Sequence[str],
    assignments_payload: Optional[Dict[str, Any]],
    ensure_exp_dirs: Sequence[str],
) -> str:
    return f"""
import base64, glob, json, os

spool = {spool_dir!r}
outbox = os.path.join(spool, 'outbox')
models_dir = os.path.join(spool, 'models')
os.makedirs(outbox, exist_ok=True)
os.makedirs(models_dir, exist_ok=True)

for eid in {list(ensure_exp_dirs)!r}:
    os.makedirs(os.path.join(models_dir, eid, 'model'), exist_ok=True)
    # Prune old checkpoints beyond latest 5 to keep /content clean
    pts = sorted(glob.glob(os.path.join(models_dir, eid, 'model', 'weight_iter_*.pt')), key=os.path.getmtime)
    for old_p in pts[:-5]:
        try:
            os.unlink(old_p)
        except OSError:
            pass

for fn in {list(ack_files)!r}:
    fp = os.path.join(outbox, os.path.basename(fn))
    if os.path.isfile(fp):
        try:
            os.unlink(fp)
        except OSError:
            pass

asgn_raw = {json.dumps(json.dumps(assignments_payload)) if assignments_payload is not None else 'None'}
asgn_data = json.loads(asgn_raw) if asgn_raw is not None else None
if asgn_data is not None:
    tmp = os.path.join(spool, '.assignments.json.tmp')
    dest = os.path.join(spool, 'assignments.json')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(asgn_data, f)
    os.replace(tmp, dest)

reg = None
reg_p = os.path.join(spool, 'register.json')
if os.path.isfile(reg_p):
    try:
        reg = json.load(open(reg_p))
    except Exception:
        pass

hb = None
hb_p = os.path.join(spool, 'heartbeat.json')
if os.path.isfile(hb_p):
    try:
        hb = json.load(open(hb_p))
    except Exception:
        pass

batches = []
total_b64 = 0
for fp in sorted(glob.glob(os.path.join(outbox, '*.json.gz')))[:16]:
    try:
        raw = open(fp, 'rb').read()
        if total_b64 + len(raw) > 2_000_000 and batches:
            break
        batches.append({{'name': os.path.basename(fp), 'b64': base64.b64encode(raw).decode('ascii')}})
        total_b64 += len(raw)
    except OSError:
        pass

print('COLAB_JSON_RESULT:' + json.dumps({{
    'register': reg,
    'heartbeat': hb,
    'batches': batches,
}}), flush=True)
"""


@dataclasses.dataclass
class ManagedColabVM:
    session_name: str
    worker_id: str
    tier_gpu: str
    high_mem: bool
    remote_hub_port: int
    created_at: float
    state: str = 'provisioning'      # provisioning | ready | draining | error | stopped
    gpu_name: str = ''
    last_error: Optional[str] = None
    tunnel_connected: bool = False
    tunnel_restarts: int = 0
    bootstrap_mode: str = ''         # prebuilt | compiled
    _tunnel_stop: threading.Event = dataclasses.field(default_factory=threading.Event, repr=False)
    _tunnel_proc: Optional[subprocess.Popen] = dataclasses.field(default=None, repr=False)
    _tunnel_thread: Optional[threading.Thread] = dataclasses.field(default=None, repr=False)

    def to_dict(self, now: float) -> Dict[str, Any]:
        return {
            'session_name': self.session_name,
            'worker_id': self.worker_id,
            'tier_gpu': self.tier_gpu,
            'high_mem': self.high_mem,
            'gpu_name': self.gpu_name or self.tier_gpu,
            'state': self.state,
            'uptime_s': round(max(0.0, now - self.created_at), 1),
            'tunnel_connected': self.tunnel_connected,
            'tunnel_restarts': self.tunnel_restarts,
            'bootstrap_mode': self.bootstrap_mode,
            'last_error': self.last_error,
        }


class ColabFleetManager:
    """Supervises a dynamic pool of stateless Colab SP worker VMs."""

    def __init__(
        self,
        *,
        local_hub_port: int,
        has_sp_demand_fn: Callable[[], bool],
        cli: Optional[ColabCLIClient] = None,
        minizero_dir: str = DEFAULT_MINIZERO_DIR,
        galcon_dir: str = DEFAULT_GALCON_DIR,
        bin_cache_dir: Path = DEFAULT_BIN_CACHE_DIR,
        max_vms: int = 4,
        target_vms: int = 0,          # Default 0 until user enables scaling from CLI/Dashboard!
        auto_scale: bool = False,
        allow_t4_fallback: bool = True,
        max_vm_hours: float = 22.0,
        idle_shutdown_s: float = 300.0,
        quota_backoff_s: float = 120.0,
        clock: Callable[[], float] = time.time,
        tunnel_launcher: Optional[Callable[[ManagedColabVM], None]] = None,
    ) -> None:
        self.local_hub_port = int(local_hub_port)
        self.has_sp_demand_fn = has_sp_demand_fn
        self.cli = cli or ColabCLIClient()
        self.minizero_dir = Path(minizero_dir)
        self.galcon_dir = Path(galcon_dir)
        self.bin_cache_dir = Path(bin_cache_dir)
        self.bin_cache_dir.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        self._custom_tunnel_launcher = tunnel_launcher

        self._lock = threading.RLock()
        self.max_vms = max(0, min(4, int(max_vms)))
        self.target_vms = max(0, min(self.max_vms, int(target_vms)))
        self.auto_scale = bool(auto_scale)
        self.allow_t4_fallback = bool(allow_t4_fallback)
        self.max_vm_hours = float(max_vm_hours)
        self.idle_shutdown_s = float(idle_shutdown_s)
        self.quota_backoff_s = float(quota_backoff_s)

        self._vms: Dict[str, ManagedColabVM] = {}
        self._vm_counter: int = 0
        self._next_provision_allowed_at: float = 0.0
        self._last_demand_seen_at: float = clock()
        self._last_usage_poll_at: float = 0.0
        self._usage_info: Dict[str, Any] = {'balance': None, 'rate_per_hr': None, 'active_assignments': None}
        self._last_fleet_event: str = 'idle'
        self._stop = threading.Event()
        self._loop_thread: Optional[threading.Thread] = None
        self._provisioning_inflight: int = 0

    def start(self) -> None:
        if self._loop_thread is not None and self._loop_thread.is_alive():
            return
        self._stop.clear()
        self._loop_thread = threading.Thread(target=self._loop, name='ColabFleetLoop', daemon=True)
        self._loop_thread.start()

    def stop(self, *, stop_vms: bool = False) -> None:
        self._stop.set()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=5.0)
        if stop_vms:
            self.stop_all_vms()
        else:
            # Close local SSH tunnels cleanly on exit
            with self._lock:
                for vm in self._vms.values():
                    self._stop_tunnel(vm)

    def configure(
        self,
        *,
        target_vms: Optional[int] = None,
        max_vms: Optional[int] = None,
        auto_scale: Optional[bool] = None,
        allow_t4_fallback: Optional[bool] = None,
        idle_shutdown_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if max_vms is not None:
                self.max_vms = max(0, min(4, int(max_vms)))
            if target_vms is not None:
                self.target_vms = max(0, min(self.max_vms, int(target_vms)))
                # Reset quota backoff when user explicitly raises target_vms
                self._next_provision_allowed_at = 0.0
            if auto_scale is not None:
                self.auto_scale = bool(auto_scale)
                if self.auto_scale:
                    self._next_provision_allowed_at = 0.0
            if allow_t4_fallback is not None:
                self.allow_t4_fallback = bool(allow_t4_fallback)
            if idle_shutdown_s is not None:
                self.idle_shutdown_s = max(30.0, float(idle_shutdown_s))
        return self.snapshot()

    def is_worker_draining(self, worker_id: str) -> bool:
        with self._lock:
            for vm in self._vms.values():
                if vm.worker_id == worker_id:
                    return vm.state in ('draining', 'stopped')
        return False

    def _desired_tiers(self) -> List[Tuple[str, bool]]:
        tiers = [('L4', False)]
        if self.allow_t4_fallback:
            tiers.append(('T4', True))
        return tiers

    def _stop_tunnel(self, vm: ManagedColabVM) -> None:
        vm._tunnel_stop.set()
        proc = vm._tunnel_proc
        vm._tunnel_proc = None
        vm.tunnel_connected = False
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop_vm(self, session_name: str) -> bool:
        with self._lock:
            vm = self._vms.get(session_name)
            if vm is None:
                return False
            vm.state = 'draining'
        self._stop_tunnel(vm)
        try:
            self.cli.stop_session(session_name)
        finally:
            with self._lock:
                vm.state = 'stopped'
                self._vms.pop(session_name, None)
                self._last_fleet_event = f'stopped {session_name}'
        return True

    def stop_all_vms(self) -> int:
        with self._lock:
            names = list(self._vms.keys())
        count = 0
        for name in names:
            if self.stop_vm(name):
                count += 1
        return count

    def _start_spool_bridge(
        self,
        vm: ManagedColabVM,
        *,
        spool_dir: str = '/content/sp_spool',
        preloaded_cfgs: Optional[Sequence[str]] = None,
        preloaded_models: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> None:
        """Pure colab-CLI bidirectional bridge (zero SSH needed): syncs heartbeats, games, and weights."""
        if self._custom_tunnel_launcher is not None:
            self._custom_tunnel_launcher(vm)
            return

        vm._tunnel_stop.clear()
        hub_base = f'http://127.0.0.1:{self.local_hub_port}'
        init_cfgs = set(str(c) for c in (preloaded_cfgs or ()))
        init_models = {(str(eid), int(mi)) for (eid, mi) in (preloaded_models or ())}
        init_dirs = set(init_cfgs) | {eid for (eid, _mi) in init_models}

        def _hub_json(method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
            data = json.dumps(payload).encode('utf-8') if payload is not None else None
            headers = {'Content-Type': 'application/json'} if payload is not None else {}
            req = urllib.request.Request(f'{hub_base}{path}', data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=15.0) as resp:
                    return json.loads(resp.read().decode('utf-8'))
            except Exception:
                return None

        def _post_gz_games(exp_id: str, gz_bytes: bytes) -> bool:
            req = urllib.request.Request(
                f'{hub_base}/api/experiments/{exp_id}/games',
                data=gz_bytes,
                headers={'Content-Type': 'application/json', 'Content-Encoding': 'gzip'},
                method='POST',
            )
            try:
                with urllib.request.urlopen(req, timeout=20.0) as resp:
                    resp.read()
                    return (200 <= resp.status < 300) or (400 <= resp.status < 500)
            except urllib.error.HTTPError as exc:
                try:
                    exc.read()
                except Exception:
                    pass
                # Permanent 4xx (e.g. 404 paused/removed experiment): ack & delete remote spool file
                return 400 <= exc.code < 500
            except Exception:
                return False

        def _resolve_local_artifacts(exp_id: str, model_iter: int) -> Tuple[Optional[Path], Optional[Path]]:
            st = _hub_json('GET', '/api/state')
            if not st:
                return None, None
            for e in st.get('experiments') or []:
                if e.get('exp_id') == exp_id:
                    cfg_p = Path(e['cfg_path']) if e.get('cfg_path') else None
                    run_dir = Path(e['run_dir'])
                    mod_p = run_dir / 'model' / f'weight_iter_{model_iter}.pt'
                    if not mod_p.is_file():
                        rp = (e.get('relay') or {}).get('model_path')
                        if rp:
                            mod_p = Path(rp)
                    return (cfg_p if cfg_p and cfg_p.is_file() else None, mod_p if mod_p.is_file() else None)
            return None, None

        def _bridge_loop() -> None:
            registered = False
            uploaded_cfgs: set = set(init_cfgs)
            uploaded_models: set = set(init_models)
            ensured_dirs: set = set(init_dirs)
            ack_files: List[str] = []
            pending_asgn: Optional[Dict[str, Any]] = None
            consecutive_errors = 0
            last_heard_at = time.monotonic()

            while not vm._tunnel_stop.is_set() and not self._stop.is_set():
                try:
                    code = _build_spool_sync_code(
                        spool_dir=spool_dir,
                        ack_files=ack_files,
                        assignments_payload=pending_asgn,
                        ensure_exp_dirs=sorted(ensured_dirs),
                    )
                    res = self.cli.exec_python(vm.session_name, code, timeout_s=60.0)
                    vm.tunnel_connected = True
                    vm.last_error = None
                    consecutive_errors = 0
                    last_heard_at = time.monotonic()
                    ack_files = []

                    reg = res.get('register')
                    if reg and not registered:
                        r = _hub_json('POST', '/api/workers/register', reg)
                        if r and r.get('ok'):
                            registered = True

                    # Ingest all spooled gzipped game batches into local Hub -> ZeroServer
                    for b in res.get('batches') or []:
                        bname = str(b.get('name') or '')
                        b64 = b.get('b64') or ''
                        if not bname or not b64:
                            continue
                        try:
                            gz_bytes = base64.b64decode(b64)
                            meta = json.loads(gzip.decompress(gz_bytes).decode('utf-8'))
                            eid = str(meta.get('exp_id') or '')
                            if eid and _post_gz_games(eid, gz_bytes):
                                ack_files.append(bname)
                        except Exception:
                            pass

                    # Forward heartbeat to local Hub and stage any newly required cfg/models onto Colab
                    hb = res.get('heartbeat')
                    if hb:
                        if not registered and reg:
                            r = _hub_json('POST', '/api/workers/register', reg)
                            if r and r.get('ok'):
                                registered = True
                        hb_resp = _hub_json('POST', f'/api/workers/{vm.worker_id}/heartbeat', hb)
                        if hb_resp and hb_resp.get('reregister') and reg:
                            registered = False
                            r = _hub_json('POST', '/api/workers/register', reg)
                            if r and r.get('ok'):
                                registered = True
                                hb_resp = _hub_json('POST', f'/api/workers/{vm.worker_id}/heartbeat', hb)

                        if hb_resp and hb_resp.get('ok'):
                            assignments = hb_resp.get('assignments') or {}
                            need_dirs: List[str] = []
                            uploads_todo: List[Tuple[Path, str, str, Any]] = []
                            for asgn in assignments.values():
                                if not asgn or not asgn.get('exp_id') or asgn.get('model_iter') is None:
                                    continue
                                eid = str(asgn['exp_id'])
                                miter = int(asgn['model_iter'])
                                if eid not in ensured_dirs:
                                    need_dirs.append(eid)
                                    ensured_dirs.add(eid)
                                cfg_p, mod_p = _resolve_local_artifacts(eid, miter)
                                if eid not in uploaded_cfgs and cfg_p is not None:
                                    uploads_todo.append((cfg_p, f'{spool_dir}/models/{eid}/{eid}.cfg', 'cfg', eid))
                                if (eid, miter) not in uploaded_models and mod_p is not None:
                                    uploads_todo.append((mod_p, f'{spool_dir}/models/{eid}/model/weight_iter_{miter}.pt', 'model', (eid, miter)))

                            if need_dirs:
                                mk_code = (
                                    "import json, os\n"
                                    f"for eid in {need_dirs!r}:\n"
                                    f"    os.makedirs(f'{spool_dir}/models/{{eid}}/model', exist_ok=True)\n"
                                    "print('COLAB_JSON_RESULT:' + json.dumps({'ok': True}), flush=True)\n"
                                )
                                self.cli.exec_python(vm.session_name, mk_code, timeout_s=30.0)

                            for local_p, remote_p, kind, key in uploads_todo:
                                self.cli.upload(vm.session_name, local_p, remote_p)
                                if kind == 'cfg':
                                    uploaded_cfgs.add(key)
                                else:
                                    uploaded_models.add(key)

                            pending_asgn = hb_resp
                            if uploads_todo:
                                # Push assignments.json immediately so slots start without waiting 4s
                                push_code = _build_spool_sync_code(
                                    spool_dir=spool_dir,
                                    ack_files=[],
                                    assignments_payload=pending_asgn,
                                    ensure_exp_dirs=[],
                                )
                                self.cli.exec_python(vm.session_name, push_code, timeout_s=30.0)
                except Exception as exc:
                    vm.tunnel_connected = False
                    vm.tunnel_restarts += 1
                    consecutive_errors += 1
                    silent_s = time.monotonic() - last_heard_at
                    vm.last_error = f'bridge sync error ({consecutive_errors}, silent {silent_s:.0f}s): {str(exc)[:160]}'
                    print(f'[colab_fleet:{vm.session_name}] {vm.last_error}', flush=True)
                    if _should_reap_bridge_vm(consecutive_errors, silent_s):
                        print(
                            f'[colab_fleet:{vm.session_name}] {consecutive_errors} consecutive bridge errors '
                            f'and {silent_s / 60.0:.1f}m without contact -> reaping dead VM',
                            flush=True,
                        )
                        threading.Thread(target=self.stop_vm, args=(vm.session_name,), daemon=True).start()
                        return
                    vm._tunnel_stop.wait(5.0)
                    continue

                vm._tunnel_stop.wait(4.0)

        t = threading.Thread(target=_bridge_loop, name=f'SpoolBridge-{vm.session_name}', daemon=True)
        vm._tunnel_thread = t
        t.start()

    def _bootstrap_vm(self, vm: ManagedColabVM, *, max_attempts: int = 3, retry_delay_s: float = 5.0) -> None:
        session_name = vm.session_name
        gpu = vm.tier_gpu
        spool_dir = '/content/sp_spool'
        last_exc: Optional[Exception] = None
        for attempt in range(1, max(1, int(max_attempts)) + 1):
            if self._stop.is_set():
                return
            try:
                # Step 1: Probe PyTorch/CUDA/GPU on the VM (generous timeout for cold torch import)
                probe = self.cli.exec_python(session_name, _REMOTE_PROBE_CODE, timeout_s=180.0)
                torch_ver = re.sub(r'[^A-Za-z0-9._-]', '_', str(probe.get('torch_version', 'unknown')))
                vm.gpu_name = str(probe.get('gpu') or gpu)
                has_binary = bool(probe.get('has_binary'))
                binary_fp = str(probe.get('binary_fp') or '')
                ld_path = str(probe.get('ld_path') or '')

                # Step 2: Existing binary (adopted VM matching current source fingerprint) -> prebuilt cache -> compile-once-and-cache
                src_fp = compute_source_fingerprint(self.minizero_dir, self.galcon_dir)
                cached_tar = self.bin_cache_dir / f'minizero_galcon_{src_fp}_torch_{torch_ver}.tar.gz'

                if has_binary and binary_fp == src_fp:
                    vm.bootstrap_mode = 'existing'
                else:
                    if probe.get('agent_alive'):
                        # Stop stale worker_agent & minizero_galcon BEFORE replacing/rebuilding the binary
                        # so old SP workers don't compete with `make -j` or trigger ETXTBSY on the executable.
                        stop_old_code = (
                            "import json, os, signal, subprocess, time\n"
                            "try:\n"
                            "    old_pid = int(open('/content/sp_worker/agent.pid').read().strip())\n"
                            "    os.kill(old_pid, signal.SIGTERM)\n"
                            "    time.sleep(1.5)\n"
                            "except Exception:\n"
                            "    pass\n"
                            "subprocess.run(['pkill', '-9', '-f', 'minizero_galcon'], check=False)\n"
                            "time.sleep(0.3)\n"
                            "print('COLAB_JSON_RESULT:' + json.dumps({'ok': True}), flush=True)\n"
                        )
                        self.cli.exec_python(session_name, stop_old_code, timeout_s=30.0)
                    if cached_tar.is_file() and cached_tar.stat().st_size > 100_000:
                        vm.bootstrap_mode = 'prebuilt'
                        self.cli.upload(session_name, cached_tar, '/content/minizero_prebuilt.tar.gz')
                        res = self.cli.exec_python(session_name, _REMOTE_FAST_INSTALL_CODE, timeout_s=180.0)
                        ld_path = str(res.get('ld_path') or ld_path)
                        self.cli.exec_python(
                            session_name,
                            f"import json; open('/content/MiniZero/build/galcon/.src_fingerprint', 'w').write({src_fp!r}); print('COLAB_JSON_RESULT:' + json.dumps({{'ok': True}}))",
                            timeout_s=30.0,
                        )
                    else:
                        vm.bootstrap_mode = 'compiled'
                        with tempfile.TemporaryDirectory(prefix='mz_colab_src_') as td:
                            td_p = Path(td)
                            mz_tar = td_p / 'repo_src.tar.gz'
                            gb_tar = td_p / 'galcon_src.tar.gz'
                            _pack_tar_gz(self.minizero_dir, ['CMakeLists.txt', 'minizero', 'scripts', 'tools', 'cfg'], mz_tar)
                            _pack_tar_gz(self.galcon_dir, ['galcon_bot_arena', 'pyproject.toml', 'setup.py'], gb_tar)
                            self.cli.upload(session_name, mz_tar, '/content/repo_src.tar.gz')
                            self.cli.upload(session_name, gb_tar, '/content/galcon_src.tar.gz')
                        res = self.cli.exec_python(session_name, _REMOTE_SOURCE_BUILD_CODE, timeout_s=900.0)
                        ld_path = str(res.get('ld_path') or ld_path)
                        self.cli.exec_python(
                            session_name,
                            f"import json; open('/content/MiniZero/build/galcon/.src_fingerprint', 'w').write({src_fp!r}); print('COLAB_JSON_RESULT:' + json.dumps({{'ok': True}}))",
                            timeout_s=30.0,
                        )
                        # Cache prebuilt binary locally for instant future VM launches
                        tmp_dl = cached_tar.with_suffix('.tmp')
                        try:
                            self.cli.download(session_name, '/content/minizero_prebuilt.tar.gz', tmp_dl)
                            if tmp_dl.is_file() and tmp_dl.stat().st_size > 100_000:
                                os.replace(tmp_dl, cached_tar)
                        except Exception:
                            if tmp_dl.exists():
                                tmp_dl.unlink()

                # Step 3-4: Hot-reattach if the VM already has a matching live worker_agent.py
                # running with the same slot config (preserves all in-progress SP games across Hub restarts!).
                agent_src = Path(__file__).resolve().parent / 'worker_agent.py'
                num_slots, sp_batch, sp_threads = TIER_SLOT_DEFAULTS.get(gpu, (2, 64, 3))
                local_agent_sha = ''
                if agent_src.is_file():
                    local_agent_sha = hashlib.sha256(agent_src.read_bytes()).hexdigest()

                can_reattach = (
                    vm.bootstrap_mode == 'existing'
                    and _can_hot_reattach_colab_agent(
                        probe,
                        expected_worker_id=vm.worker_id,
                        local_agent_sha256=local_agent_sha,
                        num_slots=num_slots,
                        sp_batch=sp_batch,
                        sp_threads=sp_threads,
                    )
                )
                if can_reattach:
                    vm.bootstrap_mode = 'reattached'
                    print(
                        f'[colab_fleet:{session_name}] hot-reattaching live worker_agent '
                        f'(pid={probe.get("agent_pid")}, zero SP restart)',
                        flush=True,
                    )
                else:
                    self.cli.upload(session_name, agent_src, '/content/sp_worker/worker_agent.py')
                    launch_code = (
                        "import os, signal, subprocess, time\n"
                        "try:\n"
                        "    old_pid = int(open('/content/sp_worker/agent.pid').read().strip())\n"
                        "    os.kill(old_pid, signal.SIGTERM)\n"
                        "    time.sleep(1.5)\n"
                        "except Exception:\n"
                        "    pass\n"
                        "subprocess.run(['pkill', '-9', '-f', 'minizero_galcon'], check=False)\n"
                        "time.sleep(0.3)\n"
                    ) + _build_launch_worker_code(
                        worker_id=vm.worker_id,
                        session_name=session_name,
                        spool_dir=spool_dir,
                        num_slots=num_slots,
                        sp_batch=sp_batch,
                        sp_threads=sp_threads,
                        ld_path=ld_path,
                    )
                    self.cli.exec_python(session_name, launch_code, timeout_s=60.0)

                # Step 5: Start pure colab-CLI spool bridge to sync heartbeats, games, and weights
                pre_cfgs = [str(c) for c in (probe.get('existing_cfgs') or [])]
                pre_models = [
                    (str(item[0]), int(item[1]))
                    for item in (probe.get('existing_models') or [])
                    if isinstance(item, (list, tuple)) and len(item) == 2
                ]
                self._start_spool_bridge(
                    vm,
                    spool_dir=spool_dir,
                    preloaded_cfgs=pre_cfgs,
                    preloaded_models=pre_models,
                )

                with self._lock:
                    vm.state = 'ready'
                    self._last_fleet_event = f'ready {session_name} ({gpu}, {vm.bootstrap_mode})'
                return
            except Exception as exc:
                last_exc = exc
                if self._stop.is_set():
                    return
                if attempt < max_attempts:
                    wait_s = retry_delay_s * attempt
                    msg = f'bootstrap attempt {attempt}/{max_attempts} failed for {session_name} (retrying in {wait_s:.0f}s): {str(exc)[:140]}'
                    print(f'[colab_fleet] {msg}', flush=True)
                    with self._lock:
                        self._last_fleet_event = msg
                    if self._stop.wait(wait_s):
                        return

        if self._stop.is_set():
            return
        err_msg = f'bootstrap failed {session_name} after {max_attempts} attempts: {str(last_exc)[:180]}'
        print(f'[colab_fleet] {err_msg}', flush=True)
        self.stop_vm(session_name)
        with self._lock:
            self._last_fleet_event = err_msg
            self._next_provision_allowed_at = self.clock() + 120.0

    def adopt_existing_sessions(self) -> int:
        """Adopt live ``mz-sp-*`` Colab sessions surviving a Hub restart (or stop excess orphans)."""
        try:
            raw = self.cli.sessions()
        except Exception:
            return 0
        discovered = [s for s in parse_colab_sessions(raw) if s[0].startswith('mz-sp-')]
        if not discovered:
            return 0
        adopted = 0
        for sess_name, gpu, high_mem in discovered:
            with self._lock:
                if sess_name in self._vms:
                    continue
                desired = self.max_vms if self.auto_scale else min(self.target_vms, self.max_vms)
                if len(self._vms) >= desired:
                    should_adopt = False
                else:
                    should_adopt = True
                    self._vm_counter += 1
                    idx = self._vm_counter
                    vm = ManagedColabVM(
                        session_name=sess_name,
                        worker_id=f'colab_{sess_name}',
                        tier_gpu=gpu,
                        high_mem=high_mem,
                        remote_hub_port=18788 + (idx % 200),
                        created_at=self.clock(),
                        state='provisioning',
                    )
                    self._vms[sess_name] = vm
                    self._provisioning_inflight += 1
                    self._last_fleet_event = f'adopting existing {sess_name} ({gpu})'
            if not should_adopt:
                self.cli.stop_session(sess_name)
                continue
            adopted += 1

            def _run_adopt(target_vm: ManagedColabVM) -> None:
                try:
                    self._bootstrap_vm(target_vm)
                finally:
                    with self._lock:
                        self._provisioning_inflight = max(0, self._provisioning_inflight - 1)

            threading.Thread(target=_run_adopt, args=(vm,), name=f'Adopt-{sess_name}', daemon=True).start()
        return adopted

    def _provision_one_vm(self) -> None:
        with self._lock:
            self._vm_counter += 1
            idx = self._vm_counter
            session_name = f'mz-sp-{idx}-{int(self.clock()) % 10000}'
            worker_id = f'colab_{session_name}'
            remote_port = 18788 + (idx % 200)
            tiers = self._desired_tiers()
            self._provisioning_inflight += 1
            self._last_fleet_event = f'provisioning {session_name}'

        allocated_tier: Optional[Tuple[str, bool]] = None
        last_err = ''
        try:
            for gpu, high_mem in tiers:
                try:
                    self.cli.new_session(session_name, gpu=gpu, high_mem=high_mem)
                    allocated_tier = (gpu, high_mem)
                    break
                except Exception as exc:
                    last_err = str(exc)
                    self.cli.stop_session(session_name)

            if allocated_tier is None:
                with self._lock:
                    if len(self._vms) >= 1 and ('412' in last_err or 'Precondition' in last_err or 'too many' in last_err.lower() or 'toomanyassignments' in last_err.lower()):
                        backoff = 1800.0
                    else:
                        backoff = min(180.0, self.quota_backoff_s) if len(self._vms) == 0 else self.quota_backoff_s
                    self._next_provision_allowed_at = self.clock() + backoff
                    clean_err = ' '.join(last_err.split())
                    err_tail = clean_err[-140:] if len(clean_err) > 140 else clean_err
                    self._last_fleet_event = f'allocation failed (backoff {int(backoff)}s): {err_tail}'
                return

            gpu, high_mem = allocated_tier
            vm = ManagedColabVM(
                session_name=session_name,
                worker_id=worker_id,
                tier_gpu=gpu,
                high_mem=high_mem,
                remote_hub_port=remote_port,
                created_at=self.clock(),
                state='provisioning',
            )
            with self._lock:
                self._vms[session_name] = vm
            self._bootstrap_vm(vm)
        finally:
            with self._lock:
                self._provisioning_inflight = max(0, self._provisioning_inflight - 1)

    def tick_once(self) -> None:
        """One reconciliation tick (separated from thread loop for deterministic unit tests)."""
        now = self.clock()
        has_demand = bool(self.has_sp_demand_fn())
        if has_demand:
            self._last_demand_seen_at = now

        # Poll `colab usage` every 60s
        if now - self._last_usage_poll_at >= 60.0:
            self._last_usage_poll_at = now
            try:
                usage = self.cli.usage()
                with self._lock:
                    self._usage_info = usage
            except Exception:
                pass

        # 1. Idle auto-shutdown guardrail: never burn Compute Units when no experiments need SP
        with self._lock:
            active_names = list(self._vms.keys())
            idle_dur = now - self._last_demand_seen_at
        if not has_demand and active_names and idle_dur >= self.idle_shutdown_s:
            with self._lock:
                self._last_fleet_event = f'idle for {int(idle_dur)}s -> stopping {len(active_names)} VM(s)'
            self.stop_all_vms()
            return

        # 2. Rolling 22h replacement before Colab's 24h hard cutoff
        to_recycle: List[str] = []
        with self._lock:
            for name, vm in self._vms.items():
                if vm.state == 'ready' and (now - vm.created_at) >= self.max_vm_hours * 3600.0:
                    to_recycle.append(name)
        for name in to_recycle:
            with self._lock:
                self._last_fleet_event = f'recycling {name} (> {self.max_vm_hours:.1f}h)'
            self.stop_vm(name)

        # 3. Scale down if user lowered target_vms (do NOT immediately kill VMs on brief
        #    between-iteration OP pauses; idle_shutdown_s in step 1 handles true idleness).
        with self._lock:
            desired = self.max_vms if self.auto_scale else min(self.target_vms, self.max_vms)
            current_ready = [vm for vm in self._vms.values() if vm.state in ('ready', 'provisioning')]
            excess = len(current_ready) - desired
            victims = [vm.session_name for vm in sorted(current_ready, key=lambda v: v.created_at)[:max(0, excess)]]
        for name in victims:
            self.stop_vm(name)

        # 4. Scale up one VM at a time if under desired count and backoff expired
        should_spawn = False
        with self._lock:
            total_active = len(self._vms) + self._provisioning_inflight
            if has_demand and total_active < desired and self._provisioning_inflight == 0 and now >= self._next_provision_allowed_at:
                should_spawn = True
        if should_spawn:
            threading.Thread(target=self._provision_one_vm, name='ColabProvision', daemon=True).start()

    def _loop(self) -> None:
        try:
            self.adopt_existing_sessions()
        except Exception:
            pass
        while not self._stop.is_set():
            try:
                self.tick_once()
            except Exception as exc:
                with self._lock:
                    self._last_fleet_event = f'fleet tick error: {exc}'
            self._stop.wait(5.0)

    def snapshot(self) -> Dict[str, Any]:
        now = self.clock()
        with self._lock:
            return {
                'max_vms': self.max_vms,
                'target_vms': self.target_vms,
                'auto_scale': self.auto_scale,
                'allow_t4_fallback': self.allow_t4_fallback,
                'max_vm_hours': self.max_vm_hours,
                'idle_shutdown_s': self.idle_shutdown_s,
                'provisioning_inflight': self._provisioning_inflight,
                'next_provision_in_s': round(max(0.0, self._next_provision_allowed_at - now), 1),
                'last_event': self._last_fleet_event,
                'usage': dict(self._usage_info),
                'vms': [vm.to_dict(now) for vm in self._vms.values()],
            }
