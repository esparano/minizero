"""Cross-process + cross-thread GPU execution lock (flock on /dev/shm/minizero_gpu<id>.lock).

Matches ``minizero/network/gpu_lock.h`` so C++ SP workers, C++ evaluators,
Python ``train.py`` learners, and any external GPU scripts serialize active CUDA
execution on WSL2/WDDM without blocking each other's CPU work.

Usage as a context manager:
    from tools.sp_cluster.gpu_lock import GpuProcessLock
    with GpuProcessLock.hold(device):
        ...

Usage as a CLI wrapper:
    python3 -m tools.sp_cluster.gpu_lock --gpu 0 -- <command...>
"""

from __future__ import annotations

import argparse
import contextlib
import os
import platform
import subprocess
import sys
import threading
from typing import Dict, Iterator, Optional, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover (non-POSIX)
    fcntl = None  # type: ignore


def is_wsl2() -> bool:
    if os.path.exists('/mnt/c/Windows/System32/nvidia-smi.exe'):
        return True
    rel = platform.release().lower()
    return ('microsoft' in rel) or ('wsl' in rel)


def is_gpu_lock_enabled() -> bool:
    if fcntl is None:
        return False
    v = os.environ.get('MINIZERO_GPU_LOCK')
    if v is not None:
        s = v.strip().lower()
        if s in ('0', 'false', 'off', 'no'):
            return False
        if s in ('1', 'true', 'on', 'yes'):
            return True
    return is_wsl2()


def resolve_gpu_lock_path(gpu_index: int = 0) -> str:
    custom = os.environ.get('MINIZERO_GPU_LOCK_PATH', '').strip()
    if custom:
        return custom
    logical_idx = max(0, int(gpu_index))
    gpu_tag = str(logical_idx)
    cvd = os.environ.get('CUDA_VISIBLE_DEVICES')
    if cvd:
        tokens = [t.strip() for t in cvd.split(',')]
        if logical_idx < len(tokens) and tokens[logical_idx]:
            safe = ''.join(c for c in tokens[logical_idx] if c.isalnum() or c in ('-', '_'))
            if safe:
                gpu_tag = safe
    if os.access('/dev/shm', os.W_OK):
        return f'/dev/shm/minizero_gpu{gpu_tag}.lock'
    return f'/tmp/minizero_gpu{gpu_tag}.lock'


class _LockEntry:
    def __init__(self, path: str) -> None:
        self.path = path
        self.mtx = threading.RLock()
        self.depth = 0
        flags = os.O_CREAT | os.O_RDWR | getattr(os, 'O_CLOEXEC', 0)
        self.fd = os.open(path, flags, 0o666)


class GpuProcessLock:
    """Process- and thread-safe re-entrant flock matching ``ScopedGpuProcessLock``."""

    _reg_lock = threading.Lock()
    _registry: Dict[str, _LockEntry] = {}

    @classmethod
    def _get_entry(cls, path: str) -> _LockEntry:
        with cls._reg_lock:
            entry = cls._registry.get(path)
            if entry is None:
                entry = _LockEntry(path)
                cls._registry[path] = entry
            return entry

    @classmethod
    @contextlib.contextmanager
    def hold(
        cls,
        device=None,
        *,
        gpu_index: Optional[int] = None,
        sync_cuda: bool = True,
        force: bool = False,
    ) -> Iterator[bool]:
        """Acquire the cross-process GPU lock for ``device`` (no-op on CPU or when disabled).

        Yields ``True`` if the lock was acquired, ``False`` if skipped.
        """
        is_cuda = False
        idx = 0
        if device is not None:
            dev_type = getattr(device, 'type', None)
            if dev_type == 'cuda':
                is_cuda = True
                dev_idx = getattr(device, 'index', None)
                idx = int(dev_idx) if dev_idx is not None else 0
            elif isinstance(device, str) and device.startswith('cuda'):
                is_cuda = True
                if ':' in device:
                    idx = int(device.split(':', 1)[1])
        elif gpu_index is not None:
            is_cuda = True
            idx = int(gpu_index)

        if not is_cuda or (not force and not is_gpu_lock_enabled()) or fcntl is None:
            yield False
            return

        path = resolve_gpu_lock_path(idx)
        entry = cls._get_entry(path)
        entry.mtx.acquire()
        if entry.depth == 0:
            fcntl.flock(entry.fd, fcntl.LOCK_EX)
        entry.depth += 1
        try:
            yield True
        finally:
            is_outermost = (entry.depth == 1)
            if is_outermost and sync_cuda:
                try:
                    import torch  # local import so CLI/tests without torch still work
                    if torch.cuda.is_available():
                        torch.cuda.synchronize(idx)
                except Exception:
                    pass
            entry.depth -= 1
            if is_outermost:
                fcntl.flock(entry.fd, fcntl.LOCK_UN)
            entry.mtx.release()


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description='Run a command while holding the MiniZero GPU execution lock')
    parser.add_argument('--gpu', type=int, default=0, help='Logical GPU index (default: 0)')
    parser.add_argument('--force', action='store_true', help='Hold lock even outside WSL2')
    parser.add_argument('cmd', nargs=argparse.REMAINDER, help='Command to run (prefix with --)')
    args = parser.parse_args(argv)
    cmd = list(args.cmd)
    if cmd and cmd[0] == '--':
        cmd = cmd[1:]
    if not cmd:
        parser.error('Missing command after --')
    with GpuProcessLock.hold(gpu_index=args.gpu, sync_cuda=False, force=args.force or True):
        return subprocess.call(cmd)


if __name__ == '__main__':
    raise SystemExit(main())
