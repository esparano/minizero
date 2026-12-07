"""Local GPU OP concurrency arbiter.

Caps how many local ``minizero/learner/train.py`` optimization steps may run
simultaneously on the local GPU (e.g., max 1-2 on an RTX 5080) so running
many experiments in parallel never OOMs VRAM or thrashes DataLoader CPU threads.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Dict, List, Optional, Tuple


class OpArbiter:
    """Priority-ordered semaphore with lease expiration for local OP workers."""

    def __init__(self, max_concurrent: int = 2, lease_ttl_s: float = 1800.0) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._max_concurrent = max(1, int(max_concurrent))
        self._lease_ttl_s = float(lease_ttl_s)
        # token -> {'exp_id': str, 'acquired_at': float, 'priority': float}
        self._active: Dict[str, Dict[str, object]] = {}
        # waiter_id -> (priority, created_at, exp_id)
        self._waiters: Dict[str, Tuple[float, float, str]] = {}

    @property
    def max_concurrent(self) -> int:
        with self._lock:
            return self._max_concurrent

    def set_max_concurrent(self, value: int) -> int:
        with self._lock:
            self._max_concurrent = max(1, int(value))
            self._cv.notify_all()
            return self._max_concurrent

    def _prune_expired_locked(self, now: float) -> None:
        expired = [
            tok for tok, meta in self._active.items()
            if now - float(meta['acquired_at']) > self._lease_ttl_s
        ]
        for tok in expired:
            del self._active[tok]

    def _is_next_waiter_locked(self, waiter_id: str) -> bool:
        if waiter_id not in self._waiters:
            return False
        # Highest priority first, then FIFO by created_at
        ordered = sorted(
            self._waiters.items(),
            key=lambda kv: (-kv[1][0], kv[1][1], kv[0]),
        )
        free_slots = max(0, self._max_concurrent - len(self._active))
        top_ids = {wid for wid, _ in ordered[:free_slots]}
        return waiter_id in top_ids

    def acquire(self, exp_id: str, *, priority: float = 1.0, timeout_s: float = 30.0) -> Optional[str]:
        """Block up to ``timeout_s`` until a local OP slot is granted; return lease token or None."""
        waiter_id = uuid.uuid4().hex
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._lock:
            self._waiters[waiter_id] = (float(priority), time.monotonic(), exp_id)
            try:
                while True:
                    now = time.time()
                    self._prune_expired_locked(now)
                    if len(self._active) < self._max_concurrent and self._is_next_waiter_locked(waiter_id):
                        token = uuid.uuid4().hex
                        self._active[token] = {
                            'exp_id': exp_id,
                            'acquired_at': now,
                            'priority': float(priority),
                        }
                        return token
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cv.wait(timeout=min(remaining, 1.0))
            finally:
                self._waiters.pop(waiter_id, None)

    def release(self, token: str) -> bool:
        with self._lock:
            removed = self._active.pop(token, None) is not None
            if removed:
                self._cv.notify_all()
            return removed

    def release_for_experiment(self, exp_id: str) -> int:
        with self._lock:
            toks = [t for t, m in self._active.items() if m['exp_id'] == exp_id]
            for t in toks:
                del self._active[t]
            if toks:
                self._cv.notify_all()
            return len(toks)

    def snapshot(self) -> Dict[str, object]:
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            active_list: List[Dict[str, object]] = [
                {
                    'token': tok[:8],
                    'exp_id': meta['exp_id'],
                    'age_s': round(now - float(meta['acquired_at']), 1),
                    'priority': meta['priority'],
                }
                for tok, meta in self._active.items()
            ]
            waiting_exps = [w[2] for w in sorted(self._waiters.values(), key=lambda x: (-x[0], x[1]))]
            return {
                'max_concurrent': self._max_concurrent,
                'active_count': len(active_list),
                'active': active_list,
                'waiting_count': len(waiting_exps),
                'waiting': waiting_exps,
            }
