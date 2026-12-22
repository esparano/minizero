"""Persistent SQLite registry for experiments, fleet config, and worker/slot history."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_STATE_DIR = Path.home() / '.local' / 'share' / 'minizero_cluster'


class ClusterStore:
    """Thread-safe SQLite backing store for cluster configuration and experiments."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id TEXT PRIMARY KEY,
                    run_dir TEXT NOT NULL,
                    cfg_path TEXT NOT NULL,
                    repo_dir TEXT NOT NULL,
                    port INTEGER NOT NULL,
                    end_iter INTEGER NOT NULL DEFAULT 500,
                    priority REAL NOT NULL DEFAULT 1.0,
                    mode TEXT NOT NULL DEFAULT 'managed',
                    status TEXT NOT NULL DEFAULT 'queued',
                    enable_elo INTEGER NOT NULL DEFAULT 1,
                    elo_min_step_gap INTEGER NOT NULL DEFAULT 3000,
                    elo_estimate_elo REAL DEFAULT NULL,
                    local_sp_slots INTEGER NOT NULL DEFAULT 0,
                    extra_conf TEXT NOT NULL DEFAULT '',
                    learner_lr_override REAL DEFAULT NULL,
                    auto_lr_cooldown INTEGER NOT NULL DEFAULT 0,
                    lr_cooldown_state TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sp_rate_history (
                    ts REAL PRIMARY KEY,
                    total_gpm REAL NOT NULL,
                    colab_gpm REAL NOT NULL DEFAULT 0.0,
                    local_gpm REAL NOT NULL DEFAULT 0.0,
                    cumulative_games INTEGER NOT NULL DEFAULT 0,
                    active_slots INTEGER NOT NULL DEFAULT 0,
                    colab_vms INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS sys_resource_history (
                    ts REAL PRIMARY KEY,
                    cpu_pct REAL NOT NULL DEFAULT 0.0,
                    ram_pct REAL NOT NULL DEFAULT 0.0,
                    ram_used_gb REAL NOT NULL DEFAULT 0.0,
                    ram_total_gb REAL NOT NULL DEFAULT 0.0,
                    gpu_pct REAL NOT NULL DEFAULT 0.0,
                    vram_pct REAL NOT NULL DEFAULT 0.0,
                    vram_used_mb REAL NOT NULL DEFAULT 0.0,
                    vram_total_mb REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            cols = {
                row['name']
                for row in self._conn.execute('PRAGMA table_info(experiments)').fetchall()
            }
            if 'elo_estimate_elo' not in cols:
                self._conn.execute(
                    'ALTER TABLE experiments ADD COLUMN elo_estimate_elo REAL DEFAULT NULL'
                )
            if 'learner_lr_override' not in cols:
                self._conn.execute(
                    'ALTER TABLE experiments ADD COLUMN learner_lr_override REAL DEFAULT NULL'
                )
            if 'auto_lr_cooldown' not in cols:
                self._conn.execute(
                    'ALTER TABLE experiments ADD COLUMN auto_lr_cooldown INTEGER NOT NULL DEFAULT 0'
                )
            if 'lr_cooldown_state' not in cols:
                self._conn.execute(
                    "ALTER TABLE experiments ADD COLUMN lr_cooldown_state TEXT NOT NULL DEFAULT '{}'"
                )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # --- Settings ---

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._lock:
            row = self._conn.execute('SELECT value FROM settings WHERE key = ?', (key,)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(row['value'])
        except json.JSONDecodeError:
            return row['value']

    def set_setting(self, key: str, value: Any) -> None:
        encoded = json.dumps(value)
        with self._lock, self._conn:
            self._conn.execute(
                'INSERT INTO settings(key, value) VALUES (?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value = excluded.value',
                (key, encoded),
            )

    def get_all_settings(self) -> Dict[str, Any]:
        with self._lock:
            rows = self._conn.execute('SELECT key, value FROM settings').fetchall()
        out: Dict[str, Any] = {}
        for row in rows:
            try:
                out[row['key']] = json.loads(row['value'])
            except json.JSONDecodeError:
                out[row['key']] = row['value']
        return out

    # --- Experiments ---

    def upsert_experiment(self, exp: Dict[str, Any]) -> None:
        now = time.time()
        created_at = float(exp.get('created_at') or now)
        raw_est = exp.get('elo_estimate_elo')
        elo_est = float(raw_est) if raw_est is not None else None
        raw_lr = exp.get('learner_lr_override')
        lr_override = float(raw_lr) if raw_lr is not None else None
        raw_cd_state = exp.get('lr_cooldown_state')
        cd_state_str = (
            raw_cd_state
            if isinstance(raw_cd_state, str)
            else json.dumps(raw_cd_state or {})
        )
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO experiments (
                    exp_id, run_dir, cfg_path, repo_dir, port, end_iter,
                    priority, mode, status, enable_elo, elo_min_step_gap,
                    elo_estimate_elo, local_sp_slots, extra_conf,
                    learner_lr_override, auto_lr_cooldown, lr_cooldown_state,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exp_id) DO UPDATE SET
                    run_dir = excluded.run_dir,
                    cfg_path = excluded.cfg_path,
                    repo_dir = excluded.repo_dir,
                    port = excluded.port,
                    end_iter = excluded.end_iter,
                    priority = excluded.priority,
                    mode = excluded.mode,
                    status = excluded.status,
                    enable_elo = excluded.enable_elo,
                    elo_min_step_gap = excluded.elo_min_step_gap,
                    elo_estimate_elo = excluded.elo_estimate_elo,
                    local_sp_slots = excluded.local_sp_slots,
                    extra_conf = excluded.extra_conf,
                    learner_lr_override = excluded.learner_lr_override,
                    auto_lr_cooldown = excluded.auto_lr_cooldown,
                    lr_cooldown_state = excluded.lr_cooldown_state,
                    updated_at = excluded.updated_at
                """,
                (
                    exp['exp_id'],
                    str(exp['run_dir']),
                    str(exp['cfg_path']),
                    str(exp['repo_dir']),
                    int(exp['port']),
                    int(exp.get('end_iter', 500)),
                    float(exp.get('priority', 1.0)),
                    str(exp.get('mode', 'managed')),
                    str(exp.get('status', 'queued')),
                    1 if exp.get('enable_elo', True) else 0,
                    int(exp.get('elo_min_step_gap', 3000)),
                    elo_est,
                    int(exp.get('local_sp_slots', 0)),
                    str(exp.get('extra_conf', '')),
                    lr_override,
                    1 if exp.get('auto_lr_cooldown', False) else 0,
                    cd_state_str,
                    created_at,
                    now,
                ),
            )

    def update_experiment_fields(self, exp_id: str, **fields: Any) -> bool:
        if not fields:
            return False
        allowed = {
            'run_dir', 'cfg_path', 'repo_dir', 'port', 'end_iter', 'priority',
            'mode', 'status', 'enable_elo', 'elo_min_step_gap',
            'elo_estimate_elo', 'local_sp_slots', 'extra_conf',
            'learner_lr_override', 'auto_lr_cooldown', 'lr_cooldown_state',
        }
        filtered = {k: v for k, v in fields.items() if k in allowed}
        if not filtered:
            return False
        if 'enable_elo' in filtered:
            filtered['enable_elo'] = 1 if filtered['enable_elo'] else 0
        if 'auto_lr_cooldown' in filtered:
            filtered['auto_lr_cooldown'] = 1 if filtered['auto_lr_cooldown'] else 0
        if 'lr_cooldown_state' in filtered and not isinstance(filtered['lr_cooldown_state'], str):
            filtered['lr_cooldown_state'] = json.dumps(filtered['lr_cooldown_state'] or {})
        filtered['updated_at'] = time.time()
        cols = ', '.join(f'{k} = ?' for k in filtered)
        vals = list(filtered.values()) + [exp_id]
        with self._lock, self._conn:
            cur = self._conn.execute(f'UPDATE experiments SET {cols} WHERE exp_id = ?', vals)
        return cur.rowcount > 0

    def delete_experiment(self, exp_id: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute('DELETE FROM experiments WHERE exp_id = ?', (exp_id,))
        return cur.rowcount > 0

    def get_experiment(self, exp_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute('SELECT * FROM experiments WHERE exp_id = ?', (exp_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute('SELECT * FROM experiments ORDER BY created_at ASC').fetchall()
        return [self._row_to_dict(r) for r in rows]

    # --- SP Rate History ---

    def append_sp_rate_sample(
        self,
        *,
        ts: float,
        total_gpm: float,
        colab_gpm: float,
        local_gpm: float,
        cumulative_games: int,
        active_slots: int,
        colab_vms: int,
        retention_s: float = 48.0 * 3600.0,
    ) -> None:
        cutoff = float(ts) - float(retention_s)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sp_rate_history
                    (ts, total_gpm, colab_gpm, local_gpm, cumulative_games, active_slots, colab_vms)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(ts),
                    round(float(total_gpm), 3),
                    round(float(colab_gpm), 3),
                    round(float(local_gpm), 3),
                    int(cumulative_games),
                    int(active_slots),
                    int(colab_vms),
                ),
            )
            self._conn.execute('DELETE FROM sp_rate_history WHERE ts < ?', (cutoff,))

    def get_last_cumulative_games(self) -> int:
        with self._lock:
            row = self._conn.execute(
                'SELECT cumulative_games FROM sp_rate_history ORDER BY ts DESC LIMIT 1'
            ).fetchone()
        return int(row['cumulative_games']) if row is not None else 0

    def get_sp_rate_history(self, *, since_ts: float, max_points: int = 360) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, total_gpm, colab_gpm, local_gpm, cumulative_games, active_slots, colab_vms
                FROM sp_rate_history
                WHERE ts >= ?
                ORDER BY ts ASC
                """,
                (float(since_ts),),
            ).fetchall()
        pts = [dict(r) for r in rows]
        if len(pts) > max_points and max_points > 2:
            # Uniformly downsample while preserving first and last point
            step = (len(pts) - 1) / float(max_points - 1)
            pts = [pts[int(round(i * step))] for i in range(max_points)]
        return pts

    # --- Local System Resource History (CPU / RAM / GPU / VRAM) ---

    def append_sys_resource_sample(
        self,
        *,
        ts: float,
        cpu_pct: float,
        ram_pct: float,
        ram_used_gb: float,
        ram_total_gb: float,
        gpu_pct: float,
        vram_pct: float,
        vram_used_mb: float,
        vram_total_mb: float,
        retention_s: float = 48.0 * 3600.0,
    ) -> None:
        cutoff = float(ts) - float(retention_s)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO sys_resource_history
                    (ts, cpu_pct, ram_pct, ram_used_gb, ram_total_gb, gpu_pct, vram_pct, vram_used_mb, vram_total_mb)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(ts),
                    round(float(cpu_pct), 2),
                    round(float(ram_pct), 2),
                    round(float(ram_used_gb), 2),
                    round(float(ram_total_gb), 2),
                    round(float(gpu_pct), 2),
                    round(float(vram_pct), 2),
                    round(float(vram_used_mb), 1),
                    round(float(vram_total_mb), 1),
                ),
            )
            self._conn.execute('DELETE FROM sys_resource_history WHERE ts < ?', (cutoff,))

    def get_sys_resource_history(self, *, since_ts: float, max_points: int = 360) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, cpu_pct, ram_pct, ram_used_gb, ram_total_gb,
                       gpu_pct, vram_pct, vram_used_mb, vram_total_mb
                FROM sys_resource_history
                WHERE ts >= ?
                ORDER BY ts ASC
                """,
                (float(since_ts),),
            ).fetchall()
        pts = [dict(r) for r in rows]
        if len(pts) > max_points and max_points > 2:
            step = (len(pts) - 1) / float(max_points - 1)
            pts = [pts[int(round(i * step))] for i in range(max_points)]
        return pts

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d['enable_elo'] = bool(d['enable_elo'])
        d['auto_lr_cooldown'] = bool(d.get('auto_lr_cooldown', 0))
        raw_cd = d.get('lr_cooldown_state')
        if isinstance(raw_cd, str):
            try:
                d['lr_cooldown_state'] = json.loads(raw_cd) if raw_cd else {}
            except json.JSONDecodeError:
                d['lr_cooldown_state'] = {}
        elif raw_cd is None:
            d['lr_cooldown_state'] = {}
        return d
