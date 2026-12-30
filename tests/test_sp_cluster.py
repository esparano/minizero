"""Unit and end-to-end integration tests for MiniZero's distributed SP cluster."""

from __future__ import annotations

import json
import os
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from werkzeug.serving import make_server

from tools.sp_cluster.colab_fleet import (
    BRIDGE_MAX_CONSECUTIVE_ERRORS,
    BRIDGE_MAX_SILENT_SECONDS,
    TIER_SLOT_DEFAULTS,
    ColabCLIClient,
    ColabFleetManager,
    ManagedColabVM,
    _can_hot_reattach_colab_agent,
    _should_reap_bridge_vm,
    compute_source_fingerprint,
    parse_colab_usage,
)
from tools.sp_cluster.gpu_lock import GpuProcessLock
from tools.sp_cluster.hub import ClusterHub, create_app
from tools.sp_cluster.op_arbiter import OpArbiter
from tools.sp_cluster.scheduler import (
    ExperimentDemand,
    SchedulerConfig,
    WorkerSlotState,
    compute_slot_assignments,
    is_wave_committed,
    resolve_wave_duration_s,
)
from tools.sp_cluster.worker_agent import WorkerAgent
from tools.sp_cluster.zero_relay import ZeroServerRelay, read_run_telemetry


# ---------------------------------------------------------------------------
# Mock ZeroServer (speaks exact MiniZero ZeroServer TCP protocol)
# ---------------------------------------------------------------------------

class MockZeroServer:
    def __init__(self, run_dir: Path, initial_model_iter: int = 0) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / 'model').mkdir(exist_ok=True)
        (self.run_dir / 'exp.cfg').write_text('actor_num_simulation=50\n', encoding='utf-8')
        self.write_model(initial_model_iter, b'PT_BYTES_ITER_' + str(initial_model_iter).encode())

        self.model_iter = initial_model_iter
        self.received_games: List[str] = []
        self.worker_infos: List[str] = []
        self._clients: List[socket.socket] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(('127.0.0.1', 0))
        self.port = self._srv.getsockname()[1]
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def write_model(self, model_iter: int, content: bytes) -> Path:
        p = self.run_dir / 'model' / f'weight_iter_{model_iter}.pt'
        p.write_bytes(content)
        return p

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            with self._lock:
                self._clients.append(conn)
            threading.Thread(target=self._client_loop, args=(conn,), daemon=True).start()

    def _client_loop(self, conn: socket.socket) -> None:
        buf = b''
        while not self._stop.is_set():
            try:
                chunk = conn.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            while b'\n' in buf:
                raw, buf = buf.split(b'\n', 1)
                line = raw.decode('utf-8', errors='replace').strip()
                if line.startswith('Info '):
                    with self._lock:
                        self.worker_infos.append(line)
                    model_p = self.run_dir / 'model' / f'weight_iter_{self.model_iter}.pt'
                    msgs = [
                        f'Job_SelfPlay {self.run_dir} nn_file_name={model_p}:program_auto_seed=false:program_seed=42',
                        'update_config zero_current_iteration=1',
                        f'load_model {model_p}',
                        'reset_actors',
                        'start',
                    ]
                    conn.sendall(('\n'.join(msgs) + '\n').encode('utf-8'))
                elif line.startswith('SelfPlay '):
                    with self._lock:
                        self.received_games.append(line)

    def broadcast(self, cmd: str) -> None:
        data = (cmd + '\n').encode('utf-8')
        with self._lock:
            for c in list(self._clients):
                try:
                    c.sendall(data)
                except OSError:
                    pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        with self._lock:
            for c in self._clients:
                try:
                    c.close()
                except OSError:
                    pass
            self._clients.clear()


# ---------------------------------------------------------------------------
# 1. Scheduler tests
# ---------------------------------------------------------------------------

def test_scheduler_single_exp_and_weighted_fair_share():
    slots = [
        WorkerSlotState('w1:0', 'w1', 'L4'),
        WorkerSlotState('w1:1', 'w1', 'L4'),
        WorkerSlotState('w2:0', 'w2', 'T4'),
        WorkerSlotState('w2:1', 'w2', 'T4'),
    ]
    # Single active exp gets all 4 slots
    a1 = compute_slot_assignments([ExperimentDemand('exp_a', priority=1.0, accepting_sp=True)], slots, now=100.0)
    assert list(a1.values()) == ['exp_a'] * 4

    # Two equal exps split evenly across fast+slow slots
    exps = [
        ExperimentDemand('exp_a', priority=1.0, accepting_sp=True, last_sp_time_s=60.0, last_op_time_s=20.0),
        ExperimentDemand('exp_b', priority=1.0, accepting_sp=True, last_sp_time_s=60.0, last_op_time_s=20.0),
    ]
    a2 = compute_slot_assignments(exps, slots, now=100.0)
    assert sum(1 for v in a2.values() if v == 'exp_a') == 2
    assert sum(1 for v in a2.values() if v == 'exp_b') == 2

    # Higher priority exp gets more slots
    exps_prio = [
        ExperimentDemand('exp_a', priority=3.0, accepting_sp=True, last_sp_time_s=60.0, last_op_time_s=20.0),
        ExperimentDemand('exp_b', priority=1.0, accepting_sp=True, last_sp_time_s=60.0, last_op_time_s=20.0),
    ]
    a3 = compute_slot_assignments(exps_prio, slots, now=100.0)
    assert sum(1 for v in a3.values() if v == 'exp_a') >= 3


def test_scheduler_immediate_preemption_on_op_backpressure_and_sticky_lease():
    cfg = SchedulerConfig(min_lease_s=120.0, switch_hysteresis=1.25)
    slots = [
        WorkerSlotState('w1:0', 'w1', 'L4', current_exp_id='exp_a', assigned_since=90.0),
        WorkerSlotState('w1:1', 'w1', 'L4', current_exp_id='exp_a', assigned_since=90.0),
    ]
    # Lease is only 10s old (<120s) and exp_a is still accepting SP -> stays sticky on exp_a!
    exps_both = [
        ExperimentDemand('exp_a', priority=1.0, accepting_sp=True),
        ExperimentDemand('exp_b', priority=2.0, accepting_sp=True),
    ]
    a_sticky = compute_slot_assignments(exps_both, slots, now=100.0, config=cfg)
    assert a_sticky == {'w1:0': 'exp_a', 'w1:1': 'exp_a'}

    # Now exp_a pauses SP due to OP backpressure (accepting_sp=False) -> IMMEDIATE switch to exp_b!
    exps_bp = [
        ExperimentDemand('exp_a', priority=1.0, accepting_sp=False, op_in_flight=True),
        ExperimentDemand('exp_b', priority=1.0, accepting_sp=True),
    ]
    a_preempt = compute_slot_assignments(exps_bp, slots, now=100.0, config=cfg)
    assert a_preempt == {'w1:0': 'exp_b', 'w1:1': 'exp_b'}

    # Draining slots always become None
    slots_drain = [WorkerSlotState('w1:0', 'w1', 'L4', current_exp_id='exp_b', assigned_since=95.0, draining=True)]
    assert compute_slot_assignments(exps_bp, slots_drain, now=100.0, config=cfg) == {'w1:0': None}


# ---------------------------------------------------------------------------
# 2. ZeroServerRelay & telemetry tests
# ---------------------------------------------------------------------------

def test_zero_relay_protocol_and_telemetry(tmp_path: Path):
    run_dir = tmp_path / 'run1'
    srv = MockZeroServer(run_dir, initial_model_iter=300)
    relay = ZeroServerRelay('run1', '127.0.0.1', srv.port, run_dir)
    relay.start()
    try:
        deadline = time.time() + 5.0
        while time.time() < deadline:
            snap = relay.snapshot()
            if snap['connected'] and snap['sp_running'] and snap['model_iter'] == 300:
                break
            time.sleep(0.05)
        snap = relay.snapshot()
        assert snap['connected'] is True
        assert snap['sp_running'] is True
        assert snap['model_iter'] == 300
        assert snap['model_sha256'] is not None

        # Valid game delivery
        ok, reason = relay.submit_game('SelfPlay true 10 10 1.0 (;GM[galcon]NM[weight_iter_300.pt];) #')
        assert ok and reason == 'ok'
        # Invalid & stale rejection
        ok_bad, _ = relay.submit_game('not a game')
        assert not ok_bad
        ok_stale, reason_stale = relay.submit_game(
            'SelfPlay true 10 10 1.0 (;NM[weight_iter_0.pt];) #',
            max_model_lag_steps=100,
        )
        assert not ok_stale and 'stale_model' in reason_stale

        # Wait for mock server to record game
        time.sleep(0.15)
        assert len(srv.received_games) == 1

        # Server pauses SP -> relay reflects sp_running=False immediately
        srv.broadcast('stop')
        time.sleep(0.15)
        assert relay.snapshot()['sp_running'] is False

        # Telemetry parsing
        (run_dir / 'Training.log').write_text(
            '[2026/12/06_01:39:14.432] [Optimization] Start.\n'
            '[2026/12/06_01:39:14.432] [Iteration] =====78=====\n'
            '[2026/12/06_01:39:14.432] [SelfPlay] Start 22800\n'
            '[2026/12/06_01:39:33.237] [Optimization] Finished.\n'
            '[2026/12/06_01:39:55.059] [SelfPlay Progress] 24 / 50\n'
            '[2026/12/06_01:40:31.983] [SelfPlay] Finished.\n'
            '[2026/12/06_01:40:31.983] [SelfPlay Avg. Game Lengths] 382.560000\n',
            encoding='utf-8',
        )
        (run_dir / 'elo_ladder').mkdir()
        (run_dir / 'elo_ladder' / 'state.json').write_text(
            json.dumps({'benchmark_history': [{'step': 22800, 'rating': 1425.4}]}),
            encoding='utf-8',
        )
        tel = read_run_telemetry(run_dir)
        assert tel.current_iteration == 78
        assert tel.model_step == 22800
        assert tel.last_op_time_s == pytest.approx(18.81, abs=0.05)
        assert tel.last_sp_time_s == pytest.approx(77.55, abs=0.05)
        assert tel.actor_learner_balance is not None and tel.actor_learner_balance < -0.5
        assert tel.elo_rating == 1425.4
    finally:
        relay.stop()
        srv.close()


# ---------------------------------------------------------------------------
# 3. OpArbiter tests
# ---------------------------------------------------------------------------

def test_op_arbiter_concurrency_and_priority():
    arb = OpArbiter(max_concurrent=1)
    t1 = arb.acquire('exp_low', priority=1.0, timeout_s=1.0)
    assert t1 is not None
    # Second caller cannot acquire while cap=1
    assert arb.acquire('exp_other', priority=1.0, timeout_s=0.1) is None

    order: List[str] = []

    def waiter(name: str, prio: float) -> None:
        tok = arb.acquire(name, priority=prio, timeout_s=3.0)
        assert tok is not None
        order.append(name)
        time.sleep(0.05)
        arb.release(tok)

    th_low = threading.Thread(target=waiter, args=('low', 1.0))
    th_high = threading.Thread(target=waiter, args=('high', 5.0))
    th_low.start()
    time.sleep(0.03)
    th_high.start()
    time.sleep(0.05)
    arb.release(t1)
    th_low.join(timeout=3.0)
    th_high.join(timeout=3.0)
    assert order == ['high', 'low']


# ---------------------------------------------------------------------------
# 4. Full End-to-End Integration Test (Mock ZeroServer <-> Hub <-> WorkerAgent)
# ---------------------------------------------------------------------------

_MOCK_SP_BINARY = f"""#!{sys.executable}
import os, sys, threading, time

running = False
current_model = "weight_iter_0.pt"
stop = False
lock = threading.Lock()
pid = os.getpid()

def emit_loop():
    seq = 0
    while not stop:
        with lock:
            r = running
            m = current_model
        if r:
            seq += 1
            sys.stdout.write(f"SelfPlay true 5 5 1.0 (;GM[galcon]PID[{{pid}}]NM[{{os.path.basename(m)}}]SEQ[{{seq}}];) #\\n")
            sys.stdout.flush()
        time.sleep(0.08)

threading.Thread(target=emit_loop, daemon=True).start()

for raw in sys.stdin:
    line = raw.strip()
    if line.startswith("load_model "):
        with lock:
            current_model = line.split(" ", 1)[1].strip()
    elif line == "start":
        with lock:
            running = True
    elif line == "stop":
        with lock:
            running = False
    elif line == "quit":
        stop = True
        break
"""


def test_e2e_hub_worker_hot_reload_and_experiment_switch(tmp_path: Path):
    mock_bin = tmp_path / 'mock_minizero_galcon.py'
    mock_bin.write_text(_MOCK_SP_BINARY, encoding='utf-8')
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

    srv_a = MockZeroServer(tmp_path / 'exp_a', initial_model_iter=0)
    srv_b = MockZeroServer(tmp_path / 'exp_b', initial_model_iter=0)

    # Pick a free port for Flask Hub
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        hub_port = s.getsockname()[1]

    hub = ClusterHub(
        host='127.0.0.1',
        port=hub_port,
        state_dir=tmp_path / 'state',
        start_background=False,
        scheduler_cfg=SchedulerConfig(min_lease_s=60.0),
    )
    app = create_app(hub)
    http_srv = make_server('127.0.0.1', hub_port, app, threaded=True)
    http_thread = threading.Thread(target=http_srv.serve_forever, daemon=True)
    http_thread.start()

    agent = WorkerAgent(
        hub_url=f'http://127.0.0.1:{hub_port}',
        worker_id='test_worker_1',
        sp_executable=str(mock_bin),
        num_slots=1,
        gpu='cpu',
        sp_batch=8,
        sp_threads=1,
        cache_dir=str(tmp_path / 'worker_cache'),
        heartbeat_interval_s=0.25,
    )
    agent_thread = threading.Thread(target=agent.run, daemon=True)

    try:
        # Attach exp_a
        hub.experiments.attach_external(exp_id='exp_a', run_dir=str(srv_a.run_dir), port=srv_a.port, priority=1.0)
        agent_thread.start()

        # 1. Wait for games from weight_iter_0.pt to land in MockZeroServer A
        deadline = time.time() + 10.0
        while time.time() < deadline and not any('weight_iter_0.pt' in g for g in srv_a.received_games):
            time.sleep(0.1)
        assert any('weight_iter_0.pt' in g for g in srv_a.received_games), f'Got: {srv_a.received_games}'
        pid_before = srv_a.received_games[0].split('PID[')[1].split(']')[0]

        # 2. Hot-reload model weight_iter_300.pt WITHOUT restarting the mock subprocess!
        p300 = srv_a.write_model(300, b'NEW_WEIGHTS_300')
        srv_a.broadcast(f'load_model {p300}')
        deadline = time.time() + 10.0
        while time.time() < deadline and not any('weight_iter_300.pt' in g for g in srv_a.received_games):
            time.sleep(0.1)
        games_300 = [g for g in srv_a.received_games if 'weight_iter_300.pt' in g]
        assert games_300, 'Expected hot-reloaded games using weight_iter_300.pt'
        pid_after = games_300[0].split('PID[')[1].split(']')[0]
        assert pid_before == pid_after, 'Subprocess should hot-reload load_model in-place without restarting'

        # 2b. Brief single-experiment OP pause (stop -> start) preserves warm subprocess PID!
        srv_a.broadcast('stop')
        time.sleep(0.4)
        srv_a.broadcast('start')
        count_before_resume = len(srv_a.received_games)
        deadline = time.time() + 6.0
        while time.time() < deadline and len(srv_a.received_games) <= count_before_resume:
            time.sleep(0.1)
        assert len(srv_a.received_games) > count_before_resume
        pid_after_pause = srv_a.received_games[-1].split('PID[')[1].split(']')[0]
        assert pid_after_pause == pid_before, 'Brief single-exp OP pause must keep subprocess warm without restart'

        # 3. Attach exp_b and pause exp_a -> slot switches immediately to exp_b!
        hub.experiments.attach_external(exp_id='exp_b', run_dir=str(srv_b.run_dir), port=srv_b.port, priority=1.0)
        hub.experiments.pause_experiment('exp_a')
        deadline = time.time() + 10.0
        while time.time() < deadline and len(srv_b.received_games) == 0:
            time.sleep(0.1)
        assert len(srv_b.received_games) > 0, 'Worker slot should immediately switch to exp_b when exp_a is paused'

        # 4. Verify Dashboard HTML, /api/state (including local_cpu), /api/history, and /api/sys_history
        hub.sample_sp_rate_history(force=True)
        client = app.test_client()
        assert client.get('/').status_code == 200
        st = client.get('/api/state').get_json()
        assert st['totals']['workers'] == 1
        assert st['totals']['cumulative_games'] >= 2
        assert st['local_cpu']['cores'] >= 1
        assert len(st['experiments']) == 2
        hist = client.get('/api/history?window_s=3600').get_json()
        assert hist['ok'] is True and len(hist['points']) >= 1
        sys_hist = client.get('/api/sys_history?window_s=3600').get_json()
        assert sys_hist['ok'] is True and len(sys_hist['points']) >= 1
    finally:
        agent.stop()
        agent_thread.join(timeout=5.0)
        http_srv.shutdown()
        hub.stop()
        srv_a.close()
        srv_b.close()


# ---------------------------------------------------------------------------
# 5. ColabFleetManager guardrails, fallback, recycling, and idle shutdown
# ---------------------------------------------------------------------------

class FakeColabCLI(ColabCLIClient):
    def __init__(self, *, fail_l4: bool = False, fail_all: bool = False) -> None:
        super().__init__(colab_bin='fake_colab')
        self.fail_l4 = fail_l4
        self.fail_all = fail_all
        self.created: List[tuple] = []
        self.stopped: List[str] = []
        self.uploads: List[str] = []

    def new_session(self, session: str, gpu: str, high_mem: bool = False) -> str:
        # Preserve real guardrail check!
        if gpu.upper() in ('A100', 'H100', 'G4', 'V100'):
            return super().new_session(session, gpu, high_mem)
        if self.fail_all:
            raise RuntimeError('HTTP 429 quota exceeded: max concurrent runtimes reached')
        if self.fail_l4 and gpu.upper() == 'L4':
            raise RuntimeError('HTTP 503 L4 temporarily unavailable')
        self.created.append((session, gpu.upper(), high_mem))
        return 'ok'

    def stop_session(self, session: str) -> str:
        self.stopped.append(session)
        return 'stopped'

    def usage(self) -> Dict[str, Any]:
        return parse_colab_usage('Current balance: 2400.0 compute units\nUsage rate: 2.73/hr\nActive assignments: 1\n')

    def upload(self, session: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
        self.uploads.append(remote_path)

    def exec_python(self, session: str, code: str, *, timeout_s: float = 600.0) -> Dict[str, Any]:
        if 'torch_version' in code:
            return {'torch_version': '2.14.0+cu130', 'cuda_version': '13.0', 'gpu': 'Tesla T4', 'cpus': 8}
        return {'ok': True, 'ld_path': '/usr/lib', 'pid': 1234}


def test_colab_fleet_guardrail_fallback_recycle_and_idle_shutdown(tmp_path: Path):
    # 1. Hard GPU guardrail blocks A100/H100/G4
    cli = FakeColabCLI(fail_l4=True)
    with pytest.raises(ValueError, match='guardrail'):
        cli.new_session('bad', gpu='A100')

    # Pre-seed binary cache so bootstrap takes the fast prebuilt path
    bin_cache = tmp_path / 'bin_cache'
    bin_cache.mkdir()
    mz_dir = tmp_path / 'MiniZero'
    gb_dir = tmp_path / 'galcon'
    mz_dir.mkdir()
    gb_dir.mkdir()
    from tools.sp_cluster.colab_fleet import compute_source_fingerprint
    fp = compute_source_fingerprint(mz_dir, gb_dir)
    cached_bin = bin_cache / f'minizero_galcon_{fp}_torch_2.14.0_cu130.tar.gz'
    cached_bin.write_bytes(b'X' * 200_000)

    now = [1000.0]
    demand = [True]

    def fake_tunnel(vm: ManagedColabVM) -> None:
        vm.tunnel_connected = True

    fleet = ColabFleetManager(
        local_hub_port=8788,
        has_sp_demand_fn=lambda: demand[0],
        cli=cli,
        minizero_dir=str(mz_dir),
        galcon_dir=str(gb_dir),
        bin_cache_dir=bin_cache,
        max_vms=4,
        target_vms=1,
        auto_scale=False,
        allow_t4_fallback=True,
        max_vm_hours=22.0,
        idle_shutdown_s=300.0,
        clock=lambda: now[0],
        tunnel_launcher=fake_tunnel,
    )

    # 2. L4 fails with 503 -> cleanly falls back to T4 --high-mem using prebuilt binary cache!
    fleet._provision_one_vm()
    snap = fleet.snapshot()
    assert len(snap['vms']) == 1
    assert snap['vms'][0]['tier_gpu'] == 'T4'
    assert snap['vms'][0]['high_mem'] is True
    assert snap['vms'][0]['bootstrap_mode'] == 'prebuilt'
    assert snap['vms'][0]['state'] == 'ready'

    # 3. Brief 30s dip in demand does NOT kill VM (< 300s idle_shutdown_s)
    demand[0] = False
    now[0] += 30.0
    fleet.tick_once()
    assert len(fleet.snapshot()['vms']) == 1

    # 4. Demand returns, then VM exceeds 22h -> rolling recycle stops it cleanly
    demand[0] = True
    now[0] += 22.1 * 3600.0
    fleet.tick_once()
    assert any(s.startswith('mz-sp-1-') for s in cli.stopped)

    # Wait briefly if replacement thread spawned, then verify idle auto-shutdown after >300s
    time.sleep(0.2)
    demand[0] = False
    now[0] += 350.0
    fleet.tick_once()
    assert len(fleet.snapshot()['vms']) == 0


def test_colab_fleet_quota_backoff(tmp_path: Path):
    cli = FakeColabCLI(fail_all=True)
    now = [5000.0]
    fleet = ColabFleetManager(
        local_hub_port=8788,
        has_sp_demand_fn=lambda: True,
        cli=cli,
        bin_cache_dir=tmp_path / 'cache',
        max_vms=4,
        auto_scale=True,
        quota_backoff_s=600.0,
        clock=lambda: now[0],
    )
    fleet._provision_one_vm()
    snap = fleet.snapshot()
    assert len(snap['vms']) == 0
    # Fast recovery (180s) when 0 VMs are running
    assert snap['next_provision_in_s'] == pytest.approx(180.0, abs=1.0)


def test_local_cpu_worker_autoscale_up_and_smart_down(tmp_path: Path):
    hub = ClusterHub(
        host='127.0.0.1',
        port=18999,
        state_dir=tmp_path / 'state',
        start_background=False,
    )
    spawned_ids: List[str] = []

    def fake_spawn(*, gpu='cpu', num_slots=1, sp_batch=16, sp_threads=4):
        wid = f'local_cpu_fake_{len(spawned_ids) + 1}'
        spawned_ids.append(wid)
        hub.register_worker({
            'worker_id': wid,
            'hostname': 'local',
            'accelerator': 'CPU',
            'gpu_name': 'CPU',
            'cpu_count': 32,
            'num_slots': num_slots,
        })
        return {'ok': True, 'worker_id': wid, 'pid': 9999}

    hub.spawn_local_worker = fake_spawn  # type: ignore
    hub._has_any_sp_demand = lambda: True  # type: ignore

    # Fake two experiments with different priorities (high=5.0 vs low=1.0)
    hub.experiments.get_demands = lambda: [  # type: ignore
        ExperimentDemand('exp_high', priority=5.0, accepting_sp=True, last_sp_time_s=80.0, last_op_time_s=15.0),
        ExperimentDemand('exp_low', priority=1.0, accepting_sp=True, last_sp_time_s=20.0, last_op_time_s=20.0),
    ]

    try:
        # 1. Scale up 0 -> 3 spawns 3 workers
        snap = hub.configure_local_cpu(target_workers=3, sp_threads=4)
        assert snap['target_workers'] == 3
        assert snap['active_workers'] == 3
        assert len(spawned_ids) == 3

        # Assign leases: w1 -> idle, w2 -> exp_low, w3 -> exp_high
        hub._workers['local_cpu_fake_1'].slot_leases = {0: (None, 0.0)}
        hub._workers['local_cpu_fake_2'].slot_leases = {0: ('exp_low', 100.0)}
        hub._workers['local_cpu_fake_3'].slot_leases = {0: ('exp_high', 100.0)}

        # 2. Scale down 3 -> 1 should evict idle (w1) and low-priority (w2), keeping high-priority (w3)!
        snap2 = hub.configure_local_cpu(target_workers=1)
        assert snap2['active_workers'] == 1
        assert snap2['worker_ids'] == ['local_cpu_fake_3']
        assert hub._workers['local_cpu_fake_1'].shutdown_requested is True
        assert hub._workers['local_cpu_fake_2'].shutdown_requested is True
        assert hub._workers['local_cpu_fake_3'].shutdown_requested is False

        # 3. Manually stopping w3 decrements target_workers 1 -> 0 so it isn't respawned
        hub.stop_worker('local_cpu_fake_3')
        snap3 = hub.local_cpu_pool_snapshot()
        assert snap3['target_workers'] == 0
        assert snap3['active_workers'] == 0
    finally:
        hub.stop()


def test_colab_bridge_reap_requires_100_errors_and_30m_silence():
    assert BRIDGE_MAX_CONSECUTIVE_ERRORS == 100
    assert BRIDGE_MAX_SILENT_SECONDS == 1800.0

    # 100+ errors within < 30 minutes must NOT reap
    assert _should_reap_bridge_vm(100, 1799.0) is False
    assert _should_reap_bridge_vm(250, 600.0) is False

    # >= 30 minutes silent but < 100 consecutive errors must NOT reap
    assert _should_reap_bridge_vm(99, 1800.0) is False
    assert _should_reap_bridge_vm(10, 3600.0) is False

    # Both >= 100 consecutive errors AND >= 30 minutes silent triggers reap
    assert _should_reap_bridge_vm(100, 1800.0) is True
    assert _should_reap_bridge_vm(150, 2400.0) is True


def test_colab_tier_slot_defaults_lowered_batches():
    assert TIER_SLOT_DEFAULTS['L4'] == (5, 48, 4)
    assert TIER_SLOT_DEFAULTS['T4'] == (4, 64, 3)


def test_scheduler_wave_30pct_commit_protection_estimated_and_measured():
    cfg = SchedulerConfig(
        min_lease_s=60.0,
        switch_hysteresis=1.25,
        default_wave_duration_s=600.0,
        wave_commit_fraction=0.30,
        max_wave_protect_s=5400.0,
    )
    exps = [
        ExperimentDemand('exp_a', priority=1.0, accepting_sp=True, last_sp_time_s=1000.0, sp_target=50),
        ExperimentDemand('exp_b', priority=4.0, accepting_sp=True, last_sp_time_s=100.0, sp_target=50),
    ]

    # 1. Explicit estimated_wave_s=1000s: at 25% (250s <= 300s) and past min_lease_s, CAN cut off -> switches to exp_b
    slot_early = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=250.0, estimated_wave_s=1000.0,
    )
    assert is_wave_committed(slot_early, exps[0], lease_age=250.0, config=cfg) is False
    assert compute_slot_assignments(exps, [slot_early], now=250.0, config=cfg) == {'w1:0': 'exp_b'}

    # 2. At 35% (350s > 300s): NEVER cut off -> stays locked on exp_a despite 4x higher priority challenge
    slot_committed = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=350.0, estimated_wave_s=1000.0,
    )
    assert is_wave_committed(slot_committed, exps[0], lease_age=350.0, config=cfg) is True
    assert compute_slot_assignments(exps, [slot_committed], now=350.0, config=cfg) == {'w1:0': 'exp_a'}

    # 3. Wave running past its initial estimate (1200s > 1000s, < 5400s): STILL protected until wave finishes!
    slot_overrun = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=1200.0, estimated_wave_s=1000.0,
    )
    assert compute_slot_assignments(exps, [slot_overrun], now=1200.0, config=cfg) == {'w1:0': 'exp_a'}

    # 4. Past wave 1: measured_wave_s overrides estimated_wave_s; right after wave completes (elapsed=10s <= 30%),
    #    slot is cleanly switchable to exp_b!
    slot_between_waves = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=10.0, measured_wave_s=2000.0, estimated_wave_s=1000.0,
    )
    assert resolve_wave_duration_s(slot_between_waves, exps[0], cfg) == pytest.approx(2000.0)
    assert is_wave_committed(slot_between_waves, exps[0], lease_age=2010.0, config=cfg) is False
    assert compute_slot_assignments(exps, [slot_between_waves], now=2010.0, config=cfg) == {'w1:0': 'exp_b'}

    # 5. Once wave 2 passes 30% of measured_wave_s (650s > 600s), it locks in again!
    slot_wave2_committed = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=650.0, measured_wave_s=2000.0, estimated_wave_s=1000.0,
    )
    assert compute_slot_assignments(exps, [slot_wave2_committed], now=2650.0, config=cfg) == {'w1:0': 'exp_a'}

    # 6. Fallback estimate from incumbent.last_sp_time_s scaled by sp_batch / sp_target (1000 * 48/50 = 960s)
    slot_from_sp_time = WorkerSlotState(
        'w1:0', 'w1', 'L4',
        current_exp_id='exp_a', assigned_since=0.0,
        wave_elapsed_s=300.0, sp_batch=48,
    )
    assert resolve_wave_duration_s(slot_from_sp_time, exps[0], cfg) == pytest.approx(960.0)
    assert is_wave_committed(slot_from_sp_time, exps[0], lease_age=300.0, config=cfg) is True

    # 7. If incumbent pauses (accepting_sp=False), even a committed wave is immediately freed
    exps_paused = [
        ExperimentDemand('exp_a', priority=1.0, accepting_sp=False),
        ExperimentDemand('exp_b', priority=1.0, accepting_sp=True),
    ]
    assert compute_slot_assignments(exps_paused, [slot_committed], now=350.0, config=cfg) == {'w1:0': 'exp_b'}


def test_gpu_process_lock_cross_process_mutual_exclusion(tmp_path: Path, monkeypatch):
    lock_file = tmp_path / 'gpu0.lock'
    monkeypatch.setenv('MINIZERO_GPU_LOCK', '1')
    monkeypatch.setenv('MINIZERO_GPU_LOCK_PATH', str(lock_file))
    GpuProcessLock._registry.clear()

    # Re-entrant acquisition in the same process must not deadlock
    with GpuProcessLock.hold(gpu_index=0, sync_cuda=False, force=True) as outer:
        assert outer is True
        with GpuProcessLock.hold(gpu_index=0, sync_cuda=False, force=True) as inner:
            assert inner is True

    # Cross-process exclusion: child holds lock for 0.35s, parent must wait until child releases
    ready_file = tmp_path / 'child_ready'
    child_code = (
        'import os, time\n'
        'from pathlib import Path\n'
        'from tools.sp_cluster.gpu_lock import GpuProcessLock\n'
        'with GpuProcessLock.hold(gpu_index=0, sync_cuda=False, force=True):\n'
        f'    Path({str(ready_file)!r}).write_text(str(time.monotonic()))\n'
        '    time.sleep(0.35)\n'
        '    release_t = time.monotonic()\n'
        f'    Path({str(tmp_path / "child_release")!r}).write_text(str(release_t))\n'
    )
    env = os.environ.copy()
    env['MINIZERO_GPU_LOCK'] = '1'
    env['MINIZERO_GPU_LOCK_PATH'] = str(lock_file)
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    proc = subprocess.Popen([sys.executable, '-c', child_code], env=env)
    try:
        deadline = time.monotonic() + 5.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert ready_file.is_file(), 'Child failed to acquire lock'
        t_wait_start = time.monotonic()
        with GpuProcessLock.hold(gpu_index=0, sync_cuda=False, force=True):
            t_parent_acquired = time.monotonic()
        proc.wait(timeout=5.0)
        assert proc.returncode == 0
        child_release_t = float((tmp_path / 'child_release').read_text())
        assert t_parent_acquired - t_wait_start >= 0.25
        assert t_parent_acquired >= child_release_t - 0.02
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_pause_local_sp_during_op_toggle(tmp_path: Path):
    srv = MockZeroServer(tmp_path / 'exp_op', initial_model_iter=0)
    hub = ClusterHub(
        host='127.0.0.1',
        port=18998,
        state_dir=tmp_path / 'state',
        pause_local_sp_during_op=False,
        start_background=False,
    )
    app = create_app(hub)
    client = app.test_client()
    try:
        hub.experiments.attach_external(exp_id='exp_op', run_dir=str(srv.run_dir), port=srv.port, priority=1.0)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            r = hub.experiments.get_relay('exp_op')
            if r and r.snapshot().get('connected') and r.snapshot().get('model_iter') == 0:
                break
            time.sleep(0.05)

        hub.register_worker({
            'worker_id': 'local_gpu_test',
            'hostname': 'local',
            'accelerator': 'RTX5080',
            'gpu_name': 'NVIDIA GeForce RTX 5080',
            'cpu_count': 24,
            'num_slots': 1,
        })
        tok = hub.op_arbiter.acquire('exp_op', priority=1.0, timeout_s=1.0)
        assert tok is not None

        # Default False: local GPU SP stays UNPAUSED during active OP (GPU flock handles mutual exclusion)
        hb_off = hub.handle_heartbeat('local_gpu_test', {'slots': []})
        assert hb_off['assignments']['0']['paused'] is False

        # Live toggle True via /api/op_gate/config: local GPU SP pauses during active OP
        res = client.post('/api/op_gate/config', json={'pause_local_sp_during_op': True}).get_json()
        assert res['ok'] is True
        assert res['op_arbiter']['pause_local_sp_during_op'] is True
        hb_on = hub.handle_heartbeat('local_gpu_test', {'slots': []})
        assert hb_on['assignments']['0']['paused'] is True

        # Toggle back to False
        res2 = client.post('/api/op_gate/config', json={'pause_local_sp_during_op': False}).get_json()
        assert res2['op_arbiter']['pause_local_sp_during_op'] is False
        hb_off2 = hub.handle_heartbeat('local_gpu_test', {'slots': []})
        assert hb_off2['assignments']['0']['paused'] is False
        hub.op_arbiter.release(tok)
    finally:
        hub.stop()
        srv.close()


def test_hub_hot_reattach_preserves_workers_experiments_and_slot_leases(tmp_path: Path):
    srv_a = MockZeroServer(tmp_path / 'exp_a', initial_model_iter=300)
    srv_b = MockZeroServer(tmp_path / 'exp_b', initial_model_iter=600)
    state_dir = tmp_path / 'state'

    # Hub 1: register managed experiments backed by srv_a/srv_b, plus a fake surviving local worker
    hub1 = ClusterHub(
        host='127.0.0.1',
        port=18997,
        state_dir=state_dir,
        start_background=False,
    )
    fake_proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    try:
        hub1.store.upsert_experiment({
            'exp_id': 'exp_a',
            'run_dir': str(srv_a.run_dir),
            'cfg_path': str(srv_a.run_dir / 'exp.cfg'),
            'repo_dir': str(tmp_path),
            'port': srv_a.port,
            'end_iter': 1500,
            'priority': 1.0,
            'mode': 'managed',
            'status': 'running',
            'enable_elo': False,
            'elo_min_step_gap': 6000,
            'local_sp_slots': 0,
            'extra_conf': '',
        })
        hub1.store.upsert_experiment({
            'exp_id': 'exp_b',
            'run_dir': str(srv_b.run_dir),
            'cfg_path': str(srv_b.run_dir / 'exp.cfg'),
            'repo_dir': str(tmp_path),
            'port': srv_b.port,
            'end_iter': 1500,
            'priority': 3.0,
            'mode': 'managed',
            'status': 'running',
            'enable_elo': False,
            'elo_min_step_gap': 6000,
            'local_sp_slots': 0,
            'extra_conf': '',
        })
        # Also a managed experiment whose port is NOT listening (cold boot -> should become paused)
        hub1.store.upsert_experiment({
            'exp_id': 'exp_dead',
            'run_dir': str(tmp_path / 'exp_dead'),
            'cfg_path': '',
            'repo_dir': str(tmp_path),
            'port': 59997,
            'end_iter': 500,
            'priority': 1.0,
            'mode': 'managed',
            'status': 'running',
            'enable_elo': False,
            'elo_min_step_gap': 6000,
            'local_sp_slots': 0,
            'extra_conf': '',
        })
        hub1._local_worker_procs['local_0_1'] = fake_proc

        # Default stop() detaches cleanly: fake local worker process MUST stay alive!
        hub1.stop(stop_workers=False)
        assert fake_proc.poll() is None

        # Hub 2 starts up on the same SQLite state_dir:
        # exp_a and exp_b have live ports -> hot-reattach as running; exp_dead -> paused!
        hub2 = ClusterHub(
            host='127.0.0.1',
            port=18997,
            state_dir=state_dir,
            start_background=False,
        )
        try:
            assert hub2.store.get_experiment('exp_a')['status'] == 'running'
            assert hub2.store.get_experiment('exp_b')['status'] == 'running'
            assert hub2.store.get_experiment('exp_dead')['status'] == 'paused'

            hub2.experiments.wait_relays_ready(timeout_s=5.0)
            assert hub2.experiments.get_relay('exp_a').snapshot()['connected'] is True
            assert hub2.experiments.get_relay('exp_b').snapshot()['connected'] is True

            # Surviving worker re-registers and sends its first heartbeat with live slots:
            # Slot 0 is mid-wave on lower-priority exp_a; Slot 1 is on exp_b.
            # Hub MUST preserve slot 0 on exp_a (no reshuffling / killing mid-wave!).
            hub2.register_worker({
                'worker_id': 'local_0_1',
                'hostname': 'local',
                'accelerator': 'RTX5080',
                'gpu_name': 'NVIDIA GeForce RTX 5080',
                'cpu_count': 24,
                'num_slots': 2,
                'sp_batch': 192,
                'sp_threads': 10,
            })
            hb = hub2.handle_heartbeat('local_0_1', {
                'slots': [
                    {'slot_idx': 0, 'exp_id': 'exp_a', 'model_iter': 300, 'alive': True, 'running': True, 'wave_elapsed_s': 200.0},
                    {'slot_idx': 1, 'exp_id': 'exp_b', 'model_iter': 600, 'alive': True, 'running': True, 'wave_elapsed_s': 150.0},
                ],
            })
            assert hb['ok'] is True
            assert hb['assignments']['0']['exp_id'] == 'exp_a'
            assert hb['assignments']['0']['model_iter'] == 300
            assert hb['assignments']['1']['exp_id'] == 'exp_b'
            assert hb['assignments']['1']['model_iter'] == 600
        finally:
            hub2.stop(stop_workers=False)
    finally:
        if fake_proc.poll() is None:
            fake_proc.terminate()
            fake_proc.wait(timeout=5.0)
        srv_a.close()
        srv_b.close()


def test_colab_hot_reattach_skips_agent_kill_and_pkill(tmp_path: Path):
    import hashlib
    from tools.sp_cluster import colab_fleet as cf

    agent_sha = hashlib.sha256((Path(cf.__file__).resolve().parent / 'worker_agent.py').read_bytes()).hexdigest()
    good_probe = {
        'torch_version': '2.10.0',
        'gpu': 'NVIDIA L4',
        'has_binary': True,
        'binary_fp': 'deadbeef1234',
        'ld_path': '/usr/local/cuda/lib64',
        'agent_alive': True,
        'agent_pid': 4242,
        'agent_sha256': agent_sha,
        'agent_register': {
            'worker_id': 'colab_mz-sp-1',
            'num_slots': 5,
            'sp_batch': 48,
            'sp_threads': 4,
        },
        'existing_cfgs': ['exp_a'],
        'existing_models': [['exp_a', 300]],
    }
    assert _can_hot_reattach_colab_agent(
        good_probe,
        expected_worker_id='colab_mz-sp-1',
        local_agent_sha256=agent_sha,
        num_slots=5,
        sp_batch=48,
        sp_threads=4,
    ) is True
    # Any mismatch forces clean relaunch
    assert _can_hot_reattach_colab_agent(
        {**good_probe, 'agent_alive': False},
        expected_worker_id='colab_mz-sp-1',
        local_agent_sha256=agent_sha,
        num_slots=5,
        sp_batch=48,
        sp_threads=4,
    ) is False
    assert _can_hot_reattach_colab_agent(
        {**good_probe, 'agent_sha256': '0000'},
        expected_worker_id='colab_mz-sp-1',
        local_agent_sha256=agent_sha,
        num_slots=5,
        sp_batch=48,
        sp_threads=4,
    ) is False
    assert _can_hot_reattach_colab_agent(
        {**good_probe, 'agent_register': {**good_probe['agent_register'], 'sp_batch': 64}},
        expected_worker_id='colab_mz-sp-1',
        local_agent_sha256=agent_sha,
        num_slots=5,
        sp_batch=48,
        sp_threads=4,
    ) is False

    # End-to-end _bootstrap_vm check with fake ColabCLIClient: zero upload, zero pkill!
    exec_calls: List[str] = []
    upload_calls: List[tuple] = []
    bridge_started: List[str] = []

    class FakeCLI:
        def exec_python(self, session: str, code: str, *, timeout_s: float = 600.0) -> Dict[str, Any]:
            exec_calls.append(code)
            return dict(good_probe, binary_fp=compute_source_fingerprint(Path(tmp_path), Path(tmp_path)))

        def upload(self, session: str, local_path: Path, remote_path: str, retries: int = 3) -> None:
            upload_calls.append((session, str(local_path), remote_path))

    fleet = ColabFleetManager(
        local_hub_port=18996,
        has_sp_demand_fn=lambda: True,
        minizero_dir=str(tmp_path),
        galcon_dir=str(tmp_path),
        cli=FakeCLI(),  # type: ignore
        tunnel_launcher=lambda vm: bridge_started.append(vm.session_name),
    )
    vm = ManagedColabVM(
        session_name='mz-sp-1',
        worker_id='colab_mz-sp-1',
        tier_gpu='L4',
        high_mem=False,
        remote_hub_port=18996,
        created_at=time.time(),
    )
    fleet._bootstrap_vm(vm)
    assert vm.state == 'ready'
    assert vm.bootstrap_mode == 'reattached'
    assert upload_calls == []
    assert len(exec_calls) == 1  # Only the probe! No kill/pkill/launch exec!
    assert all('pkill' not in c for c in exec_calls)
    assert bridge_started == ['mz-sp-1']


def test_store_elo_estimate_elo_roundtrip_and_legacy_migration(tmp_path: Path):
    import sqlite3
    from tools.sp_cluster.store import ClusterStore

    # Create a legacy DB without elo_estimate_elo column
    db_path = tmp_path / 'legacy.db'
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE experiments (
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
            elo_min_step_gap INTEGER NOT NULL DEFAULT 6000,
            local_sp_slots INTEGER NOT NULL DEFAULT 0,
            extra_conf TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        INSERT INTO experiments VALUES (
            'legacy_exp', '/tmp/r', '/tmp/c.cfg', '/tmp/repo', 9901, 500, 1.0,
            'managed', 'paused', 1, 6000, 0, '', 1.0, 1.0
        );
        """
    )
    conn.commit()
    conn.close()

    store = ClusterStore(db_path)
    try:
        legacy = store.get_experiment('legacy_exp')
        assert legacy is not None
        assert legacy['elo_estimate_elo'] is None

        store.upsert_experiment({
            'exp_id': 'boot_exp',
            'run_dir': '/tmp/boot',
            'cfg_path': '/tmp/boot.cfg',
            'repo_dir': '/tmp/repo',
            'port': 9902,
            'elo_estimate_elo': 2250.0,
        })
        loaded = store.get_experiment('boot_exp')
        assert loaded is not None
        assert loaded['elo_estimate_elo'] == 2250.0

        assert store.update_experiment_fields('boot_exp', elo_estimate_elo=2100.5) is True
        assert store.get_experiment('boot_exp')['elo_estimate_elo'] == 2100.5
    finally:
        store.close()


def test_game_uploader_drops_404_and_isolates_transient_backoff():
    """HTTP 404 (paused/removed exp) must be dropped immediately without infinite retries
    or sleeping, while transient 503 errors back off per-exp without blocking healthy exps."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from tools.sp_cluster.worker_agent import GameUploader

    hits: Dict[str, int] = {'dead_exp': 0, 'flaky_exp': 0, 'good_exp': 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get('Content-Length', '0'))
            if length > 0:
                self.rfile.read(length)
            if '/dead_exp/' in self.path:
                with lock:
                    hits['dead_exp'] += 1
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b'{"ok": false, "error": "unknown experiment"}')
            elif '/flaky_exp/' in self.path:
                with lock:
                    hits['flaky_exp'] += 1
                    n = hits['flaky_exp']
                if n == 1:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b'{"ok": false}')
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b'{"ok": true}')
            else:
                with lock:
                    hits['good_exp'] += 1
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')

    srv = HTTPServer(('127.0.0.1', 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    uploader = GameUploader(f'http://127.0.0.1:{port}', 'w_test', max_batch=4, flush_interval_s=0.05)
    uploader.start()
    try:
        # Enqueue dead (404), flaky (503 -> 200), and healthy (200) games
        uploader.enqueue('dead_exp', 0, 'SelfPlay true 1 1 1.0 (;GM[galcon];) #')
        uploader.enqueue('dead_exp', 0, 'SelfPlay true 1 1 1.0 (;GM[galcon];) #')
        uploader.enqueue('flaky_exp', 0, 'SelfPlay true 1 1 1.0 (;GM[galcon];) #')
        uploader.enqueue('good_exp', 0, 'SelfPlay true 1 1 1.0 (;GM[galcon];) #')

        # Healthy game must flush quickly without being stalled by dead_exp or flaky_exp
        t0 = time.monotonic()
        while time.monotonic() - t0 < 2.0:
            with lock:
                if hits['good_exp'] >= 1 and hits['dead_exp'] >= 1 and hits['flaky_exp'] >= 2:
                    break
            time.sleep(0.03)

        # Wait briefly to confirm dead_exp is NOT retried again
        time.sleep(0.25)
        with lock:
            assert hits['dead_exp'] == 1, f"404 dead_exp was retried: {hits['dead_exp']}"
            assert hits['good_exp'] == 1
            assert hits['flaky_exp'] == 2
        assert uploader.games_uploaded == 2
        assert uploader.games_dropped == 2
        assert uploader.upload_errors == 1
    finally:
        uploader.stop()
        srv.shutdown()
        srv.server_close()


def test_auto_lr_cooldown_rolling_patience_buffer_turnovers_and_anchor_guard(tmp_path):
    """Verify 8-eval rolling-3 Elo plateau rule, single-spike immunity, steady creep non-trigger,
    anchor-shift reset, buffer-aware Stage 1 min-iters (max(600, 2*rb)), and full 3e-4 -> 1e-4 -> 3e-5 progression."""
    from tools.sp_cluster.lr_cooldown import (
        evaluate_auto_lr_cooldown,
        read_cfg_effective_replay_buffer,
    )

    def mk_eval(step, elo, anchor_elo=2349.0):
        return {
            'step': step,
            'elo': elo,
            'opponents': [{'rung_id': 'gz_0.7.4_mcts50', 'elo': anchor_elo}],
        }

    # 0. Verify cfg effective replay buffer helper mirrors C++ getEffectiveReplayBuffer
    cfg_4l = tmp_path / 'test_4l.cfg'
    cfg_4l.write_text(
        'zero_replay_buffer=40\nzero_replay_buffer_max=600\n'
        'zero_replay_buffer_growth_rate=0.20\nzero_replay_buffer_offset=20.0\n',
        encoding='utf-8',
    )
    assert read_cfg_effective_replay_buffer(cfg_4l, 100) == 40
    assert read_cfg_effective_replay_buffer(cfg_4l, 1500) == 320
    assert read_cfg_effective_replay_buffer(cfg_4l, 3000) == 600

    # 1. Steady +10 Elo creep across 12 evals (+110 total) must NOT falsely trigger a drop
    hist = [mk_eval(100000 + i * 3000, 2200.0 + i * 10.0) for i in range(12)]
    st, rec_lr, reason = evaluate_auto_lr_cooldown({}, history=hist, current_iter=1200, current_lr=3e-4)
    assert rec_lr is None
    assert st['stage_idx'] == 0
    assert st['stale_evals'] < 8

    # 1b. Single noisy +60 Elo outlier spike must NOT lock stage_best_elo 60 Elo too high!
    # Rolling-3 averages [2250, 2250, 2250]=2250, then [2250, 2250, 2310]=2270 (+20 -> new best 2270, NOT 2310),
    # so subsequent real climb to 2290+ resets stale_evals cleanly.
    hist_spike = [
        mk_eval(100000, 2250.0),
        mk_eval(103000, 2250.0),
        mk_eval(106000, 2250.0),
        mk_eval(109000, 2310.0),  # single noisy +60 spike
        mk_eval(112000, 2250.0),
        mk_eval(115000, 2295.0),
        mk_eval(118000, 2300.0),
        mk_eval(121000, 2300.0),  # rolling-3 = 2298.3 >= 2270 + 20 -> resets stale_evals!
    ]
    st_sp, rec_sp, _ = evaluate_auto_lr_cooldown({}, history=hist_spike, current_iter=1500, current_lr=3e-4)
    assert rec_sp is None
    assert st_sp['stale_evals'] == 0
    assert st_sp['stage_best_elo'] == pytest.approx(2298.33, abs=0.05)

    # 2. Rolling-3 warmup takes 3 evals to set initial best, then 7 stale evals must NOT trigger;
    # the 8th stale rolling-3 eval drops 3e-4 -> 1e-4 once iter >= 1000.
    hist7 = [mk_eval(100000 + i * 3000, 2250.0) for i in range(3)] + [
        mk_eval(109000 + i * 3000, 2255.0) for i in range(7)
    ]
    st, rec_lr, _ = evaluate_auto_lr_cooldown({}, history=hist7, current_iter=1200, current_lr=3e-4)
    assert rec_lr is None
    assert st['stale_evals'] == 7
    assert st['patience_evals'] == 8
    assert st['rolling_window'] == 3

    # Min-iter guard: even with 8 stale evals, iter < 1000 must hold at 3e-4
    hist8 = hist7 + [mk_eval(130000, 2248.0)]
    st_early, rec_lr_early, _ = evaluate_auto_lr_cooldown({}, history=hist8, current_iter=800, current_lr=3e-4)
    assert rec_lr_early is None
    assert st_early['stale_evals'] == 8

    # Once iter >= 1000 with 8 stale rolling-3 evals -> drops 3e-4 -> 1e-4
    st1, rec_lr1, reason1 = evaluate_auto_lr_cooldown(st, history=hist8, current_iter=1200, current_lr=3e-4)
    assert rec_lr1 == pytest.approx(1e-4)
    assert st1['stage_idx'] == 1
    assert st1['stale_evals'] == 0
    assert st1['stage_recent_elos'] == []
    assert '8 consecutive stale rolling-3 evals' in (reason1 or '')

    # 3. Anchor recalibration mid-stage resets stale_evals & rolling window (must NOT trigger false drop!)
    hist_shift = hist8 + [
        mk_eval(133000, 2320.0, anchor_elo=2349.0),
        mk_eval(136000, 2310.0, anchor_elo=2349.0),
        mk_eval(139000, 2315.0, anchor_elo=2349.0),
        mk_eval(142000, 2312.0, anchor_elo=2349.0),
        # Ladder recalibrated down by ~100 Elo -> candidate drops 2312 -> 2210
        mk_eval(145000, 2210.0, anchor_elo=2245.0),
    ]
    st_shift, rec_shift, _ = evaluate_auto_lr_cooldown(
        st1, history=hist_shift, current_iter=2000, current_lr=1e-4, effective_replay_buffer=450
    )
    assert rec_shift is None
    assert st_shift['stage_idx'] == 1
    assert st_shift['stale_evals'] == 0
    assert st_shift['anchor_resets'] == 1
    assert st_shift['stage_recent_elos'] == [2210.0]

    # 4. Buffer-aware Stage 1 guard: with effective_rb=450, Stage 1 requires max(600, 2*450) = 900 iters!
    # Anchor shift left 1 eval in window -> 2 more evals finish rolling-3 warmup, then 8 stale evals.
    hist_s2 = hist_shift + [mk_eval(148000 + i * 3000, 2215.0, anchor_elo=2245.0) for i in range(10)]
    # 700 iters in Stage 1 (1200 -> 1900) passes the 600 floor, but is < 2*450 = 900 -> MUST HOLD!
    st_wait, rec_wait, _ = evaluate_auto_lr_cooldown(
        st_shift, history=hist_s2, current_iter=1900, current_lr=1e-4, effective_replay_buffer=450
    )
    assert rec_wait is None
    assert st_wait['stale_evals'] == 8
    assert st_wait['stage_req_iters'] == 900

    # At 900 iters in Stage 1 (1200 -> 2100) with 8 stale rolling-3 evals -> drops 1e-4 -> 3e-5
    st2, rec_lr2, _ = evaluate_auto_lr_cooldown(
        st_wait, history=hist_s2, current_iter=2100, current_lr=1e-4, effective_replay_buffer=450
    )
    assert rec_lr2 == pytest.approx(3e-5)
    assert st2['stage_idx'] == 2

    # 5. Final Stage 2 (3e-5) requires max(400, 1*rb) = 500 iters (at rb=500) & 8 stale rolling-3 evals
    hist_done = hist_s2 + [mk_eval(180000 + i * 3000, 2300.0, anchor_elo=2245.0) for i in range(11)]
    st_hold2, rec_hold2, _ = evaluate_auto_lr_cooldown(
        st2, history=hist_done, current_iter=2550, current_lr=3e-5, effective_replay_buffer=500
    )
    assert rec_hold2 is None
    assert st_hold2['cooldown_complete'] is False
    assert st_hold2['stage_req_iters'] == 500

    st_done, rec_done, reason_done = evaluate_auto_lr_cooldown(
        st_hold2, history=hist_done, current_iter=2600, current_lr=3e-5, effective_replay_buffer=500
    )
    assert rec_done is None
    assert st_done['cooldown_complete'] is True
    assert 'cooldown_complete' in (reason_done or '')


def test_hub_set_lr_and_op_gate_live_override(tmp_path):
    """Verify Hub set_lr action persists LR override to SQLite + run_dir cfg and returns
    learner_lr in /api/op_gate/acquire for zero-restart op_gated_worker injection."""
    run_dir = tmp_path / 'exp_lr_run'
    run_dir.mkdir()
    cfg_file = run_dir / 'exp_lr_run.cfg'
    cfg_file.write_text('learner_learning_rate=0.0003 # base\nzero_server_port=9988\n', encoding='utf-8')

    hub = ClusterHub(
        host='127.0.0.1',
        port=18996,
        state_dir=tmp_path / 'state',
        start_background=False,
    )
    app = create_app(hub)
    client = app.test_client()
    try:
        hub.store.upsert_experiment({
            'exp_id': 'exp_lr_test',
            'run_dir': str(run_dir),
            'cfg_path': str(cfg_file),
            'repo_dir': str(tmp_path),
            'port': 9988,
            'status': 'paused',
        })

        # Toggle auto_lr_cooldown on
        r_cd = client.post('/api/experiments/exp_lr_test/action', json={'action': 'auto_lr_cooldown', 'enabled': True})
        assert r_cd.status_code == 200
        assert r_cd.get_json()['experiment']['auto_lr_cooldown'] is True

        # Manual set_lr -> 1e-4
        r_lr = client.post('/api/experiments/exp_lr_test/action', json={'action': 'set_lr', 'lr': 0.0001})
        assert r_lr.status_code == 200
        exp_after = r_lr.get_json()['experiment']
        assert exp_after['learner_lr_override'] == pytest.approx(1e-4)
        assert exp_after['lr_cooldown_state']['stage_idx'] == 1
        assert 'learner_learning_rate=0.0001' in cfg_file.read_text(encoding='utf-8')

        # /api/op_gate/acquire returns learner_lr so op_gated_worker injects update_config live
        r_acq = client.post('/api/op_gate/acquire', json={'exp_id': 'exp_lr_test', 'timeout_s': 2.0})
        assert r_acq.status_code == 200
        acq = r_acq.get_json()
        assert acq['ok'] is True
        assert acq['learner_lr'] == pytest.approx(1e-4)
        client.post('/api/op_gate/release', json={'token': acq['token']})
    finally:
        hub.stop()


def test_slot_gpm_rolling_window(tmp_path):
    """Verify both SlotRunner and Hub compute smoothed 20-minute rolling g/m."""
    from tools.sp_cluster.hub import RegisteredWorker, SLOT_GPM_WINDOW_S
    from tools.sp_cluster.worker_agent import SLOT_GPM_MIN_WINDOW_S, SlotRunner

    # 1) SlotRunner 20-minute sliding window with warmup normalization
    slot = SlotRunner(
        slot_idx=0,
        sp_executable='/bin/true',
        cache=None,  # type: ignore[arg-type]
        uploader=None,  # type: ignore[arg-type]
        gpu='cpu',
        sp_batch=48,
        sp_threads=4,
    )
    now = time.time()
    # Warmup (<120s): 4 games in 60s uses 120s floor -> 2.0 g/m
    slot._first_active_at = now - 60.0
    slot._game_times.extend([now - 50.0, now - 40.0, now - 20.0, now - 5.0])
    assert slot.snapshot()['games_per_min'] == pytest.approx(2.0, abs=0.05)

    # Mid-warmup (10 min active): 20 games spread over 10 min -> 2.0 g/m (not 0 from a 2m trough!)
    slot._game_times.clear()
    slot._first_active_at = now - 600.0
    for i in range(20):
        slot._game_times.append(now - 580.0 + i * 20.0)
    assert slot.snapshot()['games_per_min'] == pytest.approx(2.0, abs=0.05)

    # Full 20m window: prune games older than 1200s
    slot._game_times.clear()
    slot._first_active_at = now - 3600.0
    slot._game_times.append(now - 1500.0)  # should be pruned
    for i in range(40):
        slot._game_times.append(now - 1100.0 + i * 25.0)
    assert slot.snapshot()['games_per_min'] == pytest.approx(2.0, abs=0.05)

    # 2) Hub-side rolling (ts, games_produced) delta window
    hub = ClusterHub(
        host='127.0.0.1',
        port=18995,
        state_dir=tmp_path / 'state_gpm',
        start_background=False,
    )
    try:
        w = RegisteredWorker(
            worker_id='w_test',
            hostname='host',
            session_name=None,
            accelerator='L4',
            gpu_name='L4',
            cpu_count=12,
            num_slots=1,
            registered_at=1000.0,
            last_heartbeat_at=1000.0,
        )
        # Warmup (<120s): falls back to worker-reported games_per_min
        w.reported_slots = [{'slot_idx': 0, 'games_produced': 100, 'games_per_min': 3.5}]
        hub._record_slot_game_history_locked(w, 1000.0)
        w.reported_slots = [{'slot_idx': 0, 'games_produced': 102, 'games_per_min': 3.5}]
        hub._record_slot_game_history_locked(w, 1060.0)
        assert hub._slot_games_per_min_locked(w, 0, w.reported_slots[0], 1060.0) == pytest.approx(3.5)

        # After 10 min (600s) with 25 new games (100 -> 125): 2.5 g/m even if worker reports 0.5 trough
        w.reported_slots = [{'slot_idx': 0, 'games_produced': 125, 'games_per_min': 0.5}]
        hub._record_slot_game_history_locked(w, 1600.0)
        assert hub._slot_games_per_min_locked(w, 0, w.reported_slots[0], 1600.0) == pytest.approx(2.5, abs=0.05)

        # After >20m, old samples prune and window stays ~20m
        t_late = 1000.0 + SLOT_GPM_WINDOW_S + 600.0
        w.reported_slots = [{'slot_idx': 0, 'games_produced': 185, 'games_per_min': 0.0}]
        hub._record_slot_game_history_locked(w, t_late)
        # Anchor at t=1600 (125 games), now t=2800 (185 games) -> 60 games / 20m = 3.0 g/m
        assert hub._slot_games_per_min_locked(w, 0, w.reported_slots[0], t_late) == pytest.approx(3.0, abs=0.05)

        # Worker restart (games_produced drops) resets history cleanly and falls back until >=120s
        w.reported_slots = [{'slot_idx': 0, 'games_produced': 5, 'games_per_min': 2.5}]
        hub._record_slot_game_history_locked(w, t_late + 10.0)
        assert hub._slot_games_per_min_locked(w, 0, w.reported_slots[0], t_late + 10.0) == pytest.approx(2.5)
        assert SLOT_GPM_MIN_WINDOW_S == 120.0
    finally:
        hub.stop()


