"""CLI entrypoint for MiniZero distributed SP cluster.

Examples:
    # Start the central Hub + Web Dashboard (http://localhost:8788)
    python3 -m tools.sp_cluster hub --port 8788 --auto-scale --max-vms 4

    # Attach an already-running local train-galcon.sh experiment (e.g. port 9994)
    python3 -m tools.sp_cluster attach \
        --exp-id exp_20p_vs010 \
        --run-dir /home/evan/minizero_runs/exp_20p_etf_4l80_sim025_vs010_local \
        --port 9994 --priority 2.0

    # Launch a new hub-managed experiment
    python3 -m tools.sp_cluster add \
        --exp-id exp_new \
        --run-dir /home/evan/minizero_runs/exp_new \
        --cfg /home/evan/MiniZero/cfg/galcon_sampled_gaz_64ch.cfg \
        --end-iter 500

    # Manually attach a local CPU/GPU SP worker to the Hub
    python3 -m tools.sp_cluster worker --hub-url http://127.0.0.1:8788 --gpu cpu --slots 1 --sp-batch 24 --sp-threads 4

    # Inspect live cluster status from terminal
    python3 -m tools.sp_cluster status
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import urllib.request
from pathlib import Path
from typing import List, Optional

from .colab_fleet import DEFAULT_GALCON_DIR, DEFAULT_MINIZERO_DIR
from .hub import ClusterHub, create_app
from .scheduler import SchedulerConfig
from .store import DEFAULT_STATE_DIR
from .worker_agent import WorkerAgent


def _req(url: str, payload: Optional[dict] = None) -> dict:
    if payload is not None:
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    else:
        req = urllib.request.Request(url, method='GET')
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode('utf-8'))


def cmd_hub(args: argparse.Namespace) -> int:
    sched_cfg = SchedulerConfig(
        default_wave_duration_s=args.default_wave_s,
        wave_commit_fraction=args.wave_commit_fraction,
    )
    hub = ClusterHub(
        host=args.host,
        port=args.port,
        state_dir=Path(args.state_dir),
        repo_dir=args.repo_dir,
        galcon_dir=args.galcon_dir,
        local_gpu=args.local_gpu,
        max_concurrent_ops=args.max_ops,
        max_local_gpu_workers=args.max_local_gpu_workers,
        pause_local_sp_during_op=args.pause_local_sp_during_op,
        max_vms=args.max_vms,
        target_vms=args.target_vms,
        auto_scale=args.auto_scale,
        scheduler_cfg=sched_cfg,
    )
    app = create_app(hub)

    def _shutdown(_signum, _frame):
        mode = 'stopping workers' if args.stop_workers_on_exit else 'detaching workers for hot-reattach'
        print(f'\n[sp_cluster] Shutting down hub ({mode})...', flush=True)
        hub.stop(stop_colab_vms=args.stop_vms_on_exit, stop_workers=args.stop_workers_on_exit)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f'[sp_cluster] Hub + Dashboard running at http://localhost:{args.port}', flush=True)
    print(f'[sp_cluster] State dir: {args.state_dir} | Max Colab VMs: {args.max_vms} | Auto-scale: {args.auto_scale}', flush=True)
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    finally:
        hub.stop(stop_colab_vms=args.stop_vms_on_exit, stop_workers=args.stop_workers_on_exit)
    return 0


def cmd_attach(args: argparse.Namespace) -> int:
    res = _req(f'{args.hub_url.rstrip("/")}/api/experiments', {
        'mode': 'external',
        'exp_id': args.exp_id,
        'run_dir': args.run_dir,
        'port': args.port,
        'priority': args.priority,
        'end_iter': args.end_iter,
    })
    print(json.dumps(res, indent=2))
    return 0


def cmd_add(args: argparse.Namespace) -> int:
    payload = {
        'mode': 'managed',
        'exp_id': args.exp_id,
        'run_dir': args.run_dir,
        'cfg_path': args.cfg,
        'end_iter': args.end_iter,
        'priority': args.priority,
        'repo_dir': args.repo_dir,
        'enable_elo': not args.no_elo,
        'extra_conf': args.extra_conf,
    }
    if args.estimate_elo is not None:
        payload['elo_estimate_elo'] = args.estimate_elo
    res = _req(f'{args.hub_url.rstrip("/")}/api/experiments', payload)
    print(json.dumps(res, indent=2))
    return 0


def cmd_fleet(args: argparse.Namespace) -> int:
    if args.stop_all:
        res = _req(f'{args.hub_url.rstrip("/")}/api/fleet/stop_all', {})
    else:
        body = {}
        if args.target_vms is not None:
            body['target_vms'] = args.target_vms
        if args.max_vms is not None:
            body['max_vms'] = args.max_vms
        if args.auto_scale is not None:
            body['auto_scale'] = args.auto_scale
        res = _req(f'{args.hub_url.rstrip("/")}/api/fleet/config', body)
    print(json.dumps(res, indent=2))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    s = _req(f'{args.hub_url.rstrip("/")}/api/state')
    if args.json:
        print(json.dumps(s, indent=2))
        return 0
    t = s['totals']
    f = s['fleet']
    u = f.get('usage') or {}
    print(f"Hub: {s['hub_url']} | Workers: {t['workers']} ({t['slots']} slots) | Total SP: {t['games_per_min']} g/m")
    print(f"Colab Fleet: {len(f['vms'])}/{f['max_vms']} VMs (auto_scale={f['auto_scale']}, target={f['target_vms']}) | CU: {u.get('balance')} ({u.get('rate_per_hr')}/hr)")
    print(f"Local GPU OP Gate: {s['op_arbiter']['active_count']}/{s['op_arbiter']['max_concurrent']} active")
    print('\nExperiments:')
    for e in s['experiments']:
        tel = e['telemetry']
        rel = e['relay']
        print(
            f"  - {e['exp_id']} [{e['status']}/{e['mode']}] iter={tel['current_iteration']}/{e['end_iter']} "
            f"slots={e['assigned_slots']} prio={e['priority']} sp={tel['last_sp_time_s']}s op={tel['last_op_time_s']}s "
            f"elo={tel['elo_rating']} remote_games={rel['games_injected']} ({rel['games_per_min']} g/m)"
        )
    return 0


def cmd_worker(args: argparse.Namespace) -> int:
    agent = WorkerAgent(
        hub_url=args.hub_url,
        worker_id=args.worker_id or f'local_{args.gpu}',
        sp_executable=args.sp_exec,
        num_slots=args.slots,
        gpu=args.gpu,
        sp_batch=args.sp_batch,
        sp_threads=args.sp_threads,
        cache_dir=args.cache_dir,
    )
    return agent.run()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog='python3 -m tools.sp_cluster', description='MiniZero distributed SP cluster')
    sub = parser.add_subparsers(dest='command', required=True)

    p_hub = sub.add_parser('hub', help='Run central Hub + Web Dashboard + Colab Fleet Manager')
    p_hub.add_argument('--host', default='0.0.0.0')
    p_hub.add_argument('--port', type=int, default=8788)
    p_hub.add_argument('--state-dir', default=str(DEFAULT_STATE_DIR))
    p_hub.add_argument('--repo-dir', default=DEFAULT_MINIZERO_DIR)
    p_hub.add_argument('--galcon-dir', default=DEFAULT_GALCON_DIR)
    p_hub.add_argument('--local-gpu', default='0')
    p_hub.add_argument('--max-ops', type=int, default=2, help='Max simultaneous local GPU OP learners')
    p_hub.add_argument('--max-local-gpu-workers', type=int, default=4, help='Max local GPU SP workers (serialized via GPU flock)')
    p_hub.add_argument('--pause-local-sp-during-op', action='store_true', help='Coarsely pause local GPU SP workers during OP (unneeded when GPU flock is active)')
    p_hub.add_argument('--default-wave-s', type=float, default=600.0, help='Fallback estimated SP wave duration in seconds before first wave is measured')
    p_hub.add_argument('--wave-commit-fraction', type=float, default=0.30, help='Never preempt a wave past this fraction of its expected duration (default 0.30)')
    p_hub.add_argument('--max-vms', type=int, default=4, help='Hard cap on concurrent Colab VMs (max 4)')
    p_hub.add_argument('--target-vms', type=int, default=0, help='Initial target Colab VMs')
    p_hub.add_argument('--auto-scale', action='store_true', help='Auto-scale up to max-vms whenever experiments run')
    p_hub.add_argument('--stop-vms-on-exit', action='store_true', help='Stop all Colab VMs when Hub exits')
    p_hub.add_argument('--stop-workers-on-exit', action='store_true', help='Also terminate local SP workers and managed experiments when Hub exits (default: detach for zero-downtime hot-reattach)')
    p_hub.set_defaults(func=cmd_hub)

    p_att = sub.add_parser('attach', help='Attach an already-running local ZeroServer experiment')
    p_att.add_argument('--hub-url', default='http://127.0.0.1:8788')
    p_att.add_argument('--exp-id', required=True)
    p_att.add_argument('--run-dir', required=True)
    p_att.add_argument('--port', type=int, required=True)
    p_att.add_argument('--priority', type=float, default=1.0)
    p_att.add_argument('--end-iter', type=int, default=1500)
    p_att.set_defaults(func=cmd_attach)

    p_add = sub.add_parser('add', help='Launch a new hub-managed local experiment')
    p_add.add_argument('--hub-url', default='http://127.0.0.1:8788')
    p_add.add_argument('--exp-id', required=True)
    p_add.add_argument('--run-dir', required=True)
    p_add.add_argument('--cfg', required=True)
    p_add.add_argument('--end-iter', type=int, default=500)
    p_add.add_argument('--priority', type=float, default=1.0)
    p_add.add_argument('--repo-dir', default=DEFAULT_MINIZERO_DIR)
    p_add.add_argument('--extra-conf', default='')
    p_add.add_argument('--estimate-elo', type=float, default=None, help='Initial Elo estimate for first benchmark bracket & Fisher allocation')
    p_add.add_argument('--no-elo', action='store_true')
    p_add.set_defaults(func=cmd_add)

    p_fl = sub.add_parser('fleet', help='Configure or stop Colab fleet VMs')
    p_fl.add_argument('--hub-url', default='http://127.0.0.1:8788')
    p_fl.add_argument('--target-vms', type=int, default=None)
    p_fl.add_argument('--max-vms', type=int, default=None)
    p_fl.add_argument('--auto-scale', type=lambda v: v.lower() in ('1', 'true', 'yes'), default=None)
    p_fl.add_argument('--stop-all', action='store_true')
    p_fl.set_defaults(func=cmd_fleet)

    p_st = sub.add_parser('status', help='Print cluster summary')
    p_st.add_argument('--hub-url', default='http://127.0.0.1:8788')
    p_st.add_argument('--json', action='store_true')
    p_st.set_defaults(func=cmd_status)

    p_wk = sub.add_parser('worker', help='Start a standalone SP worker connected to the Hub')
    p_wk.add_argument('--hub-url', default='http://127.0.0.1:8788')
    p_wk.add_argument('--worker-id', default=None)
    p_wk.add_argument('--sp-exec', default=f'{DEFAULT_MINIZERO_DIR}/build/galcon/minizero_galcon')
    p_wk.add_argument('--gpu', default='cpu')
    p_wk.add_argument('--slots', type=int, default=1)
    p_wk.add_argument('--sp-batch', type=int, default=24)
    p_wk.add_argument('--sp-threads', type=int, default=4)
    p_wk.add_argument('--cache-dir', default='/tmp/mz_sp_cache_local')
    p_wk.set_defaults(func=cmd_worker)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == '__main__':
    raise SystemExit(main())
