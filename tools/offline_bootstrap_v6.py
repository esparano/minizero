#!/usr/bin/env python3
"""Hub-gated offline bootstrapping driver for MiniZero Galcon v6 models.

Drives ``minizero/learner/train.py`` directly over a fixed directory of SGF files
(``1.sgf .. N.sgf``) while strictly coordinating GPU access through the SP Cluster
Hub's ``/api/op_gate/acquire`` and ``/api/op_gate/release`` endpoints so we NEVER
run a second concurrent CUDA OP context alongside live Hub experiments.

Usage:
    python3 tools/offline_bootstrap_v6.py \
        --run-dir /home/evan/minizero_runs/boot_v6_wafflenn_av1_s5 \
        --cfg /home/evan/minizero_runs/cfgs/galcon_20p_v6_deep_pcr.cfg \
        --start-iter 1 --end-iter 80 \
        --total-steps 10000 --steps-per-chunk 200 \
        --hub-url http://127.0.0.1:8788
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def _http_json(url: str, payload: dict, timeout_s: float = 35.0) -> Optional[dict]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _acquire_op_gate(hub_url: Optional[str], exp_id: str) -> Optional[str]:
    if not hub_url:
        return None
    url = hub_url.rstrip("/") + "/api/op_gate/acquire"
    while True:
        res = _http_json(url, {"exp_id": exp_id, "timeout_s": 300.0}, timeout_s=315.0)
        if res is None:
            print(f"[bootstrap] Hub unreachable at {hub_url}; proceeding with local flock only.", flush=True)
            return None
        token = res.get("token")
        if token:
            return str(token)
        time.sleep(0.5)


def _release_op_gate(hub_url: Optional[str], token: Optional[str]) -> None:
    if not hub_url or not token:
        return
    url = hub_url.rstrip("/") + "/api/op_gate/release"
    _http_json(url, {"token": token}, timeout_s=5.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--exp-id", default=None, help="Gate label for Hub op_arbiter")
    ap.add_argument("--start-iter", type=int, default=1)
    ap.add_argument("--end-iter", type=int, default=60)
    ap.add_argument("--stage-from-dir", default=None, help="Optional source sgf dir to symlink into run_dir/sgf/1..N.sgf")
    ap.add_argument("--stage-src-start", type=int, default=1, help="First source SGF index when staging")
    ap.add_argument("--total-steps", type=int, default=10000)
    ap.add_argument("--steps-per-chunk", type=int, default=200)
    ap.add_argument("--hub-url", default="http://127.0.0.1:8788")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--yield-seconds", type=float, default=1.0, help="Pause between gate chunks so live Hub runs interleave cleanly")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    cfg_src = Path(args.cfg).resolve()
    exp_id = args.exp_id or run_dir.name
    (run_dir / "model").mkdir(parents=True, exist_ok=True)
    (run_dir / "sgf").mkdir(parents=True, exist_ok=True)

    if args.stage_from_dir:
        src_dir = Path(args.stage_from_dir).resolve()
        n_files = args.end_iter - args.start_iter + 1
        for k in range(n_files):
            dst_idx = args.start_iter + k
            src_idx = args.stage_src_start + k
            src_p = src_dir / f"{src_idx}.sgf"
            dst_p = run_dir / "sgf" / f"{dst_idx}.sgf"
            if not src_p.exists():
                raise FileNotFoundError(f"Missing source SGF: {src_p}")
            if dst_p.exists() or dst_p.is_symlink():
                dst_p.unlink()
            os.symlink(src_p, dst_p)
        print(f"[bootstrap:{exp_id}] Staged {n_files} SGFs ({args.stage_src_start}..{args.stage_src_start + n_files - 1}) -> {run_dir / 'sgf'}", flush=True)

    # Copy config into run_dir/<run_name>.cfg (matching standard MiniZero layout)
    run_cfg = run_dir / f"{run_dir.name}.cfg"
    if cfg_src != run_cfg:
        shutil.copy2(cfg_src, run_cfg)

    # Verify SGFs exist
    for idx in range(args.start_iter, args.end_iter + 1):
        p = run_dir / "sgf" / f"{idx}.sgf"
        if not p.exists():
            raise FileNotFoundError(f"Missing SGF file: {p}")

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    if str(args.gpu).lower() in ("cpu", "-1", "none", ""):
        env["CUDA_VISIBLE_DEVICES"] = ""
    else:
        env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    op_log_path = run_dir / "op.log"

    # 1. Initialize weight_iter_0.{pkl,pt} if absent (gated)
    w0_pkl = run_dir / "model" / "weight_iter_0.pkl"
    if not w0_pkl.exists():
        print(f"[bootstrap:{exp_id}] Initializing weight_iter_0...", flush=True)
        tok = _acquire_op_gate(args.hub_url, exp_id)
        try:
            init_cmd = [args.python, str(REPO_ROOT / "minizero/learner/train.py"), "galcon", str(run_dir), str(run_cfg)]
            proc = subprocess.run(
                init_cmd,
                input='train "" -1 -1\nquit\n',
                text=True,
                capture_output=True,
                cwd=str(REPO_ROOT),
                env=env,
                check=True,
            )
            with op_log_path.open("a", encoding="utf-8") as lf:
                lf.write(proc.stderr)
        finally:
            _release_op_gate(args.hub_url, tok)
        assert w0_pkl.exists(), f"Expected {w0_pkl} after init"

    # Determine latest existing checkpoint so script is safely resumable
    existing = sorted(
        (int(p.stem.split("_")[-1]), p.name)
        for p in (run_dir / "model").glob("weight_iter_*.pkl")
    )
    cur_step, cur_model = existing[-1]
    if cur_step >= args.total_steps:
        print(f"[bootstrap:{exp_id}] Already at step {cur_step} >= {args.total_steps}; nothing to do.", flush=True)
        return

    print(
        f"[bootstrap:{exp_id}] Starting train.py from {cur_model} (step {cur_step} -> {args.total_steps}, "
        f"SGF {args.start_iter}..{args.end_iter}, chunk={args.steps_per_chunk}, hub={args.hub_url})",
        flush=True,
    )

    proc = subprocess.Popen(
        [args.python, str(REPO_ROOT / "minizero/learner/train.py"), "galcon", str(run_dir), str(run_cfg)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=str(REPO_ROOT),
        env=env,
    )

    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    def _drain_stderr() -> None:
        with op_log_path.open("a", encoding="utf-8") as lf:
            for line in proc.stderr:
                lf.write(line)
                lf.flush()
                if "nn step " in line or "loss_total:" in line or "loss_policy:" in line or "loss_value:" in line or "accuracy_policy:" in line or "NaN-Guard" in line:
                    print(f"[{exp_id}] {line.rstrip()}", flush=True)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    t0 = time.monotonic()
    try:
        # Override learner_training_step to chunk size
        proc.stdin.write(f"update_config learner_training_step={args.steps_per_chunk}\n")
        proc.stdin.flush()

        while cur_step < args.total_steps:
            tok = _acquire_op_gate(args.hub_url, exp_id)
            chunk_t0 = time.monotonic()
            try:
                cmd = f"train weight_iter_{cur_step}.pkl {args.start_iter} {args.end_iter}\n"
                proc.stdin.write(cmd)
                proc.stdin.flush()

                done_line = None
                for out_line in proc.stdout:
                    s = out_line.strip()
                    if s.startswith("Optimization_Done"):
                        done_line = s
                        break
                if done_line is None:
                    rc = proc.wait()
                    raise RuntimeError(f"train.py exited unexpectedly (rc={rc}) while training from step {cur_step}")
                parts = done_line.split()
                cur_step = int(parts[1]) if len(parts) > 1 else (cur_step + args.steps_per_chunk)
            finally:
                _release_op_gate(args.hub_url, tok)

            chunk_dt = time.monotonic() - chunk_t0
            elapsed = time.monotonic() - t0
            print(
                f"[bootstrap:{exp_id}] step={cur_step}/{args.total_steps} "
                f"(chunk {chunk_dt:.1f}s, elapsed {elapsed / 60:.1f}m)",
                flush=True,
            )
            if cur_step < args.total_steps and args.yield_seconds > 0:
                time.sleep(args.yield_seconds)

        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        t_err.join(timeout=5)

    print(f"[bootstrap:{exp_id}] DONE! Final checkpoint: {run_dir / 'model' / f'weight_iter_{cur_step}.pt'}", flush=True)


if __name__ == "__main__":
    main()
