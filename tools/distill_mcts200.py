#!/usr/bin/env python3
"""Stage 4a + 4b: Offline Noise-Free MCTS200/400/1000 Relabeling & Full-Network Supervised Distillation.

Step 4a (--stage relabel):
  Samples diverse board states from Stage 2/3 replay games (<run_dir>/sgf/) and relabels each
  state using noise-free MCTS (default S=200, K_root=16, K_int=16, m=32) with master.pt, saving
  BOTH hard top-1 and soft top-8 completed-Q targets plus P1-perspective MCTS root value V to .npz.

  Backends (--relabel-mode):
    - relabel (default): Uses MiniZero's GPU/CPU-batched C++ `-mode relabel` (`RelabelGroup`),
      batching 64-256 independent board states at exact `think_batch_size=1` (zero virtual-loss
      distortion, 5-10x faster than `-mode console` on Colab L4 / RTX 5080).
      * Colab L4 / standalone Linux (--hub-url=""): spawns `--workers` persistent `-mode relabel`
        processes (e.g., `--gpu 0 --workers 3 --parallel-slots 64 --sp-threads 4`) using the C++
        `sync` chunk barrier so CUDA + the model initialize once per worker while overlapping CPU
        MCTS and GPU forward passes across vCPUs.
      * Local WSL2 RTX 5080 with active Hub (--hub-url http://127.0.0.1:8788): runs 1 single-context
        chunk-scoped process at a time (`--parallel-slots 128..256`), acquiring/releasing the Hub
        `op_gate` token around each chunk so live learners aren't starved and WSL2 avoids TDR.
    - console: Legacy `-mode console` (`reg_genmove`) worker pool fallback.

Step 4b (--stage train):
  Fine-tunes a forked copy of master.pkl (FULL network — never freezing trunk!) on the Step 4a
  relabeled dataset with `--target-mode hard|soft`, dynamic schema dims (20p/48p, M=1 or tf_mix),
  exact .clone()-safe O(2) augmentation, cosine LR decay, optional CUDA BF16 autocast, and
  optional paired (P1, P2) antisymmetry loss. Exports distilled.pkl + TorchScript distilled.pt.
"""
from __future__ import annotations

import argparse
import atexit
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_minizero_root() -> Path:
    env_dir = os.environ.get("MINIZERO_DIR")
    if env_dir:
        return Path(env_dir)
    # If running from inside the MiniZero repo (e.g. tools/distill_mcts200.py on Colab or local)
    here = Path(__file__).resolve()
    for parent in (here.parent.parent, Path.cwd()):
        if (parent / "minizero" / "network" / "py" / "entity_transformer_network.py").exists():
            return parent
    return Path("/home/evan/MiniZero")


MINIZERO_ROOT = _default_minizero_root()

NODE_RE = re.compile(r";([BW])\[([^\]]*)\]([^;]*)")
SD_RE = re.compile(r"SD\[(\d+)\]")
BIT_MASKS_64 = (np.uint64(1) << np.arange(64, dtype=np.uint64)).view(np.int64)
MAX_SOFT_K = 8


def _parse_cfg_kv(cfg_path: Path) -> Dict[str, str]:
    kv: Dict[str, str] = {}
    for raw in Path(cfg_path).read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip()
    return kv


def _cfg_schema(cfg_path: Path) -> Dict[str, int]:
    kv = _parse_cfg_kv(cfg_path)

    def _i(k: str, d: int) -> int:
        return int(round(float(kv[k]))) if k in kv else d

    max_p = _i("env_galcon_max_planets", 64)
    f_side = _i("env_galcon_max_fleets_per_side", 50)
    num_p = max(_i("env_galcon_num_planets", 20), _i("env_galcon_max_planets_gen", 0))
    p_cap = min(max_p, max(20, num_p))
    f_cap = min(f_side, 40)
    num_pcts = max(1, _i("env_galcon_num_send_pcts", 20))
    feat_ver = _i("env_galcon_feature_version", 6)
    in_c_map = {1: 32, 2: 65, 3: 67, 4: 80, 5: 90, 6: 76, 7: 76}
    in_c = in_c_map.get(feat_ver, 76)
    return {
        "max_p": max_p,
        "f_side": f_side,
        "p_cap": p_cap,
        "f_cap": f_cap,
        "num_pcts": num_pcts,
        "feat_ver": feat_ver,
        "in_c": in_c,
    }


def build_entity_net_from_cfg(cfg_path: Path, minizero_dir: Optional[Path] = None):
    mz_root = Path(minizero_dir) if minizero_dir is not None else MINIZERO_ROOT
    if str(mz_root) not in sys.path:
        sys.path.insert(0, str(mz_root))
    from minizero.network.py.entity_transformer_network import GalconEntityTransformerNetwork

    kv = _parse_cfg_kv(cfg_path)
    sc = _cfg_schema(cfg_path)

    def _i(k: str, d: int) -> int:
        return int(round(float(kv[k]))) if k in kv else d

    def _f(k: str, d: float) -> float:
        return float(kv[k]) if k in kv else d

    def _b(k: str, d: bool) -> bool:
        return kv[k].lower() in ("1", "true", "yes", "on") if k in kv else d

    max_p = sc["max_p"]
    f_side = sc["f_side"]
    in_c = sc["in_c"]
    in_h = max_p + 2 * f_side
    block_type = kv.get("nn_block_type", "entity_transformer_modern").strip().lower()
    if "modern" in block_type:
        variant = "modern"
    elif "swiglu" in block_type:
        variant = "swiglu"
    elif "fast" in block_type:
        variant = "fast"
    elif "unified" in block_type:
        variant = "unified"
    else:
        variant = "bipartite"
    enable_ms = _b("env_galcon_enable_multiselect", True)
    use_aux = (_f("learner_aux_ownership_loss_scale", 0.0) > 0.0) or (_f("learner_aux_prod_share_loss_scale", 0.0) > 0.0)
    act_size = (1 + max_p) if enable_ms else (1 + max_p * max_p)

    return GalconEntityTransformerNetwork(
        game_name="galcon",
        num_input_channels=in_c,
        input_channel_height=in_h,
        input_channel_width=1,
        num_hidden_channels=_i("nn_num_hidden_channels", 80),
        hidden_channel_height=1,
        hidden_channel_width=1,
        num_blocks=_i("nn_num_blocks", 4),
        action_size=act_size,
        num_value_hidden_channels=_i("nn_num_value_hidden_channels", 64),
        discrete_value_size=_i("nn_discrete_value_size", 1),
        max_planets=max_p,
        max_fleets_per_side=f_side,
        policy_head_embed_dim=_i("nn_policy_head_embed_dim", 64),
        num_send_pcts=sc["num_pcts"],
        pair_action_size=act_size,
        pct_head_hidden_dim=_i("nn_pct_head_hidden_dim", 64),
        variant=variant,
        use_aux_heads=use_aux,
        enable_multiselect=enable_ms,
        multiselect_hidden_dim=_i("nn_multiselect_hidden_dim", 80),
        multiselect_mix_components=_i("nn_multiselect_mix_components", 1),
        use_wdl_value_head=_b("nn_use_wdl_value_head", False),
        num_value_bins=_i("nn_num_value_bins", 1),
        margin_utility_weight=_f("nn_margin_utility_weight", 0.0),
        feature_version=sc["feat_ver"],
    )


def hl_gauss_targets(z_own: torch.Tensor, num_bins: int, sigma_ratio: float = 0.75) -> torch.Tensor:
    k = int(num_bins)
    w = 2.0 / float(k - 1)
    sigma = max(1e-4, float(sigma_ratio) * w)
    edges = torch.linspace(-1.0 - 0.5 * w, 1.0 + 0.5 * w, k + 1, device=z_own.device, dtype=torch.float32)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - z_own.unsqueeze(1)) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


# --- Optional SP Cluster Hub OP Gate (for local WSL2 RTX 5080 anti-TDR coordination) ---

_ACTIVE_OP_GATES: List[Tuple[str, str]] = []


def _http_json(url: str, payload: dict, timeout_s: float = 35.0) -> Optional[dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def acquire_op_gate(hub_url: str, exp_id: str) -> Optional[str]:
    if not hub_url:
        return None
    url = hub_url.rstrip("/") + "/api/op_gate/acquire"
    while True:
        res = _http_json(url, {"exp_id": exp_id, "timeout_s": 60.0}, timeout_s=75.0)
        if res is None:
            return None
        tok = res.get("token")
        if res.get("ok") and tok:
            tok_s = str(tok)
            _ACTIVE_OP_GATES.append((hub_url, tok_s))
            time.sleep(0.4)
            return tok_s
        time.sleep(1.0)


def release_op_gate(hub_url: str, token: Optional[str]) -> None:
    if not hub_url or not token:
        return
    try:
        _ACTIVE_OP_GATES.remove((hub_url, token))
    except ValueError:
        pass
    _http_json(hub_url.rstrip("/") + "/api/op_gate/release", {"token": token}, timeout_s=15.0)


def _cleanup_op_gates(*_args) -> None:
    while _ACTIVE_OP_GATES:
        hub_url, tok = _ACTIVE_OP_GATES.pop()
        release_op_gate(hub_url, tok)


atexit.register(_cleanup_op_gates)


def _sig_handler(signum, _frame):
    _cleanup_op_gates()
    raise SystemExit(128 + signum)


signal.signal(signal.SIGTERM, _sig_handler)
signal.signal(signal.SIGINT, _sig_handler)


# --- Token & Soft-Policy Parsing ---

def parse_ms_token(tok: str, p_cap: int, num_pcts: int) -> Tuple[int, int, int, int, int]:
    """Return (tgt_cls, cand_tgt, cand_pct, cand_pm, cand_fm)."""
    if tok and tok.upper() != "PASS" and tok.startswith("MS"):
        parts = tok[2:].split("_")
        if len(parts) == 4:
            t = int(parts[0])
            pc = max(0, min(num_pcts - 1, int(round(int(parts[1]) * num_pcts / 100.0)) - 1))
            pm = int(parts[2], 16)
            fm = int(parts[3], 16)
            if 0 <= t < p_cap:
                return 1 + t, t, pc, pm, fm
    return 0, -1, 0, 0, 0


def parse_soft_policy(
    pol_str: str, p_cap: int, num_pcts: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse C++ GumbelZero::getMCTSPolicy string 'MS...:w,PASS:w,...' into fixed MAX_SOFT_K arrays."""
    st_cls = np.zeros(MAX_SOFT_K, dtype=np.int16)
    sc_t = np.full(MAX_SOFT_K, -1, dtype=np.int16)
    sc_pc = np.zeros(MAX_SOFT_K, dtype=np.int8)
    sc_pm = np.zeros(MAX_SOFT_K, dtype=np.uint64)
    sc_fm = np.zeros(MAX_SOFT_K, dtype=np.uint64)
    sw = np.zeros(MAX_SOFT_K, dtype=np.float32)

    entries = []
    for item in pol_str.split(","):
        if ":" not in item:
            continue
        tok, wstr = item.rsplit(":", 1)
        try:
            w = float(wstr)
        except ValueError:
            continue
        if w > 0.0 and math.isfinite(w):
            entries.append((w, tok))
    entries.sort(key=lambda x: x[0], reverse=True)
    entries = entries[:MAX_SOFT_K]
    tot = sum(w for w, _ in entries)
    if tot <= 0.0:
        sw[0] = 1.0
        return st_cls, sc_t, sc_pc, sc_pm, sc_fm, sw
    for k, (w, tok) in enumerate(entries):
        tc, ct, cp, cpm, cfm = parse_ms_token(tok, p_cap, num_pcts)
        st_cls[k] = tc
        sc_t[k] = ct
        sc_pc[k] = cp
        sc_pm[k] = cpm
        sc_fm[k] = cfm
        sw[k] = w / tot
    return st_cls, sc_t, sc_pc, sc_pm, sc_fm, sw


def _encode_relabel_chunk_features(
    env,
    chunk_games: List[Tuple[int, str, int, List[Tuple[str, str]]]],
    relabel_map: Dict[Tuple[int, int, int], Tuple[str, float, str]],
    stride: int,
    min_tick: int,
    p_max: int,
    f_side: int,
    p_cap: int,
    f_cap: int,
    num_pcts: int,
    in_c: int,
) -> Dict[str, np.ndarray]:
    """Replay chunk games in CPU mz_py.Environment and pack features + hard/soft targets."""
    feats_l, tgt_l, ct_l, cp_l, cpm_l, cfm_l, lpm_l, lfm_l, ft_l, val_l = ([] for _ in range(10))
    st_l, sct_l, scp_l, scpm_l, scfm_l, sw_l = ([] for _ in range(6))

    for gid, _sgf_line, seed, nodes in chunk_games:
        env.reset_seed(seed)
        n_ticks = len(nodes) // 2
        for t_num in range(n_ticks):
            if env.is_terminal():
                break
            if t_num >= min_tick and (t_num % stride == 0):
                planets = env.get_planets()
                p_ids = [int(p["id"]) for p in planets]
                pid_to_idx = {pid: idx for idx, pid in enumerate(p_ids)}
                fl_map = {int(f["id"]): int(f["target_id"]) for f in env.get_fleets()}
                for player in (1, 2):
                    rec = relabel_map.get((gid, t_num, player))
                    if rec is None:
                        continue
                    act_str, v_p1, pol_str = rec
                    env.set_turn(player)
                    if len(env.legal_pair_actions()) <= 1:
                        continue
                    full_f = np.array(env.features(0), dtype=np.float32)
                    c_dim = int(full_f.shape[0])
                    compact = np.zeros((c_dim, p_cap + 2 * f_cap), dtype=np.float16)
                    p_copy = min(p_cap, p_max)
                    f_copy = min(f_cap, f_side)
                    compact[:, :p_copy] = full_f[:, :p_copy, 0]
                    compact[:, p_cap:p_cap + f_copy] = full_f[:, p_max:p_max + f_copy, 0]
                    compact[:, p_cap + f_cap:p_cap + f_cap + f_copy] = full_f[:, p_max + f_side:p_max + f_side + f_copy, 0]

                    tgt_cls, c_t, c_pc, c_pm, c_fm = parse_ms_token(act_str, p_cap, num_pcts)
                    stc, sct, scp, scpm, scfm, sw = parse_soft_policy(pol_str, p_cap, num_pcts)

                    l_pm = 0
                    for i, p in enumerate(planets[:p_cap]):
                        if int(p["owner"]) == player and math.floor(float(p["ships"])) >= 1.0:
                            l_pm |= (1 << i)
                    l_fm = 0
                    ft_arr = np.full(f_cap, -1, dtype=np.int16)
                    for s, fid in enumerate(env.sorted_friendly_fleet_ids(player)[:f_cap]):
                        l_fm |= (1 << s)
                        ft_arr[s] = pid_to_idx.get(fl_map.get(int(fid), -1), -1)

                    feats_l.append(compact)
                    tgt_l.append(np.int16(tgt_cls))
                    ct_l.append(np.int16(c_t))
                    cp_l.append(np.int8(c_pc))
                    cpm_l.append(np.uint64(c_pm))
                    cfm_l.append(np.uint64(c_fm))
                    lpm_l.append(np.uint64(l_pm))
                    lfm_l.append(np.uint64(l_fm))
                    ft_l.append(ft_arr)
                    val_l.append(np.float32(v_p1))
                    st_l.append(stc)
                    sct_l.append(sct)
                    scp_l.append(scp)
                    scpm_l.append(scpm)
                    scfm_l.append(scfm)
                    sw_l.append(sw)

            t1, t2 = nodes[2 * t_num][1], nodes[2 * t_num + 1][1]
            p1_t = [] if (not t1 or t1.upper() == "PASS") else [t1]
            p2_t = [] if (not t2 or t2.upper() == "PASS") else [t2]
            env.step_simultaneous(p1_t, p2_t)

    if feats_l:
        return {
            "feats": np.stack(feats_l),
            "tgt_cls": np.array(tgt_l, dtype=np.int16),
            "cand_tgt": np.array(ct_l, dtype=np.int16),
            "cand_pct": np.array(cp_l, dtype=np.int8),
            "cand_pm": np.array(cpm_l, dtype=np.uint64),
            "cand_fm": np.array(cfm_l, dtype=np.uint64),
            "leg_pm": np.array(lpm_l, dtype=np.uint64),
            "leg_fm": np.array(lfm_l, dtype=np.uint64),
            "fl_tgt": np.stack(ft_l),
            "val": np.array(val_l, dtype=np.float32),
            "soft_tgt_cls": np.stack(st_l),
            "soft_cand_tgt": np.stack(sct_l),
            "soft_cand_pct": np.stack(scp_l),
            "soft_cand_pm": np.stack(scpm_l),
            "soft_cand_fm": np.stack(scfm_l),
            "soft_weight": np.stack(sw_l),
            "meta_p_cap": np.array([p_cap], dtype=np.int32),
            "meta_f_cap": np.array([f_cap], dtype=np.int32),
            "meta_num_pcts": np.array([num_pcts], dtype=np.int32),
        }
    return {
        "feats": np.zeros((0, in_c, p_cap + 2 * f_cap), dtype=np.float16),
        "val": np.zeros((0,), dtype=np.float32),
        "meta_p_cap": np.array([p_cap], dtype=np.int32),
        "meta_f_cap": np.array([f_cap], dtype=np.int32),
        "meta_num_pcts": np.array([num_pcts], dtype=np.int32),
    }


def _relabel_conf_str(
    model_pt: Path,
    sims: int,
    k_root: int,
    k_int: int,
    m_gumbel: int,
    parallel_slots: int,
    sp_threads: int,
    seed: int,
) -> str:
    return ":".join([
        f"nn_file_name={model_pt}",
        "program_auto_seed=false",
        f"program_seed={seed}",
        f"zero_num_threads={sp_threads}",
        f"zero_num_parallel_games={parallel_slots}",
        f"actor_num_simulation={sims}",
        "actor_mcts_think_batch_size=1",
        f"actor_sampled_root_action_size={k_root}",
        f"actor_sampled_action_size={k_int}",
        f"actor_gumbel_sample_size={m_gumbel}",
        "actor_sampled_root_apply_without_noise=true",
        "actor_use_gumbel=true",
        "actor_use_gumbel_noise=false",
        "actor_use_dirichlet_noise=false",
        "actor_use_playout_cap_randomization=false",
        "actor_select_action_by_count=true",
        "actor_select_action_by_softmax_count=false",
        "actor_resign_threshold=-1.0",
        "program_quiet=true",
    ])


def _make_subprocess_env(gpu_id: int) -> Dict[str, str]:
    ev = os.environ.copy()
    if gpu_id < 0:
        ev["CUDA_VISIBLE_DEVICES"] = ""
        ev["OMP_NUM_THREADS"] = "1"
        ev["MKL_NUM_THREADS"] = "1"
    else:
        ev["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        if os.path.isdir("/usr/lib/wsl/lib"):
            ev["PATH"] = "/usr/lib/wsl/lib:" + ev.get("PATH", "")
    return ev


class _PersistentRelabelProc:
    """Persistent C++ `minizero_galcon -mode relabel` worker using the `sync` chunk barrier."""

    def __init__(
        self,
        exe: Path,
        cfg_path: Path,
        model_pt: Path,
        sims: int,
        k_root: int,
        k_int: int,
        m_gumbel: int,
        parallel_slots: int,
        sp_threads: int,
        gpu_id: int,
        seed: int,
    ) -> None:
        conf_str = _relabel_conf_str(
            model_pt, sims, k_root, k_int, m_gumbel, parallel_slots, sp_threads, seed
        )
        self.proc = subprocess.Popen(
            [str(exe), "-conf_file", str(cfg_path), "-conf_str", conf_str, "-mode", "relabel"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_make_subprocess_env(gpu_id),
        )

    def run_chunk(
        self,
        chunk_games: List[Tuple[int, str, int, List[Tuple[str, str]]]],
        stride: int,
        min_tick: int,
    ) -> Dict[Tuple[int, int, int], Tuple[str, float, str]]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"-mode relabel worker exited prematurely ({self.proc.returncode}): {err[:500]}")

        feed_err: List[BaseException] = []

        def _feed() -> None:
            try:
                assert self.proc.stdin is not None
                for gid, sgf_line, _, _ in chunk_games:
                    self.proc.stdin.write(f"relabel_sgf {gid} {stride} {min_tick} {sgf_line}\n")
                self.proc.stdin.write("sync\n")
                self.proc.stdin.flush()
            except BaseException as exc:
                feed_err.append(exc)

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        relabel_map: Dict[Tuple[int, int, int], Tuple[str, float, str]] = {}
        got_sync = False
        for line in self.proc.stdout:
            line = line.strip()
            if line == "RELABEL_SYNC":
                got_sync = True
                break
            if line == "RELABEL_DONE":
                break
            if line.startswith("RELABEL "):
                parts = line.split(" ", 6)
                if len(parts) >= 7:
                    relabel_map[(int(parts[1]), int(parts[2]), int(parts[3]))] = (
                        parts[4],
                        float(parts[5]),
                        parts[6],
                    )
        feeder.join(timeout=30)
        if feed_err:
            raise RuntimeError(f"Failed feeding chunk to -mode relabel: {feed_err[0]}")
        if not got_sync:
            rc = self.proc.wait(timeout=10)
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"-mode relabel ended before RELABEL_SYNC (rc={rc}): {err[:500]}")
        return relabel_map

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("quit\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()


# --- Persistent per-worker state for ProcessPoolExecutor ---
_W_ENV = None
_W_CON = None
_W_REL = None
_W_MODE = "relabel"
_W_P_MAX = 0
_W_F_SIDE = 0
_W_P_CAP = 20
_W_F_CAP = 40
_W_NUM_PCTS = 20
_W_IN_C = 76
_W_STRIDE = 8
_W_MIN_TICK = 4


def _close_worker() -> None:
    global _W_CON, _W_REL
    if _W_CON is not None:
        try:
            _W_CON.close()
        except Exception:
            pass
        _W_CON = None
    if _W_REL is not None:
        try:
            _W_REL.close()
        except Exception:
            pass
        _W_REL = None


def _init_worker(
    relabel_mode: str,
    model_pt: str,
    cfg_path: str,
    sims: int,
    k_root: int,
    k_int: int,
    m_gumbel: int,
    think_batch_size: int,
    parallel_slots: int,
    sp_threads: int,
    gpu_id: int,
    tick_stride: int,
    min_tick: int,
    minizero_dir: str,
    seed: int,
) -> None:
    global _W_ENV, _W_CON, _W_REL, _W_MODE
    global _W_P_MAX, _W_F_SIDE, _W_P_CAP, _W_F_CAP, _W_NUM_PCTS, _W_IN_C, _W_STRIDE, _W_MIN_TICK
    _W_MODE = relabel_mode
    if gpu_id < 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if str(minizero_dir) not in sys.path:
        sys.path.insert(0, str(minizero_dir))
    from build.galcon import minizero_py as mz_py

    assert mz_py.load_config_file(str(cfg_path))
    sc = _cfg_schema(Path(cfg_path))
    _W_ENV = mz_py.Environment()
    _W_P_MAX = _W_ENV.max_planets()
    _W_F_SIDE = _W_ENV.max_fleets_per_side()
    _W_P_CAP = sc["p_cap"]
    _W_F_CAP = sc["f_cap"]
    _W_NUM_PCTS = sc["num_pcts"]
    _W_IN_C = sc["in_c"]
    _W_STRIDE = int(tick_stride)
    _W_MIN_TICK = int(min_tick)

    exe = Path(minizero_dir) / "build" / "galcon" / "minizero_galcon"
    if relabel_mode == "relabel":
        _W_REL = _PersistentRelabelProc(
            exe=exe,
            cfg_path=Path(cfg_path),
            model_pt=Path(model_pt),
            sims=sims,
            k_root=k_root,
            k_int=k_int,
            m_gumbel=m_gumbel,
            parallel_slots=parallel_slots,
            sp_threads=sp_threads,
            gpu_id=gpu_id,
            seed=seed + (os.getpid() % 10000),
        )
    else:
        arena_dir = "/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena"
        if os.path.isdir(arena_dir) and arena_dir not in sys.path:
            sys.path.insert(0, arena_dir)
        from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer

        class _TeacherConsole(MiniZeroConsolePlayer):
            def __init__(self) -> None:
                self.sim_spec = ArenaSimSpec.from_cfg(Path(cfg_path))
                conf_str = (
                    f"nn_file_name={model_pt}:"
                    f"actor_num_simulation={sims}:"
                    f"actor_mcts_think_batch_size={think_batch_size}:"
                    f"actor_gumbel_sample_size={m_gumbel}:"
                    f"actor_sampled_action_size={k_int}:"
                    f"actor_sampled_root_action_size={k_root}:"
                    f"actor_sampled_root_apply_without_noise=true:"
                    f"actor_use_gumbel_noise=false:"
                    f"actor_use_dirichlet_noise=false:"
                    f"actor_select_action_by_count=true:actor_select_action_by_softmax_count=false:"
                    f"actor_resign_threshold=-1.0:program_quiet=true"
                )
                self.proc = subprocess.Popen(
                    [str(exe), "-mode", "console", "-conf_file", str(cfg_path), "-conf_str", conf_str],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    env=_make_subprocess_env(gpu_id),
                    bufsize=1,
                )
                self._has_last_value = None
                self._has_eval_value = None

        _W_CON = _TeacherConsole()
    atexit.register(_close_worker)


def _worker_relabel_chunk(
    chunk_idx: int,
    chunk_games: List[Tuple[int, str, int, List[Tuple[str, str]]]],
    out_chunk_path: str,
) -> Tuple[int, int, int, float]:
    """Relabel one chunk of games using the worker's persistent C++ process and atomically save .npz."""
    t0 = time.time()
    if _W_MODE == "relabel":
        assert _W_REL is not None
        relabel_map = _W_REL.run_chunk(chunk_games, stride=_W_STRIDE, min_tick=_W_MIN_TICK)
        data = _encode_relabel_chunk_features(
            _W_ENV,
            chunk_games,
            relabel_map,
            stride=_W_STRIDE,
            min_tick=_W_MIN_TICK,
            p_max=_W_P_MAX,
            f_side=_W_F_SIDE,
            p_cap=_W_P_CAP,
            f_cap=_W_F_CAP,
            num_pcts=_W_NUM_PCTS,
            in_c=_W_IN_C,
        )
    else:
        assert _W_CON is not None
        relabel_map = {}
        for gid, _sgf, seed, nodes in chunk_games:
            _W_ENV.reset_seed(seed)
            _W_CON.reset_seed(seed)
            n_ticks = len(nodes) // 2
            for t_num in range(n_ticks):
                if _W_ENV.is_terminal():
                    break
                if t_num >= _W_MIN_TICK and (t_num % _W_STRIDE == 0):
                    for player in (1, 2):
                        _W_ENV.set_turn(player)
                        if len(_W_ENV.legal_pair_actions()) <= 1:
                            continue
                        tok = _W_CON.reg_genmove_token(player)
                        lv = _W_CON.last_value()
                        v_mover = float(lv[0]) if lv else 0.0
                        v_p1 = v_mover if player == 1 else -v_mover
                        relabel_map[(gid, t_num, player)] = (tok, v_p1, f"{tok}:1.0")
                t1, t2 = nodes[2 * t_num][1], nodes[2 * t_num + 1][1]
                p1_t = [] if (not t1 or t1.upper() == "PASS") else [t1]
                p2_t = [] if (not t2 or t2.upper() == "PASS") else [t2]
                _W_ENV.step_simultaneous(p1_t, p2_t)
                _W_CON.step_simultaneous(p1_t, p2_t)
        data = _encode_relabel_chunk_features(
            _W_ENV,
            chunk_games,
            relabel_map,
            stride=_W_STRIDE,
            min_tick=_W_MIN_TICK,
            p_max=_W_P_MAX,
            f_side=_W_F_SIDE,
            p_cap=_W_P_CAP,
            f_cap=_W_F_CAP,
            num_pcts=_W_NUM_PCTS,
            in_c=_W_IN_C,
        )

    n_plies = int(len(data["val"]))
    tmp_path = out_chunk_path + ".tmp.npz"
    np.savez(tmp_path, **data)
    os.replace(tmp_path, out_chunk_path)
    return chunk_idx, len(chunk_games), n_plies, time.time() - t0


def _relabel_chunk_hub_gated(
    exe: Path,
    cfg_path: Path,
    model_pt: Path,
    chunk_games: List[Tuple[int, str, int, List[Tuple[str, str]]]],
    sims: int,
    stride: int,
    min_tick: int,
    parallel_slots: int,
    sp_threads: int,
    k_root: int,
    k_int: int,
    m_gumbel: int,
    gpu_id: int,
    hub_url: str,
    seed: int,
    mz_env,
    sc: Dict[str, int],
) -> Dict[str, np.ndarray]:
    """Run one chunk via a single-context `-mode relabel` process guarded by Hub `op_gate`."""
    conf_str = _relabel_conf_str(
        model_pt, sims, k_root, k_int, m_gumbel, parallel_slots, sp_threads, seed
    )
    relabel_map: Dict[Tuple[int, int, int], Tuple[str, float, str]] = {}
    tok = acquire_op_gate(hub_url, f"distill_relabel_s{sims}_g{chunk_games[0][0]}")
    try:
        proc = subprocess.Popen(
            [str(exe), "-conf_file", str(cfg_path), "-conf_str", conf_str, "-mode", "relabel"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=_make_subprocess_env(gpu_id),
        )

        def _feed() -> None:
            assert proc.stdin is not None
            for gid, sgf_line, _, _ in chunk_games:
                proc.stdin.write(f"relabel_sgf {gid} {stride} {min_tick} {sgf_line}\n")
            proc.stdin.write("flush\n")
            proc.stdin.flush()
            proc.stdin.close()

        feeder = threading.Thread(target=_feed, daemon=True)
        feeder.start()
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if line == "RELABEL_DONE":
                break
            if line.startswith("RELABEL "):
                parts = line.split(" ", 6)
                if len(parts) >= 7:
                    relabel_map[(int(parts[1]), int(parts[2]), int(parts[3]))] = (
                        parts[4],
                        float(parts[5]),
                        parts[6],
                    )
        feeder.join(timeout=30)
        rc = proc.wait(timeout=30)
        if rc != 0:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"-mode relabel exited {rc}: {err[:500]}")
    finally:
        release_op_gate(hub_url, tok)

    return _encode_relabel_chunk_features(
        mz_env,
        chunk_games,
        relabel_map,
        stride=stride,
        min_tick=min_tick,
        p_max=mz_env.max_planets(),
        f_side=mz_env.max_fleets_per_side(),
        p_cap=sc["p_cap"],
        f_cap=sc["f_cap"],
        num_pcts=sc["num_pcts"],
        in_c=sc["in_c"],
    )


def stage_relabel(args) -> None:
    t0 = time.time()
    mz_dir = Path(args.minizero_dir)
    exe = mz_dir / "build" / "galcon" / "minizero_galcon"
    assert exe.exists(), f"Missing MiniZero binary: {exe}"

    sgf_files = sorted(
        glob.glob(str(args.sgf_dir / "*.sgf")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]) if os.path.splitext(os.path.basename(p))[0].isdigit() else 0,
    )
    recent = sgf_files[-args.recent_sgf_files:] if args.recent_sgf_files > 0 else sgf_files
    games: List[Tuple[int, str, int, List[Tuple[str, str]]]] = []
    per_file = max(1, math.ceil(args.num_games / max(1, len(recent))))
    for fp in recent:
        c = 0
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("(;"):
                    continue
                m = SD_RE.search(line)
                if not m:
                    continue
                nodes = [(col, tok) for col, tok, _ in NODE_RE.findall(line)]
                if len(nodes) >= 40:
                    games.append((len(games), line, int(m.group(1)), nodes))
                    c += 1
                    if c >= per_file or len(games) >= args.num_games:
                        break
        if len(games) >= args.num_games:
            break
    assert games, f"No valid SGF games found in {args.sgf_dir}"

    is_gpu = args.gpu >= 0
    relabel_mode = args.relabel_mode
    use_hub_gate = bool(args.hub_url) and is_gpu and relabel_mode == "relabel"
    workers = 1 if use_hub_gate else max(1, int(args.workers))
    if args.sp_threads > 0:
        sp_threads = int(args.sp_threads)
    else:
        sp_threads = (4 if workers > 1 else 8) if is_gpu else 1
    if args.parallel_slots > 0:
        parallel_slots = int(args.parallel_slots)
    else:
        parallel_slots = (64 if workers > 1 else 128) if is_gpu else max(4, sp_threads * 4)
    think_bs = args.think_batch_size if args.think_batch_size > 0 else (8 if is_gpu else 1)

    chunk_games = max(1, int(args.chunk_games))
    chunks = [games[i:i + chunk_games] for i in range(0, len(games), chunk_games)]
    chunk_dir = Path(str(args.data_npz) + ".chunks")
    if args.no_resume and chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    pending = []
    resumed_chunks = 0
    resumed_games = 0
    resumed_plies = 0
    for idx, ch in enumerate(chunks):
        cp = chunk_dir / f"chunk_{idx:05d}.npz"
        if not args.no_resume and cp.exists():
            try:
                with np.load(str(cp)) as z:
                    resumed_plies += int(len(z["val"]))
                resumed_chunks += 1
                resumed_games += len(ch)
                continue
            except Exception:
                cp.unlink(missing_ok=True)
        pending.append((idx, ch, str(cp)))

    mode_desc = (
        f"relabel(slots={parallel_slots}, sp_threads={sp_threads}, hub_gate={'on' if use_hub_gate else 'off'})"
        if relabel_mode == "relabel"
        else f"console(think_bs={think_bs})"
    )
    print(
        f"[Step 4a] Relabeling {len(games)} games in {len(chunks)} chunks (chunk_games={chunk_games}, "
        f"stride={args.tick_stride}, min_tick={args.min_tick}, sims={args.sims}, {mode_desc}, "
        f"K_root={args.k_root}, K_int={args.k_int}, m={args.m_gumbel}, gpu={args.gpu}, workers={workers}) "
        f"[resumed {resumed_chunks}/{len(chunks)} chunks / {resumed_plies} plies]...",
        flush=True,
    )

    if pending:
        done_new_chunks = 0
        done_new_games = 0
        done_new_plies = 0
        t_run = time.time()

        if use_hub_gate:
            if str(mz_dir) not in sys.path:
                sys.path.insert(0, str(mz_dir))
            from build.galcon import minizero_py as mz_py

            assert mz_py.load_config_file(str(args.cfg))
            mz_env = mz_py.Environment()
            sc = _cfg_schema(args.cfg)
            for idx, ch, cp in pending:
                tc = time.time()
                data = _relabel_chunk_hub_gated(
                    exe=exe,
                    cfg_path=args.cfg,
                    model_pt=args.teacher_pt,
                    chunk_games=ch,
                    sims=args.sims,
                    stride=args.tick_stride,
                    min_tick=args.min_tick,
                    parallel_slots=parallel_slots,
                    sp_threads=sp_threads,
                    k_root=args.k_root,
                    k_int=args.k_int,
                    m_gumbel=args.m_gumbel,
                    gpu_id=args.gpu,
                    hub_url=args.hub_url,
                    seed=args.seed + idx,
                    mz_env=mz_env,
                    sc=sc,
                )
                tmp_path = cp + ".tmp.npz"
                np.savez(tmp_path, **data)
                os.replace(tmp_path, cp)
                dt_c = time.time() - tc
                n_p = int(len(data["val"]))
                done_new_chunks += 1
                done_new_games += len(ch)
                done_new_plies += n_p
                elapsed = max(1e-3, time.time() - t_run)
                tot_c = resumed_chunks + done_new_chunks
                tot_g = resumed_games + done_new_games
                tot_p = resumed_plies + done_new_plies
                plies_per_s = done_new_plies / elapsed
                rem_chunks = len(pending) - done_new_chunks
                eta_min = (elapsed / done_new_chunks) * rem_chunks / 60.0
                print(
                    f"[Step 4a] chunk {tot_c:4d}/{len(chunks)} (#{idx:04d}, {n_p} plies in {dt_c:.1f}s) | "
                    f"{tot_g}/{len(games)} games, {tot_p} plies | {plies_per_s:.1f} plies/s | ETA {eta_min:.1f}m",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(
                max_workers=min(workers, len(pending)),
                initializer=_init_worker,
                initargs=(
                    relabel_mode,
                    str(args.teacher_pt),
                    str(args.cfg),
                    args.sims,
                    args.k_root,
                    args.k_int,
                    args.m_gumbel,
                    think_bs,
                    parallel_slots,
                    sp_threads,
                    args.gpu,
                    args.tick_stride,
                    args.min_tick,
                    str(mz_dir),
                    args.seed,
                ),
            ) as ex:
                futs = [ex.submit(_worker_relabel_chunk, idx, ch, cp) for idx, ch, cp in pending]
                for fut in as_completed(futs):
                    c_idx, n_g, n_p, dt_c = fut.result()
                    done_new_chunks += 1
                    done_new_games += n_g
                    done_new_plies += n_p
                    elapsed = max(1e-3, time.time() - t_run)
                    tot_c = resumed_chunks + done_new_chunks
                    tot_g = resumed_games + done_new_games
                    tot_p = resumed_plies + done_new_plies
                    plies_per_s = done_new_plies / elapsed
                    rem_chunks = len(pending) - done_new_chunks
                    eta_min = (elapsed / done_new_chunks) * rem_chunks / 60.0
                    print(
                        f"[Step 4a] chunk {tot_c:4d}/{len(chunks)} (#{c_idx:04d}, {n_p} plies in {dt_c:.1f}s) | "
                        f"{tot_g}/{len(games)} games, {tot_p} plies | {plies_per_s:.1f} plies/s | ETA {eta_min:.1f}m",
                        flush=True,
                    )

    # Merge all saved chunks in deterministic order
    parts = []
    meta_keys: Dict[str, np.ndarray] = {}
    for idx in range(len(chunks)):
        cp = chunk_dir / f"chunk_{idx:05d}.npz"
        with np.load(str(cp)) as z:
            for mk in ("meta_p_cap", "meta_f_cap", "meta_num_pcts"):
                if mk in z.files and mk not in meta_keys:
                    meta_keys[mk] = z[mk].copy()
            if len(z["val"]) > 0:
                parts.append({k: z[k] for k in z.files if not k.startswith("meta_")})
    assert parts, "No relabeled plies collected!"
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()}
    merged.update(meta_keys)
    args.data_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = str(args.data_npz) + ".tmp.npz"
    np.savez(tmp_out, **merged)
    os.replace(tmp_out, str(args.data_npz))
    print(f"[Step 4a] Saved {len(merged['val'])} relabeled plies -> {args.data_npz} in {time.time() - t0:.1f}s", flush=True)
    if not args.keep_chunks:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def _build_param_groups(net: nn.Module, wd: float):
    decay, no_decay = [], []
    no_decay_ids = set()
    norm_types = (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm1d, nn.BatchNorm2d)
    if hasattr(nn, "RMSNorm"):
        norm_types = norm_types + (nn.RMSNorm,)
    for m in net.modules():
        if isinstance(m, norm_types):
            for p in m.parameters(recurse=False):
                no_decay_ids.add(id(p))
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in no_decay_ids or p.ndim < 2 or name.endswith(".bias") or "dist_slope" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _find_same_tick_pairs(feats: np.ndarray, p_cap: int) -> np.ndarray:
    """Return indices i where (i, i+1) are verified (P1, P2) plies of the exact same simultaneous tick."""
    n = len(feats)
    if n < 2:
        return np.zeros((0,), dtype=np.int64)
    ts = feats[:, -2, 0].astype(np.float32) - feats[:, -1, 0].astype(np.float32)
    cand = np.flatnonzero((ts[:-1] > 0.5) & (ts[1:] < -0.5))
    if len(cand) == 0:
        return cand
    p0 = feats[cand][:, [1, 2, 6, 10], :p_cap].astype(np.float32)
    p1 = feats[cand + 1][:, [1, 2, 6, 10], :p_cap].astype(np.float32)
    same = np.max(np.abs(p0 - p1), axis=(1, 2)) < 2e-2
    return cand[same].astype(np.int64)


def _as_int64_bitmask(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint64:
        return arr.view(np.int64).copy()
    return arr.astype(np.int64)


def stage_train(args) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if args.gpu < 0 else str(args.gpu)
    device = torch.device("cuda:0" if (args.gpu >= 0 and torch.cuda.is_available()) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.train_threads)

    ds = dict(np.load(str(args.data_npz)))
    N = int(len(ds["val"]))
    sc = _cfg_schema(args.cfg)
    p_max = sc["max_p"]
    f_side = sc["f_side"]
    n_slots = p_max + 2 * f_side
    c_dim = int(ds["feats"].shape[1])
    p_cap = int(ds["meta_p_cap"][0]) if "meta_p_cap" in ds else min(p_max, 20)
    f_cap = int(ds["meta_f_cap"][0]) if "meta_f_cap" in ds else max(0, (int(ds["feats"].shape[2]) - p_cap) // 2)
    p_copy = min(p_cap, p_max)
    f_copy = min(f_cap, f_side)

    soft_targets = args.target_mode == "soft"
    if soft_targets:
        assert "soft_tgt_cls" in ds and "soft_weight" in ds, (
            f"--target-mode soft requires soft_* arrays in {args.data_npz} (regenerate with -mode relabel)"
        )

    kv = _parse_cfg_kv(args.cfg)
    use_bf16 = (device.type == "cuda") and (not args.no_bf16) and (
        args.bf16 or kv.get("nn_use_bf16", "true").lower() in ("1", "true", "yes")
    )

    steps = args.steps if args.steps > 0 else max(200, int(round(args.epochs * N / float(args.batch_size))))
    antisym_lam = max(0.0, float(args.antisym_lambda))
    pair_starts = _find_same_tick_pairs(ds["feats"], p_cap) if antisym_lam > 0.0 else np.zeros((0,), dtype=np.int64)
    if antisym_lam > 0.0:
        assert len(pair_starts) > 0, "--antisym-lambda > 0 requires paired (P1, P2) simultaneous ticks in data_npz!"
        assert args.batch_size % 2 == 0, "--batch-size must be even when --antisym-lambda > 0"

    print(
        f"[Step 4b] Training full net on {N} relabeled plies ({steps} steps = {steps * args.batch_size / max(1, N):.2f} epochs, "
        f"target={args.target_mode}, bs={args.batch_size}, lr={args.lr}->{args.min_lr}, bf16={use_bf16}, "
        f"antisym_lam={antisym_lam} [pairs={len(pair_starts)}], "
        f"init={'scratch' if args.master_pkl is None else args.master_pkl.name}, dev={device})",
        flush=True,
    )

    tok = acquire_op_gate(args.hub_url, f"distill_train_{args.out_prefix.name}") if (device.type == "cuda" and args.hub_url) else None
    try:
        net = build_entity_net_from_cfg(args.cfg, minizero_dir=args.minizero_dir)
        if args.master_pkl is not None:
            snap = torch.load(str(args.master_pkl), map_location="cpu", weights_only=False)
            net.load_state_dict(snap[args.ckpt_key])
        else:
            snap = {}
        net.to(device)
        net.train()

        wd = float(kv.get("learner_weight_decay", "0.01"))
        opt_kwargs = {"lr": args.lr}
        if device.type == "cuda":
            opt_kwargs["fused"] = True
        opt = torch.optim.AdamW(_build_param_groups(net, wd=wd), **opt_kwargs)
        bit_masks_t = torch.from_numpy(BIT_MASKS_64.copy()).to(device)
        p_ids_t = torch.arange(64, dtype=torch.int32, device=device)
        rng = np.random.default_rng(args.seed)
        t0 = time.time()

        for step in range(1, steps + 1):
            prog = float(step - 1) / float(max(1, steps - 1))
            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            if antisym_lam > 0.0:
                n_pairs = args.batch_size // 2
                p_sel = pair_starts[rng.integers(0, len(pair_starts), size=n_pairs)]
                idxs = np.empty((args.batch_size,), dtype=np.int64)
                idxs[0::2] = p_sel
                idxs[1::2] = p_sel + 1
                theta_p = rng.uniform(0.0, 2.0 * math.pi, size=(n_pairs, 1)).astype(np.float32)
                flip_p = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n_pairs, 1))
                theta_np = np.repeat(theta_p, 2, axis=0)
                flip_np = np.repeat(flip_p, 2, axis=0)
            else:
                idxs = rng.integers(0, N, size=args.batch_size)
                theta_np = rng.uniform(0.0, 2.0 * math.pi, size=(len(idxs), 1)).astype(np.float32)
                flip_np = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(len(idxs), 1))

            B = len(idxs)
            cf = ds["feats"][idxs].astype(np.float32)
            state_np = np.zeros((B, c_dim, n_slots, 1), dtype=np.float32)
            state_np[:, :, :p_copy, 0] = cf[:, :, :p_copy]
            state_np[:, :, p_max:p_max + f_copy, 0] = cf[:, :, p_cap:p_cap + f_copy]
            state_np[:, :, p_max + f_side:p_max + f_side + f_copy, 0] = cf[:, :, p_cap + f_cap:p_cap + f_cap + f_copy]

            valid_p = state_np[:, 0, :p_copy, 0] > 0.5
            p_act = int(np.flatnonzero(valid_p.any(axis=0))[-1]) + 1 if valid_p.any() else 1
            valid_fo = state_np[:, 0, p_max:p_max + f_copy, 0] > 0.5
            f_own_act = int(np.flatnonzero(valid_fo.any(axis=0))[-1]) + 1 if valid_fo.any() else 0
            valid_fe = state_np[:, 0, p_max + f_side:p_max + f_side + f_copy, 0] > 0.5
            f_ene_act = int(np.flatnonzero(valid_fe.any(axis=0))[-1]) + 1 if valid_fe.any() else 0

            state_t = torch.from_numpy(state_np).to(device)
            theta = torch.from_numpy(theta_np).to(device)
            flip = torch.from_numpy(flip_np).to(device)
            c, s = torch.cos(theta), torch.sin(theta)
            x = state_t[:, 1, :, 0].clone()
            y = state_t[:, 2, :, 0].clone() * flip
            state_t[:, 1, :, 0] = x * c - y * s
            state_t[:, 2, :, 0] = x * s + y * c
            vx = state_t[:, 10, p_max:, 0].clone()
            vy = state_t[:, 11, p_max:, 0].clone() * flip
            state_t[:, 10, p_max:, 0] = vx * c - vy * s
            state_t[:, 11, p_max:, 0] = vx * s + vy * c

            val_tgt = torch.from_numpy(ds["val"][idxs].astype(np.float32)).unsqueeze(1).to(device)
            leg_pm = torch.from_numpy(_as_int64_bitmask(ds["leg_pm"][idxs])).to(device)
            leg_fm = torch.from_numpy(_as_int64_bitmask(ds["leg_fm"][idxs])).to(device)
            fl_tgt = torch.from_numpy(ds["fl_tgt"][idxs, :max(1, f_own_act)].astype(np.int32)).to(device)

            if soft_targets:
                st_cls = torch.from_numpy(ds["soft_tgt_cls"][idxs].astype(np.int64)).to(device)
                cand_tgt = torch.from_numpy(ds["soft_cand_tgt"][idxs].astype(np.int32)).to(device)
                cand_pct = torch.from_numpy(ds["soft_cand_pct"][idxs].astype(np.int64)).to(device)
                cand_pm = torch.from_numpy(_as_int64_bitmask(ds["soft_cand_pm"][idxs])).to(device)
                cand_fm = torch.from_numpy(_as_int64_bitmask(ds["soft_cand_fm"][idxs])).to(device)
                cand_w = torch.from_numpy(ds["soft_weight"][idxs].astype(np.float32)).to(device)
            else:
                tgt_cls = torch.from_numpy(ds["tgt_cls"][idxs].astype(np.int64)).to(device)
                cand_tgt = torch.from_numpy(ds["cand_tgt"][idxs].astype(np.int32)).unsqueeze(1).to(device)
                cand_pct = torch.from_numpy(ds["cand_pct"][idxs].astype(np.int64)).unsqueeze(1).to(device)
                cand_pm = torch.from_numpy(_as_int64_bitmask(ds["cand_pm"][idxs])).unsqueeze(1).to(device)
                cand_fm = torch.from_numpy(_as_int64_bitmask(ds["cand_fm"][idxs])).unsqueeze(1).to(device)
                cand_w = torch.ones((B, 1), dtype=torch.float32, device=device)

            p_masks = bit_masks_t[:p_act]
            pmask_bits = ((cand_pm.unsqueeze(-1) & p_masks) != 0).to(torch.float32)
            legal_p_base = (leg_pm.unsqueeze(-1) & p_masks) != 0
            cand_legal_p = legal_p_base.unsqueeze(1) & (p_ids_t[:p_act].view(1, 1, p_act) != cand_tgt.unsqueeze(-1))

            if f_own_act > 0:
                f_masks = bit_masks_t[:f_own_act]
                fmask_bits = ((cand_fm.unsqueeze(-1) & f_masks) != 0).to(torch.float32)
                legal_f_base = (leg_fm.unsqueeze(-1) & f_masks) != 0
                cand_legal_f = legal_f_base.unsqueeze(1) & (fl_tgt[:, :f_own_act].unsqueeze(1) != cand_tgt.unsqueeze(-1))
                sel_target = torch.cat([pmask_bits, fmask_bits], dim=-1)
                sel_legal = torch.cat([cand_legal_p, cand_legal_f], dim=-1).to(torch.float32)
            else:
                sel_target = pmask_bits
                sel_legal = cand_legal_p.to(torch.float32)

            cand_tgt_safe = cand_tgt.clamp_min(0)
            non_pass_w = (cand_tgt >= 0).to(torch.float32) * cand_w
            has_planet = (cand_pm != 0).to(torch.float32)
            turn_sign = state_t[:, -2, 0, 0] - state_t[:, -1, 0, 0]

            opt.zero_grad(set_to_none=True)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = net.forward_with_counts(state_t, p_act, f_own_act, f_ene_act)
            else:
                out = net.forward_with_counts(state_t, p_act, f_own_act, f_ene_act)

            if soft_targets:
                n_cls = out["policy_logit"].shape[-1]
                soft_dist = torch.zeros((B, n_cls), dtype=torch.float32, device=device)
                soft_dist.scatter_add_(1, st_cls.clamp(0, n_cls - 1), cand_w)
                log_p_tgt = F.log_softmax(out["policy_logit"].float(), dim=-1)
                loss_tgt = -(soft_dist * log_p_tgt).sum(dim=-1).mean()
            else:
                loss_tgt = F.cross_entropy(out["policy_logit"].float(), tgt_cls)

            # Continuous MCTS root V targets must use expectation MSE (NOT unimodal HL-Gauss KL) on bimodal cat21 heads.
            loss_val = F.mse_loss(out["value"].float(), val_tgt)

            legal_cnt = sel_legal.sum(dim=-1).clamp_min(1.0)
            ms_feat_f = out["ms_feat"].float()
            mix_m = int(getattr(net, "multiselect_mix_components", 1))
            if mix_m > 1 and hasattr(net, "score_multiselect_mix"):
                sel_logits_m, mix_logits = net.score_multiselect_mix(ms_feat_f, cand_tgt_safe, p_act, f_own_act)
                log_pi = F.log_softmax(mix_logits, dim=-1)
                lp_on = F.logsigmoid(sel_logits_m)
                lp_off = F.logsigmoid(-sel_logits_m)
                legal_f = sel_legal.unsqueeze(-1)
                sel_t = (sel_target > 0.5).unsqueeze(-1)
                log_p_raw = (torch.where(sel_t, lp_on, lp_off) * legal_f).sum(dim=2)
                log_p_empty = (lp_off * legal_f).sum(dim=2).clamp(max=-1e-7)
                log_p_nonempty = torch.log((-torch.expm1(log_p_empty)).clamp_min(1e-12))
                log_p_mask = torch.logsumexp(log_pi + (log_p_raw - log_p_nonempty), dim=-1)
                per_cand_sel = (-log_p_mask) / legal_cnt
            else:
                sel_logits = net.score_multiselect_sel(ms_feat_f, cand_tgt_safe, p_act, f_own_act)
                bce = F.binary_cross_entropy_with_logits(sel_logits, sel_target, reduction="none")
                per_cand_sel = (bce * sel_legal).sum(dim=-1) / legal_cnt
            loss_sel = (per_cand_sel * non_pass_w).sum(dim=-1).mean()

            pct_logits = net.score_multiselect_pct(ms_feat_f, cand_tgt_safe, pmask_bits)
            pct_lp = F.log_softmax(pct_logits, dim=-1)
            ce_pct = -torch.gather(pct_lp, -1, cand_pct.clamp(0, pct_lp.shape[-1] - 1).unsqueeze(-1)).squeeze(-1)
            loss_pct = (ce_pct * non_pass_w * has_planet).sum(dim=-1).mean()

            loss_asym_v = 0.0
            loss = loss_tgt + 1.0 * loss_sel + 0.5 * loss_pct + args.val_scale * loss_val
            if antisym_lam > 0.0:
                val_p1 = out["value"].float().squeeze(1)
                pair_mask = ((turn_sign[0::2] * turn_sign[1::2]) < -0.5).to(torch.float32)
                pair_diff = val_p1[0::2] - val_p1[1::2]
                loss_asym = ((pair_diff * pair_diff) * pair_mask).sum() / pair_mask.sum().clamp_min(1.0)
                loss = loss + antisym_lam * loss_asym
                loss_asym_v = float((pair_diff.detach().abs() * pair_mask).sum().item() / pair_mask.sum().clamp_min(1.0).item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()

            if step % max(1, steps // 5) == 0 or step == steps:
                asym_str = f" asym_mae={loss_asym_v:.4f}" if antisym_lam > 0.0 else ""
                print(
                    f"  step {step:4d}/{steps} lr={cur_lr:.2e} loss={loss.item():.4f} "
                    f"(tgt={loss_tgt.item():.3f} sel={loss_sel.item():.3f} pct={loss_pct.item():.3f} val={loss_val.item():.3f}{asym_str}) [{time.time() - t0:.1f}s]",
                    flush=True,
                )

        net.eval().to("cpu")
        args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
        pkl_path = args.out_prefix.with_suffix(".pkl")
        pt_path = args.out_prefix.with_suffix(".pt")
        out_snap = dict(snap)
        out_snap["network"] = net.state_dict()
        out_snap["distill_meta"] = {
            "master_pkl": str(args.master_pkl) if args.master_pkl is not None else None,
            "data_npz": str(args.data_npz),
            "target_mode": args.target_mode,
            "steps": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "min_lr": args.min_lr,
            "val_scale": args.val_scale,
            "antisym_lambda": antisym_lam,
            "grad_clip": args.grad_clip,
            "bf16": use_bf16,
        }
        torch.save(out_snap, str(pkl_path))
        torch.jit.script(net).save(str(pt_path))
        print(f"[Step 4b] Saved distilled checkpoint -> {pkl_path} & {pt_path}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    finally:
        release_op_gate(args.hub_url, tok)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 4a (Batched MCTS Relabel) + Stage 4b (Full-Net Distillation)")
    ap.add_argument("--stage", required=True, choices=["relabel", "train", "both"])
    ap.add_argument("--cfg", required=True, type=Path)
    ap.add_argument("--data-npz", required=True, type=Path)
    # Step 4a args
    ap.add_argument("--sgf-dir", type=Path)
    ap.add_argument("--teacher-pt", type=Path)
    ap.add_argument("--relabel-mode", default="relabel", choices=["relabel", "console"], help="Batched C++ -mode relabel (default) vs legacy -mode console")
    ap.add_argument("--num-games", type=int, default=4000)
    ap.add_argument("--recent-sgf-files", type=int, default=400)
    ap.add_argument("--tick-stride", type=int, default=8)
    ap.add_argument("--min-tick", type=int, default=4)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--k-root", type=int, default=16)
    ap.add_argument("--k-int", type=int, default=16)
    ap.add_argument("--m-gumbel", type=int, default=32)
    ap.add_argument("--parallel-slots", type=int, default=0, help="0=auto (64/worker if multi-worker GPU, 128 if 1-worker GPU, 4*threads on CPU)")
    ap.add_argument("--sp-threads", type=int, default=0, help="0=auto (4/worker if multi-worker GPU, 8 if 1-worker GPU, 1 on CPU)")
    ap.add_argument("--think-batch-size", type=int, default=0, help="Only for --relabel-mode console (0=auto: 8 GPU / 1 CPU)")
    ap.add_argument("--chunk-games", type=int, default=25, help="Games per saved checkpoint chunk")
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing chunk checkpoints")
    ap.add_argument("--keep-chunks", action="store_true", help="Keep chunk dir after merging data_npz")
    ap.add_argument("--workers", type=int, default=3, help="Concurrent relabel processes (e.g. 3 on Colab L4; forced to 1 when --hub-url is set)")
    ap.add_argument("--hub-url", default="", help="Optional local SP Cluster Hub URL (e.g. http://127.0.0.1:8788) for op_gate anti-TDR coordination")
    # Step 4b args
    ap.add_argument("--master-pkl", type=Path)
    ap.add_argument("--ckpt-key", default="network", choices=["network", "ema_network"])
    ap.add_argument("--out-prefix", type=Path)
    ap.add_argument("--target-mode", default="hard", choices=["hard", "soft"], help="hard=top-1 mode (default), soft=top-8 completed-Q P[...] distribution")
    ap.add_argument("--epochs", type=float, default=1.25)
    ap.add_argument("--steps", type=int, default=0, help="Override epoch-computed step count if >0")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--val-scale", type=float, default=0.1)
    ap.add_argument("--antisym-lambda", type=float, default=0.0, help="Paired (P1, P2) antisymmetry MSE loss weight (0.0 for 6L; A/B 0.0 vs 0.02 on 4L student distillation)")
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--bf16", action="store_true", help="Force BF16 autocast on CUDA")
    ap.add_argument("--no-bf16", action="store_true", help="Disable BF16 autocast on CUDA")
    ap.add_argument("--train-threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=-1, help="-1 for CPU-only (default)")
    ap.add_argument("--minizero-dir", type=Path, default=MINIZERO_ROOT)
    args = ap.parse_args()

    if args.stage in ("relabel", "both"):
        assert args.sgf_dir and args.teacher_pt, "--sgf-dir and --teacher-pt required for relabel"
        stage_relabel(args)
    if args.stage in ("train", "both"):
        assert args.out_prefix, "--out-prefix required for train (--master-pkl optional for fresh student distillation)"
        stage_train(args)


if __name__ == "__main__":
    main()
