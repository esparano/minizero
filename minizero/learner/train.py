#!/usr/bin/env python

import contextlib
import copy
import json
import math
import os
import platform
import sys
import threading
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from minizero.network.py.create_network import create_network
from tools.galcon_behavior_metrics import compute_sgf_action0_rate
from tools.tensorboard_logger import TensorBoardLogger

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None


class _GpuProcessLock:
    """Cross-process flock matching C++ minizero/network/gpu_lock.h (/dev/shm/minizero_gpu<id>.lock)."""

    _reg_lock = threading.Lock()
    _registry = {}

    @staticmethod
    def is_enabled():
        if _fcntl is None:
            return False
        v = os.environ.get("MINIZERO_GPU_LOCK")
        if v is not None:
            s = v.strip().lower()
            if s in ("0", "false", "off", "no"):
                return False
            if s in ("1", "true", "on", "yes"):
                return True
        return ("microsoft" in platform.release().lower()) or os.path.exists("/mnt/c/Windows/System32/nvidia-smi.exe")

    @staticmethod
    def resolve_path(device):
        custom = os.environ.get("MINIZERO_GPU_LOCK_PATH", "").strip()
        if custom:
            return custom
        idx = int(device.index) if (device is not None and device.index is not None) else 0
        idx = max(0, idx)
        gpu_tag = str(idx)
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cvd:
            toks = [t.strip() for t in cvd.split(",")]
            if idx < len(toks) and toks[idx]:
                safe = "".join(c for c in toks[idx] if c.isalnum() or c in ("-", "_"))
                if safe:
                    gpu_tag = safe
        if os.access("/dev/shm", os.W_OK):
            return f"/dev/shm/minizero_gpu{gpu_tag}.lock"
        return f"/tmp/minizero_gpu{gpu_tag}.lock"

    @classmethod
    def _get_entry(cls, path):
        with cls._reg_lock:
            entry = cls._registry.get(path)
            if entry is None:
                flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
                entry = {"mtx": threading.RLock(), "fd": os.open(path, flags, 0o666), "depth": 0}
                cls._registry[path] = entry
            return entry

    @classmethod
    @contextlib.contextmanager
    def hold(cls, device, sync_cuda=True):
        if device is None or device.type != "cuda" or not cls.is_enabled():
            yield False
            return
        entry = cls._get_entry(cls.resolve_path(device))
        entry["mtx"].acquire()
        if entry["depth"] == 0:
            _fcntl.flock(entry["fd"], _fcntl.LOCK_EX)
        entry["depth"] += 1
        try:
            yield True
        finally:
            is_outermost = (entry["depth"] == 1)
            if is_outermost and sync_cuda:
                torch.cuda.synchronize(device)
            entry["depth"] -= 1
            if is_outermost:
                _fcntl.flock(entry["fd"], _fcntl.LOCK_UN)
            entry["mtx"].release()


class _OpGpuPacer:
    """Rate-limits local WSL2 CUDA OP steps so Windows DWM/dxgkrnl never freezes.

    On WSL2 CUDA, back-to-back un-synced PyTorch training steps can saturate the
    WDDM GPU queue and freeze the Windows desktop for 10-30s. Draining the CUDA
    stream and sleeping briefly between steps guarantees regular idle GPU windows
    for Windows display/apps. Controlled live via ~/.local/share/minizero_cluster/op_throttle.json
    or env vars MINIZERO_OP_STEP_SLEEP_MS / MINIZERO_OP_MAX_GPU_DUTY.
    No-op by default on native Linux / Colab.
    """

    def __init__(self):
        self._is_wsl2 = ("microsoft" in platform.release().lower()) or os.path.exists("/mnt/c/Windows/System32/nvidia-smi.exe")
        env_sleep = os.environ.get("MINIZERO_OP_STEP_SLEEP_MS")
        env_duty = os.environ.get("MINIZERO_OP_MAX_GPU_DUTY")
        self._default_sleep_ms = float(env_sleep) if env_sleep is not None else (15.0 if self._is_wsl2 else 0.0)
        self._default_duty = float(env_duty) if env_duty is not None else (0.85 if self._is_wsl2 else 1.0)
        self._throttle_path = Path.home() / ".local" / "share" / "minizero_cluster" / "op_throttle.json"
        self._last_check = 0.0
        self._last_mtime = -1.0
        self.step_sleep_ms = self._default_sleep_ms
        self.max_gpu_duty = self._default_duty
        self.pause_op = False
        self._refresh(force=True)

    def _refresh(self, force=False):
        now = time.monotonic()
        if not force and (now - self._last_check) < 1.0:
            return
        self._last_check = now
        try:
            st = self._throttle_path.stat()
            if st.st_mtime != self._last_mtime:
                self._last_mtime = st.st_mtime
                data = json.loads(self._throttle_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.step_sleep_ms = max(0.0, min(500.0, float(data.get("step_sleep_ms", self._default_sleep_ms))))
                    self.max_gpu_duty = max(0.1, min(1.0, float(data.get("max_gpu_duty", self._default_duty))))
                    self.pause_op = bool(data.get("pause_op", False))
        except OSError:
            if self._last_mtime != -1.0:
                self._last_mtime = -1.0
                self.step_sleep_ms = self._default_sleep_ms
                self.max_gpu_duty = self._default_duty
                self.pause_op = False
        except Exception:
            pass

    def after_step(self, device, step_dt, already_synced=False):
        self._refresh()
        while self.pause_op:
            if device.type == "cuda" and not already_synced:
                with _GpuProcessLock.hold(device, sync_cuda=True):
                    pass
                already_synced = True
            time.sleep(0.25)
            self._refresh(force=True)
        if device.type != "cuda":
            return
        if self.step_sleep_ms <= 0.0 and self.max_gpu_duty >= 0.999:
            return
        if not already_synced:
            torch.cuda.synchronize()
        sleep_s = self.step_sleep_ms / 1000.0
        if self.max_gpu_duty < 0.999:
            duty_sleep = max(0.0, float(step_dt) * (1.0 - self.max_gpu_duty) / self.max_gpu_duty)
            if duty_sleep > sleep_s:
                sleep_s = duty_sleep
        if sleep_s > 0.25:
            sleep_s = 0.25
        if sleep_s > 0.0:
            time.sleep(sleep_s)


_OP_GPU_PACER = _OpGpuPacer()


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs, flush=True)


def _bucket_entity_p(p_act, p_max):
    if p_act <= 6:
        return min(6, p_max)
    if p_act <= 8:
        return min(8, p_max)
    if p_act <= 16:
        return min(16, p_max)
    if p_act <= 20:
        return min(20, p_max)
    if p_act <= 26:
        return min(26, p_max)
    if p_act <= 32:
        return min(32, p_max)
    if p_act <= 48:
        return min(48, p_max)
    return p_max


def _bucket_entity_f(f_act, f_side):
    if f_act <= 0:
        return 0
    if f_act <= 8:
        return min(8, f_side)
    if f_act <= 16:
        return min(16, f_side)
    if f_act <= 32:
        return min(32, f_side)
    return f_side


class MinizeroDadaLoader:
    def __init__(self, conf_file_name):
        self.data_loader = py.DataLoader(conf_file_name)
        self.data_loader.initialize()
        self.data_list = []
        self._ms_device_consts = {}
        self.value_accumulator = np.ones(1) if py.get_nn_discrete_value_size() == 1 else np.arange(-int(py.get_nn_discrete_value_size() / 2), int(py.get_nn_discrete_value_size() / 2) + 1)
        self.num_send_pcts = py.get_nn_num_send_pcts() if hasattr(py, "get_nn_num_send_pcts") else 1
        self.pair_action_size = py.get_nn_pair_action_size() if hasattr(py, "get_nn_pair_action_size") else py.get_nn_action_size()
        self.use_multiselect = (
            hasattr(py, "get_env_galcon_enable_multiselect")
            and bool(py.get_env_galcon_enable_multiselect())
            and py.get_nn_type_name() == "alphazero"
        )
        self.use_pct_head = (not self.use_multiselect) and (self.num_send_pcts > 1 and py.get_nn_type_name() == "alphazero")
        sampled_k = py.get_sampled_action_size() if hasattr(py, "get_sampled_action_size") else 16
        self.pct_max_pairs = max(16, int(sampled_k))
        self.ms_max_cands = max(8, int(sampled_k))
        self.entity_slice_mode = py.get_nn_entity_slice_mode() if hasattr(py, "get_nn_entity_slice_mode") else "legacy"
        self.entity_max_planets = py.get_env_galcon_max_planets() if hasattr(py, "get_env_galcon_max_planets") else 64
        self.entity_max_fleets_per_side = py.get_env_galcon_max_fleets_per_side() if hasattr(py, "get_env_galcon_max_fleets_per_side") else 50
        self.is_entity_obs = (
            hasattr(py, "get_env_galcon_obs_mode")
            and str(py.get_env_galcon_obs_mode()).lower() == "entity"
            and py.get_nn_input_channel_height() == self.entity_max_planets + 2 * self.entity_max_fleets_per_side
        )
        aux_own_s = float(py.get_aux_ownership_loss_scale()) if hasattr(py, "get_aux_ownership_loss_scale") else 0.0
        aux_prod_s = float(py.get_aux_prod_share_loss_scale()) if hasattr(py, "get_aux_prod_share_loss_scale") else 0.0
        self.use_aux_heads = (
            (aux_own_s > 0.0 or aux_prod_s > 0.0)
            and self.is_entity_obs
            and (
                (self.use_pct_head and hasattr(self.data_loader, "sample_data_pct_aux"))
                or (self.use_multiselect and hasattr(self.data_loader, "sample_data_ms_aux"))
            )
        )
        self.aux_num_horizons = 3

        # Double-buffered host arrays allow the C++ DataLoader slave threads to fill slot (1 - s)
        # asynchronously while the main thread transfers/trains on slot s (zero Python threads,
        # avoiding CPython cyclic-GC races with PyTorch autograd during loss.backward()).
        self._buffer_slots = [self._alloc_sample_buffers(), self._alloc_sample_buffers()]
        self._empty_f32 = np.empty(0, dtype=np.float32)

        # Expose slot 0 attributes for backwards compatibility.
        slot0 = self._buffer_slots[0]
        self.sampled_index = slot0["sampled_index"]
        self.features = slot0["features"]
        self.loss_scale = slot0["loss_scale"]
        self.action_features = slot0["action_features"]
        self.policy = slot0["policy"]
        self.value = slot0["value"]
        self.reward = slot0["reward"]

    def _alloc_sample_buffers(self):
        bs = py.get_batch_size()
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        features = np.zeros(bs * py.get_nn_num_input_channels() * py.get_nn_input_channel_height() * py.get_nn_input_channel_width(), dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        pct_pair_idx = None
        pct_pair_weight = None
        pct_target = None
        aux_own = None
        aux_prod_share = None
        ms_cand_tgt = None
        ms_cand_pct = None
        ms_cand_pmask = None
        ms_cand_fmask = None
        ms_cand_weight = None
        ms_legal_pmask = None
        ms_legal_fmask = None
        ms_fleet_tgt = None
        if py.get_nn_type_name() == "alphazero":
            action_features = None
            pol_dim = self.pair_action_size if (self.use_pct_head or self.use_multiselect) else py.get_nn_action_size()
            policy = np.zeros(bs * pol_dim, dtype=np.float32)
            value = np.zeros(bs * py.get_nn_discrete_value_size(), dtype=np.float32)
            reward = None
            if self.use_pct_head:
                pct_pair_idx = np.zeros(bs * self.pct_max_pairs, dtype=np.int32)
                pct_pair_weight = np.zeros(bs * self.pct_max_pairs, dtype=np.float32)
                pct_target = np.zeros(bs * self.pct_max_pairs * self.num_send_pcts, dtype=np.float32)
            if self.use_multiselect:
                ms_cand_tgt = np.full(bs * self.ms_max_cands, -1, dtype=np.int32)
                ms_cand_pct = np.zeros(bs * self.ms_max_cands, dtype=np.int32)
                ms_cand_pmask = np.zeros(bs * self.ms_max_cands, dtype=np.uint64)
                ms_cand_fmask = np.zeros(bs * self.ms_max_cands, dtype=np.uint64)
                ms_cand_weight = np.zeros(bs * self.ms_max_cands, dtype=np.float32)
                ms_legal_pmask = np.zeros(bs, dtype=np.uint64)
                ms_legal_fmask = np.zeros(bs, dtype=np.uint64)
                ms_fleet_tgt = np.full(bs * self.entity_max_fleets_per_side, -1, dtype=np.int32)
            if self.use_aux_heads:
                aux_own = np.full(bs * self.entity_max_planets * self.aux_num_horizons, -1, dtype=np.int8)
                aux_prod_share = np.full(bs * self.aux_num_horizons, 0.5, dtype=np.float32)
        else:
            action_features = np.zeros(bs * py.get_muzero_unrolling_step() * py.get_nn_num_action_feature_channels()
                                       * py.get_nn_hidden_channel_height() * py.get_nn_hidden_channel_width(), dtype=np.float32)
            policy = np.zeros(bs * (py.get_muzero_unrolling_step() + 1) * py.get_nn_action_size(), dtype=np.float32)
            value = np.zeros(bs * (py.get_muzero_unrolling_step() + 1) * py.get_nn_discrete_value_size(), dtype=np.float32)
            reward = np.zeros(bs * py.get_muzero_unrolling_step() * py.get_nn_discrete_value_size(), dtype=np.float32)
        return {
            "sampled_index": sampled_index,
            "features": features,
            "loss_scale": loss_scale,
            "action_features": action_features,
            "policy": policy,
            "value": value,
            "reward": reward,
            "pct_pair_idx": pct_pair_idx,
            "pct_pair_weight": pct_pair_weight,
            "pct_target": pct_target,
            "aux_own": aux_own,
            "aux_prod_share": aux_prod_share,
            "ms_cand_tgt": ms_cand_tgt,
            "ms_cand_pct": ms_cand_pct,
            "ms_cand_pmask": ms_cand_pmask,
            "ms_cand_fmask": ms_cand_fmask,
            "ms_cand_weight": ms_cand_weight,
            "ms_legal_pmask": ms_legal_pmask,
            "ms_legal_fmask": ms_legal_fmask,
            "ms_fleet_tgt": ms_fleet_tgt,
        }

    def close(self):
        if hasattr(self.data_loader, "finish_sample_data"):
            self.data_loader.finish_sample_data()

    def load_data(self, training_dir, start_iter, end_iter):
        for i in range(start_iter, end_iter + 1):
            file_name = f"{training_dir}/sgf/{i}.sgf"
            if file_name in self.data_list:
                continue
            self.data_loader.load_data_from_file(file_name)
            self.data_list.append(file_name)
            while len(self.data_list) > py.get_zero_replay_buffer():
                self.data_list.pop(0)

    @staticmethod
    def _to_device(array, shape, device):
        is_cuda = (isinstance(device, torch.device) and device.type == "cuda") or (isinstance(device, str) and device.startswith("cuda"))
        if is_cuda:
            # Copy directly to GPU without per-step pin_memory() (avoids WSL2 WDDM cudaHostAlloc overhead
            # on 4+ MB policy batches while keeping the copy completed before the next in-place sample_data).
            return torch.from_numpy(array).view(*shape).to(device)
        return torch.from_numpy(array.copy()).view(*shape).to(device)

    def _slot_args(self, slot_idx):
        buf = self._buffer_slots[slot_idx]
        return (
            buf["features"],
            self._empty_f32 if buf["action_features"] is None else buf["action_features"],
            buf["policy"],
            buf["value"],
            self._empty_f32 if buf["reward"] is None else buf["reward"],
            buf["loss_scale"],
            buf["sampled_index"],
        )

    def _sample_raw(self, slot_idx):
        if self.use_multiselect:
            buf = self._buffer_slots[slot_idx]
            ms_args = (
                buf["ms_cand_tgt"],
                buf["ms_cand_pct"],
                buf["ms_cand_pmask"],
                buf["ms_cand_fmask"],
                buf["ms_cand_weight"],
                buf["ms_legal_pmask"],
                buf["ms_legal_fmask"],
                buf["ms_fleet_tgt"],
                self.ms_max_cands,
            )
            if self.use_aux_heads:
                self.data_loader.sample_data_ms_aux(
                    *self._slot_args(slot_idx),
                    *ms_args,
                    buf["aux_own"],
                    buf["aux_prod_share"],
                )
            else:
                self.data_loader.sample_data_ms(*self._slot_args(slot_idx), *ms_args)
            return buf
        if self.use_pct_head:
            buf = self._buffer_slots[slot_idx]
            if self.use_aux_heads:
                self.data_loader.sample_data_pct_aux(
                    *self._slot_args(slot_idx),
                    buf["pct_pair_idx"],
                    buf["pct_pair_weight"],
                    buf["pct_target"],
                    self.pct_max_pairs,
                    buf["aux_own"],
                    buf["aux_prod_share"],
                )
            else:
                self.data_loader.sample_data_pct(
                    *self._slot_args(slot_idx),
                    buf["pct_pair_idx"],
                    buf["pct_pair_weight"],
                    buf["pct_target"],
                    self.pct_max_pairs,
                )
            return buf
        self.data_loader.sample_data(*self._slot_args(slot_idx))
        return self._buffer_slots[slot_idx]

    def _start_sample_raw(self, slot_idx):
        if self.use_multiselect:
            buf = self._buffer_slots[slot_idx]
            ms_args = (
                buf["ms_cand_tgt"],
                buf["ms_cand_pct"],
                buf["ms_cand_pmask"],
                buf["ms_cand_fmask"],
                buf["ms_cand_weight"],
                buf["ms_legal_pmask"],
                buf["ms_legal_fmask"],
                buf["ms_fleet_tgt"],
                self.ms_max_cands,
            )
            if self.use_aux_heads:
                self.data_loader.start_sample_data_ms_aux(
                    *self._slot_args(slot_idx),
                    *ms_args,
                    buf["aux_own"],
                    buf["aux_prod_share"],
                )
            else:
                self.data_loader.start_sample_data_ms(*self._slot_args(slot_idx), *ms_args)
            return
        if self.use_pct_head:
            buf = self._buffer_slots[slot_idx]
            if self.use_aux_heads:
                self.data_loader.start_sample_data_pct_aux(
                    *self._slot_args(slot_idx),
                    buf["pct_pair_idx"],
                    buf["pct_pair_weight"],
                    buf["pct_target"],
                    self.pct_max_pairs,
                    buf["aux_own"],
                    buf["aux_prod_share"],
                )
            else:
                self.data_loader.start_sample_data_pct(
                    *self._slot_args(slot_idx),
                    buf["pct_pair_idx"],
                    buf["pct_pair_weight"],
                    buf["pct_target"],
                    self.pct_max_pairs,
                )
            return
        self.data_loader.start_sample_data(*self._slot_args(slot_idx))

    def _pack_batch(self, buf, device):
        bs = py.get_batch_size()
        in_c = py.get_nn_num_input_channels()
        in_h = py.get_nn_input_channel_height()
        in_w = py.get_nn_input_channel_width()
        entity_counts = None
        if self.is_entity_obs and self.entity_slice_mode in ("exact", "bucket"):
            feat_np = buf["features"].reshape(bs, in_c, in_h, in_w)
            valid_ch = feat_np[:, 0, :, 0] > 0.5
            p_max = self.entity_max_planets
            f_side = self.entity_max_fleets_per_side
            p_any = valid_ch[:, :p_max].any(axis=0)
            p_act = int(np.flatnonzero(p_any)[-1]) + 1 if p_any.any() else 1
            fo_any = valid_ch[:, p_max:p_max + f_side].any(axis=0)
            f_own_act = int(np.flatnonzero(fo_any)[-1]) + 1 if fo_any.any() else 0
            fe_any = valid_ch[:, p_max + f_side:p_max + 2 * f_side].any(axis=0)
            f_ene_act = int(np.flatnonzero(fe_any)[-1]) + 1 if fe_any.any() else 0
            if self.entity_slice_mode == "bucket":
                p_act = _bucket_entity_p(p_act, p_max)
                f_own_act = _bucket_entity_f(f_own_act, f_side)
                f_ene_act = _bucket_entity_f(f_ene_act, f_side)
            entity_counts = (p_act, f_own_act, f_ene_act)
        with _GpuProcessLock.hold(device if isinstance(device, torch.device) else torch.device(device)):
            features = self._to_device(
                buf["features"],
                (bs, in_c, in_h, in_w),
                device,
            )
            action_features = None if buf["action_features"] is None else self._to_device(
                buf["action_features"],
                (bs, -1, py.get_nn_num_action_feature_channels(), py.get_nn_hidden_channel_height(), py.get_nn_hidden_channel_width()),
                device,
            )
            pol_dim = self.pair_action_size if (self.use_pct_head or self.use_multiselect) else py.get_nn_action_size()
            policy = self._to_device(buf["policy"], (bs, -1, pol_dim), device)
            value = self._to_device(buf["value"], (bs, -1, py.get_nn_discrete_value_size()), device)
            reward = None if buf["reward"] is None else self._to_device(buf["reward"], (bs, -1, py.get_nn_discrete_value_size()), device)
            scaled_loss = (buf["loss_scale"] / np.amax(buf["loss_scale"])).astype(np.float32, copy=False)
            loss_scale = self._to_device(scaled_loss, (bs,), device)
            sampled_index = buf["sampled_index"].copy()
            pct_batch = None
            if self.use_pct_head:
                pct_pair_idx = self._to_device(buf["pct_pair_idx"], (bs, self.pct_max_pairs), device)
                pct_pair_weight = self._to_device(buf["pct_pair_weight"], (bs, self.pct_max_pairs), device)
                pct_target = self._to_device(buf["pct_target"], (bs, self.pct_max_pairs, self.num_send_pcts), device)
                pct_batch = (pct_pair_idx, pct_pair_weight, pct_target)
            aux_batch = None
            if self.use_aux_heads:
                aux_own = self._to_device(buf["aux_own"], (bs, self.entity_max_planets, self.aux_num_horizons), device)
                aux_prod_share = self._to_device(buf["aux_prod_share"], (bs, self.aux_num_horizons), device)
                aux_batch = (aux_own, aux_prod_share)
            ms_batch = None
            if self.use_multiselect:
                k_c = self.ms_max_cands
                p_act_u = entity_counts[0] if entity_counts is not None else self.entity_max_planets
                f_own_u = entity_counts[1] if entity_counts is not None else self.entity_max_fleets_per_side
                dev_key = str(device)
                consts = self._ms_device_consts.get(dev_key)
                if consts is None:
                    bit_masks_np = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64)).view(np.int64)
                    bit_masks_t = torch.from_numpy(bit_masks_np.copy()).to(device)
                    p_ids_t = torch.arange(64, dtype=torch.int32, device=device)
                    consts = (bit_masks_t, p_ids_t)
                    self._ms_device_consts[dev_key] = consts
                bit_masks_t, p_ids_t = consts

                cand_tgt = self._to_device(buf["ms_cand_tgt"], (bs, k_c), device)
                cand_pct = self._to_device(buf["ms_cand_pct"], (bs, k_c), device)
                cand_weight = self._to_device(buf["ms_cand_weight"], (bs, k_c), device)
                cand_pm = self._to_device(buf["ms_cand_pmask"].view(np.int64), (bs, k_c), device)
                legal_pm = self._to_device(buf["ms_legal_pmask"].view(np.int64), (bs,), device)

                p_masks = bit_masks_t[:p_act_u]
                pmask_bits = ((cand_pm.unsqueeze(-1) & p_masks) != 0).to(torch.float32)
                legal_p_base = (legal_pm.unsqueeze(-1) & p_masks) != 0
                cand_legal_p = legal_p_base.unsqueeze(1) & (p_ids_t[:p_act_u].view(1, 1, p_act_u) != cand_tgt.unsqueeze(-1))
                sel_n_planets = pmask_bits.sum(dim=-1)

                if f_own_u > 0:
                    cand_fm = self._to_device(buf["ms_cand_fmask"].view(np.int64), (bs, k_c), device)
                    legal_fm = self._to_device(buf["ms_legal_fmask"].view(np.int64), (bs,), device)
                    fleet_tgt_full = buf["ms_fleet_tgt"].reshape(bs, self.entity_max_fleets_per_side)
                    fleet_tgt_slice = np.ascontiguousarray(fleet_tgt_full[:, :f_own_u])
                    fleet_tgt = self._to_device(fleet_tgt_slice, (bs, f_own_u), device)

                    f_masks = bit_masks_t[:f_own_u]
                    fmask_bits = ((cand_fm.unsqueeze(-1) & f_masks) != 0).to(torch.float32)
                    legal_f_base = (legal_fm.unsqueeze(-1) & f_masks) != 0
                    cand_legal_f = legal_f_base.unsqueeze(1) & (fleet_tgt.unsqueeze(1) != cand_tgt.unsqueeze(-1))
                    sel_target = torch.cat([pmask_bits, fmask_bits], dim=-1)
                    sel_legal = torch.cat([cand_legal_p, cand_legal_f], dim=-1).to(torch.float32)
                    sel_n_fleets = fmask_bits.sum(dim=-1)
                else:
                    sel_target = pmask_bits
                    sel_legal = cand_legal_p.to(torch.float32)
                    sel_n_fleets = torch.zeros((bs, k_c), dtype=torch.float32, device=device)

                has_planet_send = (cand_pm != 0).to(torch.float32)
                ms_batch = (
                    cand_tgt,
                    cand_pct,
                    cand_weight,
                    pmask_bits,
                    sel_target,
                    sel_legal,
                    has_planet_send,
                    sel_n_planets,
                    sel_n_fleets,
                    p_act_u,
                    f_own_u,
                )
        return features, action_features, policy, value, reward, loss_scale, sampled_index, pct_batch, entity_counts, aux_batch, ms_batch

    def sample_data(self, device='cpu'):
        return self._pack_batch(self._sample_raw(0), device)

    def iter_batches(self, num_steps, device='cpu', prefetch=True):
        """Yield exactly num_steps sampled batches, optionally prefetching 1 batch ahead in C++.

        Triggers C++ DataLoader slave threads via start_sample_data/finish_sample_data on
        alternating host buffer slots without spawning any extra Python threads. Calls occur
        strictly sequentially and exactly num_steps times so C++ PRNG progression is identical
        to synchronous sampling. Must not be used with prioritized replay (PER) where step i+1
        depends on step i's update_priority().
        """
        if num_steps <= 0:
            return
        can_async = hasattr(self.data_loader, "start_sample_data") and hasattr(self.data_loader, "finish_sample_data")
        if not prefetch or not can_async or num_steps == 1:
            for _ in range(num_steps):
                yield self.sample_data(device)
            return

        slot = 0
        self._start_sample_raw(slot)
        pending = True
        try:
            for step in range(num_steps):
                self.data_loader.finish_sample_data()
                pending = False
                buf = self._buffer_slots[slot]
                if step + 1 < num_steps:
                    slot = 1 - slot
                    self._start_sample_raw(slot)
                    pending = True
                yield self._pack_batch(buf, device)
        finally:
            if pending:
                self.data_loader.finish_sample_data()

    def update_priority(self, sampled_index, batch_values):
        batch_values = (batch_values * self.value_accumulator).sum(axis=1)
        self.data_loader.update_priority(sampled_index, batch_values)


_NO_DECAY_MODULE_TYPES = tuple(
    t for t in (
        nn.LayerNorm,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
        getattr(nn, "RMSNorm", None),
    )
    if t is not None
)


def _build_optimizer_param_groups(network, weight_decay):
    """Split trainable parameters into decay (2D+ weight matrices) and no_decay
    (norm weights, biases, 1D params, and learned attention distance slopes)."""
    no_decay_param_ids = set()
    for module in network.modules():
        if isinstance(module, _NO_DECAY_MODULE_TYPES):
            for p in module.parameters(recurse=False):
                no_decay_param_ids.add(id(p))

    decay_params = []
    no_decay_params = []
    seen = set()
    for name, p in network.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if (
            id(p) in no_decay_param_ids
            or p.ndim < 2
            or name.endswith(".bias")
            or "dist_slope" in name
        ):
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = []
    if decay_params:
        groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        groups.append({"params": no_decay_params, "weight_decay": 0.0})
    return groups


def _load_optimizer_state_compat(optimizer, network, opt_state):
    """Load optimizer state_dict, seamlessly migrating legacy 1-group snapshots
    into 2-group (decay / no_decay) optimizers without losing Adam moments."""
    src_groups = opt_state.get("param_groups", [])
    dst_groups = optimizer.param_groups
    if len(src_groups) == len(dst_groups):
        optimizer.load_state_dict(opt_state)
        return False

    if len(src_groups) == 1 and len(dst_groups) >= 2:
        old_trainable = []
        seen = set()
        for p in network.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                old_trainable.append(p)
        old_pids = src_groups[0].get("params", [])
        if len(old_trainable) == len(old_pids):
            id_to_old_pid = {id(p): pid for p, pid in zip(old_trainable, old_pids)}
            old_state = opt_state.get("state", {})
            migrated = optimizer.state_dict()
            new_state = {}
            for g_idx, pg in enumerate(dst_groups):
                new_pids = migrated["param_groups"][g_idx]["params"]
                for p, new_pid in zip(pg["params"], new_pids):
                    old_pid = id_to_old_pid.get(id(p))
                    if old_pid is not None and old_pid in old_state:
                        new_state[new_pid] = old_state[old_pid]
            migrated["state"] = new_state
            optimizer.load_state_dict(migrated)
            return True

    optimizer.load_state_dict(opt_state)
    return False


_EMA_MAX_DECAY = 1.0 - 1e-6


def _sanitize_ema_decay(decay):
    d = float(decay)
    if not math.isfinite(d) or d <= 0.0:
        return 0.0
    return min(d, _EMA_MAX_DECAY)


def _unwrap_network(network):
    while True:
        if isinstance(network, nn.DataParallel):
            network = network.module
        elif hasattr(network, "_orig_mod"):
            network = network._orig_mod
        else:
            return network


def _save_torchscript_atomic(module, pt_path, pid):
    pt_tmp = f"{pt_path}.tmp.{pid}"
    torch.jit.script(module).save(pt_tmp)
    os.replace(pt_tmp, pt_path)


class Model:
    def __init__(self):
        self.training_step = 0
        self.network = None
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu" and not os.environ.get("OMP_NUM_THREADS"):
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.optimizer = None
        self.scheduler = None
        self.compile_mode = ""
        self.train_forward = None
        self.train_forward_with_counts = None
        self.seen_entity_shapes = set()
        self.nan_guard_skips = 0
        self.nan_guard_consec = 0
        self.nan_guard_disable_bf16 = False
        self.nan_guard_disable_compile = False
        self.ema_network = None
        self.ema_updates = 0
        self.ema_decay = 0.0
        self.ema_use_warmup = True
        self.ema_export_as_pt = False

    def _init_ema_network(self, base_net, snapshot=None, model_file=""):
        if self.ema_decay <= 0.0:
            self.ema_network = None
            self.ema_updates = 0
            return

        # Always clone unwrapped FP32 base module (preserving integer buffers) before DataParallel / torch.compile
        ema_net = copy.deepcopy(_unwrap_network(base_net)).float().to(self.device)
        ema_net.eval()
        ema_net.requires_grad_(False)
        self.ema_network = ema_net

        if snapshot is not None and 'ema_network' in snapshot:
            self.ema_network.load_state_dict(snapshot['ema_network'])
            self.ema_network.eval()
            self.ema_network.requires_grad_(False)
            self.ema_updates = int(snapshot.get('ema_updates', 0))
            eprint(
                f"[Model] Loaded EMA shadow weights from {model_file} "
                f"(decay={self.ema_decay}, warmup={self.ema_use_warmup}, "
                f"export_as_pt={self.ema_export_as_pt}, updates={self.ema_updates})"
            )
        elif model_file:
            self.ema_updates = 0
            eprint(
                f"[Model] Legacy checkpoint {model_file} has no 'ema_network'; "
                f"initialized EMA shadow weights from live network "
                f"(decay={self.ema_decay}, warmup={self.ema_use_warmup}, "
                f"export_as_pt={self.ema_export_as_pt}, updates=0)"
            )
        else:
            self.ema_updates = 0
            eprint(
                f"[Model] Enabled EMA shadow weights "
                f"(decay={self.ema_decay}, warmup={self.ema_use_warmup}, "
                f"export_as_pt={self.ema_export_as_pt})"
            )

    def get_ema_effective_decay(self):
        if self.ema_decay <= 0.0:
            return 0.0
        if self.ema_use_warmup:
            n = float(self.ema_updates)
            return min(self.ema_decay, (1.0 + n) / (10.0 + n))
        return self.ema_decay

    def update_ema(self):
        if self.ema_network is None or self.ema_decay <= 0.0:
            return
        base_net = _unwrap_network(self.network)
        eff_decay = self.get_ema_effective_decay()
        one_minus_decay = 1.0 - eff_decay
        with torch.no_grad():
            for ema_p, live_p in zip(self.ema_network.parameters(), base_net.parameters()):
                src = live_p.detach()
                if ema_p.is_floating_point():
                    if src.dtype != ema_p.dtype or src.device != ema_p.device:
                        src = src.to(device=ema_p.device, dtype=ema_p.dtype)
                    ema_p.mul_(eff_decay).add_(src, alpha=one_minus_decay)
                else:
                    ema_p.copy_(src.to(device=ema_p.device))
            for ema_b, live_b in zip(self.ema_network.buffers(), base_net.buffers()):
                src = live_b.detach()
                if ema_b.is_floating_point():
                    if src.dtype != ema_b.dtype or src.device != ema_b.device:
                        src = src.to(device=ema_b.device, dtype=ema_b.dtype)
                    ema_b.mul_(eff_decay).add_(src, alpha=one_minus_decay)
                else:
                    ema_b.copy_(src.to(device=ema_b.device))
        self.ema_updates += 1

    def load_model(self, training_dir, model_file):
        self.training_step = 0
        self.ema_decay = _sanitize_ema_decay(
            py.get_learner_ema_decay() if hasattr(py, "get_learner_ema_decay") else 0.0
        )
        self.ema_use_warmup = (
            bool(py.get_learner_ema_use_warmup())
            if hasattr(py, "get_learner_ema_use_warmup")
            else True
        )
        self.ema_export_as_pt = (
            bool(py.get_learner_ema_export_as_pt())
            if hasattr(py, "get_learner_ema_export_as_pt")
            else False
        )
        self.ema_network = None
        self.ema_updates = 0
        self.network = create_network(py.get_game_name(),
                                      py.get_nn_num_input_channels(),
                                      py.get_nn_input_channel_height(),
                                      py.get_nn_input_channel_width(),
                                      py.get_nn_num_hidden_channels(),
                                      py.get_nn_hidden_channel_height(),
                                      py.get_nn_hidden_channel_width(),
                                      py.get_nn_num_action_feature_channels(),
                                      py.get_nn_num_blocks(),
                                      py.get_nn_action_size(),
                                      py.get_nn_num_value_hidden_channels(),
                                      py.get_nn_discrete_value_size(),
                                      py.get_nn_type_name(),
                                      norm_type=py.get_nn_norm_type(),
                                      policy_head_type=py.get_nn_policy_head_type(),
                                      policy_head_embed_dim=py.get_nn_policy_head_embed_dim(),
                                      block_type=py.get_nn_block_type() if hasattr(py, "get_nn_block_type") else "resnet",
                                      num_send_pcts=py.get_nn_num_send_pcts() if hasattr(py, "get_nn_num_send_pcts") else 1,
                                      pair_action_size=py.get_nn_pair_action_size() if hasattr(py, "get_nn_pair_action_size") else 0,
                                      pct_head_hidden_dim=py.get_nn_pct_head_hidden_dim() if hasattr(py, "get_nn_pct_head_hidden_dim") else 64,
                                      max_planets=py.get_env_galcon_max_planets() if hasattr(py, "get_env_galcon_max_planets") else 64,
                                      max_fleets_per_side=py.get_env_galcon_max_fleets_per_side() if hasattr(py, "get_env_galcon_max_fleets_per_side") else 50,
                                      use_aux_heads=(
                                          (float(py.get_aux_ownership_loss_scale()) if hasattr(py, "get_aux_ownership_loss_scale") else 0.0) > 0.0
                                          or (float(py.get_aux_prod_share_loss_scale()) if hasattr(py, "get_aux_prod_share_loss_scale") else 0.0) > 0.0
                                      ),
                                      enable_multiselect=bool(py.get_env_galcon_enable_multiselect()) if hasattr(py, "get_env_galcon_enable_multiselect") else False,
                                      multiselect_hidden_dim=int(py.get_nn_multiselect_hidden_dim()) if hasattr(py, "get_nn_multiselect_hidden_dim") else 80,
                                      multiselect_mix_components=int(py.get_nn_multiselect_mix_components()) if hasattr(py, "get_nn_multiselect_mix_components") else 1,
                                      use_wdl_value_head=bool(py.get_nn_use_wdl_value_head()) if hasattr(py, "get_nn_use_wdl_value_head") else False,
                                      num_value_bins=int(py.get_nn_num_value_bins()) if hasattr(py, "get_nn_num_value_bins") else 1,
                                      margin_utility_weight=float(py.get_nn_margin_utility_weight()) if hasattr(py, "get_nn_margin_utility_weight") else 0.0,
                                      feature_version=int(py.get_env_galcon_feature_version()) if hasattr(py, "get_env_galcon_feature_version") else 0)
        with _GpuProcessLock.hold(self.device):
            self.network.to(self.device)
            use_fused = (self.device.type == "cuda")
            param_groups = _build_optimizer_param_groups(self.network, py.get_weight_decay())
            if py.get_optimizer().lower() == "adam":
                self.optimizer = optim.Adam(param_groups,
                                            lr=py.get_learning_rate(),
                                            fused=use_fused)
            elif py.get_optimizer().lower() == "adamw":
                self.optimizer = optim.AdamW(param_groups,
                                             lr=py.get_learning_rate(),
                                             fused=use_fused)
            else:
                self.optimizer = optim.SGD(param_groups,
                                           lr=py.get_learning_rate(),
                                           momentum=py.get_momentum())
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1000000, gamma=0.1)

            snapshot = None
            if model_file:
                expected_wds = [pg["weight_decay"] for pg in self.optimizer.param_groups]
                snapshot = torch.load(f"{training_dir}/model/{model_file}", map_location=torch.device('cpu'))
                self.training_step = snapshot['training_step']
                self.network.load_state_dict(snapshot['network'])
                migrated = _load_optimizer_state_compat(self.optimizer, self.network, snapshot['optimizer'])
                for pg, wd in zip(self.optimizer.param_groups, expected_wds):
                    pg["lr"] = py.get_learning_rate()
                    pg["weight_decay"] = wd
                sched_state = dict(snapshot['scheduler'])
                n_groups = len(self.optimizer.param_groups)
                sched_state["base_lrs"] = [py.get_learning_rate()] * n_groups
                if "_last_lr" in sched_state:
                    sched_state["_last_lr"] = [py.get_learning_rate()] * n_groups
                self.scheduler.load_state_dict(sched_state)
                if migrated:
                    eprint(f"[Model] Migrated legacy 1-group optimizer state -> {n_groups} param groups (decay={expected_wds[0]}, no_decay=0.0)")

            self._init_ema_network(self.network, snapshot=snapshot, model_file=model_file)

            # for multi-gpu
            if self.device.type == "cuda" and torch.cuda.device_count() > 1:
                self.network = nn.DataParallel(self.network)

        # Optional torch.compile for CUDA OP training (keeps self.network unwrapped for torch.jit.script export)
        self.compile_mode = (py.get_learner_torch_compile() if hasattr(py, "get_learner_torch_compile") else "").strip()
        self.train_forward = self.network
        base_net = _unwrap_network(self.network)
        self.train_forward_with_counts = getattr(base_net, "forward_with_counts", None)
        if self.compile_mode and self.device.type == "cuda" and not isinstance(self.network, nn.DataParallel):
            if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            eprint(f"[Model] Compiling OP network with torch.compile(mode={self.compile_mode!r})")
            self.train_forward = torch.compile(self.network, mode=self.compile_mode)
            if self.train_forward_with_counts is not None:
                self.train_forward_with_counts = torch.compile(base_net.forward_with_counts, mode=self.compile_mode)

    def save_model(self, training_dir):
        base_net = _unwrap_network(self.network)
        with _GpuProcessLock.hold(self.device):
            snapshot = {'training_step': self.training_step,
                        'network': base_net.state_dict(),
                        'optimizer': self.optimizer.state_dict(),
                        'scheduler': self.scheduler.state_dict()}
            if self.ema_network is not None:
                snapshot['ema_network'] = self.ema_network.state_dict()
                snapshot['ema_updates'] = int(self.ema_updates)
            pid = os.getpid()
            pkl_path = f"{training_dir}/model/weight_iter_{self.training_step}.pkl"
            pkl_tmp = f"{pkl_path}.tmp.{pid}"
            torch.save(snapshot, pkl_tmp)
            os.replace(pkl_tmp, pkl_path)

            pt_path = f"{training_dir}/model/weight_iter_{self.training_step}.pt"
            if self.ema_network is None:
                _save_torchscript_atomic(base_net, pt_path, pid)
            elif self.ema_export_as_pt:
                # Active KataGo mode: primary .pt is EMA (for SP / Elo ladder), companion _live.pt keeps live weights.
                live_pt_path = f"{training_dir}/model/weight_iter_{self.training_step}_live.pt"
                _save_torchscript_atomic(base_net, live_pt_path, pid)
                _save_torchscript_atomic(self.ema_network, pt_path, pid)
            else:
                # Passive / safe A/B mode: primary .pt stays live, companion _ema.pt holds EMA weights.
                ema_pt_path = f"{training_dir}/model/weight_iter_{self.training_step}_ema.pt"
                _save_torchscript_atomic(self.ema_network, ema_pt_path, pid)
                _save_torchscript_atomic(base_net, pt_path, pid)


def hl_gauss_targets(z_own, num_bins, sigma_ratio=0.75):
    """Convert scalar targets z_own in [-1, 1] into normalized HL-Gauss probabilities over K bins.

    Bin centers sit at linspace(-1.0, 1.0, K) with width w = 2.0 / (K - 1) and edges at
    [-1 - w/2, ..., +1 + w/2], preserving exact P1/P2 mirror symmetry p(-z) == flip(p(z)).
    """
    k = int(num_bins)
    w = 2.0 / float(k - 1)
    sigma = max(1e-4, float(sigma_ratio) * w)
    edges = torch.linspace(-1.0 - 0.5 * w, 1.0 + 0.5 * w, k + 1, device=z_own.device, dtype=torch.float32)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - z_own.unsqueeze(1)) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-7)
    return probs / probs.sum(dim=-1, keepdim=True)


def calculate_loss(network_output, label_policy, label_value, label_reward, loss_scale, turn_sign=None):
    # policy (mask out PCR fast-search plies whose label_policy is all zeros; average over full batch B
    # per KataGo PCR so masked plies contribute 0 without 1/p gradient amplification)
    policy_mask = (label_policy.sum(dim=1) > 1e-6).to(dtype=loss_scale.dtype)
    if py.use_gumbel():
        per_sample_policy = nn.functional.kl_div(
            nn.functional.log_softmax(network_output["policy_logit"], dim=1),
            label_policy,
            reduction='none',
        ).sum(dim=1)
    else:
        per_sample_policy = -(label_policy * nn.functional.log_softmax(network_output["policy_logit"], dim=1)).sum(dim=1)
    loss_policy = (per_sample_policy * loss_scale * policy_mask).mean()

    # value (trains on 100% of plies, both full-search and fast-search)
    if "value_cat_logit" in network_output:
        if turn_sign is None:
            raise ValueError("turn_sign is required when training with categorical HL-Gauss value head")
        z_own = (label_value.squeeze(1).float() * turn_sign.float()).clamp(-1.0, 1.0)
        cat_logits = network_output["value_cat_logit"].float()
        sigma_ratio = float(py.get_nn_value_hl_gauss_sigma_ratio()) if hasattr(py, "get_nn_value_hl_gauss_sigma_ratio") else 0.75
        cat_target = hl_gauss_targets(z_own, cat_logits.shape[-1], sigma_ratio=sigma_ratio)
        cat_log_probs = nn.functional.log_softmax(cat_logits, dim=-1)
        loss_value = (nn.functional.kl_div(cat_log_probs, cat_target, reduction='none').sum(dim=-1) * loss_scale.float()).mean()
    elif "wdl_logit" in network_output:
        if turn_sign is None:
            raise ValueError("turn_sign is required when training with WDL value head")
        # Convert P1-perspective discounted target z in [-1, 1] to current-player WDL soft target
        # (L, D, W) where E[W - L] == z_own exactly and draws map to (0, 1, 0).
        z_own = (label_value.squeeze(1).float() * turn_sign.float()).clamp(-1.0, 1.0)
        y_win = z_own.clamp_min(0.0)
        y_loss = (-z_own).clamp_min(0.0)
        y_draw = (1.0 - z_own.abs()).clamp_min(0.0)
        wdl_target = torch.stack([y_loss, y_draw, y_win], dim=-1)
        wdl_log_probs = nn.functional.log_softmax(network_output["wdl_logit"].float(), dim=-1)
        loss_value = (-(wdl_target * wdl_log_probs).sum(dim=-1) * loss_scale.float()).mean()
    elif py.get_nn_discrete_value_size() == 1:
        loss_value = (nn.functional.mse_loss(network_output["value"], label_value, reduction='none').squeeze(1) * loss_scale).mean()
    else:
        loss_value = -((label_value * nn.functional.log_softmax(network_output["value_logit"], dim=1)).sum(dim=1) * loss_scale).mean()

    # reward
    loss_reward = 0
    if label_reward is not None and "reward_logit" in network_output:
        loss_reward = -((label_reward * nn.functional.log_softmax(network_output["reward_logit"], dim=1)).sum(dim=1) * loss_scale).mean()

    return loss_policy, loss_value, loss_reward


def add_training_info(training_info, key, value):
    if isinstance(value, torch.Tensor):
        val = value.detach().to(dtype=torch.float64)
        if key not in training_info:
            training_info[key] = val.clone()
        else:
            training_info[key] = training_info[key] + val
    else:
        if key not in training_info:
            training_info[key] = 0.0
        training_info[key] += value


def materialize_training_info(training_info):
    """Transfer all accumulated on-device metric tensors to Python floats in one batched sync."""
    tensor_keys = [k for k, v in training_info.items() if isinstance(v, torch.Tensor)]
    if not tensor_keys:
        return dict(training_info)
    first_dev = training_info[tensor_keys[0]].device
    with _GpuProcessLock.hold(first_dev):
        values = torch.stack([training_info[k] for k in tensor_keys]).cpu().tolist()
    result = dict(training_info)
    for k, v in zip(tensor_keys, values):
        result[k] = v
    return result


def calculate_accuracy(output, label, batch_size):
    with torch.no_grad():
        valid = label.detach().sum(dim=1) > 1e-6
        denom = valid.to(dtype=torch.float64).sum().clamp_min(1.0)
        max_output = output.detach().argmax(dim=1)
        max_label = label.detach().argmax(dim=1)
        return ((max_output == max_label) & valid).to(dtype=torch.float64).sum() / denom


def calculate_policy_and_value_diagnostics(network_output, label_policy, label_value, is_scalar_value):
    with torch.no_grad():
        log_probs = nn.functional.log_softmax(network_output["policy_logit"].detach(), dim=1)
        probs = log_probs.exp()
        policy_entropy = -(probs * log_probs).sum(dim=1).mean()

        target_p = label_policy.detach().clamp_min(0.0)
        valid_f = (target_p.sum(dim=1) > 1e-6).to(dtype=target_p.dtype)
        valid_denom = valid_f.sum().clamp_min(1.0)
        safe_target_log_p = torch.where(
            target_p > 0,
            torch.log(target_p.clamp_min(1e-12)),
            torch.zeros_like(target_p),
        )
        target_policy_entropy = (-(target_p * safe_target_log_p).sum(dim=1) * valid_f).sum() / valid_denom
        policy_action0_prob = probs[:, 0].mean()
        target_action0_prob = (target_p[:, 0] * valid_f).sum() / valid_denom

        result = {
            "policy_entropy": policy_entropy.float(),
            "target_policy_entropy": target_policy_entropy.float(),
            "policy_action0_prob": policy_action0_prob.float(),
            "target_action0_prob": target_action0_prob.float(),
        }
        if hasattr(py, "use_playout_cap_randomization") and py.use_playout_cap_randomization():
            result["pcr_full_search_rate"] = valid_f.mean().float()
        if is_scalar_value and "value" in network_output:
            result["predicted_values"] = network_output["value"].detach().float().mean()
            result["target_value"] = label_value.detach().float().mean()
        if "wdl_logit" in network_output:
            wdl_probs = torch.softmax(network_output["wdl_logit"].detach().float(), dim=-1)
            result["wdl_draw_prob"] = wdl_probs[:, 1].mean()
        if "value_cat_logit" in network_output:
            cat_lp = nn.functional.log_softmax(network_output["value_cat_logit"].detach().float(), dim=-1)
            result["cat_value_entropy"] = -(cat_lp.exp() * cat_lp).sum(dim=-1).mean()
    return result


def calculate_pct_loss_and_diagnostics(base_net, pct_feat, pct_batch, loss_scale, num_cells, policy_mask=None):
    pct_pair_idx, pct_pair_weight, pct_target = pct_batch
    src_idx = torch.div(pct_pair_idx, num_cells, rounding_mode="floor")
    dst_idx = pct_pair_idx % num_cells
    pct_logits = base_net.score_pct(pct_feat, src_idx, dst_idx)
    pct_log_probs = nn.functional.log_softmax(pct_logits, dim=-1)
    if py.use_gumbel():
        per_pair = nn.functional.kl_div(pct_log_probs, pct_target, reduction="none").sum(dim=-1)
    else:
        per_pair = -(pct_target * pct_log_probs).sum(dim=-1)
    if policy_mask is None:
        loss_pct = ((per_pair * pct_pair_weight).sum(dim=-1) * loss_scale).mean()
    else:
        pm = policy_mask.to(dtype=loss_scale.dtype)
        loss_pct = ((per_pair * pct_pair_weight).sum(dim=-1) * loss_scale * pm).mean()

    with torch.no_grad():
        w = pct_pair_weight.detach()
        w_sum = w.sum().clamp_min(1e-8)
        probs = pct_log_probs.detach().exp()
        pred_ent = -(probs * pct_log_probs.detach()).sum(dim=-1)
        policy_pct_entropy = (pred_ent * w).sum() / w_sum

        tp = pct_target.detach().clamp_min(0.0)
        safe_tlog = torch.where(tp > 0, torch.log(tp.clamp_min(1e-12)), torch.zeros_like(tp))
        tgt_ent = -(tp * safe_tlog).sum(dim=-1)
        target_pct_entropy = (tgt_ent * w).sum() / w_sum

        num_pcts = pct_logits.shape[-1]
        pct_grid = torch.arange(1, num_pcts + 1, device=pct_logits.device, dtype=pct_logits.dtype) / float(num_pcts)
        policy_mean_send_pct = ((probs * pct_grid).sum(dim=-1) * w).sum() / w_sum
        target_mean_send_pct = ((tp * pct_grid).sum(dim=-1) * w).sum() / w_sum
        accuracy_policy_pct = ((pct_logits.detach().argmax(dim=-1) == tp.argmax(dim=-1)).float() * w).sum() / w_sum

    return loss_pct, {
        "loss_policy_pct": loss_pct,
        "policy_pct_entropy": policy_pct_entropy.float(),
        "target_pct_entropy": target_pct_entropy.float(),
        "policy_mean_send_pct": policy_mean_send_pct.float(),
        "target_mean_send_pct": target_mean_send_pct.float(),
        "accuracy_policy_pct": accuracy_policy_pct.float(),
    }


def calculate_ms_loss_and_diagnostics(base_net, ms_feat, ms_batch, loss_scale, policy_mask=None):
    (
        ms_cand_tgt,
        ms_cand_pct,
        ms_cand_weight,
        pmask_bits,
        sel_target,
        sel_legal,
        has_planet_send,
        sel_n_planets,
        sel_n_fleets,
        p_act_u,
        f_own_u,
    ) = ms_batch

    legal_cnt = sel_legal.sum(dim=-1).clamp_min(1.0)
    mix_m = int(getattr(base_net, "multiselect_mix_components", 1))
    if mix_m > 1 and hasattr(base_net, "score_multiselect_mix"):
        sel_logits_m, mix_logits = base_net.score_multiselect_mix(ms_feat, ms_cand_tgt, p_act_u, f_own_u)  # (B, K, E, M), (B, K, M)
        log_pi = nn.functional.log_softmax(mix_logits, dim=-1)  # (B, K, M)
        lp_on = nn.functional.logsigmoid(sel_logits_m)
        lp_off = nn.functional.logsigmoid(-sel_logits_m)
        legal_f = sel_legal.unsqueeze(-1)
        sel_t = (sel_target > 0.5).unsqueeze(-1)
        log_p_raw = (torch.where(sel_t, lp_on, lp_off) * legal_f).sum(dim=2)  # (B, K, M)
        log_p_empty = (lp_off * legal_f).sum(dim=2).clamp(max=-1e-7)
        log_p_nonempty = torch.log((-torch.expm1(log_p_empty)).clamp_min(1e-12))
        log_p_mask = torch.logsumexp(log_pi + (log_p_raw - log_p_nonempty), dim=-1)  # (B, K)
        per_cand_sel = (-log_p_mask) / legal_cnt
        with torch.no_grad():
            best_m = mix_logits.detach().argmax(dim=-1, keepdim=True).unsqueeze(-2).expand(-1, -1, sel_logits_m.shape[2], 1)
            sel_logits = torch.gather(sel_logits_m.detach(), -1, best_m).squeeze(-1)
    else:
        sel_logits = base_net.score_multiselect_sel(ms_feat, ms_cand_tgt, p_act_u, f_own_u)  # (B, K, E_act)
        bce = nn.functional.binary_cross_entropy_with_logits(sel_logits, sel_target, reduction="none")
        per_cand_sel = (bce * sel_legal).sum(dim=-1) / legal_cnt

    pct_logits = base_net.score_multiselect_pct(ms_feat, ms_cand_tgt, pmask_bits)  # (B, K, num_pcts)
    num_pcts = pct_logits.shape[-1]
    pct_log_probs = nn.functional.log_softmax(pct_logits, dim=-1)
    tgt_pct_idx = ms_cand_pct.to(torch.long).clamp(0, num_pcts - 1)
    ce_pct = -torch.gather(pct_log_probs, -1, tgt_pct_idx.unsqueeze(-1)).squeeze(-1)
    pct_w = ms_cand_weight * has_planet_send

    if policy_mask is None:
        loss_ms_sel = ((per_cand_sel * ms_cand_weight).sum(dim=-1) * loss_scale).mean()
        loss_ms_pct = ((ce_pct * pct_w).sum(dim=-1) * loss_scale).mean()
    else:
        pm = policy_mask.to(dtype=loss_scale.dtype)
        loss_ms_sel = ((per_cand_sel * ms_cand_weight).sum(dim=-1) * loss_scale * pm).mean()
        loss_ms_pct = ((ce_pct * pct_w).sum(dim=-1) * loss_scale * pm).mean()

    with torch.no_grad():
        w = ms_cand_weight.detach()
        w_sum = w.sum().clamp_min(1e-8)
        pw = pct_w.detach()
        pw_sum = pw.sum().clamp_min(1e-8)

        pred_sel = (sel_logits.detach() > 0.0).float()
        cand_acc = ((pred_sel == sel_target) * sel_legal).sum(dim=-1) / legal_cnt
        ms_sel_accuracy = (cand_acc * w).sum() / w_sum
        ms_avg_planets_selected = (sel_n_planets * w).sum() / w_sum
        ms_avg_fleets_selected = (sel_n_fleets * w).sum() / w_sum

        probs = pct_log_probs.detach().exp()
        pred_ent = -(probs * pct_log_probs.detach()).sum(dim=-1)
        policy_pct_entropy = (pred_ent * pw).sum() / pw_sum
        pct_grid = torch.arange(1, num_pcts + 1, device=pct_logits.device, dtype=pct_logits.dtype) / float(num_pcts)
        policy_mean_send_pct = ((probs * pct_grid).sum(dim=-1) * pw).sum() / pw_sum
        target_mean_send_pct = (((tgt_pct_idx.float() + 1.0) / float(num_pcts)) * pw).sum() / pw_sum
        accuracy_policy_pct = ((pct_logits.detach().argmax(dim=-1) == tgt_pct_idx).float() * pw).sum() / pw_sum

    return loss_ms_sel, loss_ms_pct, {
        "loss_ms_sel": loss_ms_sel,
        "loss_ms_pct": loss_ms_pct,
        "loss_policy_pct": loss_ms_pct,
        "ms_sel_accuracy": ms_sel_accuracy.float(),
        "ms_avg_planets_selected": ms_avg_planets_selected.float(),
        "ms_avg_fleets_selected": ms_avg_fleets_selected.float(),
        "policy_pct_entropy": policy_pct_entropy.float(),
        "policy_mean_send_pct": policy_mean_send_pct.float(),
        "target_mean_send_pct": target_mean_send_pct.float(),
        "accuracy_policy_pct": accuracy_policy_pct.float(),
    }


def parse_lr_schedule(spec):
    """Parse piecewise-constant LR schedule string.

    Supported formats (all -conf_str safe without ':' or '='):
      - '' -> ('step', [])
      - 'iter/1600@1e-4,2000@3e-5'
      - 'step/160000@1e-4,200000@3e-5'
      - '1600i@1e-4,2000i@3e-5' or '160000s@1e-4,200000s@3e-5' or '160000@1e-4,200000@3e-5'
    """
    raw = str(spec or "").strip()
    if not raw:
        return "step", []
    mode = None
    body = raw
    if "/" in raw:
        prefix, rest = raw.split("/", 1)
        p = prefix.strip().lower()
        if p in ("iter", "iters", "i"):
            mode = "iter"
            body = rest
        elif p in ("step", "steps", "s"):
            mode = "step"
            body = rest
        else:
            raise ValueError(f"Unsupported learner_lr_schedule prefix {prefix!r} in {spec!r}; use 'iter/' or 'step/'")

    milestones = []
    for part in body.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "@" not in tok:
            raise ValueError(f"Invalid learner_lr_schedule entry {tok!r} in {spec!r}; expected '<threshold>@<lr>'")
        th_s, lr_s = tok.split("@", 1)
        th_s = th_s.strip().lower()
        entry_mode = mode
        if th_s.endswith("i"):
            if entry_mode is not None and entry_mode != "iter":
                raise ValueError(f"Mixed iter/step units in learner_lr_schedule {spec!r}")
            entry_mode = "iter"
            th_s = th_s[:-1]
        elif th_s.endswith("s"):
            if entry_mode is not None and entry_mode != "step":
                raise ValueError(f"Mixed iter/step units in learner_lr_schedule {spec!r}")
            entry_mode = "step"
            th_s = th_s[:-1]
        if mode is None:
            mode = entry_mode or "step"
        threshold = int(th_s)
        lr_val = float(lr_s.strip())
        if threshold < 0 or not (lr_val > 0.0 and math.isfinite(lr_val)):
            raise ValueError(f"Invalid threshold/lr in learner_lr_schedule entry {tok!r}")
        milestones.append((threshold, lr_val))

    milestones.sort(key=lambda pair: pair[0])
    return (mode or "step"), milestones


def resolve_scheduled_lr(base_lr, spec, training_step, current_iter):
    """Return active LR given base_lr, schedule string, training_step, and current_iter."""
    lr = float(base_lr)
    mode, milestones = parse_lr_schedule(spec)
    if not milestones:
        return lr
    progress = int(current_iter) if mode == "iter" else int(training_step)
    for threshold, target_lr in milestones:
        if progress >= threshold:
            lr = float(target_lr)
    return lr


def _release_idle_cuda_cache(model):
    """Release idle parameter grads and cached CUDA allocator blocks between OP iterations."""
    if model.optimizer is not None:
        model.optimizer.zero_grad(set_to_none=True)
    if torch.cuda.is_available() and model.device.type == "cuda":
        with _GpuProcessLock.hold(model.device):
            torch.cuda.synchronize(model.device)
            torch.cuda.empty_cache()


def _run_training_steps(model, data_loader, tb_writer, end_iter):
    training_info = {}
    window_finite_steps = 0
    use_prefetch = (not py.use_per()) and os.environ.get("MINIZERO_PREFETCH", "1") != "0"
    num_cells = py.get_nn_hidden_channel_height() * py.get_nn_hidden_channel_width()
    base_net = _unwrap_network(model.network)
    is_entity_net = bool(getattr(base_net, "is_entity_transformer", False))
    entity_p_max = int(getattr(base_net, "max_planets", 64))
    cfg_use_bf16 = bool(py.get_nn_use_bf16() if hasattr(py, "get_nn_use_bf16") else False) and (model.device.type == "cuda")
    base_lr = float(py.get_learning_rate())
    lr_schedule_spec = str(py.get_learner_lr_schedule() if hasattr(py, "get_learner_lr_schedule") else "").strip()
    warmup_steps = 1500 if is_entity_net else 0
    prev_target_lr = float(model.optimizer.param_groups[0]["lr"])
    for i, batch in enumerate(
        data_loader.iter_batches(py.get_training_step(), model.device, prefetch=use_prefetch),
        start=1,
    ):
        use_bf16 = cfg_use_bf16 and (not model.nan_guard_disable_bf16)
        active_compile = "" if model.nan_guard_disable_compile else model.compile_mode
        use_cg_mark = (active_compile == "reduce-overhead") and hasattr(torch, "compiler") and hasattr(torch.compiler, "cudagraph_mark_step_begin")

        target_lr = resolve_scheduled_lr(base_lr, lr_schedule_spec, model.training_step, end_iter)
        if warmup_steps > 0 and model.training_step < warmup_steps:
            frac = 0.1 + 0.9 * (float(model.training_step + 1) / float(warmup_steps))
            active_lr = target_lr * frac
        else:
            active_lr = target_lr
            if abs(active_lr - prev_target_lr) > 1e-12:
                eprint(
                    "[{}] [LR] step={} iter={} lr: {:.6g} -> {:.6g} (base={:.6g}, schedule={!r})".format(
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                        model.training_step,
                        end_iter,
                        prev_target_lr,
                        active_lr,
                        base_lr,
                        lr_schedule_spec,
                    )
                )
                prev_target_lr = active_lr
        for pg in model.optimizer.param_groups:
            pg["lr"] = active_lr
        if model.scheduler is not None and hasattr(model.scheduler, "base_lrs"):
            model.scheduler.base_lrs = [target_lr] * len(model.optimizer.param_groups)
        features, action_features, label_policy, label_value, label_reward, loss_scale, sampled_index, pct_batch, entity_counts, aux_batch, ms_batch = batch

        if entity_counts is not None and entity_counts not in model.seen_entity_shapes:
            model.seen_entity_shapes.add(entity_counts)
            eprint(
                "[{}] [EntityShape] New bucket shape counts={} at step={} (seen={}, compile={!r}, bf16={})".format(
                    time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                    entity_counts,
                    model.training_step,
                    len(model.seen_entity_shapes),
                    active_compile,
                    use_bf16,
                )
            )

        with _GpuProcessLock.hold(model.device) as locked_gpu:
            model.optimizer.zero_grad(set_to_none=True)
            if is_entity_net:
                # Continuous random 0..2pi rotation on GPU (composes with C++ D4 reflections for full O(2))
                theta = torch.rand((features.shape[0], 1, 1), device=features.device, dtype=features.dtype) * (2.0 * np.pi)
                cos_t = torch.cos(theta)
                sin_t = torch.sin(theta)
                x = features[:, 1, :, :]
                y = features[:, 2, :, :]
                features = features.clone()
                features[:, 1, :, :] = x * cos_t - y * sin_t
                features[:, 2, :, :] = x * sin_t + y * cos_t
                vx = features[:, 10, entity_p_max:, :]
                vy = features[:, 11, entity_p_max:, :]
                features[:, 10, entity_p_max:, :] = vx * cos_t - vy * sin_t
                features[:, 11, entity_p_max:, :] = vx * sin_t + vy * cos_t

            step_t0 = time.monotonic()
            step_metrics = {}
            if py.get_nn_type_name() == "alphazero":
                if use_cg_mark:
                    torch.compiler.cudagraph_mark_step_begin()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if entity_counts is not None and model.train_forward_with_counts is not None:
                        fn_fwd = base_net.forward_with_counts if model.nan_guard_disable_compile else model.train_forward_with_counts
                        network_output = fn_fwd(features, entity_counts[0], entity_counts[1], entity_counts[2])
                    else:
                        fn_fwd = model.network if model.nan_guard_disable_compile else model.train_forward
                        network_output = fn_fwd(features)
                turn_sign = features[:, -2, 0, 0] - features[:, -1, 0, 0]
                loss_policy_pair, loss_value, _ = calculate_loss(
                    network_output, label_policy[:, 0], label_value[:, 0], None, loss_scale, turn_sign=turn_sign
                )
                policy_mask = (label_policy[:, 0].sum(dim=1) > 1e-6).to(dtype=loss_scale.dtype)
                if ms_batch is not None and "ms_feat" in network_output:
                    loss_ms_sel, loss_ms_pct, ms_diag = calculate_ms_loss_and_diagnostics(
                        base_net, network_output["ms_feat"], ms_batch, loss_scale, policy_mask=policy_mask
                    )
                    ms_sel_scale = float(py.get_multiselect_sel_loss_scale()) if hasattr(py, "get_multiselect_sel_loss_scale") else 1.0
                    ms_pct_scale = float(py.get_multiselect_pct_loss_scale()) if hasattr(py, "get_multiselect_pct_loss_scale") else 0.5
                    loss_policy = loss_policy_pair + ms_sel_scale * loss_ms_sel + ms_pct_scale * loss_ms_pct
                    step_metrics['loss_ms_tgt'] = loss_policy_pair
                    step_metrics['loss_policy_pair'] = loss_policy_pair
                    for mk, mv in ms_diag.items():
                        step_metrics[mk] = mv
                elif pct_batch is not None and "pct_feat" in network_output:
                    loss_policy_pct, pct_diag = calculate_pct_loss_and_diagnostics(
                        base_net, network_output["pct_feat"], pct_batch, loss_scale, num_cells, policy_mask=policy_mask
                    )
                    loss_policy = loss_policy_pair + loss_policy_pct
                    step_metrics['loss_policy_pair'] = loss_policy_pair
                    for pk, pv in pct_diag.items():
                        step_metrics[pk] = pv
                else:
                    loss_policy = loss_policy_pair
                loss = loss_policy + py.get_value_loss_scale() * loss_value
                aux_own_scale = float(py.get_aux_ownership_loss_scale()) if hasattr(py, "get_aux_ownership_loss_scale") else 0.0
                aux_prod_scale = float(py.get_aux_prod_share_loss_scale()) if hasattr(py, "get_aux_prod_share_loss_scale") else 0.0
                if aux_batch is not None and "aux_own_logit" in network_output and "aux_prod_logit" in network_output:
                    aux_own_t, aux_prod_t = aux_batch
                    aux_own_logit = network_output["aux_own_logit"]  # (B, p_act, 3, 3)
                    p_act = aux_own_logit.shape[1]
                    own_target = aux_own_t[:, :p_act, :].to(torch.long)
                    ce_own = nn.functional.cross_entropy(
                        aux_own_logit.reshape(-1, 3),
                        own_target.reshape(-1),
                        ignore_index=-1,
                        reduction="none",
                    ).view(aux_own_logit.shape[0], p_act, 3)
                    own_valid = own_target >= 0
                    own_valid_f = own_valid.to(ce_own.dtype)
                    per_sample_own = (ce_own * own_valid_f).sum(dim=(1, 2)) / own_valid_f.sum(dim=(1, 2)).clamp_min(1.0)
                    loss_aux_own = (per_sample_own * loss_scale).mean()

                    bce_prod = nn.functional.binary_cross_entropy_with_logits(
                        network_output["aux_prod_logit"],
                        aux_prod_t,
                        reduction="none",
                    ).mean(dim=1)
                    loss_aux_prod = (bce_prod * loss_scale).mean()

                    if aux_own_scale > 0.0:
                        loss = loss + aux_own_scale * loss_aux_own
                    if aux_prod_scale > 0.0:
                        loss = loss + aux_prod_scale * loss_aux_prod
                    with torch.no_grad():
                        pred_own = aux_own_logit.detach().argmax(dim=-1)
                        acc_aux_own = ((pred_own == own_target) & own_valid).float().sum() / own_valid.float().sum().clamp_min(1.0)
                    step_metrics['loss_aux_own'] = loss_aux_own
                    step_metrics['loss_aux_prod'] = loss_aux_prod
                    step_metrics['accuracy_aux_own'] = acc_aux_own

                step_metrics['loss_total'] = loss
                step_metrics['loss_policy'] = loss_policy
                step_metrics['accuracy_policy'] = calculate_accuracy(network_output["policy_logit"], label_policy[:, 0], py.get_batch_size())
                step_metrics['loss_value'] = loss_value
                diag = calculate_policy_and_value_diagnostics(
                    network_output,
                    label_policy[:, 0],
                    label_value[:, 0],
                    py.get_nn_discrete_value_size() == 1,
                )
                for dk, dv in diag.items():
                    step_metrics[dk] = dv
            elif py.get_nn_type_name() == "muzero":
                network_output = model.network(features)
                use_per = py.use_per()
                batch_values = network_output['value'].to('cpu').detach().numpy() if use_per else None
                loss_step_policy, loss_step_value, loss_step_reward = calculate_loss(network_output, label_policy[:, 0], label_value[:, 0], None, loss_scale)
                step_metrics['loss_policy_0'] = loss_step_policy
                acc_policy_0 = calculate_accuracy(network_output["policy_logit"], label_policy[:, 0], py.get_batch_size())
                step_metrics['accuracy_policy_0'] = acc_policy_0
                step_metrics['accuracy_policy'] = acc_policy_0
                step_metrics['loss_value_0'] = loss_step_value
                diag = calculate_policy_and_value_diagnostics(
                    network_output,
                    label_policy[:, 0],
                    label_value[:, 0],
                    py.get_nn_discrete_value_size() == 1,
                )
                for dk, dv in diag.items():
                    step_metrics[dk] = dv
                loss_policy = loss_step_policy
                loss_value = loss_step_value
                loss_reward = loss_step_reward
                unroll_steps = py.get_muzero_unrolling_step()
                for u in range(unroll_steps):
                    network_output = model.network(network_output["hidden_state"], action_features[:, u])
                    if use_per:
                        batch_values = np.concatenate((batch_values, network_output['value'].to('cpu').detach().numpy()), axis=0)
                    loss_step_policy, loss_step_value, loss_step_reward = calculate_loss(network_output, label_policy[:, u + 1], label_value[:, u + 1], label_reward[:, u], loss_scale)
                    step_metrics[f'loss_policy_{u + 1}'] = loss_step_policy / unroll_steps
                    step_metrics[f'accuracy_policy_{u + 1}'] = calculate_accuracy(network_output["policy_logit"], label_policy[:, u + 1], py.get_batch_size())
                    step_metrics[f'loss_value_{u + 1}'] = loss_step_value / unroll_steps
                    if "reward_logit" in network_output:
                        step_metrics[f'loss_reward_{u + 1}'] = loss_step_reward / unroll_steps
                    loss_policy += loss_step_policy / unroll_steps
                    loss_value += loss_step_value / unroll_steps
                    loss_reward += loss_step_reward / unroll_steps
                    network_output["hidden_state"].register_hook(lambda grad: grad / 2)
                if use_per:
                    data_loader.update_priority(sampled_index, batch_values)
                loss = loss_policy + py.get_value_loss_scale() * loss_value + loss_reward

                step_metrics['loss_total'] = loss
                step_metrics['loss_policy'] = loss_policy
                step_metrics['loss_value'] = loss_value
                if "reward_logit" in network_output:
                    step_metrics['loss_reward'] = loss_reward

            loss_finite = bool(torch.isfinite(loss.detach()).item())
            grad_finite = False
            total_grad_norm = torch.tensor(float("nan"), device=model.device)
            if loss_finite:
                loss.backward()
                grad_clip = py.get_grad_clip_value()
                if grad_clip > 0.0:
                    total_grad_norm = torch.nn.utils.clip_grad_norm_(model.network.parameters(), grad_clip)
                else:
                    grads = [p.grad.detach() for p in model.network.parameters() if p.grad is not None]
                    total_grad_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads])) if grads else torch.tensor(0.0, device=model.device)
                grad_finite = bool(torch.isfinite(total_grad_norm.detach()).item()) if isinstance(total_grad_norm, torch.Tensor) else bool(np.isfinite(total_grad_norm))

            step_dt = time.monotonic() - step_t0
            if step_dt > 10.0:
                eprint(
                    "[{}] [StepSlow] step={} dt={:.1f}s counts={} compile={!r} bf16={}".format(
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                        model.training_step,
                        step_dt,
                        entity_counts,
                        active_compile,
                        use_bf16,
                    )
                )

            if not (loss_finite and grad_finite):
                model.optimizer.zero_grad(set_to_none=True)
                model.nan_guard_skips += 1
                model.nan_guard_consec += 1
                # 1-shot diagnostic probe in eager FP32 and eager BF16 to isolate compile vs BF16 vs FP32 cause
                eager_fp32_ok = None
                eager_bf16_ok = None
                if py.get_nn_type_name() == "alphazero":
                    with torch.no_grad():
                        try:
                            out_f32 = (
                                base_net.forward_with_counts(features, entity_counts[0], entity_counts[1], entity_counts[2])
                                if (entity_counts is not None and hasattr(base_net, "forward_with_counts"))
                                else base_net(features)
                            )
                            eager_fp32_ok = bool(torch.isfinite(out_f32["policy_logit"]).all().item() and torch.isfinite(out_f32["value"]).all().item())
                        except Exception:
                            eager_fp32_ok = False
                        if model.device.type == "cuda":
                            try:
                                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                                    out_b16 = (
                                        base_net.forward_with_counts(features, entity_counts[0], entity_counts[1], entity_counts[2])
                                        if (entity_counts is not None and hasattr(base_net, "forward_with_counts"))
                                        else base_net(features)
                                    )
                                eager_bf16_ok = bool(torch.isfinite(out_b16["policy_logit"]).all().item() and torch.isfinite(out_b16["value"]).all().item())
                            except Exception:
                                eager_bf16_ok = False

                loss_val = float(loss.detach().item()) if isinstance(loss, torch.Tensor) else float(loss)
                gn_val = float(total_grad_norm.detach().item()) if isinstance(total_grad_norm, torch.Tensor) else float(total_grad_norm)
                eprint(
                    "[{}] [NaN-Guard] SKIP step={} counts={} compile={!r} bf16={} | loss_finite={} grad_finite={} loss={} gnorm={} | probe: eager_fp32_ok={} eager_bf16_ok={} | skips={} consec={}/3".format(
                        time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                        model.training_step,
                        entity_counts,
                        active_compile,
                        use_bf16,
                        loss_finite,
                        grad_finite,
                        loss_val,
                        gn_val,
                        eager_fp32_ok,
                        eager_bf16_ok,
                        model.nan_guard_skips,
                        model.nan_guard_consec,
                    )
                )
                tb_writer.writer.add_scalar("train/nan_guard_skips", float(model.nan_guard_skips), model.training_step)

                if (model.nan_guard_consec >= 3 or model.nan_guard_skips >= 10) and (use_bf16 or bool(active_compile)):
                    if use_bf16 and eager_fp32_ok and (eager_bf16_ok is False):
                        # BF16 overflowed even in eager: drop BF16 only, keep compiled FP32
                        model.nan_guard_disable_bf16 = True
                        cause = "bf16_overflow -> disabling BF16 (keeping compiled FP32)"
                        fb_code = 1.0
                    elif bool(active_compile):
                        # Compiled kernel/CUDAGraph diverged (or both failed): disable compile AND BF16 (eager BF16 is slower than eager FP32)
                        model.nan_guard_disable_compile = True
                        model.nan_guard_disable_bf16 = True
                        cause = "compile_or_mixed_failure -> falling back to eager FP32"
                        fb_code = 2.0
                    else:
                        model.nan_guard_disable_bf16 = True
                        cause = "bf16_failure -> falling back to eager FP32"
                        fb_code = 2.0
                    model.nan_guard_consec = 0
                    eprint(
                        "[{}] [NaN-Guard] FALLBACK TRIGGERED at step={} counts={}: {}".format(
                            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                            model.training_step,
                            entity_counts,
                            cause,
                        )
                    )
                    tb_writer.writer.add_scalar("train/nan_guard_fallback", fb_code, model.training_step)
                    tb_writer.flush()
            else:
                model.nan_guard_consec = 0
                window_finite_steps += 1
                for mk, mv in step_metrics.items():
                    add_training_info(training_info, mk, mv)
                add_training_info(training_info, 'total_grad_norm_before_clip', total_grad_norm)
                model.optimizer.step()
                model.scheduler.step()
                model.update_ema()

        _OP_GPU_PACER.after_step(model.device, step_dt, already_synced=locked_gpu)
        model.training_step += 1
        if model.training_step != 0 and model.training_step % py.get_training_display_step() == 0:
            if training_info and window_finite_steps > 0:
                denom = window_finite_steps
                materialized_info = materialize_training_info(training_info)
                eprint("[{}] nn step {}, lr: {}.".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), model.training_step, round(model.optimizer.param_groups[0]["lr"], 6)))
                for loss_key in materialized_info:
                    eprint("\t{}: {}".format(loss_key, round(materialized_info[loss_key] / denom, 5)))

                tb_writer.log_training_info(materialized_info, model.training_step, denom)
            tb_writer.writer.add_scalar("train/nan_guard_skips", float(model.nan_guard_skips), model.training_step)
            tb_writer.writer.add_scalar("train/nan_guard_fallback", 2.0 if model.nan_guard_disable_compile else (1.0 if model.nan_guard_disable_bf16 else 0.0), model.training_step)
            if model.ema_network is not None:
                tb_writer.writer.add_scalar("train/ema_updates", float(model.ema_updates), model.training_step)
                tb_writer.writer.add_scalar("train/ema_effective_decay", float(model.get_ema_effective_decay()), model.training_step)
            tb_writer.flush()
            training_info = {}
            window_finite_steps = 0


def train(model, training_dir, data_loader, tb_writer, start_iter, end_iter):
    if start_iter == -1:
        model.save_model(training_dir)
        _release_idle_cuda_cache(model)
        return

    # mark the current iteration in op.log, matching the "[Iteration] =====N=====" format in Training.log
    eprint("[{}] [Iteration] ====={}=====".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), end_iter))

    # load data
    data_loader.load_data(training_dir, start_iter, end_iter)

    # Execute per-step training in a helper frame so batch/activation/loss GPU tensors are
    # released before save_model() and _release_idle_cuda_cache().
    _run_training_steps(model, data_loader, tb_writer, end_iter)

    model.save_model(training_dir)
    tb_writer.log_selfplay_metrics(end_iter)
    sgf_path = Path(training_dir) / "sgf" / f"{end_iter}.sgf"
    sgf_action0_rate = compute_sgf_action0_rate(sgf_path)
    if sgf_action0_rate is not None:
        tb_writer.writer.add_scalar("selfplay/action0_taken_rate", sgf_action0_rate, end_iter)
        tb_writer.writer.add_scalar("train/action0_taken_rate", sgf_action0_rate, model.training_step)
    try:
        from tools.galcon_behavior_metrics import compute_sgf_value_symmetry

        for vk, vv in compute_sgf_value_symmetry(sgf_path).items():
            tb_writer.writer.add_scalar(f"selfplay/{vk}", vv, end_iter)
            tb_writer.writer.add_scalar(f"train/{vk}", vv, model.training_step)
    except Exception:
        pass
    tb_writer.flush()
    _release_idle_cuda_cache(model)
    print("Optimization_Done", model.training_step, flush=True)
    eprint("Optimization_Done", model.training_step)
    if os.environ.get("MINIZERO_RUN_ANALYSIS", "0").lower() in ("1", "true", "yes", "on"):
        os.environ.setdefault("MPLBACKEND", "Agg")
        from tools.analysis import analysis
        analysis(training_dir, "analysis")


if __name__ == '__main__':
    if len(sys.argv) == 4:
        game_type = sys.argv[1]
        training_dir = sys.argv[2]
        conf_file_name = sys.argv[3]

        # import pybind library
        _temps = __import__(f'build.{game_type}', globals(), locals(), ['minizero_py'], 0)
        py = _temps.minizero_py
    else:
        eprint("python train.py game_type training_dir conf_file")
        exit(0)

    py.load_config_file(conf_file_name)
    data_loader = MinizeroDadaLoader(conf_file_name)
    tb_writer = TensorBoardLogger(training_dir)
    model = Model()

    while True:
        try:
            command = input()
            command_prefix = command.split()[0]
            if command == "keep_alive":
                continue

            eprint("[{}] [command] {}".format(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()), command))
            if command_prefix == "update_config":
                conf_str = command.split(" ", 1)[-1]
                if not py.load_config_string(conf_str):
                    eprint("Failed to load configuration string.")
                    exit(0)
            elif command_prefix == "train":
                _, model_file, start_iter, end_iter = command.split()
                model_file = model_file.replace('"', '')

                # skip loading model if the model is loaded
                if model.network is None:
                    model.load_model(training_dir, model_file)

                train(model, training_dir, data_loader, tb_writer, int(start_iter), int(end_iter))
            elif command_prefix == "quit":
                data_loader.close()
                tb_writer.close()
                exit(0)

        except (KeyboardInterrupt, EOFError) as e:
            data_loader.close()
            break
