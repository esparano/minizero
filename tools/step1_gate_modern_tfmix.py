#!/usr/bin/env python3
"""Step 1 Offline 10,000-Game 4-Arm Gameplay Gate:
  1. baseline_4l80              (4L x 80d fast, M=1, cat21)
  2. modern_fused_4l80          (4L x 80d modern, M=1, cat21)
  3. modern_fused_4l80_tfmix2   (4L x 80d modern, M=2, cat21)
  4. modern_fused_6l128_tfmix4  (6L x 128d modern, M=4, cat21)

Trains all 4 arms from scratch on GalconZero 1.0.0's final 10,000-game Stage-3 buffer
(iters 3660..3859 train, 3860..3888 fixed 16,384-pos val) using exact train.py losses
(including exact non-empty Bernoulli mixture log-likelihood for tf_mix2/tf_mix4 and HL-Gauss cat21),
saving both .pkl (ready for Step 2 RL warm-start!) and TorchScript .pt checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path("/home/evan/MiniZero_wt_modern_tfmix")
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "build" / "galcon"))

import numpy as np
import torch
import torch.nn.functional as F

import minizero_py as py
from minizero.learner import train as mz_train
from minizero.network.py.create_network import create_network
from tools.arch_bench_073c import _move_batch, acquire_op_gate, release_op_gate

SRC_RUN_DIR = "/home/evan/minizero_runs/exp_20p_katago_rr_expand_rb"
OUT_DIR = Path("/home/evan/minizero_runs/step1_gate_modern_tfmix")

ARMS = [
    ("baseline_4l80", dict(block_type="entity_transformer_fast", num_blocks=4, d_model=80, ms_hidden=80, mix_m=1)),
    ("modern_fused_4l80", dict(block_type="entity_transformer_modern", num_blocks=4, d_model=80, ms_hidden=80, mix_m=1)),
    ("modern_fused_4l80_tfmix2", dict(block_type="entity_transformer_modern", num_blocks=4, d_model=80, ms_hidden=80, mix_m=2)),
    ("modern_fused_6l128_tfmix4", dict(block_type="entity_transformer_modern", num_blocks=6, d_model=128, ms_hidden=128, mix_m=4)),
]


def build_arm_net(spec: dict):
    return create_network(
        game_name=py.get_game_name(),
        num_input_channels=py.get_nn_num_input_channels(),
        input_channel_height=py.get_nn_input_channel_height(),
        input_channel_width=py.get_nn_input_channel_width(),
        num_hidden_channels=spec["d_model"],
        hidden_channel_height=py.get_nn_hidden_channel_height(),
        hidden_channel_width=py.get_nn_hidden_channel_width(),
        num_blocks=spec["num_blocks"],
        action_size=py.get_nn_action_size(),
        num_value_hidden_channels=64,
        discrete_value_size=py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=64,
        block_type=spec["block_type"],
        num_send_pcts=py.get_nn_num_send_pcts(),
        pair_action_size=py.get_nn_pair_action_size(),
        pct_head_hidden_dim=64,
        max_planets=py.get_env_galcon_max_planets(),
        max_fleets_per_side=py.get_env_galcon_max_fleets_per_side(),
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=spec["ms_hidden"],
        multiselect_mix_components=spec["mix_m"],
        use_wdl_value_head=False,
        num_value_bins=21,
        margin_utility_weight=0.05,
    )


def compute_arm_loss(net, batch, use_bf16: bool):
    features, _, label_policy, label_value, _, loss_scale, _, _, entity_counts, aux_batch, ms_batch = batch
    p_act, f_own_act, f_ene_act = int(entity_counts[0]), int(entity_counts[1]), int(entity_counts[2])

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        out = net.forward_with_counts(features, p_act, f_own_act, f_ene_act)

    loss_tgt, loss_val, _ = mz_train.calculate_loss(out, label_policy[:, 0], label_value[:, 0], None, loss_scale)
    policy_mask = (label_policy[:, 0].sum(dim=1) > 1e-6).to(dtype=loss_scale.dtype)
    loss_sel, loss_pct, ms_diag = mz_train.calculate_ms_loss_and_diagnostics(
        net, out["ms_feat"], ms_batch, loss_scale, policy_mask=policy_mask
    )

    aux_own_t, aux_prod_t = aux_batch
    aux_own_logit = out["aux_own_logit"]
    p_a = aux_own_logit.shape[1]
    own_target = aux_own_t[:, :p_a, :].to(torch.long)
    ce_own = F.cross_entropy(
        aux_own_logit.reshape(-1, 3), own_target.reshape(-1), ignore_index=-1, reduction="none"
    ).view(aux_own_logit.shape[0], p_a, 3)
    own_valid_f = (own_target >= 0).to(ce_own.dtype)
    loss_aux_own = (((ce_own * own_valid_f).sum(dim=(1, 2)) / own_valid_f.sum(dim=(1, 2)).clamp_min(1.0)) * loss_scale).mean()
    loss_aux_prod = (F.binary_cross_entropy_with_logits(out["aux_prod_logit"], aux_prod_t, reduction="none").mean(dim=1) * loss_scale).mean()

    loss = loss_tgt + 1.0 * loss_sel + 0.5 * loss_pct + 0.1 * loss_val + 0.2 * loss_aux_own + 0.05 * loss_aux_prod

    with torch.no_grad():
        val_pred = out["value"].detach().float().squeeze(1)
        antisym = (val_pred[0::2] - val_pred[1::2]).abs().mean()
        tgt_acc = mz_train.calculate_accuracy(out["policy_logit"], label_policy[:, 0], features.shape[0])

    metrics = {
        "total": float(loss.detach().item()),
        "tgt": float(loss_tgt.detach().item()),
        "sel": float(loss_sel.detach().item()),
        "pct": float(loss_pct.detach().item()),
        "val": float(loss_val.detach().item()),
        "antisym": float(antisym.item()),
        "tgt_acc": float(tgt_acc.item()),
        "sel_acc": float(ms_diag["ms_sel_accuracy"].item()),
        "pct_acc": float(ms_diag["accuracy_policy_pct"].item()),
    }
    return loss, metrics


@torch.no_grad()
def eval_val(net, val_batches_cpu, device, use_bf16: bool) -> Dict[str, float]:
    net.eval()
    acc: Dict[str, float] = {}
    for b_cpu in val_batches_cpu:
        b_gpu = _move_batch(b_cpu, device)
        _, m = compute_arm_loss(net, b_gpu, use_bf16=use_bf16)
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + v
    n = max(1, len(val_batches_cpu))
    net.train()
    return {k: v / n for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=[a[0] for a in ARMS])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--chunk-steps", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--min-lr", type=float, default=3.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=300)
    ap.add_argument("--hub-url", default="http://127.0.0.1:8788")
    ap.add_argument("--yield-s", type=float, default=0.5)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Build config with cat21 + m005 + rb=200
    base_cfg = Path("/home/evan/minizero_runs/cfgs/galcon_20p_modern_6l128.cfg").read_text(encoding="utf-8")
    bench_cfg = OUT_DIR / "step1_gate.cfg"
    lines = []
    for line in base_cfg.splitlines():
        if line.startswith("zero_replay_buffer="):
            lines.append("zero_replay_buffer=200")
        elif line.startswith("zero_replay_buffer_max="):
            lines.append("zero_replay_buffer_max=200")
        elif line.startswith("learner_num_thread="):
            lines.append("learner_num_thread=6")
        else:
            lines.append(line)
    bench_cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert py.load_config_file(str(bench_cfg))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    print(f"[step1_gate] device={device} bf16={use_bf16} steps={args.steps}", flush=True)

    val_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    val_loader.load_data(SRC_RUN_DIR, 3860, 3888)
    val_batches_cpu = []
    for batch in val_loader.iter_batches(64, torch.device("cpu"), prefetch=False):
        features, af, lp, lv, lr_t, ls, si, pb, ec, aux_b, ms_b = batch
        val_batches_cpu.append((
            features.clone(), af, lp.clone(), lv.clone(), lr_t, ls.clone(), si, pb, ec,
            tuple(t.clone() for t in aux_b) if aux_b is not None else None,
            tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in ms_b) if ms_b is not None else None,
        ))
    del val_loader
    gc.collect()
    print(f"[step1_gate] Cached {len(val_batches_cpu)} fixed val batches (16,384 positions).", flush=True)

    train_loader = mz_train.MinizeroDadaLoader(str(bench_cfg))
    train_loader.load_data(SRC_RUN_DIR, 3660, 3859)
    print(f"[step1_gate] Loaded 10,000-game Stage-3 train buffer (iters 3660..3859).", flush=True)

    arm_map = dict(ARMS)
    summary_path = OUT_DIR / "step1_train_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else []
    done_names = {r["name"] for r in summary}

    for name in args.arms:
        if name in done_names:
            print(f"[step1_gate] Skipping already-completed {name}", flush=True)
            continue
        spec = arm_map[name]
        torch.manual_seed(42)
        np.random.seed(42)
        net = build_arm_net(spec)
        n_params = sum(p.numel() for p in net.parameters())
        wd = 0.02 if spec["num_blocks"] >= 6 else 0.01
        opt = torch.optim.AdamW(mz_train._build_optimizer_param_groups(net, wd), lr=args.lr, fused=(device.type == "cuda"))

        print(f"\n==================== {name} (params={n_params:,d}, wd={wd}, M={spec['mix_m']}) ====================", flush=True)
        history = []
        step = 0
        step_times = []
        t0_arm = time.perf_counter()

        while step < args.steps:
            chunk = min(args.chunk_steps, args.steps - step)
            token = acquire_op_gate(args.hub_url, f"step1_{name}")
            try:
                with mz_train._GpuProcessLock.hold(device):
                    net.to(device).train()
                    for st in opt.state.values():
                        for k, v in st.items():
                            if isinstance(v, torch.Tensor):
                                st[k] = v.to(device)
                    for batch in train_loader.iter_batches(chunk, device, prefetch=True):
                        step += 1
                        if step <= args.warmup_steps:
                            cur_lr = args.lr * (0.1 + 0.9 * (step / float(args.warmup_steps)))
                        else:
                            prog = (step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
                            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                        for pg in opt.param_groups:
                            pg["lr"] = cur_lr

                        ts = time.perf_counter()
                        opt.zero_grad(set_to_none=True)
                        loss, _ = compute_arm_loss(net, batch, use_bf16=use_bf16)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                        opt.step()
                        torch.cuda.synchronize()
                        dt = time.perf_counter() - ts
                        step_times.append(dt * 1000.0)
                        mz_train._OP_GPU_PACER.after_step(device, dt, already_synced=True)

                        if step % args.eval_every == 0 or step == args.steps:
                            vm = eval_val(net, val_batches_cpu, device, use_bf16=use_bf16)
                            vm["step"] = step
                            history.append(vm)
                            print(
                                f"  [{name}] step={step:5d}/{args.steps} lr={cur_lr:.2e} | "
                                f"val_tot={vm['total']:.4f} (tgt={vm['tgt']:.4f} [{vm['tgt_acc']*100:.1f}%], "
                                f"sel={vm['sel']:.4f} [{vm['sel_acc']*100:.1f}%], "
                                f"pct={vm['pct']:.4f} [{vm['pct_acc']*100:.1f}%], "
                                f"val={vm['val']:.4f}, asym={vm['antisym']:.4f}) [{time.perf_counter()-t0_arm:.0f}s]",
                                flush=True,
                            )

                    net.to("cpu")
                    for st in opt.state.values():
                        for k, v in st.items():
                            if isinstance(v, torch.Tensor):
                                st[k] = v.to("cpu")
                    torch.cuda.empty_cache()
            finally:
                release_op_gate(args.hub_url, token)
            if args.yield_s > 0 and step < args.steps:
                time.sleep(args.yield_s)

        net.eval().to("cpu")
        pt_path = OUT_DIR / f"{name}.pt"
        pkl_path = OUT_DIR / f"{name}.pkl"
        torch.jit.script(net).save(str(pt_path))
        torch.save({"training_step": 0, "network": net.state_dict(), "spec": spec}, str(pkl_path))
        wall_s = round(time.perf_counter() - t0_arm, 1)
        med_ms = round(float(np.median(step_times[50:] if len(step_times) > 50 else step_times)), 2)
        summary.append({
            "name": name,
            "spec": spec,
            "params": n_params,
            "pt_path": str(pt_path),
            "pkl_path": str(pkl_path),
            "wall_s": wall_s,
            "train_ms_step": med_ms,
            "final": history[-1],
            "history": history,
        })
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"  -> Saved {pt_path} & {pkl_path} in {wall_s:.1f}s (median {med_ms:.2f} ms/step)", flush=True)


if __name__ == "__main__":
    main()
