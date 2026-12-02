"""Unit tests verifying Fix #1 in minizero.learner.train:
- On-device detached float64 metric accumulation + single batched materialization
- On-device argmax accuracy parity (including ties)
- No autograd graph retention in training_info
- Safe host-buffer isolation in MinizeroDadaLoader._to_device
"""

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from minizero.learner.train import (
    MinizeroDadaLoader,
    add_training_info,
    calculate_accuracy,
    calculate_policy_and_value_diagnostics,
    materialize_training_info,
)


def test_calculate_accuracy_matches_numpy_including_ties():
    logits = torch.tensor(
        [
            [0.1, 2.0, 2.0, -1.0],  # tie -> idx 1
            [3.0, 3.0, 1.0, 3.0],   # tie -> idx 0
            [-5.0, -2.0, -3.0, -1.0],  # idx 3
            [0.0, 0.0, 0.0, 0.0],   # all zero -> idx 0
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    labels = torch.tensor(
        [
            [0.0, 0.5, 0.5, 0.0],   # tie -> idx 1 (match)
            [0.4, 0.4, 0.2, 0.0],   # tie -> idx 0 (match)
            [0.0, 0.0, 1.0, 0.0],   # idx 2 (mismatch)
            [0.0, 0.0, 0.0, 0.0],   # tie -> idx 0 (match)
        ],
        dtype=torch.float32,
    )
    acc = calculate_accuracy(logits, labels, batch_size=4)
    assert isinstance(acc, torch.Tensor)
    assert not acc.requires_grad and acc.grad_fn is None

    max_out = np.argmax(logits.detach().numpy(), axis=1)
    max_lbl = np.argmax(labels.detach().numpy(), axis=1)
    expected = float((max_out == max_lbl).sum() / 4)
    assert acc.item() == expected == 0.75


def test_deferred_metric_accumulation_exact_parity_and_no_graph_retention():
    rng = np.random.default_rng(7)
    torch.manual_seed(7)
    linear = nn.Linear(16, 16)
    val_head = nn.Linear(16, 1)

    training_info = {}
    ref_info = {}

    for _ in range(50):
        x = torch.from_numpy(rng.standard_normal((8, 16)).astype(np.float32))
        logits = linear(x)
        value = val_head(x)
        raw_p = rng.random((8, 16)).astype(np.float32)
        raw_p /= raw_p.sum(axis=1, keepdims=True)
        label_policy = torch.from_numpy(raw_p)
        label_value = torch.from_numpy(rng.choice([-1.0, 1.0], size=(8, 1)).astype(np.float32))

        loss_policy = nn.functional.kl_div(
            nn.functional.log_softmax(logits, dim=1), label_policy, reduction="none"
        ).sum(dim=1).mean()
        loss_value = nn.functional.mse_loss(value, label_value)
        loss = loss_policy + loss_value

        # Fix #1 path
        add_training_info(training_info, "loss_total", loss)
        add_training_info(training_info, "loss_policy", loss_policy)
        add_training_info(training_info, "loss_value", loss_value)
        add_training_info(training_info, "accuracy_policy", calculate_accuracy(logits, label_policy, 8))
        diag = calculate_policy_and_value_diagnostics(
            {"policy_logit": logits, "value": value},
            label_policy,
            label_value,
            is_scalar_value=True,
        )
        for k, v in diag.items():
            add_training_info(training_info, k, v)
        add_training_info(training_info, "python_scalar", 0.25)

        # Verify zero autograd graph retention
        for v in training_info.values():
            if isinstance(v, torch.Tensor):
                assert not v.requires_grad
                assert v.grad_fn is None
                assert v.dtype == torch.float64

        # Reference per-step .item() path
        ref_info["loss_total"] = ref_info.get("loss_total", 0.0) + loss.item()
        ref_info["loss_policy"] = ref_info.get("loss_policy", 0.0) + loss_policy.item()
        ref_info["loss_value"] = ref_info.get("loss_value", 0.0) + loss_value.item()
        max_o = np.argmax(logits.detach().numpy(), axis=1)
        max_l = np.argmax(label_policy.numpy(), axis=1)
        ref_info["accuracy_policy"] = ref_info.get("accuracy_policy", 0.0) + float((max_o == max_l).sum() / 8)
        with torch.no_grad():
            lp = nn.functional.log_softmax(logits, dim=1)
            pr = lp.exp()
            tp = label_policy.clamp_min(0.0)
            stlp = torch.where(tp > 0, torch.log(tp.clamp_min(1e-12)), torch.zeros_like(tp))
            ref_diag = {
                "policy_entropy": (-(pr * lp).sum(dim=1).mean()).float().item(),
                "target_policy_entropy": (-(tp * stlp).sum(dim=1).mean()).float().item(),
                "policy_action0_prob": pr[:, 0].mean().float().item(),
                "target_action0_prob": tp[:, 0].mean().float().item(),
                "predicted_values": value.float().mean().item(),
                "target_value": label_value.float().mean().item(),
            }
        for k, v in ref_diag.items():
            ref_info[k] = ref_info.get(k, 0.0) + v
        ref_info["python_scalar"] = ref_info.get("python_scalar", 0.0) + 0.25

    materialized = materialize_training_info(training_info)
    assert set(materialized.keys()) == set(ref_info.keys())
    for k in ref_info:
        assert isinstance(materialized[k], float)
        assert abs(materialized[k] - ref_info[k]) <= 1e-12, f"{k}: {materialized[k]} vs {ref_info[k]}"


def test_to_device_does_not_alias_reusable_numpy_buffer():
    buf = np.arange(24, dtype=np.float32)
    t = MinizeroDadaLoader._to_device(buf, (2, 3, 4), torch.device("cpu"))
    expected = buf.copy().reshape(2, 3, 4)
    buf[:] = -999.0  # Simulate next in-place DataLoader.sample_data overwrite
    assert np.array_equal(t.numpy(), expected)
