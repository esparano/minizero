"""Unit and end-to-end tests for KataGo Playout Cap Randomization (PCR)."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

MINIZERO_ROOT = Path(__file__).resolve().parents[1]
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_pcr_config_loading_and_defaults():
    cfg_base = MINIZERO_ROOT / "cfg" / "galcon_20p_etf_4l80_sim025.cfg"
    assert mz_py.load_config_file(str(cfg_base))
    assert mz_py.use_playout_cap_randomization() is False

    cfg_pcr = MINIZERO_ROOT / "cfg" / "galcon_20p_vs010_pcr.cfg"
    assert mz_py.load_config_file(str(cfg_pcr))
    assert mz_py.use_playout_cap_randomization() is True
    assert abs(mz_py.get_pcr_full_search_prob() - 0.25) < 1e-6
    assert mz_py.get_pcr_fast_simulations() == 24
    assert mz_py.get_pcr_full_simulations() == 128
    assert mz_py.get_pcr_fast_sampled_action_size() == 0
    assert mz_py.get_pcr_fast_gumbel_sample_size() == 0
    assert mz_py.load_config_string(
        "actor_pcr_fast_sampled_action_size=4:actor_pcr_fast_gumbel_sample_size=4:"
        "actor_pcr_full_sampled_action_size=8:actor_pcr_full_gumbel_sample_size=16"
    )
    assert mz_py.get_pcr_fast_sampled_action_size() == 4
    assert mz_py.get_pcr_fast_gumbel_sample_size() == 4
    assert mz_py.get_pcr_full_sampled_action_size() == 8
    assert mz_py.get_pcr_full_gumbel_sample_size() == 16
    assert mz_py.load_config_string(
        "actor_pcr_fast_sampled_action_size=0:actor_pcr_fast_gumbel_sample_size=0:"
        "actor_pcr_full_sampled_action_size=0:actor_pcr_full_gumbel_sample_size=0"
    )


def test_pcr_dataloader_masks_ps0_policy_but_keeps_value_and_aux():
    """PS:0 plies must zero policy + pct targets while keeping value + KataGo aux targets valid."""
    import minizero.learner.train as train_mod

    cfg_src = MINIZERO_ROOT / "cfg" / "galcon_20p_vs010_pcr.cfg"
    with tempfile.TemporaryDirectory(prefix="mz_pcr_dl_") as td:
        td_p = Path(td)
        cfg_p = td_p / "pcr_dl.cfg"
        cfg_txt = (
            cfg_src.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=32")
            .replace("learner_num_thread=10", "learner_num_thread=2")
        )
        cfg_p.write_text(cfg_txt, encoding="utf-8")
        assert mz_py.load_config_file(str(cfg_p))

        env = mz_py.Environment()
        env.reset_seed(4242)
        moves_sgf = []
        for ply in range(80):
            if env.is_terminal():
                break
            player_ch = "B" if env.turn() == 1 else "W"
            legal = env.legal_actions()
            act = legal[1] if len(legal) > 1 else 0
            assert env.act(act)
            if ply % 4 == 0:
                # Full-search ply: has policy distribution
                moves_sgf.append(f";{player_ch}[{act}]P[{act}:1.0]V[0.1]R[0]")
            else:
                # Fast-search ply: PS[0], no P[...]
                moves_sgf.append(f";{player_ch}[{act}]V[0.1]R[0]PS[0]")
        sgf_dir = td_p / "sgf"
        sgf_dir.mkdir()
        (sgf_dir / "1.sgf").write_text(
            f"(;FF[4]GM[1]SZ[8]SD[4242]RE[1.000000]{''.join(moves_sgf)})\n",
            encoding="utf-8",
        )

        old_py = getattr(train_mod, "py", None)
        train_mod.py = mz_py
        try:
            dl = train_mod.MinizeroDadaLoader(str(cfg_p))
            assert dl.use_aux_heads
            dl.load_data(str(td_p), 1, 1)
            batches = list(dl.iter_batches(4, device=torch.device("cpu"), prefetch=True))
            dl.close()
        finally:
            if old_py is not None:
                train_mod.py = old_py

        total_samples = 0
        full_samples = 0
        fast_samples = 0
        for batch in batches:
            features, _, label_policy, label_value, _, loss_scale, _, pct_batch, _, aux_batch, _ms_batch = batch
            pol = label_policy[:, 0]  # (B, pair_action_size)
            pol_sum = pol.sum(dim=1)
            is_full = pol_sum > 0.5
            is_fast = pol_sum < 1e-6
            assert (is_full | is_fast).all(), "Every sample must be either normalized full-search or zeroed fast-search"
            full_samples += int(is_full.sum().item())
            fast_samples += int(is_fast.sum().item())
            total_samples += int(pol.shape[0])

            # pct_pair_weight must be strictly 0 on fast plies
            _, pct_w, _ = pct_batch
            if is_fast.any():
                assert (pct_w[is_fast] == 0.0).all()

            # Value and KataGo aux heads remain valid on 100% of samples (including fast plies!)
            assert torch.isfinite(label_value).all()
            aux_own, aux_prod = aux_batch
            assert ((aux_own[:, :20, :] >= 0) & (aux_own[:, :20, :] <= 2)).all()
            assert (aux_own[:, 20:, :] == -1).all()
            assert ((aux_prod >= 0.0) & (aux_prod <= 1.0)).all()

        assert full_samples > 0 and fast_samples > 0
        ratio = full_samples / float(total_samples)
        assert 0.05 < ratio < 0.55, f"Unexpected full-search ratio {ratio:.3f}"


def test_pcr_masked_loss_katago_full_batch_norm_and_all_masked_safety():
    """KataGo PCR loss normalization averages over full batch B (no 1/p grad amplification) and is NaN-free on 0-valid batches."""
    import minizero.learner.train as train_mod
    from minizero.network.py.create_network import create_network

    cfg_pcr = MINIZERO_ROOT / "cfg" / "galcon_20p_vs010_pcr.cfg"
    assert mz_py.load_config_file(str(cfg_pcr))

    old_py = getattr(train_mod, "py", None)
    train_mod.py = mz_py
    try:
        torch.manual_seed(7)
        logits = torch.randn(4, 10, requires_grad=True)
        vals = torch.randn(4, 1, requires_grad=True)
        lbl_pol = torch.zeros(4, 10)
        lbl_pol[0] = torch.softmax(torch.randn(10), dim=0)
        lbl_val = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]])
        loss_scale = torch.ones(4)

        # 1. Single full-search row + 3 masked rows must equal 1/4 of 1-row policy loss (KataGo 1/B norm)
        lp_4, lv_4, _ = train_mod.calculate_loss(
            {"policy_logit": logits, "value": vals}, lbl_pol, lbl_val, None, loss_scale
        )
        lp_1, _, _ = train_mod.calculate_loss(
            {"policy_logit": logits[:1], "value": vals[:1]}, lbl_pol[:1], lbl_val[:1], None, loss_scale[:1]
        )
        torch.testing.assert_close(lp_4, 0.25 * lp_1, atol=1e-6, rtol=1e-6)
        assert torch.isfinite(lv_4)

        # 2. All-masked batch (0 full-search rows): policy loss == 0, value loss still finite & has grads
        logits_z = torch.randn(4, 10, requires_grad=True)
        vals_z = torch.randn(4, 1, requires_grad=True)
        lp_0, lv_0, _ = train_mod.calculate_loss(
            {"policy_logit": logits_z, "value": vals_z},
            torch.zeros(4, 10),
            lbl_val,
            None,
            loss_scale,
        )
        assert lp_0.item() == 0.0
        (lp_0 + lv_0).backward()
        assert torch.isfinite(vals_z.grad).all() and vals_z.grad.abs().sum().item() > 0.0

        # 3. Accuracy & diagnostics ignore masked rows and report pcr_full_search_rate == 0.25
        diag = train_mod.calculate_policy_and_value_diagnostics(
            {"policy_logit": logits, "value": vals}, lbl_pol, lbl_val, True
        )
        assert abs(float(diag["pcr_full_search_rate"]) - 0.25) < 1e-6

        # 4. Conditional send-pct loss uses full-batch 1/B normalization (0.25x for 1/4 valid rows)
        net = create_network(
            game_name="galcon_entity_20p_p64_f50",
            num_input_channels=38,
            input_channel_height=164,
            input_channel_width=1,
            num_hidden_channels=32,
            hidden_channel_height=164,
            hidden_channel_width=1,
            num_action_feature_channels=4,
            num_blocks=1,
            action_size=1 + 20 * 4096 + 3200,
            num_value_hidden_channels=32,
            discrete_value_size=1,
            network_type_name="alphazero",
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=32,
            block_type="entity_transformer_fast",
            num_send_pcts=20,
            pair_action_size=1 + 4096 + 3200,
            pct_head_hidden_dim=32,
            max_planets=64,
            max_fleets_per_side=50,
            use_aux_heads=True,
        ).eval()
        x = torch.zeros((4, 38, 164, 1), dtype=torch.float32)
        x[:, -2, :, :] = 1.0
        x[:, 0, :6, 0] = 1.0
        x[:, 3, :2, 0] = 1.0
        x[:, 4, 2:4, 0] = 1.0
        x[:, 5, 4:6, 0] = 1.0
        out = net.forward_with_counts(x, 6, 0, 0)
        pct_idx = torch.zeros((4, 2), dtype=torch.long)
        pct_idx[0, 0] = 1
        pct_w = torch.zeros((4, 2), dtype=torch.float32)
        pct_w[0, 0] = 0.8
        pct_t = torch.zeros((4, 2, 20), dtype=torch.float32)
        pct_t[0, 0, 9] = 1.0
        pm = torch.tensor([1.0, 0.0, 0.0, 0.0])
        lpct_4, _ = train_mod.calculate_pct_loss_and_diagnostics(
            net, out["pct_feat"], (pct_idx, pct_w, pct_t), loss_scale, 64, policy_mask=pm
        )
        lpct_1, _ = train_mod.calculate_pct_loss_and_diagnostics(
            net, out["pct_feat"][:1], (pct_idx[:1], pct_w[:1], pct_t[:1]), loss_scale[:1], 64, policy_mask=pm[:1]
        )
        torch.testing.assert_close(lpct_4, 0.25 * lpct_1, atol=1e-5, rtol=1e-5)

        # 5. Multiselect sel & pct losses also use full-batch 1/B normalization and 0 on all-masked
        ms_net = create_network(
            game_name="galcon_entity_20p_p64_f50",
            num_input_channels=38,
            input_channel_height=164,
            input_channel_width=1,
            num_hidden_channels=32,
            hidden_channel_height=164,
            hidden_channel_width=1,
            num_action_feature_channels=4,
            num_blocks=1,
            action_size=65,
            num_value_hidden_channels=32,
            discrete_value_size=1,
            network_type_name="alphazero",
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=32,
            block_type="entity_transformer_fast",
            num_send_pcts=20,
            pair_action_size=65,
            pct_head_hidden_dim=32,
            max_planets=64,
            max_fleets_per_side=50,
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
        ).eval()
        ms_out = ms_net.forward_with_counts(x, 6, 0, 0)
        ms_cand_tgt = torch.zeros((4, 2), dtype=torch.long)
        ms_cand_tgt[:, 0] = 3
        ms_cand_pct = torch.zeros((4, 2), dtype=torch.long)
        ms_cand_pct[:, 0] = 9
        ms_cand_weight = torch.zeros((4, 2), dtype=torch.float32)
        ms_cand_weight[:, 0] = 0.8
        pmask_bits = torch.zeros((4, 2, 64), dtype=torch.float32)
        pmask_bits[:, 0, 0] = 1.0
        sel_target = torch.zeros((4, 2, 6), dtype=torch.float32)
        sel_target[:, 0, 0] = 1.0
        sel_legal = torch.zeros((4, 2, 6), dtype=torch.float32)
        sel_legal[:, 0, :2] = 1.0
        has_planet_send = torch.zeros((4, 2), dtype=torch.float32)
        has_planet_send[:, 0] = 1.0
        sel_n_planets = torch.ones((4, 2), dtype=torch.float32)
        sel_n_fleets = torch.zeros((4, 2), dtype=torch.float32)
        ms_batch_4 = (
            ms_cand_tgt, ms_cand_pct, ms_cand_weight, pmask_bits,
            sel_target, sel_legal, has_planet_send, sel_n_planets, sel_n_fleets, 6, 0,
        )
        ms_batch_1 = tuple(t[:1] if isinstance(t, torch.Tensor) else t for t in ms_batch_4)
        lms_sel_4, lms_pct_4, _ = train_mod.calculate_ms_loss_and_diagnostics(
            ms_net, ms_out["ms_feat"], ms_batch_4, loss_scale, policy_mask=pm
        )
        lms_sel_1, lms_pct_1, _ = train_mod.calculate_ms_loss_and_diagnostics(
            ms_net, ms_out["ms_feat"][:1], ms_batch_1, loss_scale[:1], policy_mask=pm[:1]
        )
        torch.testing.assert_close(lms_sel_4, 0.25 * lms_sel_1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(lms_pct_4, 0.25 * lms_pct_1, atol=1e-5, rtol=1e-5)
        lms_sel_0, lms_pct_0, _ = train_mod.calculate_ms_loss_and_diagnostics(
            ms_net, ms_out["ms_feat"], ms_batch_4, loss_scale, policy_mask=torch.zeros(4)
        )
        assert lms_sel_0.item() == 0.0 and lms_pct_0.item() == 0.0
    finally:
        if old_py is not None:
            train_mod.py = old_py


def test_pcr_e2e_cpu_selfplay_and_learner():
    """End-to-end 1-iter CPU training with PCR: verifies mixed PS:0/full SGFs and finite OP metrics."""
    with tempfile.TemporaryDirectory(prefix="mz_pcr_e2e_") as td:
        td_p = Path(td)
        run_dir = td_p / "pcr_run"
        cfg_p = td_p / "pcr_tiny.cfg"
        base_txt = (MINIZERO_ROOT / "cfg" / "galcon_20p_vs010_pcr.cfg").read_text(encoding="utf-8")
        overrides = {
            "nn_num_blocks": "1",
            "nn_num_hidden_channels": "32",
            "nn_num_value_hidden_channels": "32",
            "nn_policy_head_embed_dim": "32",
            "nn_pct_head_hidden_dim": "32",
            "nn_use_bf16": "false",
            "env_galcon_num_planets": "6",
            "env_galcon_max_episode_steps": "14",
            "zero_num_games_per_iteration": "2",
            "zero_end_iteration": "1",
            "zero_replay_buffer": "4",
            "learner_training_step": "2",
            "learner_training_display_step": "1",
            "learner_batch_size": "8",
            "learner_num_thread": "1",
            "actor_num_simulation": "6",
            "actor_pcr_full_search_prob": "0.40",
            "actor_pcr_fast_simulations": "3",
            "actor_pcr_full_simulations": "10",
            "actor_pcr_full_sampled_action_size": "12",
            "actor_pcr_full_gumbel_sample_size": "8",
            "actor_pcr_fast_sampled_action_size": "4",
            "actor_pcr_fast_gumbel_sample_size": "4",
        }
        lines = []
        seen = set()
        for ln in base_txt.splitlines():
            key = ln.split("=", 1)[0].strip() if "=" in ln else ""
            if key in overrides:
                lines.append(f"{key}={overrides[key]}")
                seen.add(key)
            else:
                lines.append(ln)
        for k, v in overrides.items():
            if k not in seen:
                lines.append(f"{k}={v}")
        cfg_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

        port = _free_port()
        env = os.environ.copy()
        env["SP_BATCH"] = "2"
        env["SP_THREADS"] = "1"
        env["ENABLE_ELO"] = "0"
        proc = subprocess.run(
            [
                str(MINIZERO_ROOT / "scripts" / "train-galcon.sh"),
                str(run_dir),
                "1",
                str(cfg_p),
                "cpu",
                str(port),
            ],
            cwd=str(MINIZERO_ROOT),
            env=env,
            text=True,
            capture_output=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"train-galcon.sh failed:\nSTDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"

        sgf_file = run_dir / "sgf" / "1.sgf"
        assert sgf_file.is_file()
        sgf_txt = sgf_file.read_text(encoding="utf-8")
        num_fast = len(re.findall(r"PS\[0\]", sgf_txt))
        num_full = len(re.findall(r"P\[", sgf_txt))
        assert num_fast > 0, f"Expected PS[0] fast plies in SGF, got 0. SGF snippet: {sgf_txt[:400]}"
        assert num_full > 0, f"Expected P[...] full plies in SGF, got 0. SGF snippet: {sgf_txt[:400]}"

        op_log = (run_dir / "op.log").read_text(encoding="utf-8")
        assert "pcr_full_search_rate:" in op_log, f"Missing pcr_full_search_rate in op.log:\n{op_log[-800:]}"
        assert "loss_aux_own:" in op_log
        assert "nan" not in op_log.lower(), f"NaN in op.log:\n{op_log[-800:]}"
        assert (run_dir / "model" / "weight_iter_2.pt").is_file()


def test_actor_sampled_root_apply_without_noise_config_flag():
    """Verify actor_sampled_root_apply_without_noise parses cleanly via C++ config loader."""
    from build.galcon import minizero_py as mz_py

    assert mz_py.load_config_string(
        "actor_sampled_action_size=2:"
        "actor_sampled_root_action_size=16:"
        "actor_sampled_root_apply_without_noise=true"
    )
    assert mz_py.load_config_string("actor_sampled_root_apply_without_noise=false")

