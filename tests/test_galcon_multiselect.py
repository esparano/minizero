import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_ms_cfg_str(num_planets: int = 8, max_steps: int = 60) -> str:
    return (
        "env_galcon_obs_mode=entity:"
        "env_galcon_feature_version=1:"
        "env_galcon_max_planets=64:"
        "env_galcon_max_fleets_per_side=50:"
        f"env_galcon_num_planets={num_planets}:"
        "env_galcon_grid_square_size=25.0:"
        "env_galcon_grid_max_x=150.0:"
        "env_galcon_grid_max_y=120.0:"
        f"env_galcon_max_episode_steps={max_steps}:"
        "env_galcon_tick_seconds=0.25:"
        "env_galcon_fleet_speed=40.0:"
        "env_galcon_num_send_pcts=20:"
        "env_galcon_enable_fleet_redirection=true:"
        "env_galcon_enable_multiselect=true:"
        "env_galcon_simultaneous_moves=true:"
        "env_galcon_landing_buckets=10:"
        "env_galcon_neutral_min_cost=0.0:"
        "env_galcon_neutral_max_cost=20.0"
    )


def test_ms_token_and_simultaneous_env_execution():
    from build.galcon import minizero_py as mz_py

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=80))
    env = mz_py.Environment()
    env.reset_seed(12345)
    assert env.is_multiselect()
    assert env.policy_size() == 1 + 64
    assert env.pair_policy_size() == 1 + 64

    # Give P1 two planets and one fleet in flight via reset_with_planets + one initial send
    planets = env.get_planets()
    p_id = [int(p["id"]) for p in planets]
    p_owner = [1, 1, 1, 2, 2, 0, 0, 0]
    p_ships = [50.0, 40.0, 30.0, 50.0, 40.0, 10.0, 10.0, 10.0]
    p_x = [float(p["x"]) for p in planets]
    p_y = [float(p["y"]) for p in planets]
    p_prod = [float(p["production"]) for p in planets]
    p_radius = [float(p["radius"]) for p in planets]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 77)

    # Tick 1: P1 sends from planet 2 to planet 5 (50%) so P1 has a fleet in flight
    assert env.step_simultaneous(["MS5_50_4_0"], ["PASS"])
    fleets_after_1 = [f for f in env.get_fleets() if int(f["owner"]) == 1]
    assert len(fleets_after_1) == 1
    assert int(fleets_after_1[0]["target_idx"]) == 5

    # Verify legal multiselect masks for target 6: planets 0,1,2 and fleet slot 0 should all be legal
    env.set_turn(1)
    legal_pm, legal_fm = env.legal_multiselect_masks(6)
    assert (legal_pm & 0b111) == 0b111
    assert (legal_fm & 0b1) == 0b1

    # Tick 2: Joint multi-select! Planets 0 & 1 send 50% AND fleet 0 redirects to target 6!
    assert env.step_simultaneous(["MS6_50_3_1"], ["PASS"])
    fleets_after_2 = [f for f in env.get_fleets() if int(f["owner"]) == 1]
    assert len(fleets_after_2) == 3, f"Expected 1 redirected + 2 newly launched fleets, got {len(fleets_after_2)}"
    assert all(int(f["target_idx"]) == 6 for f in fleets_after_2)


def test_ms_disallow_joint_planet_and_fleet_selection():
    from build.galcon import minizero_py as mz_py

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=80) + ":env_galcon_multiselect_allow_joint=false")
    env = mz_py.Environment()
    assert env.is_multiselect()
    assert not env.is_multiselect_allow_joint()
    env.reset_seed(12345)
    planets = env.get_planets()
    p_id = [int(p["id"]) for p in planets]
    p_owner = [1, 1, 1, 2, 2, 0, 0, 0]
    p_ships = [50.0, 40.0, 30.0, 50.0, 40.0, 10.0, 10.0, 10.0]
    p_x = [float(p["x"]) for p in planets]
    p_y = [float(p["y"]) for p in planets]
    p_prod = [float(p["production"]) for p in planets]
    p_radius = [float(p["radius"]) for p in planets]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 77)

    # Tick 1: Launch a fleet from planet 2 -> 5
    assert env.step_simultaneous(["MS5_50_4_0"], ["PASS"])
    # Tick 2: Joint planet+fleet token MUST be rejected by act_str (isLegalAction) when allow_joint=false
    env.set_turn(1)
    assert not env.act_str(1, "MS6_50_3_1"), "Joint planet+fleet action must be illegal when allow_joint=false"
    # Planets-only multi-select MUST succeed
    assert env.act_str(1, "MS6_50_3_0")
    assert env.act_str(2, "PASS")
    # Fleets-only redirect MUST also succeed
    env.set_turn(1)
    assert env.act_str(1, "MS7_50_0_1")


def test_ms_network_torchscript_and_console_smoke(tmp_path: Path):
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60))
    env = mz_py.Environment()
    env.reset_seed(42)

    net = create_network(
        game_name=env.name(),
        num_input_channels=mz_py.get_nn_num_input_channels(),
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=32,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=32,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=32,
    )
    # Give output projections non-zero weights to test non-trivial math
    torch.manual_seed(0)
    with torch.no_grad():
        net.ms_sel_head.out_fc.weight.normal_(0.0, 0.2)
        net.ms_sel_head.out_fc.bias.normal_(0.0, 0.1)
        net.ms_pct_head.out_fc.weight.normal_(0.0, 0.2)
        net.ms_pct_head.out_fc.bias.normal_(0.0, 0.1)
        net.ms_target_head.tgt_out.weight.normal_(0.0, 0.2)
        net.ms_target_head.pass_fc2.weight.normal_(0.0, 0.2)
    net.eval()

    scripted = torch.jit.script(net)
    pt_path = tmp_path / "ms_test.pt"
    scripted.save(str(pt_path))
    reloaded = torch.jit.load(str(pt_path), map_location="cpu")
    reloaded.eval()

    assert reloaded.is_multiselect()
    wdict = reloaded.get_multiselect_head_weights()
    for k in (
        "sel_own_w", "sel_tgt_w", "sel_tgt_b", "sel_prod_w", "sel_extra_w", "sel_out_w", "sel_out_b", "sel_fleet_bias",
        "pct_glob_w", "pct_tgt_w", "pct_tgt_b", "pct_sel_w", "pct_out_w", "pct_out_b",
    ):
        assert k in wdict, f"Missing weight key {k}"

    feat = torch.from_numpy(np.array(env.features(0), dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        out = reloaded.forward_with_counts(feat, 8, 0, 0)
        assert out["policy_logit"].shape == (1, 65)
        assert out["ms_feat"].shape == (1, 1 + 64 + 50, 32 + 4)
        assert out["aux_own_logit"].shape == (1, 8, 3, 3)
        assert out["aux_prod_logit"].shape == (1, 3)

        tgt_t = torch.tensor([[3, 5]], dtype=torch.long)
        sel_l = reloaded.score_multiselect_sel(out["ms_feat"], tgt_t, 8, 0)
        assert sel_l.shape == (1, 2, 8)
        assert torch.isfinite(sel_l).all()

        pm_bits = torch.zeros((1, 2, 8), dtype=torch.float32)
        pm_bits[0, 0, 0] = 1.0
        pm_bits[0, 1, 0] = 1.0
        pm_bits[0, 1, 1] = 1.0
        pct_l = reloaded.score_multiselect_pct(out["ms_feat"], tgt_t, pm_bits)
        assert pct_l.shape == (1, 2, 20)
        assert torch.isfinite(pct_l).all()

    # Verify C++ LibTorch console loads the scripted .pt and generates legal MS/PASS tokens
    cfg_path = tmp_path / "ms_test.cfg"
    cfg_path.write_text(
        "\n".join(line for line in _load_ms_cfg_str(num_planets=8, max_steps=60).split(":")) + "\n"
        "actor_num_simulation=8\n"
        "actor_use_gumbel=true\n"
        "actor_use_gumbel_noise=false\n"
        "actor_gumbel_sample_size=8\n"
        "actor_use_sampled_actions=true\n"
        "actor_sampled_action_size=8\n"
        "actor_sampled_with_replacement=true\n"
        "actor_select_action_by_count=true\n"
        "actor_select_action_by_softmax_count=false\n"
        "nn_num_blocks=2\n"
        "nn_num_hidden_channels=32\n"
        "nn_num_value_hidden_channels=32\n"
        "nn_block_type=entity_transformer_fast\n"
        "nn_multiselect_hidden_dim=32\n"
        "nn_entity_slice_mode=bucket\n"
    )
    from tools.eval_galcon_bots import MiniZeroConsolePlayer, MiniZeroPolicyPlayer, ArenaSimSpec

    spec = ArenaSimSpec.from_cfg(cfg_path)
    player = MiniZeroConsolePlayer(pt_path, cfg_path, simulations=1, gpu_id=-1)
    py_player = MiniZeroPolicyPlayer(pt_path, gpu_id=-1)
    try:
        player.reset_seed(42)
        env.reset_seed(42)
        # Play 12 ticks comparing C++ LibTorch CPU head evaluator (simulations=1 greedy)
        # against Python TorchScript score_multiselect_sel / score_multiselect_pct bit-for-bit!
        for _tick in range(12):
            if env.is_terminal():
                break
            cpp_tok1 = player.reg_genmove_token(1)
            cpp_tok2 = player.reg_genmove_token(2)
            env.set_turn(1)
            py_tok1 = py_player.pick_token(env, spec)
            env.set_turn(2)
            py_tok2 = py_player.pick_token(env, spec)
            assert cpp_tok1 == py_tok1, f"P1 C++/Py parity mismatch at tick {_tick}: cpp={cpp_tok1} vs py={py_tok1}"
            assert cpp_tok2 == py_tok2, f"P2 C++/Py parity mismatch at tick {_tick}: cpp={cpp_tok2} vs py={py_tok2}"
            player.step_simultaneous([cpp_tok1], [cpp_tok2])
            assert env.step_simultaneous([cpp_tok1], [cpp_tok2])
    finally:
        player.close()

    # Also verify MCTS search (simulations=8) produces valid tokens
    mcts_player = MiniZeroConsolePlayer(pt_path, cfg_path, simulations=8, gpu_id=-1)
    try:
        mcts_player.reset_seed(42)
        env.reset_seed(42)
        tok1 = mcts_player.reg_genmove_token(1)
        tok2 = mcts_player.reg_genmove_token(2)
        assert tok1 == "PASS" or tok1.startswith("MS"), f"Unexpected P1 token: {tok1}"
        assert tok2 == "PASS" or tok2.startswith("MS"), f"Unexpected P2 token: {tok2}"
        mcts_player.step_simultaneous([tok1], [tok2])
        assert env.step_simultaneous([tok1], [tok2])
    finally:
        mcts_player.close()


def test_ms_e2e_cpu_training_and_bot_eval(tmp_path: Path):
    """2-iteration CPU-only end-to-end training smoke test (SP + OP + SGF + aux + bot eval)."""
    cfg_path = tmp_path / "ms_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_etf_4l80_sim025_vs010_aux_ms.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_num_simulation=8",
            "actor_gumbel_sample_size=8",
            "actor_sampled_action_size=8",
            "zero_num_games_per_iteration=4",
            "zero_replay_buffer=4",
            "zero_server_overlap_sp_op=false",
            "learner_training_step=6",
            "learner_training_display_step=3",
            "learner_batch_size=16",
            "learner_num_thread=2",
            "env_galcon_num_planets=6",
            "env_galcon_grid_max_x=100.0",
            "env_galcon_grid_max_y=100.0",
            "env_galcon_max_episode_steps=40",
            "env_galcon_neutral_max_cost=15.0",
        ])
        + "\n"
    )

    run_name = f"pytest_ms_smoke_{os.getpid()}"
    run_dir = tmp_path / run_name
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "8"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"

    # Run train-galcon.sh directly with a clean unused port
    cmd = [
        "bash",
        str(ROOT / "scripts" / "train-galcon.sh"),
        str(run_dir),
        "2",
        str(cfg_path),
        "cpu",
        "19873",
    ]
    res = subprocess.run(cmd, cwd=str(ROOT), env=env_vars, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"train-galcon.sh failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    sgf1 = run_dir / "sgf" / "1.sgf"
    sgf2 = run_dir / "sgf" / "2.sgf"
    assert sgf1.is_file() and sgf2.is_file()
    sgf1_txt = sgf1.read_text()
    assert ";B[MS" in sgf1_txt or ";B[PASS]" in sgf1_txt, f"Expected MS/PASS moves in SGF: {sgf1_txt[:300]}"
    assert "P[" in sgf1_txt

    op_log = (run_dir / "op.log").read_text()
    for metric in (
        "loss_ms_tgt:",
        "loss_ms_sel:",
        "loss_ms_pct:",
        "ms_sel_accuracy:",
        "ms_avg_planets_selected:",
        "ms_avg_fleets_selected:",
        "loss_aux_own:",
        "loss_aux_prod:",
    ):
        assert metric in op_log, f"Missing {metric} in op.log:\n{op_log[-2000:]}"
    assert "NaN-Guard" not in op_log, f"Unexpected NaN-Guard in op.log:\n{op_log[-2000:]}"

    model_pt = run_dir / "model" / "weight_iter_12.pt"
    assert model_pt.is_file()

    # Check SGF behavior analyzer works on multiselect SGFs
    from build.galcon import minizero_py as mz_py
    from tools.galcon_behavior_metrics import GalconMetricsConfig, analyze_sgf_file

    assert mz_py.load_config_file(str(run_dir / f"{run_name}.cfg"))
    env = mz_py.Environment()
    a0_rate, beh = analyze_sgf_file(sgf1, env, cfg=GalconMetricsConfig.from_cfg_file(run_dir / f"{run_name}.cfg"))
    assert a0_rate is not None and 0.0 <= a0_rate <= 1.0
    assert "timeout_rate" in beh

    # Check eval_galcon_bots.py works with both --simulations 0 (raw policy) and --simulations 8 (C++ MCTS)
    from tools.eval_galcon_bots import evaluate

    res0 = evaluate(model_pt, run_dir / f"{run_name}.cfg", ["waffleopt"], num_seeds=1, simulations=0, gpu_id=-1, base_seed=50000)
    assert res0["waffleopt"]["games"] == 2
    res8 = evaluate(model_pt, run_dir / f"{run_name}.cfg", ["waffleopt"], num_seeds=1, simulations=8, gpu_id=-1, base_seed=50000)
    assert res8["waffleopt"]["games"] == 2


def test_ms_sparse_init_root_k_and_lean_sgf(tmp_path: Path):
    """Verify sparse negative mask init (planets -1.2, fleets -2.7), decoupled K_root=16/K=8, and <=8 SGF P[] entries."""
    import re
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60))
    env = mz_py.Environment()
    env.reset_seed(77)
    planets = env.get_planets()
    p_id = [int(p["id"]) for p in planets]
    p_owner = [1, 1, 1, 2, 2, 0, 0, 0]
    p_ships = [50.0, 40.0, 30.0, 50.0, 40.0, 10.0, 10.0, 10.0]
    p_x = [float(p["x"]) for p in planets]
    p_y = [float(p["y"]) for p in planets]
    p_prod = [float(p["production"]) for p in planets]
    p_radius = [float(p["radius"]) for p in planets]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 77)
    assert env.step_simultaneous(["MS5_50_4_0"], ["PASS"])
    env.set_turn(1)

    net = create_network(
        game_name=env.name(),
        num_input_channels=mz_py.get_nn_num_input_channels(),
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=32,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=32,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=32,
    )
    net.eval()
    feat = torch.from_numpy(np.array(env.features(0), dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        out = net.forward_with_counts(feat, 8, 1, 0)
        sel_l = net.score_multiselect_sel(out["ms_feat"], torch.tensor([[6]], dtype=torch.long), 8, 1)
    assert sel_l.shape == (1, 1, 9)
    assert torch.allclose(sel_l[0, 0, :8], torch.full((8,), -1.2), atol=1e-5)
    assert math.isclose(float(sel_l[0, 0, 8].item()), -2.7, abs_tol=1e-5)

    # 1-iter CPU smoke with K_root=16 / K=8 / m=8 / greedy_first=true / flip_on_collision=true
    cfg_path = tmp_path / "ms_explore_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_etf_4l80_sim025_vs010_aux_ms_explore.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_num_simulation=8",
            "actor_gumbel_sample_size=8",
            "actor_sampled_action_size=8",
            "actor_sampled_root_action_size=16",
            "zero_num_games_per_iteration=4",
            "zero_replay_buffer=4",
            "zero_server_overlap_sp_op=false",
            "learner_training_step=6",
            "learner_training_display_step=3",
            "learner_batch_size=16",
            "learner_num_thread=2",
            "env_galcon_num_planets=6",
            "env_galcon_grid_max_x=100.0",
            "env_galcon_grid_max_y=100.0",
            "env_galcon_max_episode_steps=40",
            "env_galcon_neutral_max_cost=15.0",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_ms_exp_v2_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "8"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19874"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"train-galcon.sh failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    sgf_txt = (run_dir / "sgf" / "1.sgf").read_text()
    p_blocks = re.findall(r"P\[([^\]]+)\]", sgf_txt)
    assert len(p_blocks) > 0
    max_p_entries = max(pb.count(",") + 1 for pb in p_blocks)
    assert max_p_entries <= 8, f"Expected lean SGF P[] <= 8 entries, got {max_p_entries}"


def test_ms_pcr_ps0_masking_and_e2e(tmp_path: Path):
    """Verify KataGo PCR + Multiselect: PS[0] plies omit P[] and are masked cleanly from tgt/sel/pct losses."""
    import re

    cfg_path = tmp_path / "ms_pcr_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_etf_4l80_sim025_aux_ms_explore_pcr.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_pcr_full_search_prob=0.35",
            "actor_pcr_fast_simulations=4",
            "actor_pcr_full_simulations=12",
            "zero_num_games_per_iteration=4",
            "zero_replay_buffer=4",
            "zero_server_overlap_sp_op=false",
            "learner_training_step=6",
            "learner_training_display_step=3",
            "learner_batch_size=32",
            "learner_num_thread=2",
            "env_galcon_num_planets=6",
            "env_galcon_grid_max_x=100.0",
            "env_galcon_grid_max_y=100.0",
            "env_galcon_max_episode_steps=40",
            "env_galcon_neutral_max_cost=15.0",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_ms_pcr_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "8"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19875"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"train-galcon.sh failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    sgf_txt = (run_dir / "sgf" / "1.sgf").read_text()
    ps0_cnt = sgf_txt.count("PS[0]")
    p_blocks = re.findall(r"P\[([^\]]+)\]", sgf_txt)
    assert ps0_cnt > 0, "Expected PS[0] fast-search plies in PCR multiselect SGF"
    assert len(p_blocks) > 0, "Expected full-search P[] blocks in PCR multiselect SGF"
    assert max(pb.count(",") + 1 for pb in p_blocks) <= 8

    op_log = (run_dir / "op.log").read_text()
    for metric in ("pcr_full_search_rate:", "loss_ms_tgt:", "loss_ms_sel:", "loss_ms_pct:", "ms_sel_accuracy:"):
        assert metric in op_log, f"Missing {metric} in op.log:\n{op_log[-2000:]}"
    m_rate = re.findall(r"pcr_full_search_rate:\s*([0-9.]+)", op_log)
    assert m_rate and 0.05 < float(m_rate[-1]) < 0.85, f"Unexpected pcr_full_search_rate: {m_rate}"
    assert "NaN-Guard" not in op_log


def test_step_frac_disabled_and_simultaneous_resign_e2e(tmp_path):
    """Verify channel 9 (step_frac) is permanently zero and simultaneous resign works cleanly without 0-move SGFs."""
    import re
    from build.galcon import minizero_py as mz_py

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60))
    env = mz_py.Environment()
    env.reset_seed(91)
    planets = env.get_planets()
    p_id = [int(p["id"]) for p in planets]
    p_owner = [1, 1, 2, 2, 0, 0, 0, 0]
    p_ships = [50.0, 40.0, 50.0, 40.0, 10.0, 10.0, 10.0, 10.0]
    p_x = [float(p["x"]) for p in planets]
    p_y = [float(p["y"]) for p in planets]
    p_prod = [float(p["production"]) for p in planets]
    p_radius = [float(p["radius"]) for p in planets]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 91)
    for _ in range(5):
        assert env.step_simultaneous(["MS4_20_1_0"], ["MS5_20_4_0"])
    feat = np.array(env.features(0), dtype=np.float32)
    assert feat.shape[0] > 9
    assert float(np.max(np.abs(feat[9]))) == 0.0, f"Channel 9 (step_frac) must be permanently 0.0, got max={np.max(np.abs(feat[9]))}"

    # Force resignation (threshold=1.5 > max possible win rate 1.0) with disable_ratio=0.0:
    # tick-0 guard must ensure >= 2 actions (1 full tick) before resigning, valid RE, and clean OP.
    cfg_path = tmp_path / "ms_resign_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_etf_4l80_sim025_aux_ms_explore_pcr.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_use_playout_cap_randomization=false",
            "actor_num_simulation=8",
            "actor_gumbel_sample_size=4",
            "actor_sampled_action_size=4",
            "actor_sampled_root_action_size=8",
            "actor_resign_threshold=1.5",
            "zero_disable_resign_ratio=0.0",
            "zero_num_games_per_iteration=4",
            "zero_num_parallel_games=4",
            "zero_num_threads=2",
            "learner_training_step=2",
            "learner_training_display_step=2",
            "learner_batch_size=8",
            "learner_num_thread=2",
            "env_galcon_num_planets=8",
            "env_galcon_max_episode_steps=40",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_ms_resign_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "4"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19876"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"train-galcon.sh resign smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    games = [l for l in (run_dir / "sgf" / "1.sgf").read_text().splitlines() if l.strip()]
    assert len(games) == 4
    for g in games:
        moves = re.findall(r";[BW]\[", g)
        assert len(moves) == 2, f"Expected immediate resign after tick 0 (2 half-plies), got {len(moves)}: {g[:120]}"
        assert ("RE[1]" in g) or ("RE[-1]" in g), f"Expected decisive resign RE tag in {g[:120]}"
    assert "NaN-Guard" not in (run_dir / "op.log").read_text()


def test_v2_core_and_v2_dfull_schemas_e2e(tmp_path):
    """Verify compact v2_core (65 ch) and v2_dfull (67 ch) feature invariants + 1-iter PCR+resign CPU training."""
    from build.galcon import minizero_py as mz_py

    # 1. v2_core (version=2): 63 entity + 2 turn = 65 channels
    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + ":env_galcon_feature_version=2")
    assert mz_py.get_nn_num_input_channels() == 65
    env2 = mz_py.Environment()
    env2.reset_seed(123)
    assert env2.step_simultaneous(["MS2_50_1_0"], ["MS3_50_2_0"])
    env2.set_turn(1)
    f2 = np.array(env2.features(0), dtype=np.float32)
    assert f2.shape[0] == 65 and np.isfinite(f2).all()
    # Global scale populated on planet ch 9 & 16 and fleet ch 9 & 5
    assert float(f2[9, 0, 0]) > 0.0 and float(f2[16, 0, 0]) > 0.0
    assert abs(float(f2[9, 0, 0]) - float(f2[9, 64, 0])) < 1e-6
    assert abs(float(f2[16, 0, 0]) - float(f2[5, 64, 0])) < 1e-6
    # nearby_fleets (37..50) >= inc_fleets (23..36) everywhere
    assert float(np.min(f2[37:51, :8, 0] - f2[23:37, :8, 0])) >= -1e-6
    # J_fixed surrounding-fleet taper: newly launched fleet from p0 -> p2 is touching p0 while facing away (theta ~ pi);
    # with raw_e taper, its touching slice must land instantaneously in bucket 0 (<0.25s, ch 37) on p0.
    assert float(f2[37, 0, 0]) > 0.0, f"Expected J_fixed surrounding fleet in <0.25s bucket on p0, got {f2[37, 0, 0]}"

    # 2. v2_dfull (version=3): 65 entity + 2 turn = 67 channels, signed FullAttack min_net / end_net
    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + ":env_galcon_feature_version=3")
    assert mz_py.get_nn_num_input_channels() == 67
    env3 = mz_py.Environment()
    env3.reset_seed(123)
    planets = env3.get_planets()
    p_id = [int(p["id"]) for p in planets]
    # P1 overwhelmingly strong (p0=200 ships), P2 weak (p1=10 ships)
    p_owner = [1, 2, 0, 0, 0, 0, 0, 0]
    p_ships = [200.0, 10.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
    p_x = [float(p["x"]) for p in planets]
    p_y = [float(p["y"]) for p in planets]
    p_prod = [100.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0, 20.0]
    p_radius = [float(p["radius"]) for p in planets]
    env3.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 123)
    env3.set_turn(1)
    f3_p1 = np.array(env3.features(0), dtype=np.float32)
    assert f3_p1.shape[0] == 67 and np.isfinite(f3_p1).all()
    # From P1's perspective: both min_net (ch 63) and end_net (ch 64) on p0 must be strictly positive
    assert float(f3_p1[63, 0, 0]) > 0.1 and float(f3_p1[64, 0, 0]) > 0.1
    # From P2's perspective: both min_net and end_net on p0 must be strictly negative
    env3.set_turn(2)
    f3_p2 = np.array(env3.features(0), dtype=np.float32)
    assert float(f3_p2[63, 0, 0]) < -0.1 and float(f3_p2[64, 0, 0]) < -0.1

    # 3. 1-iter CPU e2e smoke with galcon_20p_v2_dfull_pcr.cfg (v3 + PCR + resign)
    cfg_path = tmp_path / "v2_dfull_pcr_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_v2_dfull_pcr.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_num_simulation=8",
            "actor_pcr_fast_simulations=4",
            "actor_pcr_full_simulations=8",
            "actor_gumbel_sample_size=4",
            "actor_pcr_full_gumbel_sample_size=4",
            "actor_sampled_action_size=4",
            "actor_sampled_root_action_size=8",
            "zero_num_games_per_iteration=4",
            "zero_num_parallel_games=4",
            "zero_num_threads=2",
            "learner_training_step=2",
            "learner_training_display_step=2",
            "learner_batch_size=8",
            "learner_num_thread=2",
            "env_galcon_num_planets=8",
            "env_galcon_max_episode_steps=30",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_v2_dfull_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "4"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19877"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"v2_dfull_pcr smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    op_log = (run_dir / "op.log").read_text()
    assert "loss_ms_tgt:" in op_log and "pcr_full_search_rate:" in op_log and "NaN-Guard" not in op_log


def test_v4_schema_torchscript_and_e2e(tmp_path):
    """Verify v4 schema (80 ch + K obs edge), PlanetTimeline 6-bin trajectory, TorchScript export, and 1-iter CPU smoke."""
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    # 1. Verify v1/v2/v3 keep use_obs_edge=False (8 pp edge dims) and v4/v5/v6 auto-enable use_obs_edge=True (9 pp edge dims)
    for ver, exp_ch, exp_obs in [(1, 38, False), (2, 65, False), (3, 67, False), (4, 80, True), (5, 90, True), (6, 76, True)]:
        assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + f":env_galcon_feature_version={ver}")
        assert mz_py.get_nn_num_input_channels() == exp_ch, f"v{ver}: expected {exp_ch} ch, got {mz_py.get_nn_num_input_channels()}"
        net = create_network(
            game_name="galcon",
            num_input_channels=exp_ch,
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=32,
            discrete_value_size=mz_py.get_nn_discrete_value_size(),
            network_type_name="alphazero",
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=32,
            block_type="entity_transformer_fast",
            num_send_pcts=20,
            pair_action_size=mz_py.get_nn_pair_action_size(),
            pct_head_hidden_dim=32,
            max_planets=64,
            max_fleets_per_side=50,
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
        )
        assert net.use_obs_edge is exp_obs
        assert net.pp_edge_enc[0].in_features == (9 if exp_obs else 8)

    # 2. v4 feature semantics: E2 6-bin signed PlanetTimeline trajectory + safe surplus (ch 77)
    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + ":env_galcon_feature_version=4")
    net = create_network(
        game_name="galcon",
        num_input_channels=80,
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=32,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=32,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=32,
    )
    env4 = mz_py.Environment()
    env4.reset_seed(42)
    p_id = [0, 1, 2, 3]
    # p0 (P1, 5 ships) at (0,0) attacked by p1 (P2, 40 ships) at (120,0) (~2s flight); p2 (P1, 80 ships) safe far away.
    p_owner = [1, 2, 1, 0]
    p_ships = [5.0, 40.0, 80.0, 20.0]
    p_x = [0.0, 120.0, -180.0, 60.0]
    p_y = [0.0, 0.0, -120.0, 0.0]
    p_prod = [15.0, 15.0, 50.0, 50.0]
    p_radius = [15.0, 15.0, 20.0, 20.0]
    env4.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 42)
    # P2 sends 100% from p1 (mask bit 1 -> mask=2) to p0 (target=0)
    assert env4.step_simultaneous(["PASS"], ["MS0_100_2_0"])
    env4.set_turn(1)
    f4 = np.array(env4.features(0), dtype=np.float32)
    assert f4.shape[0] == 80 and np.isfinite(f4).all()
    # PlanetTimeline on p0: positive at t=0.5s (ch 69) before enemy lands, negative by t=6.0s (ch 73) after enemy flips it
    assert float(f4[69, 0, 0]) > 0.0, f"Expected p0 positive at t=0.5s, got {f4[69, 0, 0]}"
    assert float(f4[73, 0, 0]) < 0.0, f"Expected p0 negative at t=6.0s after enemy landing, got {f4[73, 0, 0]}"
    assert float(f4[65, 0, 0]) < 0.0 and float(f4[66, 0, 0]) < 0.0, "Expected negative tl_min_net and tl_end_net on p0"
    assert float(f4[68, 0, 0]) > 0.0, "Expected positive first_enemy_urgency on p0"
    # Safe surplus (ch 77): negative on doomed p0 (40-ship <2s threat), 0 on enemy/neutral, strictly positive on safe p2
    assert float(f4[77, 0, 0]) < -0.05, f"Expected negative safe surplus on threatened p0, got {f4[77, 0, 0]}"
    assert float(f4[77, 1, 0]) == 0.0 and float(f4[77, 3, 0]) == 0.0
    assert float(f4[77, 2, 0]) > 0.05, f"Expected positive safe surplus on safe p2, got {f4[77, 2, 0]}"

    # 3. TorchScript export, save, reload, and exact numerical parity for v4 (with K obs_detour edge active)
    net.eval()
    ts_path = tmp_path / "v4_entity_ts.pt"
    scripted = torch.jit.script(net)
    scripted.save(str(ts_path))
    loaded = torch.jit.load(str(ts_path), map_location="cpu")
    loaded.eval()
    feat_t = torch.from_numpy(f4).unsqueeze(0)
    with torch.no_grad():
        eager_out = net.forward_with_counts(feat_t, 4, 0, 1)
        ts_out = loaded.forward_with_counts(feat_t, 4, 0, 1)
    assert torch.allclose(eager_out["value"], ts_out["value"], atol=1e-5)
    assert torch.allclose(eager_out["policy_logit"], ts_out["policy_logit"], atol=1e-5)

    # 4. 1-iter CPU e2e smoke with galcon_20p_v4_pcr.cfg (v4 + K obs edge + PCR + resign)
    cfg_path = tmp_path / "v4_pcr_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_v4_pcr.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_num_simulation=8",
            "actor_pcr_fast_simulations=4",
            "actor_pcr_full_simulations=8",
            "actor_gumbel_sample_size=4",
            "actor_pcr_full_gumbel_sample_size=4",
            "actor_sampled_action_size=4",
            "actor_sampled_root_action_size=8",
            "zero_num_games_per_iteration=4",
            "zero_num_parallel_games=4",
            "zero_num_threads=2",
            "learner_training_step=2",
            "learner_training_display_step=2",
            "learner_batch_size=8",
            "learner_num_thread=2",
            "env_galcon_num_planets=8",
            "env_galcon_max_episode_steps=30",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_v4_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "4"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19878"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"v4_pcr smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    op_log = (run_dir / "op.log").read_text()
    assert "loss_ms_tgt:" in op_log and "pcr_full_search_rate:" in op_log and "NaN-Guard" not in op_log


def test_v5_discrete_flow_fullattack_timeline_and_e2e(tmp_path):
    """Verify v5 (90 ch + DiscreteFlow 12-bucket FullAttack timeline + D4 invariance + TorchScript + 1-iter CPU smoke)."""
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + ":env_galcon_feature_version=5")
    assert mz_py.get_nn_num_input_channels() == 90

    env5 = mz_py.Environment()
    env5.reset_seed(77)
    # p0 (P1, 5 ships) at (0,0) overwhelmed by nearby p1 (P2, 60 ships) at (120,0) (~2.0s away);
    # p2 (P1, 80 ships) far away at (-220,-150) (~6s+ away).
    p_id = [0, 1, 2, 3]
    p_owner = [1, 2, 1, 0]
    p_ships = [5.0, 60.0, 80.0, 20.0]
    p_x = [0.0, 120.0, -220.0, 60.0]
    p_y = [0.0, 0.0, -150.0, 80.0]
    p_prod = [15.0, 50.0, 50.0, 50.0]
    p_radius = [15.0, 20.0, 20.0, 20.0]
    env5.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 77)
    env5.set_turn(1)
    f5 = np.array(env5.features(0), dtype=np.float32)
    assert f5.shape[0] == 90 and np.isfinite(f5).all()

    # DiscreteFlow 12-bucket FullAttack timeline on p0 (ch 76..87):
    # Starts positive at t=0.5s (ch 76), flips negative by t=3.0s (ch 81) when p1's 60 ships land,
    # then rebounds positive later (ch 87 = 10..12s) after p2's 80 ships arrive!
    assert float(f5[76, 0, 0]) > 0.0, f"Expected p0 positive at FA t=0.5s, got {f5[76, 0, 0]}"
    assert float(f5[81, 0, 0]) < 0.0, f"Expected p0 negative at FA t=3.0s, got {f5[81, 0, 0]}"
    assert float(f5[87, 0, 0]) > 0.0, f"Expected p0 positive at FA t=10..12s after p2 arrives, got {f5[87, 0, 0]}"
    assert float(f5[63, 0, 0]) < 0.0 and float(f5[64, 0, 0]) > 0.0, "Expected fa_min_net < 0 and fa_end_net > 0 on p0"
    # Safe surplus at ch 75 (not ch 77) in v5
    assert float(f5[75, 2, 0]) > 0.05

    # Exact D4 rotation invariance of all FullAttack timeline channels (ch 63..64 and ch 76..87)
    for rot in range(1, 8):
        f5_r = np.array(env5.features(rot), dtype=np.float32)
        assert np.allclose(f5[63:65, :4, 0], f5_r[63:65, :4, 0], atol=1e-5)
        assert np.allclose(f5[76:88, :4, 0], f5_r[76:88, :4, 0], atol=1e-5)

    # TorchScript export + save/load parity for v5 (90 ch, use_obs_edge=True)
    net5 = create_network(
        game_name="galcon",
        num_input_channels=90,
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=32,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=32,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=32,
    )
    assert net5.use_obs_edge is True and net5.pp_edge_enc[0].in_features == 9
    net5.eval()
    ts_path = tmp_path / "v5_entity_ts.pt"
    torch.jit.script(net5).save(str(ts_path))
    loaded = torch.jit.load(str(ts_path), map_location="cpu").eval()
    feat_t = torch.from_numpy(f5).unsqueeze(0)
    with torch.no_grad():
        e_out = net5.forward_with_counts(feat_t, 4, 0, 0)
        t_out = loaded.forward_with_counts(feat_t, 4, 0, 0)
    assert torch.allclose(e_out["value"], t_out["value"], atol=1e-5)
    assert torch.allclose(e_out["policy_logit"], t_out["policy_logit"], atol=1e-5)

    # 1-iter CPU e2e smoke with cfg/galcon_20p_v5_pcr.cfg
    cfg_path = tmp_path / "v5_pcr_smoke.cfg"
    cfg_path.write_text(
        (ROOT / "cfg" / "galcon_20p_v5_pcr.cfg").read_text()
        + "\n"
        + "\n".join([
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_policy_head_embed_dim=32",
            "nn_pct_head_hidden_dim=32",
            "nn_multiselect_hidden_dim=32",
            "nn_use_bf16=false",
            "learner_torch_compile=",
            "actor_num_simulation=8",
            "actor_pcr_fast_simulations=4",
            "actor_pcr_full_simulations=8",
            "actor_gumbel_sample_size=4",
            "actor_pcr_full_gumbel_sample_size=4",
            "actor_sampled_action_size=4",
            "actor_sampled_root_action_size=8",
            "zero_num_games_per_iteration=4",
            "zero_num_parallel_games=4",
            "zero_num_threads=2",
            "learner_training_step=2",
            "learner_training_display_step=2",
            "learner_batch_size=8",
            "learner_num_thread=2",
            "env_galcon_num_planets=8",
            "env_galcon_max_episode_steps=30",
        ])
        + "\n"
    )
    run_dir = tmp_path / f"pytest_v5_{os.getpid()}"
    env_vars = os.environ.copy()
    env_vars["SP_BATCH"] = "4"
    env_vars["SP_THREADS"] = "2"
    env_vars["ENABLE_ELO"] = "0"
    res = subprocess.run(
        ["bash", str(ROOT / "scripts" / "train-galcon.sh"), str(run_dir), "1", str(cfg_path), "cpu", "19879"],
        cwd=str(ROOT),
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 0, f"v5_pcr smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    op_log = (run_dir / "op.log").read_text()
    assert "loss_ms_tgt:" in op_log and "pcr_full_search_rate:" in op_log and "NaN-Guard" not in op_log


def test_ms_pct_exploration_temperature(tmp_path: Path):
    """Verify actor_multiselect_pct_temp widens root pct sampling without affecting eval mode."""
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60))
    env = mz_py.Environment()
    env.reset_seed(42)

    net = create_network(
        game_name=env.name(),
        num_input_channels=mz_py.get_nn_num_input_channels(),
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=32,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=32,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=32,
    )
    # Force a collapsed pct head (+10 logit on index 13 = 70% sends), active planet send, no PASS.
    with torch.no_grad():
        net.ms_target_head.tgt_out.weight.zero_()
        net.ms_target_head.tgt_out.bias.fill_(2.0)
        net.ms_target_head.pass_fc2.weight.zero_()
        net.ms_target_head.pass_fc2.bias.fill_(-10.0)
        net.ms_sel_head.out_fc.weight.zero_()
        net.ms_sel_head.out_fc.bias.fill_(2.0)
        net.ms_pct_head.out_fc.weight.zero_()
        net.ms_pct_head.out_fc.bias.zero_()
        net.ms_pct_head.out_fc.bias[13] = 10.0  # 70%
    net.eval()

    pt_path = tmp_path / "ms_collapsed_pct.pt"
    torch.jit.script(net).save(str(pt_path))

    def sample_pcts(
        pct_temp: float,
        gumbel_noise: bool,
        greedy_first_pct: bool = True,
        k_root: int = 16,
        n_trials: int = 24,
    ) -> list[int]:
        cfg_lines = _load_ms_cfg_str(num_planets=8, max_steps=60).replace(":", "\n") + "\n" + "\n".join([
            "program_seed=123",
            "program_auto_seed=false",
            "program_quiet=true",
            "actor_num_simulation=8",
            "actor_use_gumbel=true",
            f"actor_use_gumbel_noise={'true' if gumbel_noise else 'false'}",
            "actor_use_dirichlet_noise=false",
            "actor_gumbel_sample_size=8",
            "actor_use_sampled_actions=true",
            f"actor_sampled_action_size={min(8, k_root)}",
            f"actor_sampled_root_action_size={k_root}",
            "actor_sampled_with_replacement=true",
            "actor_sampled_root_temperature=1.25",
            "actor_multiselect_mask_temp=1.0",
            f"actor_multiselect_pct_temp={pct_temp}",
            "actor_multiselect_greedy_first_draw=true",
            f"actor_multiselect_greedy_first_pct={'true' if greedy_first_pct else 'false'}",
            "actor_multiselect_flip_on_collision=false",
            "actor_multiselect_mask_prior_weight=0.35",
            "actor_multiselect_pct_prior_weight=0.0",
            "actor_select_action_by_count=true",
            "actor_select_action_by_softmax_count=false",
            "nn_num_blocks=2",
            "nn_num_hidden_channels=32",
            "nn_num_value_hidden_channels=32",
            "nn_block_type=entity_transformer_fast",
            "nn_multiselect_hidden_dim=32",
            "nn_entity_slice_mode=bucket",
            f"nn_file_name={pt_path}",
        ])
        cfg_file = tmp_path / f"pct_t{pct_temp}_n{int(gumbel_noise)}_g{int(greedy_first_pct)}_k{k_root}.cfg"
        cfg_file.write_text(cfg_lines)
        cmds = ["reset_seed 42"] + ["reg_genmove b"] * n_trials + ["quit"]
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        res = subprocess.run(
            [str(ROOT / "build" / "galcon" / "minizero_galcon"), "-mode", "console", "-conf_file", str(cfg_file)],
            input="\n".join(cmds) + "\n",
            capture_output=True,
            text=True,
            env=env_vars,
            timeout=60,
        )
        assert res.returncode == 0, f"console failed:\n{res.stderr}"
        pcts = []
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.startswith("= MS"):
                tok = line[2:].strip()
                parts = tok[2:].split("_")
                pcts.append(int(parts[1]))
        assert len(pcts) == n_trials, f"Expected {n_trials} MS moves, got {len(pcts)}: {res.stdout}"
        return pcts

    # 1. Default pct_temp=0.0 inherits tau_root=1.25 -> collapsed +10 spike stays almost entirely on 70%
    pcts_default = sample_pcts(0.0, gumbel_noise=True)
    assert pcts_default.count(70) >= 22, f"Expected collapsed pct at pct_temp=0.0, got {pcts_default}"

    # 2. High pct_temp=8.0 widens exploration across distinct send percentages on stochastic root draws
    pcts_heated = sample_pcts(8.0, gumbel_noise=True)
    assert len(set(pcts_heated)) >= 4, f"Expected diverse pcts at pct_temp=8.0, got {pcts_heated}"
    assert pcts_heated.count(70) < len(pcts_heated), f"Expected non-70% exploration, got {pcts_heated}"

    # 3. Single-draw root (K_root=1 -> draw_count==0 only):
    #    greedy_first_pct=true locks draw 0 to 70%, while greedy_first_pct=false explores even on draw 0!
    pcts_draw0_greedy = sample_pcts(8.0, gumbel_noise=True, greedy_first_pct=True, k_root=1)
    assert all(p == 70 for p in pcts_draw0_greedy), f"Expected greedy draw-0 pct=70%, got {pcts_draw0_greedy}"

    pcts_draw0_stoch = sample_pcts(8.0, gumbel_noise=True, greedy_first_pct=False, k_root=1)
    assert len(set(pcts_draw0_stoch)) >= 4, f"Expected stochastic draw-0 pcts with greedy_first_pct=false, got {pcts_draw0_stoch}"

    # 4. Eval mode (gumbel_noise=false) MUST ignore both pct_temp and greedy_first_pct=false
    pcts_eval = sample_pcts(8.0, gumbel_noise=False, greedy_first_pct=False, k_root=1)
    assert all(p == 70 for p in pcts_eval), f"Eval mode leaked pct_temp/greedy_first_pct! got {pcts_eval}"


def test_v6_schema_parity_and_torchscript(tmp_path: Path):
    """Verify v6 (76ch: v2_core + E1/E2 PlanetTimeline + safe_surplus + K obs edge, NO FullAttack) matches v2/v5 channels and exports cleanly."""
    from build.galcon import minizero_py as mz_py
    from minizero.network.py.create_network import create_network

    def _build_env(ver: int):
        assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=8, max_steps=60) + f":env_galcon_feature_version={ver}")
        e = mz_py.Environment()
        e.reset_seed(42)
        p_id = [0, 1, 2, 3]
        p_owner = [1, 2, 1, 0]
        p_ships = [25.0, 40.0, 80.0, 20.0]
        p_x = [0.0, 120.0, -180.0, 60.0]
        p_y = [0.0, 0.0, -120.0, 0.0]
        p_prod = [50.0, 50.0, 50.0, 50.0]
        p_radius = [15.0, 15.0, 20.0, 20.0]
        e.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 42)
        assert e.step_simultaneous(["PASS"], ["MS0_100_2_0"])
        e.set_turn(1)
        c, h, w = e.input_shape()
        return e, np.array(e.features(0), dtype=np.float32).reshape(c, h, w)

    _, f2 = _build_env(2)
    _, f5 = _build_env(5)
    e6, f6 = _build_env(6)
    assert f6.shape[0] == 76

    # v6 ch 0..62 == v2 ch 0..62 (v2_core exact parity)
    np.testing.assert_allclose(f6[:63], f2[:63], atol=1e-6)
    # v6 ch 63..72 (PlanetTimeline E1/E2) uses 1.0x scale (4x v5's legacy 0.25x damping)
    np.testing.assert_allclose(f6[63:73], 4.0 * f5[65:75], atol=1e-6)
    # v6 ch 73 (safe_surplus): 1.0x scale AND avoids double-counting direct <2s enemy fleet targeting planet 0
    # (planet 0 has direct incoming 40-ship enemy fleet -> v6 surplus > 4x v5 double-counted surplus;
    #  planet 2 has no direct incoming fleet -> v6 == 4x v5 exactly)
    assert f6[73, 0, 0] > 4.0 * f5[75, 0, 0] + 1e-4, f"Expected v6 to avoid direct-attack double-count: v6={f6[73,0,0]}, 4*v5={4*f5[75,0,0]}"
    np.testing.assert_allclose(f6[73, 2, 0], 4.0 * f5[75, 2, 0], atol=1e-6)
    # Turn indicator planes (ch 74..75)
    np.testing.assert_allclose(f6[74:], f2[63:], atol=1e-6)

    # Verify EntityTransformerNetwork enables K obs edge (pp_edge_enc in=9) and exports via TorchScript
    assert mz_py.load_config_file(str(ROOT / "cfg" / "galcon_20p_v6_pct.cfg"))
    assert mz_py.get_nn_num_input_channels() == 76
    net = create_network(
        game_name="galcon",
        num_input_channels=76,
        input_channel_height=mz_py.get_nn_input_channel_height(),
        input_channel_width=mz_py.get_nn_input_channel_width(),
        num_hidden_channels=80,
        hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
        hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
        num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
        num_blocks=2,
        action_size=mz_py.get_nn_action_size(),
        num_value_hidden_channels=64,
        discrete_value_size=mz_py.get_nn_discrete_value_size(),
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=64,
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        pair_action_size=mz_py.get_nn_pair_action_size(),
        pct_head_hidden_dim=64,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=80,
    )
    assert net.use_obs_edge is True
    assert net.obs_edge_scale == 1.0
    assert net.pp_edge_enc[0].in_features == 9
    assert net.planet_in[0].in_features == 71  # 74 - 3 < d=80 (no bottleneck compression)
    pt_path = tmp_path / "v6_test.pt"
    net.eval()
    torch.jit.script(net).save(str(pt_path))
    loaded = torch.jit.load(str(pt_path), map_location="cpu")
    out = loaded(torch.from_numpy(f6[None]))
    assert torch.isfinite(out["value"]).all() and torch.isfinite(out["policy_logit"]).all()


def test_ms_behavior_pass_rate_when_ahead(tmp_path: Path):
    """Regression: multiselect MS tokens must increment _ahead_turns so pass_rate_when_ahead != 1.0."""
    from build.galcon import minizero_py as mz_py
    from tools.galcon_behavior_metrics import (
        GalconBehaviorTracker,
        GalconMetricsConfig,
        _record_ms_token_in_tracker,
        analyze_sgf_file,
    )

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=4, max_steps=20))
    env = mz_py.Environment()
    env.reset_seed(42)
    # P1 clearly ahead: 2 planets (100 prod, 140 ships) vs P2's 1 planet (50 prod, 40 ships)
    p_id = [0, 1, 2, 3]
    p_owner = [1, 1, 2, 0]
    p_ships = [80.0, 60.0, 40.0, 20.0]
    p_x = [-100.0, -40.0, 100.0, 20.0]
    p_y = [0.0, 20.0, 0.0, -20.0]
    p_prod = [50.0, 50.0, 50.0, 50.0]
    p_radius = [15.0, 15.0, 15.0, 15.0]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 42)

    cfg = GalconMetricsConfig(max_episode_steps=20, obs_mode="entity", enable_fleet_redirection=True)
    tracker = GalconBehaviorTracker(cfg)
    tracker.reset(env)

    # Mirror elo_ladder_galcon.py: 3 MS sends + 1 PASS while P1 is ahead => 0.25
    p1_moves = ["MS3_25_1_0", "PASS", "MS3_25_2_0", "MS2_25_1_0"]
    for tok in p1_moves:
        if tok == "PASS":
            tracker.before_action(env, 1, 0)
            p1_toks = []
        else:
            _record_ms_token_in_tracker(tracker, env, 1, tok)
            p1_toks = [tok]
        tracker.before_action(env, 2, 0)
        assert env.step_simultaneous(p1_toks, [])
        tracker.after_step(env)

    by_player, _ = tracker.finalize(env)
    assert by_player[1]["pass_rate_when_ahead"] == pytest.approx(0.25)

    # Also verify analyze_sgf_file on a multiselect SGF where P1 gets ahead and mixes MS + PASS
    env.reset_seed(42)
    planets = env.get_planets()
    p1_idx = next(i for i, p in enumerate(planets) if int(p["owner"]) == 1)
    p2_idx = next(i for i, p in enumerate(planets) if int(p["owner"]) == 2)
    # Build a valid SGF where P1 captures a cheap neutral or sends repeatedly; use tracker directly on SGF replay
    # Pick a neutral closest to P1 so P1 becomes ahead on prod/ships
    neutrals = [
        (i, (float(p["x"]) - float(planets[p1_idx]["x"])) ** 2 + (float(p["y"]) - float(planets[p1_idx]["y"])) ** 2)
        for i, p in enumerate(planets)
        if int(p["owner"]) == 0
    ]
    n_idx = min(neutrals, key=lambda kv: kv[1])[0]
    p1_mask = f"{1 << p1_idx:x}"
    # Step 1: P1 attacks neutral with 80%, P2 passes; then wait until P1 captures it, then alternate MS and PASS
    sgf_moves = [f";B[MS{n_idx}_80_{p1_mask}_0];W[PASS]"]
    for t in range(15):
        if t in (11, 13):
            sgf_moves.append(f";B[MS{p2_idx}_10_{p1_mask}_0];W[PASS]")
        else:
            sgf_moves.append(";B[PASS];W[PASS]")
    sgf_path = tmp_path / "ms_ahead.sgf"
    sgf_path.write_text(f"(;GM[Galcon]SD[42]{''.join(sgf_moves)})\n", encoding="utf-8")

    _, beh = analyze_sgf_file(sgf_path, env, cfg=cfg, max_replay_games=4)
    assert "pass_rate_when_ahead" in beh
    assert 0.0 <= beh["pass_rate_when_ahead"] < 1.0


def test_ms_behavior_planet_and_fleet_aggression():
    """Verify per-move planet_aggression and fleet_aggression deduplicate multi-source MS orders."""
    from build.galcon import minizero_py as mz_py
    from tools.galcon_behavior_metrics import (
        GalconBehaviorTracker,
        GalconMetricsConfig,
        _record_ms_token_in_tracker,
    )

    assert mz_py.load_config_string(_load_ms_cfg_str(num_planets=4, max_steps=20))
    env = mz_py.Environment()
    p_id = [0, 1, 2, 3]
    p_owner = [1, 1, 2, 0]
    p_ships = [80.0, 60.0, 40.0, 20.0]
    p_x = [-100.0, -40.0, 100.0, 20.0]
    p_y = [0.0, 20.0, 0.0, -20.0]
    p_prod = [50.0, 50.0, 50.0, 50.0]
    p_radius = [15.0, 15.0, 15.0, 15.0]
    env.reset_with_planets(p_id, p_owner, p_ships, p_x, p_y, p_prod, p_radius, 42)

    cfg = GalconMetricsConfig(max_episode_steps=20, obs_mode="entity", enable_fleet_redirection=True)
    tracker = GalconBehaviorTracker(cfg)
    tracker.reset(env)

    # 6 P1 moves:
    #   1. 2 planets -> neutral (0, 0) [also spawns 2 friendly fleets]
    #   2. 2 planets -> enemy   (+1 planet_agg, 0 fleet_agg)
    #   3. 2 fleets  -> enemy   (0 planet_agg, +1 fleet_agg)
    #   4. 2 planets + 2 fleets -> enemy (+1 planet_agg, +1 fleet_agg)
    #   5. 1 planet  + 2 fleets -> friendly (0, 0)
    #   6. PASS                 (0, 0)
    p1_moves = [
        "MS3_25_3_0",
        "MS2_25_3_0",
        "MS2_25_0_3",
        "MS2_25_3_3",
        "MS1_25_1_3",
        "PASS",
    ]
    for tok in p1_moves:
        if tok == "PASS":
            tracker.before_action(env, 1, 0)
            p1_toks = []
        else:
            _record_ms_token_in_tracker(tracker, env, 1, tok)
            p1_toks = [tok]
        tracker.before_action(env, 2, 0)
        assert env.step_simultaneous(p1_toks, [])
        tracker.after_step(env)

    by_player, summary = tracker.finalize(env)
    assert by_player[1]["planet_aggression"] == pytest.approx(2.0 / 6.0)
    assert by_player[1]["fleet_aggression"] == pytest.approx(2.0 / 6.0)
    assert by_player[2]["planet_aggression"] == pytest.approx(0.0)
    assert by_player[2]["fleet_aggression"] == pytest.approx(0.0)
    assert summary["planet_aggression"] == pytest.approx(1.0 / 6.0)
    assert summary["fleet_aggression"] == pytest.approx(1.0 / 6.0)



