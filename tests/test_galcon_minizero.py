#!/usr/bin/env python3
"""Parity, D4 symmetry, TorchScript/LibTorch CUDA, and DataLoader tests for MiniZero Galcon.

Depends ONLY on MiniZero (build/galcon/minizero_py) and galcon-bot-arena (zero LightZero dependency).
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from galcon_bot_arena.sim.fast_sim_cpp import EnvCppSimHandle
from galcon_bot_arena.sim.rules import g2_planet_radius
from galcon_bot_arena.sim.sim import Planet as ArenaPlanet
from minizero.network.py.alphazero_network import AlphaZeroNetwork
from minizero.network.py.muzero_network import MuZeroNetwork
from minizero.network.py.network_unit import FactoredSpatialPolicyNetwork

LANDING_BUCKETS_7 = (
    (0.0, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (4.0, 6.0),
    (6.0, 8.0),
    (8.0, 10.0),
    (10.0, math.inf),
)

# Inverse mapping matching minizero/utils/rotation.h
REVERSED_ROT = [0, 3, 2, 1, 4, 5, 6, 7]


def _rotate_world_xy(rot: int, x: float, y: float) -> tuple[float, float]:
    """Rotate continuous centered world coordinates (x, y) identically to minizero::utils::Rotation."""
    if rot == 0:
        return x, y
    if rot == 1:
        return y, -x
    if rot == 2:
        return -x, -y
    if rot == 3:
        return -y, x
    if rot == 4:
        return x, -y
    if rot == 5:
        return -y, -x
    if rot == 6:
        return -x, y
    if rot == 7:
        return y, x
    raise ValueError(rot)


@pytest.fixture(autouse=True)
def _load_galcon_config():
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    assert mz_py.load_config_string(
        "env_galcon_obs_mode=grid:env_galcon_enable_fleet_redirection=false:"
        "env_galcon_num_send_pcts=1:nn_pct_head_hidden_dim=64:"
        "env_galcon_rules_profile=g2:env_galcon_game_mode=classic:"
        "env_galcon_map_generator=auto:env_galcon_mode_clock=0.0:"
        "env_galcon_use_mode_timer=false:env_galcon_mcts_fast_spawn=false"
    )


def _encode_arena_obs_mask(handle: EnvCppSimHandle, cur_player: int, fleet_top_k: int = 3):
    import ctypes

    n_b = len(LANDING_BUCKETS_7)
    lo = (ctypes.c_double * n_b)(*[b[0] for b in LANDING_BUCKETS_7])
    hi = (ctypes.c_double * n_b)(*[b[1] for b in LANDING_BUCKETS_7])
    rel_ch = 8 + 2 * (fleet_top_k + 1) * 5 + n_b * 4
    obs = np.zeros((rel_ch, 8, 8), dtype=np.float32)
    mask = np.zeros((4097,), dtype=np.int8)
    ok = handle.encode_obs_and_mask(
        cur_player=cur_player,
        grid_width=8,
        grid_height=8,
        grid_max_x=100.0,
        grid_max_y=100.0,
        grid_square_size=25.0,
        fleet_top_k=fleet_top_k,
        max_expected_ships=250.0,
        max_expected_production=100.0,
        max_fleet_radius=500.0,
        max_expected_eta=20.0,
        send_ratio=0.5,
        min_send_ships=1.0,
        enable_fleet_redirection=False,
        n_buckets=n_b,
        ptr_bucket_lowers=ctypes.addressof(lo),
        ptr_bucket_uppers=ctypes.addressof(hi),
        ptr_out_obs=obs.ctypes.data,
        ptr_out_mask=mask.ctypes.data,
    )
    assert ok
    return obs, mask


def test_bit_exact_parity_with_galcon_bot_arena():
    """Verify MiniZero GalconEnv matches galcon-bot-arena C++ physics, obs, mask, and terminal logic (alternating mode)."""
    assert mz_py.load_config_string("env_galcon_simultaneous_moves=false")
    env = mz_py.Environment()
    env.reset_seed(12345)

    assert env.name() == "galcon_6p_8x8"
    assert env.input_shape() == [78, 8, 8]
    assert env.policy_size() == 4097
    assert env.num_players() == 2

    init_planets = env.get_planets()
    arena_planets = [
        ArenaPlanet(
            id=int(p["id"]),
            owner=int(p["owner"]),
            ships=float(p["ships"]),
            x=float(p["x"]),
            y=float(p["y"]),
            production=float(p["production"]),
            radius=float(p["radius"]),
        )
        for p in init_planets
    ]
    handle = EnvCppSimHandle.create(
        arena_planets,
        width=200.0,
        height=200.0,
        fleet_speed=40.0,
        tick_dt=0.25,
        physics_substeps=5,
        allow_redirect=False,
    )
    assert handle is not None

    rng = np.random.RandomState(99)
    next_fid = len(arena_planets)
    arena_fleets = []

    try:
        for step in range(40):
            if env.is_terminal():
                break
            cur_player = env.turn()  # 1 or 2

            # 1. Compare obs & mask before taking action
            mz_feat = np.array(env.features(0), dtype=np.float32)
            ar_obs, ar_mask = _encode_arena_obs_mask(handle, cur_player, fleet_top_k=3)
            np.testing.assert_allclose(mz_feat[:76], ar_obs, atol=1e-6, rtol=0.0)
            if cur_player == 1:
                assert np.all(mz_feat[76] == 1.0) and np.all(mz_feat[77] == 0.0)
            else:
                assert np.all(mz_feat[76] == 0.0) and np.all(mz_feat[77] == 1.0)

            mz_legal = env.legal_actions()
            ar_legal = np.flatnonzero(ar_mask).tolist()
            assert mz_legal == ar_legal, f"Legal mismatch at step {step}: {mz_legal} vs {ar_legal}"

            # Pick a random non-pass legal action most of the time so fleets & combats happen
            non_pass = [a for a in mz_legal if a > 0]
            action = int(non_pass[rng.randint(len(non_pass))]) if (non_pass and rng.rand() < 0.7) else 0

            # Apply action to arena handle identically
            if action > 0:
                offset = action - 1
                src_cell = offset // 64
                dst_cell = offset % 64
                src_idx = next(
                    i
                    for i, p in enumerate(arena_planets)
                    if p.owner == cur_player
                    and int(max(0, min(7, math.floor((p.y + 100.0) / 25.0)))) * 8
                    + int(max(0, min(7, math.floor((p.x + 100.0) / 25.0))))
                    == src_cell
                )
                dst_idx = next(
                    i
                    for i, p in enumerate(arena_planets)
                    if int(max(0, min(7, math.floor((p.y + 100.0) / 25.0)))) * 8
                    + int(max(0, min(7, math.floor((p.x + 100.0) / 25.0))))
                    == dst_cell
                )
                to_send = math.floor(min(arena_planets[src_idx].ships, arena_planets[src_idx].ships * 0.5))
                rc, cx, cy, rad, parts = handle.spawn_fleet_exact(cur_player, src_idx, dst_idx, to_send, next_fid)
                assert rc == 0
                arena_planets[src_idx].ships = max(0.0, arena_planets[src_idx].ships - to_send)
                from galcon_bot_arena.sim.sim import Fleet as ArenaFleet

                arena_fleets.append(
                    ArenaFleet(
                        id=next_fid,
                        owner=cur_player,
                        ships=to_send,
                        x=cx,
                        y=cy,
                        source=arena_planets[src_idx].id,
                        target=arena_planets[dst_idx].id,
                        radius=rad,
                        num_units=parts,
                    )
                )
                next_fid += 1

            arena_fleets = handle.step_physics_and_read(arena_planets, arena_fleets)
            assert env.act(action)

            # 2. Compare planet & fleet physics state bit-for-bit
            mz_planets = env.get_planets()
            for mp, ap in zip(mz_planets, arena_planets):
                assert mp["owner"] == ap.owner
                assert abs(mp["ships"] - ap.ships) < 1e-9
                assert abs(mp["x"] - ap.x) < 1e-12
                assert abs(mp["y"] - ap.y) < 1e-12

            mz_fleets = env.get_fleets()
            assert len(mz_fleets) == len(arena_fleets)
            for mf, af in zip(mz_fleets, arena_fleets):
                assert mf["id"] == af.id
                assert mf["owner"] == af.owner
                assert abs(mf["ships"] - af.ships) < 1e-9
                assert abs(mf["x"] - af.x) < 1e-9
                assert abs(mf["y"] - af.y) < 1e-9
                assert abs(mf["radius"] - af.radius) < 1e-9
    finally:
        handle.close()


def test_d4_8fold_symmetry_exactness():
    """Verify all 8 D4 rotations transform Galcon obs & actions consistently with world rotation."""
    env = mz_py.Environment()
    env.reset_seed(777)

    # Play 10 moves so both players have flying fleets & landing buckets populated
    for _ in range(10):
        legal = env.legal_actions()
        act = legal[1] if len(legal) > 1 else 0
        assert env.act(act)

    # 1. Verify action bijection and exact inverse across all 8 rotations & all 4097 actions
    for rot in range(8):
        inv = REVERSED_ROT[rot]
        seen = set()
        for a in range(4097):
            ra = env.rotate_action(a, rot)
            assert 0 <= ra < 4097
            assert env.rotate_action(ra, inv) == a
            seen.add(ra)
        assert len(seen) == 4097
        assert env.rotate_action(0, rot) == 0

    # 2. Verify geometric feature rotation vs physically rotating planet coordinates on initial map
    base_env = mz_py.Environment()
    base_env.reset_seed(2026)
    base_planets = base_env.get_planets()

    for rot in range(8):
        rot_env = mz_py.Environment()
        rx, ry = [], []
        for p in base_planets:
            nx, ny = _rotate_world_xy(rot, p["x"], p["y"])
            rx.append(nx)
            ry.append(ny)
        rot_env.reset_with_planets(
            [p["id"] for p in base_planets],
            [p["owner"] for p in base_planets],
            [p["ships"] for p in base_planets],
            rx,
            ry,
            [p["production"] for p in base_planets],
            [p["radius"] for p in base_planets],
            seed=0,
        )
        # 2a. Exact bit-tight planet & turn-plane check across all 8 rotations before launching
        f0_via_method = np.array(base_env.features(rot), dtype=np.float32)
        f0_via_world = np.array(rot_env.features(0), dtype=np.float32)
        np.testing.assert_allclose(f0_via_method, f0_via_world, atol=1e-5)

        # 2b. Launch P1 -> P2 home and P2 -> P1 home (long flight, zero partial arrivals on ticks 1..2)
        p1_home = next(p for p in base_planets if p["owner"] == 1)
        p2_home = next(p for p in base_planets if p["owner"] == 2)
        c1 = int(max(0, min(7, math.floor((p1_home["y"] + 100.0) / 25.0)))) * 8 + int(max(0, min(7, math.floor((p1_home["x"] + 100.0) / 25.0))))
        c2 = int(max(0, min(7, math.floor((p2_home["y"] + 100.0) / 25.0)))) * 8 + int(max(0, min(7, math.floor((p2_home["x"] + 100.0) / 25.0))))
        a1 = 1 + c1 * 64 + c2
        a2 = 1 + c2 * 64 + c1
        a1_rot = base_env.rotate_action(a1, rot)
        assert rot_env.is_legal_action(a1_rot)

        e_orig = mz_py.Environment()
        e_orig.reset_seed(2026)
        assert e_orig.act(a1)
        assert rot_env.act(a1_rot)

        a2_rot = e_orig.rotate_action(a2, rot)
        assert rot_env.is_legal_action(a2_rot)
        assert e_orig.act(a2)
        assert rot_env.act(a2_rot)

        f_via_method = np.array(e_orig.features(rot), dtype=np.float32)
        f_via_world = np.array(rot_env.features(0), dtype=np.float32)
        fleet_end = 8 + 2 * (3 + 1) * 5
        np.testing.assert_allclose(f_via_method[:8], f_via_world[:8], atol=1e-5)
        np.testing.assert_allclose(f_via_method[fleet_end:], f_via_world[fleet_end:], atol=1e-4)
        np.testing.assert_allclose(f_via_method[8:fleet_end], f_via_world[8:fleet_end], atol=2e-2)


@pytest.mark.parametrize("norm_type", ["LN", "GN"])
def test_factored_spatial_d4_equivariance_and_turn_sign_and_torchscript(norm_type: str):
    """Verify FactoredSpatialPolicyNetwork D4 equivariance, P1/P2 value antisymmetry, and TorchScript CUDA."""
    torch.manual_seed(0)
    head = FactoredSpatialPolicyNetwork(
        num_channels=32,
        channel_height=8,
        channel_width=8,
        action_size=4097,
        embed_dim=16,
        policy_head_channels=16,
        pass_hidden_channels=32,
        norm_type=norm_type,
    ).eval()

    # Randomize zero-initialized weights so all bilinear/unary/rel-bias/pass terms are non-trivial
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0.0, 0.2)

    env = mz_py.Environment()
    x = torch.randn(2, 32, 8, 8)
    with torch.no_grad():
        base_logits = head(x)

    # Check exact 8-fold D4 equivariance of FactoredSpatialPolicyNetwork
    for rot in range(8):
        inv = REVERSED_ROT[rot]
        src_pos = torch.tensor([env.rotate_position(p, inv) for p in range(64)], dtype=torch.long)
        x_rot = x.reshape(2, 32, 64).index_select(2, src_pos).reshape(2, 32, 8, 8)
        act_perm = torch.tensor([env.rotate_action(a, inv) for a in range(4097)], dtype=torch.long)
        with torch.no_grad():
            rot_logits = head(x_rot)
        expected = base_logits.index_select(1, act_perm)
        torch.testing.assert_close(rot_logits, expected, atol=1e-4, rtol=1e-4)

    # Check AlphaZeroNetwork P1/P2 turn_sign antisymmetry & TorchScript CUDA export/load parity
    net = AlphaZeroNetwork(
        game_name="galcon_6p_8x8",
        num_input_channels=58,
        input_channel_height=8,
        input_channel_width=8,
        num_hidden_channels=32,
        hidden_channel_height=8,
        hidden_channel_width=8,
        num_blocks=2,
        action_size=4097,
        num_value_hidden_channels=32,
        discrete_value_size=1,
        norm_type=norm_type,
        policy_head_type="factored_spatial",
        policy_head_embed_dim=16,
    ).eval()

    rel_state = torch.randn(4, 56, 8, 8)
    p1_plane = torch.ones(4, 1, 8, 8)
    p2_plane = torch.zeros(4, 1, 8, 8)
    state_p1 = torch.cat([rel_state, p1_plane, p2_plane], dim=1)
    state_p2 = torch.cat([rel_state, p2_plane, p1_plane], dim=1)

    with torch.no_grad():
        out_p1 = net(state_p1)
        out_p2 = net(state_p2)
    torch.testing.assert_close(out_p1["policy_logit"], out_p2["policy_logit"], atol=1e-6, rtol=0.0)
    torch.testing.assert_close(out_p1["value"], -out_p2["value"], atol=1e-6, rtol=0.0)

    # TorchScript export + CUDA load parity
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net_dev = net.to(device).eval()
    scripted = torch.jit.script(net_dev)
    with tempfile.TemporaryDirectory() as td:
        pt_path = os.path.join(td, "galcon_test.pt")
        scripted.save(pt_path)
        loaded = torch.jit.load(pt_path, map_location=device)
        loaded.eval()
        assert loaded.get_type_name() == "alphazero"
        assert loaded.get_game_name() == "galcon_6p_8x8"
        assert loaded.get_num_input_channels() == 58
        assert loaded.get_action_size() == 4097
        inp = state_p1.to(device)
        with torch.no_grad():
            eager_out = net_dev(inp)
            jit_out = loaded(inp)
        for k in ("policy_logit", "policy", "value"):
            torch.testing.assert_close(jit_out[k], eager_out[k], atol=1e-5, rtol=1e-5)


def test_end_to_end_selfplay_dataloader_and_training_step():
    """Verify LibTorch RTX 5080 Gumbel self-play -> SGF SD[] -> C++ DataLoader -> PyTorch train step."""
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").touch()
        (td_path / "Training.log").touch()
        cfg_file = td_path / "smoke.cfg"
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        assert exe.is_file()

        conf_str = (
            "program_seed=7:program_auto_seed=false:"
            "actor_num_simulation=8:actor_use_gumbel=true:actor_use_gumbel_noise=true:"
            "actor_gumbel_sample_size=4:actor_select_action_by_count=true:"
            "actor_select_action_by_softmax_count=false:actor_resign_threshold=-1.0:"
            "zero_disable_resign_ratio=1.0:zero_num_threads=2:zero_num_parallel_games=4:"
            "zero_num_games_per_iteration=4:zero_replay_buffer=4:"
            "learner_batch_size=32:learner_training_step=5:learner_training_display_step=5:"
            "learner_num_thread=2:learner_optimizer=AdamW:learner_learning_rate=0.0003:"
            "learner_grad_clip_value=0.5:"
            "nn_type_name=alphazero:nn_norm_type=GN:nn_policy_head_type=factored_spatial:"
            "nn_policy_head_embed_dim=16:nn_num_blocks=2:nn_num_hidden_channels=32:"
            "nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=40"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 1. Initialize & export weight_iter_0.pt via train.py
        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)
        env_vars["CUDA_VISIBLE_DEVICES"] = "0"
        res_init = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file(), res_init.stde

        # 2. Generate 4 real Gumbel AlphaZero self-play games on GPU via C++ LibTorch ActorGroup (-mode sp)
        sp_stderr_path = td_path / "sp.err"
        with open(sp_stderr_path, "w") as err_f:
            sp_proc = subprocess.Popen(
                [
                    str(exe),
                    "-mode", "sp",
                    "-conf_file", str(cfg_file),
                    "-conf_str", f"nn_file_name={pt0}",
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_f,
                text=True,
                env=env_vars,
                bufsize=1,
            )
            sgf_lines = []
            try:
                assert sp_proc.stdin is not None and sp_proc.stdout is not None
                sp_proc.stdin.write("start\n")
                sp_proc.stdin.flush()
                deadline = time.monotonic() + 60.0
                while len(sgf_lines) < 4 and time.monotonic() < deadline:
                    line = sp_proc.stdout.readline()
                    if not line:
                        break
                    if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                        sgf = line[line.index("(;GM[galcon"):]
                        if sgf.rstrip().endswith("#"):
                            sgf = sgf.rstrip()[:-1].rstrip()
                        sgf_lines.append(sgf)
                sp_proc.stdin.write("stop\n")
                sp_proc.stdin.flush()
                sp_proc.stdin.close()
                sp_proc.terminate()
                sp_proc.wait(timeout=10)
            finally:
                if sp_proc.poll() is None:
                    sp_proc.kill()
                    sp_proc.wait()

        assert len(sgf_lines) >= 4, (
            f"Expected >=4 SGF games from ActorGroup sp, got {len(sgf_lines)}. "
            f"stderr:\n{sp_stderr_path.read_text()[-2000:]}"
        )
        for sgf in sgf_lines:
            assert "SD[" in sgf and "RE[" in sgf and "P[" in sgf

        (td_path / "sgf" / "1.sgf").write_text("\n".join(sgf_lines) + "\n")

        # 3. Verify C++ DataLoader loads SD[] seeds & samples valid batches quickly
        assert mz_py.load_config_file(str(cfg_file))
        dl = mz_py.DataLoader(str(cfg_file))
        dl.initialize()
        dl.load_data_from_file(str(td_path / "sgf" / "1.sgf"))

        bs = mz_py.get_batch_size()
        n_ch = mz_py.get_nn_num_input_channels()
        assert n_ch == 78
        features = np.zeros(bs * n_ch * 8 * 8, dtype=np.float32)
        action_features = None
        policy = np.zeros(bs * 4097, dtype=np.float32)
        value = np.zeros(bs * 1, dtype=np.float32)
        reward = None
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)

        t0 = time.perf_counter()
        dl.sample_data(features, action_features, policy, value, reward, loss_scale, sampled_index)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"\nDataLoader sample_data(batch={bs}) took {dt_ms:.1f} ms")

        feat_4d = features.reshape(bs, n_ch, 8, 8)
        pol_2d = policy.reshape(bs, 4097)
        assert np.all(np.isfinite(feat_4d))
        assert np.all(np.isfinite(pol_2d))
        assert np.all(np.isfinite(value))
        np.testing.assert_allclose(pol_2d.sum(axis=1), np.ones(bs, dtype=np.float32), atol=1e-4)
        # With mainlined actor_mcts_reward_discount=0.995 and max_episode_steps=40,
        # terminal returns (±1.0) discount to ±(0.995 ** steps_to_end) (or 0.0 for draws).
        assert np.all(np.abs(value) <= 1.0 + 1e-6)
        nz = np.abs(value[value != 0.0])
        assert nz.size > 0 and np.all(nz >= (0.995 ** 40) - 1e-4)
        exponents = np.log(nz) / np.log(0.995)
        np.testing.assert_allclose(exponents, np.round(exponents), atol=1e-3)

        # 4. Run 5 real PyTorch AdamW training steps & verify weight_iter_5.pt is saved
        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        assert "Optimization_Done 5" in res_train.stdout, res_train.stde
        assert (td_path / "model" / "weight_iter_5.pt").is_file()


def test_cpu_only_console_sp_and_train():
    """Verify 100% CPU-only execution (CUDA_VISIBLE_DEVICES="") for train.py, console, and ActorGroup sp."""
    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file(), f"Missing {exe}"

    with tempfile.TemporaryDirectory(prefix="mz_galcon_cpu_test_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").touch()
        (td_path / "Training.log").touch()
        cfg_file = td_path / "galcon_cpu.cfg"

        conf_str = (
            f"zero_training_directory={td_path}:"
            "zero_num_games_per_iteration=2:"
            "zero_num_parallel_games=2:"
            "zero_num_threads=2:"
            "actor_num_simulation=4:"
            "actor_gumbel_sample_size=4:"
            "learner_batch_size=8:"
            "learner_training_step=2:"
            "learner_training_display_step=2:"
            "learner_num_thread=2:"
            "nn_num_blocks=2:"
            "nn_num_hidden_channels=16:"
            "nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=20"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"

        # 1. CPU model init
        res_init = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file(), res_init.stde

        # 2. CPU console genmove
        res_con = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_file), "-conf_str", f"nn_file_name={pt0}"],
            input="set_seed 42\ngenmove B\nquit\n",
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=30,
        )
        assert "= " in res_con.stdout, res_con.stde

        # 3. CPU ActorGroup self-play (-mode sp) with parallel CPU networks
        sp_proc = subprocess.Popen(
            [str(exe), "-mode", "sp", "-conf_file", str(cfg_file), "-conf_str", f"nn_file_name={pt0}"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env_vars,
            bufsize=1,
        )
        sgf_lines = []
        try:
            assert sp_proc.stdin is not None and sp_proc.stdout is not None
            sp_proc.stdin.write("start\n")
            sp_proc.stdin.flush()
            deadline = time.monotonic() + 30.0
            while len(sgf_lines) < 2 and time.monotonic() < deadline:
                line = sp_proc.stdout.readline()
                if not line:
                    break
                if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                    sgf = line[line.index("(;GM[galcon"):]
                    if sgf.rstrip().endswith("#"):
                        sgf = sgf.rstrip()[:-1].rstrip()
                    sgf_lines.append(sgf)
            sp_proc.stdin.write("stop\n")
            sp_proc.stdin.flush()
            sp_proc.stdin.close()
            sp_proc.terminate()
            sp_proc.wait(timeout=10)
        finally:
            if sp_proc.poll() is None:
                sp_proc.kill()
                sp_proc.wait()

        assert len(sgf_lines) >= 2
        (td_path / "sgf" / "1.sgf").write_text("\n".join(sgf_lines) + "\n")

        # 4. CPU AdamW training step
        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        assert "Optimization_Done 2" in res_train.stdout, res_train.stde
        assert (td_path / "model" / "weight_iter_2.pt").is_file()
        for expected_key in (
            "loss_total:",
            "policy_entropy:",
            "target_policy_entropy:",
            "policy_action0_prob:",
            "target_action0_prob:",
            "total_grad_norm_before_clip:",
        ):
            assert expected_key in res_train.stderr, f"Missing {expected_key} in op.log stderr:\n{res_train.stderr}"

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ea_tb = EventAccumulator(str(td_path / "tensorboard"))
        ea_tb.Reload()
        tb_tags = set(ea_tb.Tags().get("scalars", []))
        required_train_tags = {
            "train/loss_total",
            "train/policy_entropy",
            "train/target_policy_entropy",
            "train/policy_action0_prob",
            "train/target_action0_prob",
            "train/total_grad_norm_before_clip",
            "train/action0_taken_rate",
            "selfplay/action0_taken_rate",
        }
        assert not (required_train_tags - tb_tags), f"Missing native TB tags: {required_train_tags - tb_tags}"


def test_galcon_behavior_metrics_and_phase_balance():
    """Verify GalconBehaviorTracker, SGF analyzer, and Training.log actor_learner_balance math."""
    from galcon_bot_arena.bots import make_bot
    from tools.elo_ladder_galcon import parse_training_log
    from tools.eval_galcon_bots import _bot_pick_action
    from tools.galcon_behavior_metrics import (
        GalconBehaviorTracker,
        GalconMetricsConfig,
        analyze_sgf_file,
    )

    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"))
    env = mz_py.Environment()
    cfg = GalconMetricsConfig.from_cfg_file(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg")
    tracker = GalconBehaviorTracker(cfg)

    # Play one realistic expand-vs-expand game on seed 7 and build a MiniZero SGF record
    env.reset_seed(7)
    tracker.reset(env)
    b1 = make_bot("expand")
    b2 = make_bot("expand")
    rng = np.random.RandomState(7)
    sgf_moves = []
    pass_count = 0
    while not env.is_terminal():
        cur = int(env.turn())
        bot = b1 if cur == 1 else b2
        act_id = _bot_pick_action(bot, "expand", env, cur, rng)
        if act_id == 0:
            pass_count += 1
        sgf_moves.append(f";{'B' if cur == 1 else 'W'}[{act_id}]")
        tracker.before_action(env, cur, act_id)
        assert env.act(act_id)
        tracker.after_step(env)

    by_player, summary = tracker.finalize(env)
    expected_pass_rate = pass_count / len(sgf_moves)
    assert "early_neutral_prod_taken" in summary and summary["early_neutral_prod_taken"] > 0.0
    assert "pass_rate_opening" in summary and 0.0 <= summary["pass_rate_opening"] <= 1.0
    assert "target_neutral_share" in summary and summary["target_neutral_share"] > 0.0
    assert "ships_in_flight_share" in summary and summary["ships_in_flight_share"] > 0.0
    assert "prod_share_at_10s" in summary and "prod_share_at_half" in summary
    assert "timeout_rate" in summary and "p1_win_rate" in summary
    assert math.isclose(summary["send_fraction_mean"], cfg.send_ratio, abs_tol=1e-6)
    assert set(by_player.keys()) == {1, 2}

    with tempfile.TemporaryDirectory(prefix="mz_galcon_bm_test_") as td:
        td_path = Path(td)
        sgf_path = td_path / "1.sgf"
        sgf_path.write_text(f"(;GM[galcon_6p_8x8]SD[7]{''.join(sgf_moves)})\n")

        act0_rate, sgf_summary = analyze_sgf_file(sgf_path, env, cfg=cfg, max_replay_games=4)
        assert act0_rate is not None and math.isclose(act0_rate, expected_pass_rate, rel_tol=1e-6)
        assert math.isclose(sgf_summary["early_neutral_prod_taken"], summary["early_neutral_prod_taken"], rel_tol=1e-6)
        assert math.isclose(sgf_summary["ships_in_flight_share"], summary["ships_in_flight_share"], rel_tol=1e-6)
        assert math.isclose(sgf_summary["send_fraction_mean"], cfg.send_ratio, abs_tol=1e-6)

        # Verify signed actor_learner_balance across actor-bottleneck, balanced, and learner-bottleneck iters
        tlog = td_path / "Training.log"
        tlog.write_text(
            "[2026/11/30_21:00:00.000] [Iteration] =====1=====\n"
            "[2026/11/30_21:00:00.000] [SelfPlay] Start 0\n"
            "[2026/11/30_21:00:09.000] [SelfPlay] Finished.\n"
            "[2026/11/30_21:00:09.000] [SelfPlay # Finished Games] 10\n"
            "[2026/11/30_21:00:09.000] [SelfPlay Avg. Game Lengths] 50.0\n"
            "[2026/11/30_21:00:09.000] [SelfPlay Avg. Game Returns] 0.0\n"
            "[2026/11/30_21:00:09.000] [Optimization] Start.\n"
            "[2026/11/30_21:00:10.000] [Optimization] Finished.\n"
            "[2026/11/30_21:00:10.000] [Iteration] =====2=====\n"
            "[2026/11/30_21:00:10.000] [SelfPlay] Start 10\n"
            "[2026/11/30_21:00:15.000] [SelfPlay] Finished.\n"
            "[2026/11/30_21:00:15.000] [SelfPlay # Finished Games] 10\n"
            "[2026/11/30_21:00:15.000] [SelfPlay Avg. Game Lengths] 50.0\n"
            "[2026/11/30_21:00:15.000] [SelfPlay Avg. Game Returns] 0.0\n"
            "[2026/11/30_21:00:15.000] [Optimization] Start.\n"
            "[2026/11/30_21:00:20.000] [Optimization] Finished.\n"
            "[2026/11/30_21:00:20.000] [Iteration] =====3=====\n"
            "[2026/11/30_21:00:20.000] [SelfPlay] Start 20\n"
            "[2026/11/30_21:00:21.000] [SelfPlay] Finished.\n"
            "[2026/11/30_21:00:21.000] [SelfPlay # Finished Games] 10\n"
            "[2026/11/30_21:00:21.000] [SelfPlay Avg. Game Lengths] 50.0\n"
            "[2026/11/30_21:00:21.000] [SelfPlay Avg. Game Returns] 0.0\n"
            "[2026/11/30_21:00:21.000] [Optimization] Start.\n"
            "[2026/11/30_21:00:30.000] [Optimization] Finished.\n"
        )
        iters = parse_training_log(tlog)
        assert len(iters) == 3
        assert math.isclose(iters[0]["actor_learner_balance"], -0.8, abs_tol=1e-6)  # SP bottleneck
        assert math.isclose(iters[1]["actor_learner_balance"], 0.0, abs_tol=1e-6)   # Balanced
        assert math.isclose(iters[2]["actor_learner_balance"], +0.8, abs_tol=1e-6)  # Learner bottleneck

    # Verify multi-pct send_fraction_mean uses chosen send_ratio (not floor(ships*ratio)/ships)
    # and excludes PASS and redirect actions.
    from tools.galcon_behavior_metrics import _world_to_cell

    assert mz_py.load_config_string(
        "env_galcon_num_send_pcts=20:env_galcon_enable_fleet_redirection=true:env_galcon_max_episode_steps=16"
    )
    pct_env = mz_py.Environment()
    pct_cfg = GalconMetricsConfig(
        max_episode_steps=16,
        num_send_pcts=20,
        enable_fleet_redirection=True,
    )
    pct_tracker = GalconBehaviorTracker(pct_cfg)
    pct_env.reset_seed(7)
    pct_tracker.reset(pct_env)

    planets = pct_env.get_planets()
    p1_home = next(p for p in planets if int(p["owner"]) == 1)
    p2_home = next(p for p in planets if int(p["owner"]) == 2)
    other_planet = next(p for p in planets if int(p["owner"]) == 0)
    src_cell = _world_to_cell(float(p1_home["x"]), float(p1_home["y"]), pct_cfg)
    dst_cell = _world_to_cell(float(p2_home["x"]), float(p2_home["y"]), pct_cfg)
    alt_cell = _world_to_cell(float(other_planet["x"]), float(other_planet["y"]), pct_cfg)
    pair_count = pct_cfg.pair_action_count
    cells = pct_cfg.grid_cells

    # P1 turn 1: 25% send (layer=4), then P2 PASS
    act_25 = 1 + 4 * pair_count + src_cell * cells + dst_cell
    pct_tracker.before_action(pct_env, 1, act_25)
    assert pct_env.act(act_25)
    pct_tracker.after_step(pct_env)
    pct_tracker.before_action(pct_env, 2, 0)
    assert pct_env.act(0)
    pct_tracker.after_step(pct_env)

    # P1 turn 2: redirect in-flight fleet (must not affect send_fraction_mean), then P2 PASS
    fleets = [fl for fl in pct_env.get_fleets() if int(fl["owner"]) == 1]
    assert fleets
    fl_cell = _world_to_cell(float(fleets[0]["x"]), float(fleets[0]["y"]), pct_cfg)
    act_redir = 1 + pct_cfg.num_send_pcts * pair_count + fl_cell * cells + alt_cell
    pct_tracker.before_action(pct_env, 1, act_redir)
    assert pct_env.act(act_redir)
    pct_tracker.after_step(pct_env)
    pct_tracker.before_action(pct_env, 2, 0)
    assert pct_env.act(0)
    pct_tracker.after_step(pct_env)

    # P1 turn 3: PASS (must not contribute 0), then P2 PASS
    pct_tracker.before_action(pct_env, 1, 0)
    assert pct_env.act(0)
    pct_tracker.after_step(pct_env)
    pct_tracker.before_action(pct_env, 2, 0)
    assert pct_env.act(0)
    pct_tracker.after_step(pct_env)

    # P1 turn 4: 100% send (layer=19) on fractional-ship planet -> exact 1.0 chosen ratio
    act_100 = 1 + 19 * pair_count + src_cell * cells + dst_cell
    pct_tracker.before_action(pct_env, 1, act_100)
    assert pct_env.act(act_100)
    pct_tracker.after_step(pct_env)

    while not pct_env.is_terminal():
        cur = int(pct_env.turn())
        pct_tracker.before_action(pct_env, cur, 0)
        assert pct_env.act(0)
        pct_tracker.after_step(pct_env)

    pct_by_player, pct_summary = pct_tracker.finalize(pct_env)
    assert math.isclose(pct_by_player[1]["send_fraction_mean"], 0.625, abs_tol=1e-6)
    assert "send_fraction_mean" not in pct_by_player[2]
    assert math.isclose(pct_summary["send_fraction_mean"], 0.625, abs_tol=1e-6)
    # Restore default config state for subsequent tests
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"))


def test_elo_ladder_and_tb_mirror():
    """Verify MiniZeroEloDaemon runs bot + checkpoint-vs-checkpoint matches, persists state, and logs LightZero-compatible TB tags."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from tools.elo_ladder_galcon import MiniZeroEloDaemon

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file()

    with tempfile.TemporaryDirectory(prefix="mz_galcon_elo_test_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        cfg_file = td_path / "galcon_elo.cfg"

        conf_str = (
            f"zero_training_directory={td_path}:"
            "actor_num_simulation=4:actor_gumbel_sample_size=4:"
            "nn_num_blocks=2:nn_num_hidden_channels=16:nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=20"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Export two tiny CPU TorchScript checkpoints (step 0 and step 10)
        net = AlphaZeroNetwork("galcon_6p_8x8", 58, 8, 8, 16, 8, 8, 2, 4097, 32, 1, "LN", "factored_spatial", 32).eval()
        pt0 = td_path / "model" / "weight_iter_0.pt"
        pt10 = td_path / "model" / "weight_iter_10.pt"
        torch.jit.script(net).save(str(pt0))
        torch.jit.script(net).save(str(pt10))

        # Write realistic Training.log + op.log + SGF (with SD[] so behavior replay runs)
        (td_path / "Training.log").write_text(
            "[2026/11/30_21:00:00.000] [Iteration] =====1=====\n"
            "[2026/11/30_21:00:00.000] [SelfPlay] Start 0\n"
            "[2026/11/30_21:00:08.000] [SelfPlay] Finished.\n"
            "[2026/11/30_21:00:08.000] [SelfPlay # Finished Games] 10\n"
            "[2026/11/30_21:00:08.000] [SelfPlay Avg. Game Lengths] 50.000000\n"
            "[2026/11/30_21:00:08.000] [SelfPlay Avg. Game Returns] 0.200000\n"
            "[2026/11/30_21:00:08.000] [Optimization] Start.\n"
            "[2026/11/30_21:00:10.000] [Optimization] Finished.\n"
        )
        (td_path / "op.log").write_text(
            "[2026-11-30 21:00:08] [Iteration] =====1=====\n"
            "[2026-11-30 21:00:10] nn step 10, lr: 0.0003.\n"
            "\tloss_total: 4.00000\n"
            "\tloss_policy: 3.50000\n"
            "\taccuracy_policy: 0.25000\n"
            "\tloss_value: 0.50000\n"
            "\tpolicy_entropy: 4.10000\n"
            "\ttarget_policy_entropy: 1.85000\n"
            "\tpolicy_action0_prob: 0.12000\n"
            "\ttarget_action0_prob: 0.15000\n"
            "\tpredicted_values: 0.05000\n"
            "\ttarget_value: 0.10000\n"
            "\ttotal_grad_norm_before_clip: 0.72000\n"
        )
        # Generate a real 20-step SGF record using expand bot so neutral captures & action0 rate are realistic
        from galcon_bot_arena.bots import make_bot
        from tools.eval_galcon_bots import _bot_pick_action

        assert mz_py.load_config_file(str(cfg_file))
        tmp_env = mz_py.Environment()
        tmp_env.reset_seed(42)
        b_exp = make_bot("expand")
        rng_sgf = np.random.RandomState(42)
        sgf_moves = []
        while not tmp_env.is_terminal():
            cur = int(tmp_env.turn())
            aid = _bot_pick_action(b_exp, "expand", tmp_env, cur, rng_sgf)
            sgf_moves.append(f";{'B' if cur == 1 else 'W'}[{aid}]")
            assert tmp_env.act(aid)
        (td_path / "sgf" / "1.sgf").write_text(f"(;GM[galcon_6p_8x8]SD[42]{''.join(sgf_moves)})\n")

        daemon = MiniZeroEloDaemon(
            run_dir=td_path,
            cfg_path=cfg_file,
            simulations=4,
            gpu_id=-1,
            anchor_bots=("random", "expand"),
            games_per_opponent=2,
            opponents_per_eval=2,
            min_step_gap=10,
            eval_random_games=2,
        )
        try:
            # First step evaluates weight_iter_0.pt and promotes it as first checkpoint seed
            r0 = daemon.step_once()
            assert r0 is not None and r0["promoted"] == 1.0
            assert (td_path / "elo_ladder" / "rungs" / "rung_iter_0.pt").is_file()
            assert (td_path / "elo_ladder" / "elo_ckpt_best.pt").is_file()

            # Second step evaluates weight_iter_10.pt against bot + ckpt_iter_0 (exercises load_model)
            r10 = daemon.step_once()
            assert r10 is not None and math.isfinite(r10["elo"])
        finally:
            daemon.close()

        # Verify resume restores state cleanly
        daemon2 = MiniZeroEloDaemon(
            run_dir=td_path,
            cfg_path=cfg_file,
            simulations=4,
            gpu_id=-1,
            anchor_bots=("random", "expand"),
            games_per_opponent=2,
            opponents_per_eval=2,
            min_step_gap=10,
            eval_random_games=2,
        )
        try:
            assert daemon2.last_eval_step == 10
            assert daemon2.step_once() is None  # no newer checkpoint yet
        finally:
            daemon2.close()

        # Verify LightZero-compatible TensorBoard tags
        for sub, required in [
            (
                "learner",
                {
                    "learner_iter/policy_loss_avg",
                    "learner_iter/value_loss_avg",
                    "learner_iter/total_loss_avg",
                    "learner_iter/policy_entropy_avg",
                    "learner_iter/target_policy_entropy_avg",
                    "learner_iter/policy_action0_prob_avg",
                    "learner_iter/action0_taken_rate_avg",
                    "learner_iter/total_grad_norm_before_clip_avg",
                    "learner_iter/predicted_values_avg",
                    "learner_iter/target_value_avg",
                    "async_learner/ingested_envsteps",
                    "async_learner/ingested_episodes",
                    "async_learner/replay_ratio",
                    "async_learner/actor_learner_balance",
                    "async_learner/sp_time_sec",
                    "async_learner/op_time_sec",
                    "async_learner/behavior_p1_win_rate",
                    "async_learner/behavior_action0_taken_rate",
                    "async_learner/behavior_early_neutral_prod_taken",
                    "async_learner/behavior_pass_rate_opening",
                    "async_learner/behavior_ships_in_flight_share",
                    "async_learner/behavior_timeout_rate",
                },
            ),
            (
                "evaluator",
                {
                    "evaluator_iter/eval_episode_return_mean",
                    "evaluator_iter/eval/episode_length",
                    "evaluator_iter/behavior_early_neutral_prod_taken",
                    "evaluator_iter/behavior_pass_rate_opening",
                    "evaluator_iter/behavior_timeout_rate",
                    "evaluator_step/behavior_early_neutral_prod_taken",
                },
            ),
            (
                "elo_evaluator",
                {
                    "elo_iter/rating",
                    "elo_iter/best_rating",
                    "elo_step/rating",
                    "elo_iter/behavior_early_neutral_prod_taken",
                    "elo_iter/behavior_pass_rate_opening",
                    "elo_iter/behavior_timeout_rate",
                    "elo_iter/behavior_p1_minus_p2_win_rate",
                    "elo_step/behavior_early_neutral_prod_taken",
                },
            ),
        ]:
            ea = EventAccumulator(str(td_path / "log" / sub))
            ea.Reload()
            tags = set(ea.Tags().get("scalars", []))
            missing = required - tags
            assert not missing, f"Missing TB tags in log/{sub}: {missing} (got {tags})"


def test_sampled_alphazero_e2e_and_variants():
    """Verify Sampled Gumbel AlphaZero (with & without replacement) and Classic Sampled PUCT."""
    import re

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file()

    sampled_cfg = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_matched.cfg"
    assert mz_py.load_config_file(str(sampled_cfg))
    assert mz_py.use_gumbel() is True
    assert mz_py.use_sampled_actions() is True
    assert mz_py.get_sampled_action_size() == 8
    assert mz_py.sampled_with_replacement() is True
    assert math.isclose(mz_py.get_sampled_root_temperature(), 1.25, rel_tol=1e-6)

    env_vars = os.environ.copy()
    env_vars["CUDA_VISIBLE_DEVICES"] = ""
    env_vars["OMP_NUM_THREADS"] = "1"
    env_vars["MKL_NUM_THREADS"] = "1"
    env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)

    policy_re = re.compile(r"P\[([^\]]+)\]")

    def _run_sp_and_check_sgf(cfg_path: Path, pt_path: Path, extra_conf: str, max_k: int) -> list[str]:
        conf_str = f"nn_file_name={pt_path}" + (f":{extra_conf}" if extra_conf else "")
        sp_proc = subprocess.Popen(
            [str(exe), "-mode", "sp", "-conf_file", str(cfg_path), "-conf_str", conf_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env_vars,
            bufsize=1,
        )
        sgf_lines: list[str] = []
        try:
            assert sp_proc.stdin is not None and sp_proc.stdout is not None
            sp_proc.stdin.write("start\n")
            sp_proc.stdin.flush()
            deadline = time.monotonic() + 30.0
            while len(sgf_lines) < 2 and time.monotonic() < deadline:
                line = sp_proc.stdout.readline()
                if not line:
                    break
                if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                    sgf = line[line.index("(;GM[galcon"):]
                    if sgf.rstrip().endswith("#"):
                        sgf = sgf.rstrip()[:-1].rstrip()
                    sgf_lines.append(sgf)
            sp_proc.stdin.write("stop\n")
            sp_proc.stdin.flush()
            sp_proc.stdin.close()
            sp_proc.terminate()
            sp_proc.wait(timeout=10)
        finally:
            if sp_proc.poll() is None:
                sp_proc.kill()
                sp_proc.wait()

        assert len(sgf_lines) >= 2, f"Expected >=2 SGFs for conf={extra_conf!r}"
        total_moves = 0
        for sgf in sgf_lines:
            p_tags = policy_re.findall(sgf)
            assert len(p_tags) > 0
            for p_str in p_tags:
                entries = [e for e in p_str.split(",") if e]
                assert 1 <= len(entries) <= max_k, f"Expected 1..{max_k} sampled entries, got {len(entries)} in {p_str}"
                for entry in entries:
                    aid_s, w_s = entry.split(":")
                    aid = int(aid_s)
                    w = float(w_s)
                    assert 0 <= aid < 4097
                    assert math.isfinite(w) and w > 0.0
                total_moves += 1
        assert total_moves >= 4
        return sgf_lines

    with tempfile.TemporaryDirectory(prefix="mz_galcon_sampled_test_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").write_text("")
        (td_path / "Training.log").write_text("")
        cfg_file = td_path / "galcon_sampled.cfg"

        conf_str = (
            f"zero_training_directory={td_path}:"
            "zero_num_threads=2:zero_num_parallel_games=2:"
            "zero_num_games_per_iteration=2:zero_replay_buffer=2:"
            "actor_num_simulation=8:actor_gumbel_sample_size=4:"
            "actor_use_sampled_actions=true:actor_sampled_action_size=4:"
            "actor_sampled_with_replacement=true:actor_sampled_root_temperature=1.25:"
            "learner_batch_size=8:learner_training_step=2:learner_training_display_step=2:"
            "learner_num_thread=1:"
            "nn_num_blocks=2:nn_num_hidden_channels=16:nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=16"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(sampled_cfg), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 1. Initialize CPU model
        subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file()

        # 2. Sampled Gumbel (with replacement, K=4, tau_root=1.25)
        sgf_lines = _run_sp_and_check_sgf(cfg_file, pt0, "", max_k=4)
        (td_path / "sgf" / "1.sgf").write_text("\n".join(sgf_lines) + "\n")

        # 3. Sampled Gumbel (without replacement, K=4)
        _run_sp_and_check_sgf(cfg_file, pt0, "actor_sampled_with_replacement=false", max_k=4)

        # 4. Classic Sampled PUCT (Hubert et al. 2021, K=4)
        _run_sp_and_check_sgf(
            cfg_file,
            pt0,
            "actor_use_gumbel=false:actor_use_gumbel_noise=false:"
            "actor_use_dirichlet_noise=true:actor_select_action_by_count=false:"
            "actor_select_action_by_softmax_count=true",
            max_k=4,
        )

        # 5. Edge case: K=1 (single drawn action per node)
        res_k1 = subprocess.run(
            [
                str(exe),
                "-mode",
                "console",
                "-conf_file",
                str(cfg_file),
                "-conf_str",
                f"nn_file_name={pt0}:actor_sampled_action_size=1:actor_gumbel_sample_size=2:actor_num_simulation=4",
            ],
            input="set_seed 42\ngenmove B\nquit\n",
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=30,
        )
        assert "= " in res_k1.stdout, res_k1.stde

        # 6. Train on sampled SGFs & verify finite loss and console eval
        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        assert "Optimization_Done 2" in res_train.stdout, res_train.stde
        pt2 = td_path / "model" / "weight_iter_2.pt"
        assert pt2.is_file()
        assert "nan" not in res_train.stderr.lower(), res_train.stde

        from tools.eval_galcon_bots import MiniZeroConsolePlayer

        player = MiniZeroConsolePlayer(pt2, cfg_file, simulations=4, gpu_id=-1)
        try:
            player.reset_seed(7)
            mv = player.genmove(1)
            assert 0 <= mv < 4097
        finally:
            player.close()


def test_galcon_discounted_value_targets():
    """Verify GalconEnvLoader::getValue discounts terminal RE by gamma^(T - pos)."""
    base_cfg = MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"
    base_text = base_cfg.read_text(encoding="utf-8")

    # Build 3 synthetic 20-ply PASS games with RE=+1, RE=-1, and RE=0
    T = 20
    moves = "".join(f";{'B' if i % 2 == 0 else 'W'}[0]P[0:1]V[0]R[0]" for i in range(T))
    outcomes = [1.0, -1.0, 0.0]
    sgf_lines = [
        f"(;GM[galcon_6p_8x8]RE[{ret:.6f}]OBS[]SD[{1000 + idx}]SZ[8]DLEN[0-{T - 1}]{moves})"
        for idx, ret in enumerate(outcomes)
    ]

    with tempfile.TemporaryDirectory(prefix="mz_galcon_discount_test_") as td:
        td_path = Path(td)
        sgf_file = td_path / "1.sgf"
        sgf_file.write_text("\n".join(sgf_lines) + "\n", encoding="utf-8")

        for gamma in (1.0, 0.995, 0.990):
            cfg_lines = []
            for ln in base_text.splitlines():
                if ln.startswith("actor_mcts_reward_discount="):
                    cfg_lines.append(f"actor_mcts_reward_discount={gamma}")
                elif ln.startswith("learner_batch_size="):
                    cfg_lines.append("learner_batch_size=128")
                elif ln.startswith("learner_num_thread="):
                    cfg_lines.append("learner_num_thread=1")
                elif ln.startswith("zero_replay_buffer="):
                    cfg_lines.append("zero_replay_buffer=2")
                elif ln.startswith("zero_num_games_per_iteration="):
                    cfg_lines.append("zero_num_games_per_iteration=10")
                else:
                    cfg_lines.append(ln)
            cfg_path = td_path / f"galcon_g{int(round(gamma * 1000))}.cfg"
            cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

            assert mz_py.load_config_file(str(cfg_path))
            dl = mz_py.DataLoader(str(cfg_path))
            dl.initialize()
            dl.load_data_from_file(str(sgf_file))

            bs = 128
            n_ch = mz_py.get_nn_num_input_channels()
            features = np.zeros((bs, n_ch, 8, 8), dtype=np.float32)
            action_features = np.zeros((bs, 1), dtype=np.float32)
            policy = np.zeros((bs, 4097), dtype=np.float32)
            value = np.zeros((bs, 1), dtype=np.float32)
            reward = np.zeros((bs, 1), dtype=np.float32)
            loss_scale = np.zeros((bs,), dtype=np.float32)
            sampled_index = np.zeros((2 * bs,), dtype=np.int32)

            dl.sample_data(features, action_features, policy, value, reward, loss_scale, sampled_index)

            seen_pos = set()
            for i in range(bs):
                env_id = int(sampled_index[2 * i])
                pos = int(sampled_index[2 * i + 1])
                assert 0 <= env_id < len(outcomes)
                assert 0 <= pos < T
                seen_pos.add(pos)
                expected = outcomes[env_id] * (gamma ** ((T // 2) - (pos // 2)))
                assert math.isclose(float(value[i, 0]), expected, rel_tol=1e-5, abs_tol=1e-6), (
                    f"gamma={gamma}, env_id={env_id}, pos={pos}: got {value[i, 0]}, expected {expected}"
                )
            assert len(seen_pos) >= 15


@pytest.mark.parametrize("norm_type", ["LN", "GN"])
def test_muzero_network_d4_turn_sign_grad_and_torchscript(norm_type: str):
    """Verify MuZeroNetwork D4 equivariance, multi-step P1/P2 antisymmetry, grad flow, and TorchScript parity."""
    torch.manual_seed(0)
    net = MuZeroNetwork(
        game_name="galcon_6p_8x8",
        num_input_channels=58,
        input_channel_height=8,
        input_channel_width=8,
        num_hidden_channels=16,
        hidden_channel_height=8,
        hidden_channel_width=8,
        num_action_feature_channels=2,
        num_blocks=2,
        action_size=4097,
        num_value_hidden_channels=32,
        discrete_value_size=1,
        norm_type=norm_type,
        policy_head_type="factored_spatial",
        policy_head_embed_dim=16,
    ).eval()

    # Randomize zero-initialized policy head weights so all factored spatial terms are active
    with torch.no_grad():
        for p in net.prediction_network.policy.parameters():
            p.normal_(0.0, 0.2)

    rel_state = torch.randn(3, 56, 8, 8)
    p1_plane = torch.ones(3, 1, 8, 8)
    p2_plane = torch.zeros(3, 1, 8, 8)
    state_p1 = torch.cat([rel_state, p1_plane, p2_plane], dim=1)
    state_p2 = torch.cat([rel_state, p2_plane, p1_plane], dim=1)
    act_plane_1 = torch.zeros(3, 2, 8, 8)
    act_plane_1[:, 0, 1, 2] = 1.0
    act_plane_1[:, 1, 5, 6] = 1.0
    act_plane_2 = torch.zeros(3, 2, 8, 8)
    act_plane_2[:, 0, 6, 3] = 1.0
    act_plane_2[:, 1, 0, 4] = 1.0

    # 1. Exact P1/P2 symmetry sharing & value antisymmetry across initial + 2 recurrent unroll steps
    with torch.no_grad():
        o0_p1 = net.initial_inference(state_p1)
        o0_p2 = net.initial_inference(state_p2)
        torch.testing.assert_close(o0_p1["policy_logit"], o0_p2["policy_logit"], atol=1e-6, rtol=0.0)
        torch.testing.assert_close(o0_p1["value"], -o0_p2["value"], atol=1e-6, rtol=0.0)

        o1_p1 = net.recurrent_inference(o0_p1["hidden_state"], act_plane_1)
        o1_p2 = net.recurrent_inference(o0_p2["hidden_state"], act_plane_1)
        torch.testing.assert_close(o1_p1["policy_logit"], o1_p2["policy_logit"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o1_p1["value"], -o1_p2["value"], atol=1e-5, rtol=1e-5)

        o2_p1 = net.recurrent_inference(o1_p1["hidden_state"], act_plane_2)
        o2_p2 = net.recurrent_inference(o1_p2["hidden_state"], act_plane_2)
        torch.testing.assert_close(o2_p1["policy_logit"], o2_p2["policy_logit"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o2_p1["value"], -o2_p2["value"], atol=1e-5, rtol=1e-5)

    # 2. Exact 8-fold D4 equivariance of scale_hidden_state + prediction_network.policy
    # (3x3 Conv2d trunks learn D4 equivariance via DataLoader augmentation; the spatial head & scaling are exact)
    env = mz_py.Environment()
    base_h = net.scale_hidden_state(torch.randn(3, 16, 8, 8))
    with torch.no_grad():
        base_logits = net.prediction_network.policy(base_h)
    for rot in range(8):
        inv = REVERSED_ROT[rot]
        src_pos = torch.tensor([env.rotate_position(p, inv) for p in range(64)], dtype=torch.long)
        act_perm = torch.tensor([env.rotate_action(a, inv) for a in range(4097)], dtype=torch.long)
        h_rot = base_h.reshape(3, 16, 64).index_select(2, src_pos).reshape(3, 16, 8, 8)
        with torch.no_grad():
            h_rot_scaled = net.scale_hidden_state(h_rot)
            rot_logits = net.prediction_network.policy(h_rot_scaled)
        torch.testing.assert_close(h_rot_scaled, h_rot, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rot_logits, base_logits.index_select(1, act_perm), atol=1e-4, rtol=1e-4)

    # 3. Verify clean gradient flow through sign-packed hidden states across unroll steps
    net.train()
    net.zero_grad()
    g0 = net(state_p2)
    g1 = net(g0["hidden_state"], act_plane_1)
    g2 = net(g1["hidden_state"], act_plane_2)
    loss = g2["policy_logit"].pow(2).mean() + g2["value"].pow(2).mean()
    loss.backward()
    for name, mod in (
        ("representation", net.representation_network),
        ("dynamics", net.dynamics_network),
        ("prediction", net.prediction_network),
    ):
        grads = [p.grad for p in mod.parameters() if p.grad is not None]
        assert grads, f"No gradients reached {name}_network"
        assert any(float(g.abs().sum()) > 0.0 for g in grads), f"Zero gradients in {name}_network"
        assert all(torch.isfinite(g).all() for g in grads), f"Non-finite gradients in {name}_network"

    # 4. TorchScript export + load parity (CPU)
    net.eval()
    scripted = torch.jit.script(net)
    with tempfile.TemporaryDirectory() as td:
        pt_path = os.path.join(td, "galcon_mz_test.pt")
        scripted.save(pt_path)
        loaded = torch.jit.load(pt_path, map_location="cpu")
        loaded.eval()
        assert loaded.get_type_name() == "muzero"
        assert loaded.get_game_name() == "galcon_6p_8x8"
        assert loaded.get_num_input_channels() == 58
        assert loaded.get_num_action_feature_channels() == 2
        assert loaded.get_action_size() == 4097
        with torch.no_grad():
            eager0 = net.initial_inference(state_p2)
            jit0 = loaded.initial_inference(state_p2)
            jit0_fwd = loaded(state_p2)
            eager1 = net.recurrent_inference(eager0["hidden_state"], act_plane_1)
            jit1 = loaded.recurrent_inference(jit0["hidden_state"], act_plane_1)
            jit1_fwd = loaded(jit0["hidden_state"], act_plane_1)
        for k in ("policy_logit", "policy", "value", "hidden_state"):
            torch.testing.assert_close(jit0[k], eager0[k], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(jit0_fwd[k], eager0[k], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(jit1[k], eager1[k], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(jit1_fwd[k], eager1[k], atol=1e-5, rtol=1e-5)


def test_sampled_muzero_e2e_and_variants():
    """Verify Sampled Gumbel MuZero (with & without replacement) and Classic Sampled MuZero PUCT end-to-end."""
    import re

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file()

    sampled_mz_cfg = MINIZERO_ROOT / "cfg" / "galcon_sampled_gmz_matched.cfg"
    assert mz_py.load_config_file(str(sampled_mz_cfg))
    assert mz_py.get_nn_type_name() == "muzero"
    assert mz_py.use_gumbel() is True
    assert mz_py.use_sampled_actions() is True
    assert mz_py.get_sampled_action_size() == 8
    assert mz_py.sampled_with_replacement() is True
    assert math.isclose(mz_py.get_sampled_root_temperature(), 1.25, rel_tol=1e-6)

    env_vars = os.environ.copy()
    env_vars["CUDA_VISIBLE_DEVICES"] = ""
    env_vars["OMP_NUM_THREADS"] = "1"
    env_vars["MKL_NUM_THREADS"] = "1"
    env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)

    policy_re = re.compile(r"P\[([^\]]+)\]")

    def _run_sp_and_check_sgf(cfg_path: Path, pt_path: Path, extra_conf: str, max_k: int) -> list[str]:
        conf_str = f"nn_file_name={pt_path}" + (f":{extra_conf}" if extra_conf else "")
        sp_proc = subprocess.Popen(
            [str(exe), "-mode", "sp", "-conf_file", str(cfg_path), "-conf_str", conf_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env_vars,
            bufsize=1,
        )
        sgf_lines: list[str] = []
        try:
            assert sp_proc.stdin is not None and sp_proc.stdout is not None
            sp_proc.stdin.write("start\n")
            sp_proc.stdin.flush()
            deadline = time.monotonic() + 30.0
            while len(sgf_lines) < 2 and time.monotonic() < deadline:
                line = sp_proc.stdout.readline()
                if not line:
                    break
                if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                    sgf = line[line.index("(;GM[galcon"):]
                    if sgf.rstrip().endswith("#"):
                        sgf = sgf.rstrip()[:-1].rstrip()
                    sgf_lines.append(sgf)
            sp_proc.stdin.write("stop\n")
            sp_proc.stdin.flush()
            sp_proc.stdin.close()
            sp_proc.terminate()
            sp_proc.wait(timeout=10)
        finally:
            if sp_proc.poll() is None:
                sp_proc.kill()
                sp_proc.wait()

        assert len(sgf_lines) >= 2, f"Expected >=2 SGFs for conf={extra_conf!r}"
        total_moves = 0
        for sgf in sgf_lines:
            assert "SD[" in sgf and "RE[" in sgf
            p_tags = policy_re.findall(sgf)
            assert len(p_tags) > 0
            for p_str in p_tags:
                entries = [e for e in p_str.split(",") if e]
                assert 1 <= len(entries) <= max_k, f"Expected 1..{max_k} sampled entries, got {len(entries)} in {p_str}"
                for entry in entries:
                    aid_s, w_s = entry.split(":")
                    aid = int(aid_s)
                    w = float(w_s)
                    assert 0 <= aid < 4097
                    assert math.isfinite(w) and w > 0.0
                total_moves += 1
        assert total_moves >= 4
        return sgf_lines

    with tempfile.TemporaryDirectory(prefix="mz_galcon_sampled_mz_test_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").write_text("")
        (td_path / "Training.log").write_text("")
        cfg_file = td_path / "galcon_sampled_mz.cfg"

        unroll_steps = 3
        conf_str = (
            f"zero_training_directory={td_path}:"
            "zero_num_threads=2:zero_num_parallel_games=2:"
            "zero_num_games_per_iteration=2:zero_replay_buffer=2:"
            "actor_num_simulation=8:actor_gumbel_sample_size=4:"
            "actor_use_sampled_actions=true:actor_sampled_action_size=4:"
            "actor_sampled_with_replacement=true:actor_sampled_root_temperature=1.25:"
            f"learner_batch_size=8:learner_muzero_unrolling_step={unroll_steps}:"
            "learner_training_step=2:learner_training_display_step=2:"
            "learner_num_thread=1:"
            "nn_type_name=muzero:nn_num_blocks=2:nn_num_hidden_channels=16:nn_num_value_hidden_channels=32:"
            "env_galcon_max_episode_steps=16"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(sampled_mz_cfg), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 1. Initialize CPU MuZero model
        subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file()

        # 2. Sampled Gumbel MuZero (with replacement, K=4, tau_root=1.25)
        sgf_lines = _run_sp_and_check_sgf(cfg_file, pt0, "", max_k=4)
        (td_path / "sgf" / "1.sgf").write_text("\n".join(sgf_lines) + "\n")

        # 3. Sampled Gumbel MuZero (without replacement, K=4)
        _run_sp_and_check_sgf(cfg_file, pt0, "actor_sampled_with_replacement=false", max_k=4)

        # 4. Classic Sampled MuZero PUCT (Hubert et al. 2021, K=4)
        _run_sp_and_check_sgf(
            cfg_file,
            pt0,
            "actor_use_gumbel=false:actor_use_gumbel_noise=false:"
            "actor_use_dirichlet_noise=true:actor_select_action_by_count=false:"
            "actor_select_action_by_softmax_count=true",
            max_k=4,
        )

        # 5. Edge case: K=1 in console mode
        res_k1 = subprocess.run(
            [
                str(exe),
                "-mode",
                "console",
                "-conf_file",
                str(cfg_file),
                "-conf_str",
                f"nn_file_name={pt0}:actor_sampled_action_size=1:actor_gumbel_sample_size=2:actor_num_simulation=4",
            ],
            input="set_seed 42\ngenmove B\nquit\n",
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=30,
        )
        assert "= " in res_k1.stdout, res_k1.stde

        # 6. Verify C++ DataLoader samples unrolled MuZero batches cleanly
        assert mz_py.load_config_file(str(cfg_file))
        dl = mz_py.DataLoader(str(cfg_file))
        dl.initialize()
        dl.load_data_from_file(str(td_path / "sgf" / "1.sgf"))

        bs = mz_py.get_batch_size()
        n_ch = mz_py.get_nn_num_input_channels()
        assert n_ch == 78
        features = np.zeros(bs * n_ch * 8 * 8, dtype=np.float32)
        action_features = np.zeros(bs * unroll_steps * 2 * 8 * 8, dtype=np.float32)
        policy = np.zeros(bs * (unroll_steps + 1) * 4097, dtype=np.float32)
        value = np.zeros(bs * (unroll_steps + 1) * 1, dtype=np.float32)
        reward = np.zeros(bs * unroll_steps * 1, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)

        dl.sample_data(features, action_features, policy, value, reward, loss_scale, sampled_index)
        assert np.all(np.isfinite(features))
        assert np.all(np.isfinite(action_features))
        pol_3d = policy.reshape(bs, unroll_steps + 1, 4097)
        assert np.all(np.isfinite(pol_3d))
        np.testing.assert_allclose(pol_3d.sum(axis=2), np.ones((bs, unroll_steps + 1), dtype=np.float32), atol=1e-4)
        assert np.all(np.isfinite(value))
        assert np.all(reward == 0.0)

        # 7. Run unrolled MuZero AdamW training steps & verify metrics + checkpoint eval
        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=60,
        )
        assert "Optimization_Done 2" in res_train.stdout, res_train.stde
        pt2 = td_path / "model" / "weight_iter_2.pt"
        assert pt2.is_file()
        assert "nan" not in res_train.stderr.lower(), res_train.stde
        for expected_key in (
            "loss_total:",
            "loss_policy:",
            "loss_value:",
            "accuracy_policy:",
            "policy_entropy:",
            "total_grad_norm_before_clip:",
        ):
            assert expected_key in res_train.stderr, f"Missing {expected_key} in op.log stderr:\n{res_train.stderr}"

        from tools.eval_galcon_bots import MiniZeroConsolePlayer, MiniZeroPolicyPlayer

        player = MiniZeroConsolePlayer(pt2, cfg_file, simulations=4, gpu_id=-1)
        try:
            player.reset_seed(7)
            mv = player.genmove(1)
            assert 0 <= mv < 4097
        finally:
            player.close()

        # Verify MiniZeroConsolePlayer respects actor_use_gumbel=false (Classic Sampled MuZero PUCT)
        puct_cfg_file = td_path / "galcon_sampled_mz_puct.cfg"
        puct_cfg_file.write_text(
            cfg_file.read_text(encoding="utf-8").replace("actor_use_gumbel=true", "actor_use_gumbel=false"),
            encoding="utf-8",
        )
        puct_player = MiniZeroConsolePlayer(pt2, puct_cfg_file, simulations=4, gpu_id=-1)
        try:
            assert "actor_use_gumbel=" not in " ".join(str(a) for a in puct_player.proc.args)
            puct_player.reset_seed(7)
            puct_mv = puct_player.genmove(1)
            assert 0 <= puct_mv < 4097
        finally:
            puct_player.close()

        # Verify scalar value loss does not broadcast (B, 1) * (B,) into (B, B) under non-uniform PER weights
        import minizero.learner.train as mz_train

        mz_train.py = mz_py
        assert mz_py.load_config_file(str(cfg_file))
        net_out = {
            "policy_logit": torch.zeros(2, 4097),
            "value": torch.tensor([[1.0], [0.0]]),
        }
        lbl_pol = torch.zeros(2, 4097)
        lbl_pol[:, 0] = 1.0
        lbl_val = torch.tensor([[0.0], [0.0]])
        per_weights = torch.tensor([1.0, 0.25])
        _, val_loss, _ = mz_train.calculate_loss(net_out, lbl_pol, lbl_val, None, per_weights)
        # Sample 0 has sq_err=1.0 * 1.0 = 1.0; sample 1 has sq_err=0.0 * 0.25 = 0.0 -> mean = 0.5
        # (With the old (B,1)*(B,) broadcast bug this returned 0.3125 instead of 0.5)
        assert math.isclose(float(val_loss.item()), 0.5, rel_tol=1e-6)

        raw_player = MiniZeroPolicyPlayer(pt2, gpu_id=-1)
        eval_env = mz_py.Environment()
        eval_env.reset_seed(7)
        raw_mv = raw_player.pick_action(eval_env)
        assert raw_mv in set(eval_env.legal_actions())


@pytest.mark.parametrize("block_type", ["global_pool", "se"])
@pytest.mark.parametrize("network_type", ["alphazero", "muzero"])
def test_global_pool_and_se_blocks_d4_equivariance_and_torchscript(block_type: str, network_type: str):
    """Verify GlobalPool and SE residual blocks are D4-equivariant, P1/P2-symmetric, and TorchScript-exportable."""
    from minizero.network.py.create_network import create_network
    from minizero.network.py.network_unit import GlobalPoolResidualBlock, SEResidualBlock

    torch.manual_seed(1234)
    # 1. Exact 8-fold D4 equivariance of the block itself (with D4-symmetrized 3x3 kernels and active GP/SE weights)
    blk = GlobalPoolResidualBlock(32, norm_type="LN") if block_type == "global_pool" else SEResidualBlock(32, norm_type="LN")
    with torch.no_grad():
        for name, param in blk.named_parameters():
            if param.ndim == 4 and param.shape[-2:] == (3, 3):
                # Average kernel over all 8 D4 symmetries so 3x3 conv is D4-equivariant
                sym = sum(
                    (torch.flip(torch.rot90(param, k=k, dims=(-2, -1)), dims=(-1,)) if fl else torch.rot90(param, k=k, dims=(-2, -1)))
                    for k in range(4)
                    for fl in (False, True)
                ) / 8.0
                param.copy_(sym)
            elif any(k in name for k in ("gp_fc", "se_fc2")):
                param.normal_(0.0, 0.25)
    blk.eval()
    h = torch.randn(2, 32, 8, 8)
    with torch.no_grad():
        y0 = blk(h)
        for k in range(4):
            for fl in (False, True):
                ht = torch.rot90(h, k=k, dims=(-2, -1))
                yt_exp = torch.rot90(y0, k=k, dims=(-2, -1))
                if fl:
                    ht = torch.flip(ht, dims=(-1,))
                    yt_exp = torch.flip(yt_exp, dims=(-1,))
                torch.testing.assert_close(blk(ht), yt_exp, atol=1e-5, rtol=1e-5)

    # 2. Full network TorchScript export/reload parity & exact P1/P2 turn-sign symmetry
    net = create_network(
        game_name="galcon",
        num_input_channels=58,
        input_channel_height=8,
        input_channel_width=8,
        num_hidden_channels=32,
        hidden_channel_height=8,
        hidden_channel_width=8,
        num_action_feature_channels=2,
        num_blocks=4,
        action_size=4097,
        num_value_hidden_channels=64,
        discrete_value_size=1,
        network_type_name=network_type,
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type=block_type,
    )
    with torch.no_grad():
        for name, param in net.named_parameters():
            if any(k in name for k in ("gp_fc", "se_fc2", "dst_proj", "src_bias_proj", "dst_bias_proj", "rel_dist_bias", "pass_fc2")):
                param.normal_(0.0, 0.2)
    net.eval()

    scripted = torch.jit.script(net)
    with tempfile.TemporaryDirectory(prefix=f"mz_galcon_{block_type}_") as td:
        pt_path = Path(td) / "net.pt"
        scripted.save(str(pt_path))
        loaded = torch.jit.load(str(pt_path), map_location="cpu")
        loaded.eval()

        x_p1 = torch.randn(2, 58, 8, 8)
        x_p1[:, 56] = 1.0
        x_p1[:, 57] = 0.0
        x_p2 = x_p1.clone()
        x_p2[:, 56] = 0.0
        x_p2[:, 57] = 1.0

        with torch.no_grad():
            if network_type == "alphazero":
                out_eager = net(x_p1)
                out_jit = loaded(x_p1)
                out_p2 = loaded(x_p2)
                torch.testing.assert_close(out_eager["policy_logit"], out_jit["policy_logit"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out_eager["value"], out_jit["value"], atol=1e-5, rtol=1e-5)
                # Exact P1/P2 shared-trunk symmetry: same policy, negated P1-frame value
                torch.testing.assert_close(out_p2["policy_logit"], out_jit["policy_logit"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out_p2["value"], -out_jit["value"], atol=1e-5, rtol=1e-5)
            else:
                out_eager = net.initial_inference(x_p1)
                out_jit = loaded.initial_inference(x_p1)
                out_p2 = loaded.initial_inference(x_p2)
                torch.testing.assert_close(out_eager["policy_logit"], out_jit["policy_logit"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out_eager["value"], out_jit["value"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out_p2["policy_logit"], out_jit["policy_logit"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(out_p2["value"], -out_jit["value"], atol=1e-5, rtol=1e-5)
                act_plane = torch.zeros(2, 2, 8, 8)
                act_plane[:, 0, 1, 2] = 1.0
                act_plane[:, 1, 5, 6] = 1.0
                rec_eager = net.recurrent_inference(out_eager["hidden_state"], act_plane)
                rec_jit = loaded.recurrent_inference(out_jit["hidden_state"], act_plane)
                torch.testing.assert_close(rec_eager["policy_logit"], rec_jit["policy_logit"], atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(rec_eager["value"], rec_jit["value"], atol=1e-5, rtol=1e-5)


def test_default_arena_bots_delegate_to_galcon_bot_arena():
    """Verify MiniZero benchmark tools delegate default bot lists to galcon_bot_arena.bots.list_bots()."""
    from galcon_bot_arena.bots import list_bots
    from tools.benchmark_pool import FrozenBenchmarkPool, default_pool_path_for_cfg
    from tools.eval_galcon_bots import resolve_arena_bots

    expected = list(list_bots())
    assert resolve_arena_bots("all") == expected
    assert resolve_arena_bots(None) == expected
    assert resolve_arena_bots("") == expected
    assert resolve_arena_bots("random,wafflenn") == ["random", "wafflenn"]

    # Verify canonical ladder loads curated, deduplicated rungs by default (preferring wafflenn)
    pool_path = default_pool_path_for_cfg(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg")
    curated = FrozenBenchmarkPool.load(pool_path)
    full = FrozenBenchmarkPool.load(pool_path, curate=False)
    assert len(curated.rungs) < len(full.rungs)
    cur_ids = set(curated.rung_map.keys())
    assert {"bot:random", "bot:expand", "bot:sparky", "bot:waffleopt", "bot:wafflenn", "bot:hivemind"}.issubset(cur_ids)
    assert "bot:wafflenn_main" not in cur_ids
    assert "bot:pass" not in cur_ids


@pytest.mark.parametrize(
    ("max_x", "max_y", "sq", "enable_redir"),
    [
        (150.0, 100.0, 25.0, False),  # 12x8 (W > H), no redirect
        (100.0, 150.0, 25.0, True),   # 8x12 (H > W), with redirect
    ],
)
def test_rectangular_d2_symmetry_and_network_equivariance(
    max_x: float, max_y: float, sq: float, enable_redir: bool
):
    """Verify rectangular H != W Galcon collapses D4->D2 uniformly and preserves obs/action/network equivariance."""
    eff_rect = [0, 0, 2, 2, 4, 4, 6, 6]

    def _rotate_world_d2(eff: int, x: float, y: float) -> tuple[float, float]:
        if eff == 0:
            return x, y
        if eff == 2:
            return -x, -y
        if eff == 4:
            return x, -y
        if eff == 6:
            return -x, y
        raise ValueError(eff)

    conf = (
        f"env_galcon_grid_max_x={max_x}:"
        f"env_galcon_grid_max_y={max_y}:"
        f"env_galcon_grid_square_size={sq}:"
        f"env_galcon_enable_fleet_redirection={str(enable_redir).lower()}"
    )
    assert mz_py.load_config_string(conf)

    env = mz_py.Environment()
    env.reset_seed(2026)
    C, H, W = env.input_shape()
    N = H * W
    A = env.policy_size()
    assert W == round(2.0 * max_x / sq)
    assert H == round(2.0 * max_y / sq)
    assert H != W
    assert A == (2 * N * N + 1 if enable_redir else N * N + 1)

    # 1. Verify uniform 2-to-1 D4->D2 collapse, bijection, and self-inverse property across all 8 raw rotations
    for rot in range(8):
        eff = eff_rect[rot]
        seen = set()
        for p in range(N):
            rp = env.rotate_position(p, rot)
            assert 0 <= rp < N
            assert rp == env.rotate_position(p, eff)
            assert env.rotate_position(rp, rot) == p
            seen.add(rp)
        assert len(seen) == N
        assert env.rotate_action(0, rot) == 0
        for a in (1, 2, N, N + 1, N * N, A - 1):
            ra = env.rotate_action(a, rot)
            assert 0 <= ra < A
            assert ra == env.rotate_action(a, eff)
            assert env.rotate_action(ra, rot) == a

    # 2. Verify geometric feature rotation vs physically reflected/rotated world (planets + long-flight fleets)
    base_planets = env.get_planets()
    p1_home = next(p for p in base_planets if p["owner"] == 1)
    p2_home = next(p for p in base_planets if p["owner"] == 2)

    def _cell(px: float, py: float) -> int:
        gx = max(0, min(W - 1, int(math.floor((px + max_x) / sq))))
        gy = max(0, min(H - 1, int(math.floor((py + max_y) / sq))))
        return gy * W + gx

    a1 = 1 + _cell(p1_home["x"], p1_home["y"]) * N + _cell(p2_home["x"], p2_home["y"])
    a2 = 1 + _cell(p2_home["x"], p2_home["y"]) * N + _cell(p1_home["x"], p1_home["y"])

    for rot in range(8):
        eff = eff_rect[rot]
        rot_env = mz_py.Environment()
        rx, ry = zip(*[_rotate_world_d2(eff, p["x"], p["y"]) for p in base_planets])
        rot_env.reset_with_planets(
            [p["id"] for p in base_planets],
            [p["owner"] for p in base_planets],
            [p["ships"] for p in base_planets],
            list(rx),
            list(ry),
            [p["production"] for p in base_planets],
            [p["radius"] for p in base_planets],
            seed=0,
        )
        np.testing.assert_allclose(
            np.array(env.features(rot), dtype=np.float32),
            np.array(rot_env.features(0), dtype=np.float32),
            atol=1e-5,
        )

        a1_rot = env.rotate_action(a1, rot)
        assert rot_env.is_legal_action(a1_rot)
        np.testing.assert_allclose(
            np.array(env.action_features(a1, rot), dtype=np.float32),
            np.array(rot_env.action_features(a1_rot, 0), dtype=np.float32),
            atol=1e-6,
        )

        e_orig = mz_py.Environment()
        e_orig.reset_seed(2026)
        assert e_orig.act(a1)
        assert rot_env.act(a1_rot)

        a2_rot = e_orig.rotate_action(a2, rot)
        assert rot_env.is_legal_action(a2_rot)
        assert e_orig.act(a2)
        assert rot_env.act(a2_rot)

        f_method = np.array(e_orig.features(rot), dtype=np.float32)
        f_world = np.array(rot_env.features(0), dtype=np.float32)
        fleet_end = 8 + 2 * (3 + 1) * 5
        np.testing.assert_allclose(f_method[:8], f_world[:8], atol=1e-5)
        np.testing.assert_allclose(f_method[fleet_end:], f_world[fleet_end:], atol=1e-4)
        np.testing.assert_allclose(f_method[8:fleet_end], f_world[8:fleet_end], atol=2e-2)

    # 3. Verify FactoredSpatialPolicyNetwork D2 equivariance & TorchScript export for AZ + MZ on H != W
    torch.manual_seed(0)
    head = FactoredSpatialPolicyNetwork(
        num_channels=16,
        channel_height=H,
        channel_width=W,
        action_size=A,
        embed_dim=8,
        policy_head_channels=16,
        pass_hidden_channels=32,
        norm_type="LN",
    ).eval()
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(0.0, 0.2)

    x = torch.randn(2, 16, H, W)
    with torch.no_grad():
        base_logits = head(x)
    for rot in range(8):
        eff = eff_rect[rot]
        src_pos = torch.tensor([env.rotate_position(p, eff) for p in range(N)], dtype=torch.long)
        x_rot = x.reshape(2, 16, N).index_select(2, src_pos).reshape(2, 16, H, W)
        act_perm = torch.tensor([env.rotate_action(a, eff) for a in range(A)], dtype=torch.long)
        with torch.no_grad():
            rot_logits = head(x_rot)
        torch.testing.assert_close(rot_logits, base_logits.index_select(1, act_perm), atol=1e-4, rtol=1e-4)

    a_ch = 4 if enable_redir else 2
    az = AlphaZeroNetwork(env.name(), C, H, W, 16, H, W, 2, A, 16, 1, norm_type="LN", policy_head_type="factored_spatial", policy_head_embed_dim=8, block_type="se").eval()
    mz = MuZeroNetwork(env.name(), C, H, W, 16, H, W, a_ch, 2, A, 16, 1, norm_type="LN", policy_head_type="factored_spatial", policy_head_embed_dim=8, block_type="global_pool").eval()
    s_az = torch.jit.script(az)
    s_mz = torch.jit.script(mz)
    inp = torch.randn(2, C, H, W)
    act_in = torch.zeros(2, a_ch, H, W)
    with torch.no_grad():
        torch.testing.assert_close(s_az(inp)["policy_logit"], az(inp)["policy_logit"], atol=1e-5, rtol=1e-5)
        m0_e = mz.initial_inference(inp)
        m0_j = s_mz.initial_inference(inp)
        torch.testing.assert_close(m0_j["policy_logit"], m0_e["policy_logit"], atol=1e-5, rtol=1e-5)
        m1_e = mz.recurrent_inference(m0_e["hidden_state"], act_in)
        m1_j = s_mz.recurrent_inference(m0_j["hidden_state"], act_in)
        torch.testing.assert_close(m1_j["policy_logit"], m1_e["policy_logit"], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("nn_type", "base_cfg_name"),
    [
        ("alphazero", "galcon_sampled_gaz_64ch.cfg"),
        ("muzero", "galcon_sampled_gmz_matched.cfg"),
    ],
)
def test_rectangular_e2e_selfplay_dataloader_and_training(nn_type: str, base_cfg_name: str):
    """Verify rectangular 12x8 C++ self-play -> DataLoader D2 symmetry alignment -> train.py optimization."""
    import re

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.is_file()
    W, H = 12, 8
    N = W * H
    A = N * N + 1

    with tempfile.TemporaryDirectory(prefix=f"mz_rect_{nn_type}_") as td:
        td_path = Path(td)
        (td_path / "model").mkdir()
        (td_path / "sgf").mkdir()
        (td_path / "op.log").touch()
        (td_path / "Training.log").touch()
        cfg_file = td_path / "rect.cfg"
        conf_str = (
            "program_seed=42:program_auto_seed=false:"
            "actor_num_simulation=6:actor_use_random_rotation_features=true:"
            "actor_use_gumbel=true:actor_use_gumbel_noise=true:actor_gumbel_sample_size=4:"
            "actor_use_sampled_actions=true:actor_sampled_action_size=8:"
            "actor_select_action_by_count=true:actor_select_action_by_softmax_count=false:"
            "actor_resign_threshold=-1.0:zero_disable_resign_ratio=1.0:"
            "zero_num_threads=2:zero_num_parallel_games=2:zero_num_games_per_iteration=2:"
            "zero_replay_buffer=4:learner_batch_size=64:learner_training_step=2:"
            "learner_training_display_step=2:learner_num_thread=1:"
            "nn_num_blocks=1:nn_num_hidden_channels=16:nn_num_value_hidden_channels=16:"
            "nn_policy_head_type=factored_spatial:nn_policy_head_embed_dim=8:"
            "env_board_size=12:env_galcon_grid_max_x=150.0:env_galcon_grid_max_y=100.0:"
            "env_galcon_grid_square_size=25.0:env_galcon_enable_fleet_redirection=false:"
            "env_galcon_num_send_pcts=1:env_galcon_max_episode_steps=16"
        )
        subprocess.run(
            [str(exe), "-gen", str(cfg_file), "-conf_file", str(MINIZERO_ROOT / "cfg" / base_cfg_name), "-conf_str", conf_str],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        env_vars = os.environ.copy()
        env_vars["PYTHONPATH"] = str(MINIZERO_ROOT)
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"

        subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "" -1 -1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
        )
        pt0 = td_path / "model" / "weight_iter_0.pt"
        assert pt0.is_file()

        sp_stderr = td_path / "sp.err"
        with open(sp_stderr, "w") as err_f:
            sp_proc = subprocess.Popen(
                [str(exe), "-mode", "sp", "-conf_file", str(cfg_file), "-conf_str", f"nn_file_name={pt0}"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_f,
                text=True,
                env=env_vars,
                bufsize=1,
            )
            sgf_lines = []
            try:
                assert sp_proc.stdin is not None and sp_proc.stdout is not None
                sp_proc.stdin.write("start\n")
                sp_proc.stdin.flush()
                deadline = time.monotonic() + 60.0
                while len(sgf_lines) < 2 and time.monotonic() < deadline:
                    line = sp_proc.stdout.readline()
                    if not line:
                        break
                    if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                        sgf = line[line.index("(;GM[galcon") :]
                        if sgf.rstrip().endswith("#"):
                            sgf = sgf.rstrip()[:-1].rstrip()
                        sgf_lines.append(sgf)
                sp_proc.stdin.write("stop\n")
                sp_proc.stdin.flush()
                sp_proc.stdin.close()
                sp_proc.terminate()
                sp_proc.wait(timeout=10)
            finally:
                if sp_proc.poll() is None:
                    sp_proc.kill()
                    sp_proc.wait()

        assert len(sgf_lines) >= 2, sp_stderr.read_text()[-1500:]
        sgf_file = td_path / "sgf" / "1.sgf"
        sgf_file.write_text("\n".join(sgf_lines) + "\n")

        # Verify every sampled item aligns under one of the 4 D2 symmetries across features, policy, & action_features
        assert mz_py.load_config_file(str(cfg_file))
        dl = mz_py.DataLoader(str(cfg_file))
        dl.initialize()
        dl.load_data_from_file(str(sgf_file))

        bs = mz_py.get_batch_size()
        C = mz_py.get_nn_num_input_channels()
        assert (mz_py.get_nn_input_channel_height(), mz_py.get_nn_input_channel_width()) == (H, W)
        assert mz_py.get_nn_action_size() == A

        features = np.zeros(bs * C * H * W, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        if nn_type == "alphazero":
            unroll = 0
            action_features = np.empty(0, dtype=np.float32)
            policy = np.zeros(bs * A, dtype=np.float32)
            value = np.zeros(bs, dtype=np.float32)
            reward = np.empty(0, dtype=np.float32)
        else:
            unroll = mz_py.get_muzero_unrolling_step()
            a_ch = mz_py.get_nn_num_action_feature_channels()
            action_features = np.zeros(bs * unroll * a_ch * H * W, dtype=np.float32)
            policy = np.zeros(bs * (unroll + 1) * A, dtype=np.float32)
            value = np.zeros(bs * (unroll + 1), dtype=np.float32)
            reward = np.zeros(bs * unroll, dtype=np.float32)

        dl.sample_data(features, action_features, policy, value, reward, loss_scale, sampled_index)

        parsed_games = []
        for s in sgf_lines:
            seed = int(re.search(r"SD\[(\d+)\]", s).group(1))
            moves = []
            for m in re.finditer(r";([BW])\[(\d+)\]([^;)]*)", s):
                act_id = int(m.group(2))
                p_m = re.search(r"P\[([^\]]+)\]", m.group(3))
                pol = {}
                if p_m:
                    for item in p_m.group(1).split(","):
                        k, v = item.split(":")
                        pol[int(k)] = float(v)
                moves.append((act_id, pol))
            parsed_games.append((seed, moves))

        feat_4d = features.reshape(bs, C, H, W)
        pol_3d = policy.reshape(bs, unroll + 1, A)
        act_5d = action_features.reshape(bs, unroll, -1, H, W) if unroll > 0 else None

        seen_effs = set()
        for bi in range(bs):
            g_idx = int(sampled_index[2 * bi])
            pos = int(sampled_index[2 * bi + 1])
            seed, moves = parsed_games[g_idx]
            env = mz_py.Environment()
            env.reset_seed(seed)
            for mi in range(min(pos, len(moves))):
                assert env.act(moves[mi][0])

            matched = None
            for eff in (0, 2, 4, 6):
                if not np.allclose(feat_4d[bi], np.array(env.features(eff), dtype=np.float32), atol=1e-6):
                    continue
                ok = True
                for u in range(unroll + 1):
                    p_step = pos + u
                    ref_p = np.zeros(A, dtype=np.float32)
                    if p_step < len(moves):
                        act_id, pol_dict = moves[p_step]
                        if pol_dict:
                            tot = sum(pol_dict.values())
                            for aid, cnt in pol_dict.items():
                                ref_p[env.rotate_action(aid, eff)] = cnt / tot
                        else:
                            ref_p[env.rotate_action(act_id, eff)] = 1.0
                    else:
                        ref_p[:] = 1.0 / A
                    if not np.allclose(pol_3d[bi, u], ref_p, atol=1e-5):
                        ok = False
                        break
                    if u < unroll:
                        ref_af = (
                            np.array(env.action_features(moves[p_step][0], eff), dtype=np.float32)
                            if p_step < len(moves)
                            else np.zeros_like(act_5d[bi, u])
                        )
                        if not np.allclose(act_5d[bi, u], ref_af, atol=1e-6):
                            ok = False
                            break
                if ok:
                    matched = eff
                    break
            assert matched is not None, f"Sample {bi} (game={g_idx}, pos={pos}) did not match any D2 symmetry"
            seen_effs.add(matched)
        assert seen_effs == {0, 2, 4, 6}, f"Expected all 4 D2 symmetries to be sampled, got {seen_effs}"

        res_train = subprocess.run(
            [sys.executable, str(MINIZERO_ROOT / "minizero/learner/train.py"), "galcon", str(td_path), str(cfg_file)],
            input='train "weight_iter_0.pkl" 1 1\nquit\n',
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
        )
        assert "Optimization_Done 2" in res_train.stdout, res_train.stde
        assert (td_path / "model" / "weight_iter_2.pt").is_file()


def test_non_divisible_grid_max_guard():
    """Verify both C++ GalconEnv and ArenaSimSpec reject non-divisible or non-positive grid_max/grid_square_size."""
    from tools.eval_galcon_bots import ArenaSimSpec

    # Valid exact fractional square size (300/37.5 = 8, 150/37.5 = 4) must succeed
    assert mz_py.load_config_string(
        "env_galcon_grid_max_x=150.0:env_galcon_grid_max_y=75.0:env_galcon_grid_square_size=37.5"
    )
    env = mz_py.Environment()
    assert env.input_shape()[1:] == [4, 8]

    bad_cases = [
        ("non-divisible X", 120.0, 100.0, 25.0),
        ("non-divisible Y", 100.0, 80.0, 25.0),
        ("both non-divisible", 120.0, 80.0, 25.0),
        ("zero square size", 100.0, 100.0, 0.0),
        ("negative max_x", -100.0, 100.0, 25.0),
    ]
    with tempfile.TemporaryDirectory(prefix="mz_bad_grid_") as td:
        for label, mx, my, sq in bad_cases:
            with pytest.raises(ValueError, match="env_galcon_grid"):
                mz_py.load_config_string(
                    f"env_galcon_grid_max_x={mx}:env_galcon_grid_max_y={my}:env_galcon_grid_square_size={sq}"
                )
            cfg_p = Path(td) / "bad.cfg"
            cfg_p.write_text(
                f"env_galcon_grid_max_x={mx}\nenv_galcon_grid_max_y={my}\nenv_galcon_grid_square_size={sq}\n"
            )
            with pytest.raises(ValueError, match="env_galcon_grid"):
                ArenaSimSpec.from_cfg(cfg_p)

        # Valid rectangular cfg parses cleanly in ArenaSimSpec
        good_p = Path(td) / "good.cfg"
        good_p.write_text(
            "env_galcon_grid_max_x=150.0\nenv_galcon_grid_max_y=75.0\nenv_galcon_grid_square_size=37.5\n"
        )
        spec = ArenaSimSpec.from_cfg(good_p)
        assert (spec.grid_w, spec.grid_h) == (8, 4)

    # Recovery: loading a valid config file after rejected configs must succeed cleanly
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"))
    assert mz_py.Environment().input_shape()[1:] == [8, 8]


def test_variable_send_percentages_env_and_cross_replay():
    """Verify 5%..100% (20 increments) GalconEnv legality, physics, D4 action rotation, and cross-pct replay."""
    cfg_pct = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_pct5.cfg"
    assert mz_py.load_config_file(str(cfg_pct))
    env = mz_py.Environment()
    assert env.num_send_pcts() == 20
    assert env.pair_policy_size() == 4097
    assert env.policy_size() == 1 + 20 * 4096

    # Home P1=100 ships (all 20 pcts legal: 5..100), P2=10 ships (5% -> floor(0.5)=0 illegal; 10%..100% legal)
    env.reset_with_planets(
        p_id=[0, 1, 2, 3],
        p_owner=[1, 2, 0, 0],
        p_ships=[100.0, 10.0, 5.0, 5.0],
        p_x=[-75.0, 75.0, 60.0, -60.0],
        p_y=[-75.0, 75.0, -60.0, 60.0],
        p_prod=[100.0, 100.0, 50.0, 50.0],
        p_radius=[24.0, 24.0, 18.0, 18.0],
        seed=42,
    )
    legal_pairs = env.legal_pair_actions()
    assert 0 in legal_pairs
    assert len(legal_pairs) == 1 + 3  # PASS + home -> 3 other planets

    # Find P1 home cell and neutral cell
    planets = {p["id"]: p for p in env.get_planets()}
    src_cell = int(math.floor((planets[0]["y"] + 100.0) / 25.0)) * 8 + int(math.floor((planets[0]["x"] + 100.0) / 25.0))
    dst_cell = int(math.floor((planets[2]["y"] + 100.0) / 25.0)) * 8 + int(math.floor((planets[2]["x"] + 100.0) / 25.0))
    assert env.min_legal_pct_idx(src_cell) == 0  # 5% of 100 = 5 ships >= 1

    # D4 rotation preserves pct layer while rotating src & dst
    act_35 = 1 + 6 * 4096 + src_cell * 64 + dst_cell  # layer 6 => 35%
    assert env.is_legal_action(act_35)
    for rot in range(8):
        rot_a = env.rotate_action(act_35, rot)
        assert (rot_a - 1) // 4096 == 6
        rem = (rot_a - 1) % 4096
        assert rem // 64 == env.rotate_position(src_cell, rot)
        assert rem % 64 == env.rotate_position(dst_cell, rot)

    # Apply 35% send by P1, then check P2's simultaneous pre-tick legality (10 ships: 5%->0 illegal, 10%->1 legal)
    assert env.act(act_35)
    p2_cell = int(math.floor((planets[1]["y"] + 100.0) / 25.0)) * 8 + int(math.floor((planets[1]["x"] + 100.0) / 25.0))
    assert env.min_legal_pct_idx(p2_cell) == 1
    assert not env.is_legal_action(1 + 0 * 4096 + p2_cell * 64 + dst_cell)
    assert env.is_legal_action(1 + 1 * 4096 + p2_cell * 64 + dst_cell)
    assert env.act(0)  # P2 PASS commits the simultaneous tick
    fleets_after_p1 = env.get_fleets()
    assert len(fleets_after_p1) == 1
    assert abs(fleets_after_p1[0]["ships"] - 35.0) < 1e-6
    p2_ships_20 = [p["ships"] for p in env.get_planets()]

    # Verify cross-percentage opponent replay in a legacy num_send_pcts=1 env matches bit-for-bit!
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"))
    assert mz_py.load_config_string("env_galcon_num_send_pcts=1")
    env_legacy = mz_py.Environment()
    assert env_legacy.num_send_pcts() == 1
    env_legacy.reset_with_planets(
        p_id=[0, 1, 2, 3],
        p_owner=[1, 2, 0, 0],
        p_ships=[100.0, 10.0, 5.0, 5.0],
        p_x=[-75.0, 75.0, 60.0, -60.0],
        p_y=[-75.0, 75.0, -60.0, 60.0],
        p_prod=[100.0, 100.0, 50.0, 50.0],
        p_radius=[24.0, 24.0, 18.0, 18.0],
        seed=42,
    )
    sx, sy = src_cell % 8, src_cell // 8
    dx, dy = dst_cell % 8, dst_cell // 8
    assert env_legacy.step_simultaneous([f"S{sx},{sy}->{dx},{dy}@35"], [])
    fleets_legacy = env_legacy.get_fleets()
    assert len(fleets_legacy) == 1
    assert abs(fleets_legacy[0]["ships"] - 35.0) < 1e-6
    np.testing.assert_allclose([p["ships"] for p in env_legacy.get_planets()], p2_ships_20, atol=1e-9, rtol=0.0)


def test_conditional_pct_head_d4_kl_and_jit():
    """Verify ConditionalPercentageHead D4 equivariance, zero-init, exact KL chain rule, and TorchScript export."""
    from minizero.network.py.create_network import create_network

    torch.manual_seed(7)
    net = create_network(
        game_name="galcon_6p_8x8",
        num_input_channels=78,
        input_channel_height=8,
        input_channel_width=8,
        num_hidden_channels=32,
        hidden_channel_height=8,
        hidden_channel_width=8,
        num_action_feature_channels=2,
        num_blocks=2,
        action_size=1 + 20 * 4096,
        num_value_hidden_channels=32,
        discrete_value_size=1,
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=32,
        block_type="resnet",
        num_send_pcts=20,
        pair_action_size=4097,
        pct_head_hidden_dim=64,
    )
    net.eval()

    x0 = torch.randn(2, 78, 8, 8)
    x0[:, 76] = 1.0
    x0[:, 77] = 0.0
    src0 = torch.tensor([[3, 17, 50], [0, 29, 63]], dtype=torch.long)
    dst0 = torch.tensor([[42, 8, 12], [63, 4, 1]], dtype=torch.long)

    # 1. Zero-init -> exact uniform pct logits
    with torch.no_grad():
        out0 = net(x0)
        assert out0["policy_logit"].shape == (2, 4097)
        assert out0["pct_feat"].shape == (2, 32, 8, 8)
        pct0 = net.score_pct(out0["pct_feat"], src0, dst0)
        assert pct0.shape == (2, 3, 20)
        torch.testing.assert_close(pct0, torch.zeros_like(pct0), atol=1e-7, rtol=0.0)

    # Randomize zero-initialized heads so D4 equivariance and KL are non-trivial
    with torch.no_grad():
        for name, param in net.named_parameters():
            if any(k in name for k in ("dst_proj", "src_bias_proj", "dst_bias_proj", "rel_dist_bias", "pass_fc2", "rel_dist_embed", "out_fc")):
                param.normal_(0.0, 0.25)

    # 2. Exact 8-fold D4 equivariance of ConditionalPercentageHead on spatial feature maps
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_pct5.cfg"))
    env = mz_py.Environment()

    def _rot_tensor_via_env(t: torch.Tensor, rot: int) -> torch.Tensor:
        inv = REVERSED_ROT[rot]
        src_map = torch.tensor([env.rotate_position(pos, inv) for pos in range(64)], dtype=torch.long)
        return t.reshape(t.shape[0], t.shape[1], 64).index_select(2, src_map).reshape(t.shape)

    with torch.no_grad():
        base_out = net(x0)
        base_feat = base_out["pct_feat"]
        base_pct = net.score_pct(base_feat, src0, dst0)
        for rot in range(8):
            feat_r = _rot_tensor_via_env(base_feat, rot)
            src_r = torch.tensor([[env.rotate_position(int(c), rot) for c in row] for row in src0], dtype=torch.long)
            dst_r = torch.tensor([[env.rotate_position(int(c), rot) for c in row] for row in dst0], dtype=torch.long)
            pct_r = net.score_pct(feat_r, src_r, dst_r)
            torch.testing.assert_close(pct_r, base_pct, atol=1e-4, rtol=1e-4)

        # 3. Exact chain-rule KL identity: factored KL == full 81,921-way KL
        pair_log_p = torch.log_softmax(base_out["policy_logit"][0], dim=0)  # (4097,)
        q_full = torch.zeros(1 + 20 * 4096, dtype=torch.float32)
        q_pair = torch.zeros(4097, dtype=torch.float32)
        active_rem = [int(src0[0, 0]) * 64 + int(dst0[0, 0]), int(src0[0, 1]) * 64 + int(dst0[0, 1])]
        q_full[0] = 0.2
        q_pair[0] = 0.2
        # Split 0.5 across 3 pcts on pair 0, and 0.3 across 2 pcts on pair 1
        q_full[1 + 2 * 4096 + active_rem[0]] = 0.1
        q_full[1 + 9 * 4096 + active_rem[0]] = 0.25
        q_full[1 + 19 * 4096 + active_rem[0]] = 0.15
        q_pair[1 + active_rem[0]] = 0.5
        q_full[1 + 4 * 4096 + active_rem[1]] = 0.1
        q_full[1 + 14 * 4096 + active_rem[1]] = 0.2
        q_pair[1 + active_rem[1]] = 0.3

        # Compute full log_pi on the non-zero support
        pct_lp_all = torch.log_softmax(base_pct[0, :2], dim=-1)  # (2, 20)
        log_pi_full = torch.zeros_like(q_full)
        log_pi_full[0] = pair_log_p[0]
        for m, rem in enumerate(active_rem):
            for k in range(20):
                log_pi_full[1 + k * 4096 + rem] = pair_log_p[1 + rem] + pct_lp_all[m, k]
        kl_full = torch.nn.functional.kl_div(log_pi_full, q_full, reduction="sum")

        kl_pair = torch.nn.functional.kl_div(pair_log_p, q_pair, reduction="sum")
        q_pct = torch.zeros(2, 20)
        q_pct[0, 2], q_pct[0, 9], q_pct[0, 19] = 0.1 / 0.5, 0.25 / 0.5, 0.15 / 0.5
        q_pct[1, 4], q_pct[1, 14] = 0.1 / 0.3, 0.2 / 0.3
        weights = torch.tensor([0.5, 0.3])
        kl_pct = (torch.nn.functional.kl_div(pct_lp_all, q_pct, reduction="none").sum(dim=-1) * weights).sum()
        torch.testing.assert_close(kl_pair + kl_pct, kl_full, atol=1e-5, rtol=1e-5)

    # 4. TorchScript export & weight dictionary check
    scripted = torch.jit.script(net)
    with tempfile.TemporaryDirectory(prefix="mz_galcon_pct5_") as td:
        pt_path = Path(td) / "net_pct5.pt"
        scripted.save(str(pt_path))
        loaded = torch.jit.load(str(pt_path), map_location="cpu")
        assert loaded.get_num_send_pcts() == 20
        assert loaded.get_pair_action_size() == 4097
        w = loaded.get_pct_head_weights()
        assert set(w.keys()) == {"src_w", "dst_w", "glob_w", "glob_b", "rel_embed", "out_w", "out_b"}
        with torch.no_grad():
            out_j = loaded(x0)
            pct_j = loaded.score_pct(out_j["pct_feat"], src0, dst0)
            torch.testing.assert_close(pct_j, base_pct, atol=1e-5, rtol=1e-5)


def test_variable_pct_e2e_console_cross_match_and_dataloader():
    """End-to-end C++ LibTorch console (P=20 vs P=1 zero-desync match) + sparse DataLoader sample_data_pct."""
    from minizero.network.py.create_network import create_network
    from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, token_to_action_id

    cfg_20 = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch_pct5.cfg"
    cfg_1 = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"

    with tempfile.TemporaryDirectory(prefix="mz_galcon_pct5_e2e_") as td:
        td_path = Path(td)
        # Export tiny 1-block models for fast CPU console test (both P=20 and P=1)
        net20 = create_network(
            game_name="galcon_6p_8x8",
            num_input_channels=78,
            input_channel_height=8,
            input_channel_width=8,
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_action_feature_channels=2,
            num_blocks=1,
            action_size=1 + 20 * 4096,
            num_value_hidden_channels=16,
            discrete_value_size=1,
            network_type_name="alphazero",
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
            block_type="resnet",
            num_send_pcts=20,
            pair_action_size=4097,
            pct_head_hidden_dim=32,
        )
        net1 = create_network(
            game_name="galcon_6p_8x8",
            num_input_channels=78,
            input_channel_height=8,
            input_channel_width=8,
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_action_feature_channels=2,
            num_blocks=1,
            action_size=4097,
            num_value_hidden_channels=16,
            discrete_value_size=1,
            network_type_name="alphazero",
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
            block_type="resnet",
            num_send_pcts=1,
            pair_action_size=4097,
        )
        pt20 = td_path / "m20.pt"
        pt1 = td_path / "m1.pt"
        torch.jit.script(net20.eval()).save(str(pt20))
        torch.jit.script(net1.eval()).save(str(pt1))

        # 1. Cross-percentage console match (P=20 vs P=1, both noredir simultaneous) for 8 ticks on fixed seed
        cfg_1_noredir = td_path / "cfg_p1_noredir.cfg"
        cfg_1_noredir.write_text(
            cfg_1.read_text(encoding="utf-8")
            .replace("env_galcon_num_send_pcts=20", "env_galcon_num_send_pcts=1")
            .replace("env_galcon_enable_fleet_redirection=true", "env_galcon_enable_fleet_redirection=false"),
            encoding="utf-8",
        )
        assert mz_py.load_config_file(str(cfg_20))
        env = mz_py.Environment()
        env.reset_seed(777)
        p20 = MiniZeroConsolePlayer(pt20, cfg_20, simulations=8, gpu_id=-1)
        p1 = MiniZeroConsolePlayer(pt1, cfg_1_noredir, simulations=8, gpu_id=-1)
        try:
            p20.reset_seed(777)
            p1.reset_seed(777)
            for _ in range(8):
                if env.is_terminal():
                    break
                tok1 = p20.reg_genmove_token(1)
                tok2 = p1.reg_genmove_token(2)
                p1_toks = [] if (not tok1 or tok1.upper() == "PASS" or tok1 == "0") else [tok1]
                p2_toks = [] if (not tok2 or tok2.upper() == "PASS" or tok2 == "0") else [tok2]
                p20.step_simultaneous(p1_toks, p2_toks)
                p1.step_simultaneous(p1_toks, p2_toks)
                assert env.step_simultaneous(p1_toks, p2_toks), f"Illegal cross-pct step p1={p1_toks} p2={p2_toks}"
        finally:
            p20.close()
            p1.close()

        # 2. Sparse DataLoader sample_data_pct test (write temp cfg with bs=4 since DataLoader reloads cfg)
        cfg_dl = td_path / "dl_pct5.cfg"
        cfg_text = cfg_20.read_text(encoding="utf-8")
        cfg_text = cfg_text.replace("learner_batch_size=256", "learner_batch_size=4").replace("learner_num_thread=8", "learner_num_thread=2")
        cfg_dl.write_text(cfg_text, encoding="utf-8")
        assert mz_py.load_config_file(str(cfg_dl))
        env = mz_py.Environment()
        env.reset_seed(123)
        legal_pairs = [p for p in env.legal_pair_actions() if p > 0]
        rem0 = legal_pairs[0] - 1
        a_10 = 1 + 1 * 4096 + rem0   # 10%
        a_75 = 1 + 14 * 4096 + rem0  # 75%
        sgf_path = td_path / "1.sgf"
        sgf_path.write_text(
            f"(;GM[galcon_6p_8x8]SD[123]SZ[8]RE[1]DLEN[0-0];B[{a_75}]P[0:0.25,{a_10}:0.25,{a_75}:0.50]V[0.5])\n",
            encoding="utf-8",
        )
        dl = mz_py.DataLoader(str(cfg_dl))
        dl.initialize()
        dl.load_data_from_file(str(sgf_path))

        bs = 4
        max_pairs = 16
        features = np.zeros(bs * 78 * 64, dtype=np.float32)
        action_features = np.empty(0, dtype=np.float32)
        policy = np.zeros(bs * 4097, dtype=np.float32)
        value = np.zeros(bs, dtype=np.float32)
        reward = np.empty(0, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        pct_idx = np.zeros(bs * max_pairs, dtype=np.int32)
        pct_w = np.zeros(bs * max_pairs, dtype=np.float32)
        pct_t = np.zeros(bs * max_pairs * 20, dtype=np.float32)

        dl.sample_data_pct(
            features, action_features, policy, value, reward, loss_scale, sampled_index,
            pct_idx, pct_w, pct_t, max_pairs,
        )
        pol_mat = policy.reshape(bs, 4097)
        w_mat = pct_w.reshape(bs, max_pairs)
        t_mat = pct_t.reshape(bs, max_pairs, 20)
        for b in range(bs):
            assert abs(float(pol_mat[b].sum()) - 1.0) < 1e-5
            assert abs(float(pol_mat[b, 0]) - 0.25) < 1e-5
            assert abs(float(w_mat[b, 0]) - 0.75) < 1e-5
            assert abs(float(w_mat[b, 1:].sum())) < 1e-6
            assert abs(float(t_mat[b, 0, 1]) - (1.0 / 3.0)) < 1e-5
            assert abs(float(t_mat[b, 0, 14]) - (2.0 / 3.0)) < 1e-5
            assert abs(float(t_mat[b, 0].sum()) - 1.0) < 1e-5


def test_entity_transformer_invariance_and_multi_size():
    """Verify translation invariance, planet/fleet permutation equivariance, and multi-size (4p..40p, 0..50/side fleets) support."""
    from minizero.network.py.create_network import create_network

    torch.manual_seed(42)
    net = create_network(
        game_name="galcon_entity_6p_p64_f50",
        num_input_channels=32,
        input_channel_height=164,
        input_channel_width=1,
        num_hidden_channels=64,
        hidden_channel_height=64,
        hidden_channel_width=1,
        num_blocks=2,
        action_size=85121,
        num_value_hidden_channels=64,
        discrete_value_size=1,
        network_type_name="alphazero",
        block_type="entity_transformer",
        policy_head_embed_dim=32,
        num_send_pcts=20,
        pair_action_size=7297,
        pct_head_hidden_dim=32,
        max_planets=64,
        max_fleets_per_side=50,
    ).eval()
    # Give non-zero random weights to zero-initialized output projections so equivariance is non-trivial
    with torch.no_grad():
        for p in net.parameters():
            if p.abs().max().item() == 0.0:
                p.normal_(0.0, 0.05)

    scripted = torch.jit.script(net)

    # Construct a realistic 8-planet, 4 friendly + 3 enemy fleet state
    np_ = 8
    fo, fe = 4, 3
    x = torch.zeros(1, 32, 164, 1)
    x[0, 0, :np_, 0] = 1.0
    x[0, 1:3, :np_, 0] = torch.randn(2, np_) * 0.5
    x[0, 3, :3, 0] = 1.0
    x[0, 4, 3:6, 0] = 1.0
    x[0, 5, 6:np_, 0] = 1.0
    x[0, 6:30, :np_, 0] = torch.rand(24, np_)
    x[0, 0, 64:64 + fo, 0] = 1.0
    x[0, 1:3, 64:64 + fo, 0] = torch.randn(2, fo) * 0.5
    x[0, 3, 64:64 + fo, 0] = 1.0
    x[0, 6:10, 64:64 + fo, 0] = torch.rand(4, fo)
    x[0, 10, 64:64 + fo, 0] = 1.0
    x[0, 13, 64:64 + fo, 0] = torch.tensor([3.0, 4.0, 6.0, 7.0])
    x[0, 0, 114:114 + fe, 0] = 1.0
    x[0, 1:3, 114:114 + fe, 0] = torch.randn(2, fe) * 0.5
    x[0, 4, 114:114 + fe, 0] = 1.0
    x[0, 6:10, 114:114 + fe, 0] = torch.rand(4, fe)
    x[0, 11, 114:114 + fe, 0] = 1.0
    x[0, 13, 114:114 + fe, 0] = torch.tensor([0.0, 1.0, 2.0])
    x[0, 30, :, :] = 1.0

    with torch.no_grad():
        out_base = scripted(x)

        # 1. Exact translation invariance (shift all x,y by arbitrary (+3.7, -2.1))
        x_shift = x.clone()
        x_shift[0, 1, :np_, 0] += 3.7
        x_shift[0, 2, :np_, 0] -= 2.1
        x_shift[0, 1, 64:64 + fo, 0] += 3.7
        x_shift[0, 2, 64:64 + fo, 0] -= 2.1
        x_shift[0, 1, 114:114 + fe, 0] += 3.7
        x_shift[0, 2, 114:114 + fe, 0] -= 2.1
        out_shift = scripted(x_shift)
        assert torch.allclose(out_base["value"], out_shift["value"], atol=1e-5)
        assert torch.allclose(out_base["policy_logit"], out_shift["policy_logit"], atol=1e-4)

        # 2. Exact planet + friendly-fleet permutation equivariance
        p_perm = torch.tensor([5, 2, 7, 0, 4, 1, 6, 3], dtype=torch.long)
        inv_p = torch.argsort(p_perm)
        f_perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        x_perm = x.clone()
        x_perm[0, :, :np_, 0] = x[0, :, p_perm, 0]
        x_perm[0, :, 64:64 + fo, 0] = x[0, :, 64 + f_perm, 0]
        # Remap fleet target_idx (ch 13) through inv_p
        x_perm[0, 13, 64:64 + fo, 0] = inv_p[x_perm[0, 13, 64:64 + fo, 0].long()].float()
        x_perm[0, 13, 114:114 + fe, 0] = inv_p[x_perm[0, 13, 114:114 + fe, 0].long()].float()

        out_perm = scripted(x_perm)
        assert torch.allclose(out_base["value"], out_perm["value"], atol=1e-5)
        assert torch.allclose(out_base["policy_logit"][0, 0], out_perm["policy_logit"][0, 0], atol=1e-4)
        send_base = out_base["policy_logit"][0, 1:1 + 4096].reshape(64, 64)[:np_, :np_]
        send_perm = out_perm["policy_logit"][0, 1:1 + 4096].reshape(64, 64)[:np_, :np_]
        assert torch.allclose(send_base[p_perm][:, p_perm], send_perm, atol=1e-4)
        red_base = out_base["policy_logit"][0, 1 + 4096:].reshape(50, 64)[:fo, :np_]
        red_perm = out_perm["policy_logit"][0, 1 + 4096:].reshape(50, 64)[:fo, :np_]
        assert torch.allclose(red_base[f_perm][:, p_perm], red_perm, atol=1e-4)

        # 3. P1 -> P2 turn sign flip negates value exactly
        x_p2 = x.clone()
        x_p2[:, 30, :, :] = 0.0
        x_p2[:, 31, :, :] = 1.0
        out_p2 = scripted(x_p2)
        assert torch.allclose(out_base["value"], -out_p2["value"], atol=1e-6)

        # 4. Multi-size forward checks: 4p+0f and 40p+50/side fleets
        for n_p, n_fo, n_fe in [(4, 0, 0), (16, 12, 10), (40, 50, 50)]:
            xs = torch.zeros(2, 32, 164, 1)
            xs[:, 0, :n_p, 0] = 1.0
            xs[:, 1:3, :n_p, 0] = torch.randn(2, 2, n_p)
            xs[:, 3, 0, 0] = 1.0
            xs[:, 4, 1, 0] = 1.0
            xs[:, 5, 2:n_p, 0] = 1.0
            if n_fo > 0:
                xs[:, 0, 64:64 + n_fo, 0] = 1.0
                xs[:, 3, 64:64 + n_fo, 0] = 1.0
                xs[:, 13, 64:64 + n_fo, 0] = 1.0
            if n_fe > 0:
                xs[:, 0, 114:114 + n_fe, 0] = 1.0
                xs[:, 4, 114:114 + n_fe, 0] = 1.0
                xs[:, 13, 114:114 + n_fe, 0] = 0.0
            xs[:, 30, :, :] = 1.0
            os_ = scripted(xs)
            assert os_["policy_logit"].shape == (2, 7297) and torch.isfinite(os_["policy_logit"]).all()
            assert torch.isfinite(os_["value"]).all()


def test_entity_mode_env_cross_mode_match_and_dataloader():
    """Verify entity-mode GalconEnv, redirect+pct5 actions, cross-mode console match vs grid CNN, and sparse DataLoader."""
    from minizero.network.py.create_network import create_network
    from tools.eval_galcon_bots import ArenaSimSpec, MiniZeroConsolePlayer, token_to_action_id

    cfg_ent = MINIZERO_ROOT / "cfg" / "galcon_entity_transformer_64d_redir_pct5.cfg"
    cfg_grid = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    assert cfg_ent.is_file() and cfg_grid.is_file()

    assert mz_py.load_config_file(str(cfg_ent))
    env = mz_py.Environment()
    assert env.is_entity_mode()
    assert list(env.input_shape()) == [32, 164, 1]
    assert env.pair_policy_size() == 1 + 64 * 64 + 50 * 64
    assert env.policy_size() == 1 + 20 * 64 * 64 + 50 * 64

    env.reset_seed(42)
    f0 = np.array(env.features(0), dtype=np.float32)
    assert f0.shape == (32, 164, 1)
    assert int(f0[0, :64, 0].sum()) == 6
    assert int(f0[0, 64:, 0].sum()) == 0

    # P1 sends 50% (layer 9) from planet 0 -> planet 2, then P2 passes, then P1 should have 1 friendly fleet & legal redirects!
    a_send = 1 + 9 * 4096 + 0 * 64 + 2
    assert env.is_legal_action(a_send)
    assert env.act(a_send)
    assert env.act(0)  # P2 PASS
    f2 = np.array(env.features(0), dtype=np.float32)
    assert int(f2[0, 64:114, 0].sum()) == 1  # 1 friendly fleet
    assert f2[13, 64, 0] == 2.0  # targeting planet 2
    a_redir_same = 1 + 20 * 4096 + 0 * 64 + 2
    a_redir_new = 1 + 20 * 4096 + 0 * 64 + 3
    assert not env.is_legal_action(a_redir_same)
    assert env.is_legal_action(a_redir_new)
    assert env.act(a_redir_new)

    with tempfile.TemporaryDirectory(prefix="mz_entity_test_") as td:
        td_path = Path(td)
        cfg_grid_redir = td_path / "grid_redir.cfg"
        cfg_grid_redir.write_text(
            cfg_grid.read_text(encoding="utf-8").replace(
                "env_galcon_enable_fleet_redirection=false",
                "env_galcon_enable_fleet_redirection=true",
            ),
            encoding="utf-8",
        )

        # Build tiny entity transformer and tiny grid CNN checkpoints
        net_ent = create_network(
            game_name="galcon_entity_6p_p64_f50",
            num_input_channels=32, input_channel_height=164, input_channel_width=1,
            num_hidden_channels=32, hidden_channel_height=64, hidden_channel_width=1,
            num_blocks=2, action_size=85121, num_value_hidden_channels=32, discrete_value_size=1,
            network_type_name="alphazero", block_type="entity_transformer",
            policy_head_embed_dim=32, num_send_pcts=20, pair_action_size=7297,
            pct_head_hidden_dim=32, max_planets=64, max_fleets_per_side=50,
        ).eval()
        net_grid = create_network(
            game_name="galcon_6p_8x8",
            num_input_channels=78, input_channel_height=8, input_channel_width=8,
            num_hidden_channels=16, hidden_channel_height=8, hidden_channel_width=8,
            num_blocks=1, action_size=1 + 21 * 4096, num_value_hidden_channels=16, discrete_value_size=1,
            network_type_name="alphazero", norm_type="LN", policy_head_type="factored_spatial",
            policy_head_embed_dim=16, block_type="global_pool", num_send_pcts=20,
            pair_action_size=1 + 2 * 4096, pct_head_hidden_dim=32,
        ).eval()
        pt_ent = td_path / "ent.pt"
        pt_grid = td_path / "grid.pt"
        torch.jit.script(net_ent).save(str(pt_ent))
        torch.jit.script(net_grid).save(str(pt_grid))

        # Cross-mode console match: Entity Transformer (P1) vs Grid CNN (P2) with redir + pct5
        assert mz_py.load_config_file(str(cfg_ent))
        env_m = mz_py.Environment()
        env_m.reset_seed(321)
        spec_ent = ArenaSimSpec.from_cfg(cfg_ent)
        p_ent = MiniZeroConsolePlayer(pt_ent, cfg_ent, simulations=8, gpu_id=-1)
        p_grid = MiniZeroConsolePlayer(pt_grid, cfg_grid_redir, simulations=8, gpu_id=-1)
        try:
            p_ent.reset_seed(321)
            p_grid.reset_seed(321)
            for _ in range(10):
                if env_m.is_terminal():
                    break
                tok1 = p_ent.reg_genmove_token(1)
                tok2 = p_grid.reg_genmove_token(2)
                p1_toks = [] if (not tok1 or tok1.upper() == "PASS" or tok1 == "0") else [tok1]
                p2_toks = [] if (not tok2 or tok2.upper() == "PASS" or tok2 == "0") else [tok2]
                p_ent.step_simultaneous(p1_toks, p2_toks)
                p_grid.step_simultaneous(p1_toks, p2_toks)
                assert env_m.step_simultaneous(p1_toks, p2_toks), (
                    f"Illegal simultaneous cross-mode step p1={p1_toks} p2={p2_toks}"
                )
        finally:
            p_ent.close()
            p_grid.close()

        # Sparse DataLoader test in entity mode (including both send + redirect policy mass)
        cfg_dl = td_path / "dl_ent.cfg"
        cfg_dl.write_text(
            cfg_ent.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=4")
            .replace("learner_num_thread=8", "learner_num_thread=2"),
            encoding="utf-8",
        )
        assert mz_py.load_config_file(str(cfg_dl))
        a_send10 = 1 + 1 * 4096 + 0 * 64 + 2
        a_send50 = 1 + 9 * 4096 + 0 * 64 + 2
        a_redir = 1 + 20 * 4096 + 0 * 64 + 3
        sgf_path = td_path / "1.sgf"
        sgf_path.write_text(
            f"(;GM[galcon_entity_6p_p64_f50]SD[42]SZ[8]RE[1]DLEN[0-2]"
            f";B[{a_send50}]P[0:0.20,{a_send10}:0.30,{a_send50}:0.50]V[0.4]"
            f";W[0]P[0:1.0]V[-0.4]"
            f";B[{a_redir}]P[0:0.40,{a_redir}:0.60]V[0.5])\n",
            encoding="utf-8",
        )
        dl = mz_py.DataLoader(str(cfg_dl))
        dl.initialize()
        dl.load_data_from_file(str(sgf_path))

        bs = 4
        max_pairs = 16
        features = np.zeros(bs * 32 * 164, dtype=np.float32)
        action_features = np.empty(0, dtype=np.float32)
        policy = np.zeros(bs * 7297, dtype=np.float32)
        value = np.zeros(bs, dtype=np.float32)
        reward = np.empty(0, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        pct_idx = np.zeros(bs * max_pairs, dtype=np.int32)
        pct_w = np.zeros(bs * max_pairs, dtype=np.float32)
        pct_t = np.zeros(bs * max_pairs * 20, dtype=np.float32)
        dl.sample_data_pct(
            features, action_features, policy, value, reward, loss_scale, sampled_index,
            pct_idx, pct_w, pct_t, max_pairs,
        )
        pol_mat = policy.reshape(bs, 7297)
        for b in range(bs):
            assert abs(float(pol_mat[b].sum()) - 1.0) < 1e-5
            assert np.isfinite(features.reshape(bs, 32, 164)[b]).all()


def test_galcon_single_owner_3s_rule_in_minizero_env():
    """Verify GalconEnv terminates after 3.0s (12 ticks) of <=1 planet owner in both grid & entity modes."""
    cfg_ent = MINIZERO_ROOT / "cfg" / "galcon_entity_transformer_64d_redir_pct5.cfg"
    cfg_grid_base = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_64ch.cfg"
    with tempfile.TemporaryDirectory(prefix="mz_galcon_3s_test_") as td:
        cfg_grid_redir = Path(td) / "grid_redir.cfg"
        cfg_grid_redir.write_text(
            cfg_grid_base.read_text(encoding="utf-8")
            .replace("env_galcon_enable_fleet_redirection=false", "env_galcon_enable_fleet_redirection=true"),
            encoding="utf-8",
        )
        for label, cfg_path in (("grid_redir", cfg_grid_redir), ("entity_redir", cfg_ent)):
            assert mz_py.load_config_file(str(cfg_path))
            env = mz_py.Environment()
            # P1 at (-60, 0) with 25 ships, P2 at (+60, 0) with 60 ships, neutral fortress at (0, +80) with 500 ships,
            # neutral fortress at (0, -80) with 500 ships.
            env.reset_with_planets(
                [0, 1, 2, 3],
                [1, 2, 0, 0],
                [25.0, 60.0, 500.0, 500.0],
                [-60.0, 60.0, 0.0, 0.0],
                [0.0, 0.0, 80.0, -80.0],
                [50.0, 50.0, 50.0, 50.0],
                [16.0, 16.0, 16.0, 16.0],
                seed=777,
            )
            # P1 sends 20 ships to P2's home (1); P2 evacuates all 60 ships toward neutral (2) simultaneously.
            assert env.step_simultaneous(["PS0->1@80"], ["PS1->2@100"])

            # Keep redirecting P2's 60-ship fleet between neutral (2) and neutral (3) so P2 kites indefinitely with 0 planets
            # (and MORE ships in space than P1!) after P1 captures planet 1.
            single_owner_ticks = 0
            steps = 1
            while not env.is_terminal() and steps < 60:
                fleets = env.get_fleets()
                p2_fleets = [f for f in fleets if int(f["owner"]) == 2]
                p2_toks = []
                if p2_fleets:
                    fl = p2_fleets[0]
                    new_tgt = 3 if int(fl["target_idx"]) != 3 else 2
                    p2_toks = [f"FR{int(fl['id'])}->{new_tgt}"]
                assert env.step_simultaneous([], p2_toks)
                steps += 1
                owners = {int(p["owner"]) for p in env.get_planets() if int(p["owner"]) > 0}
                if len(owners) <= 1:
                    single_owner_ticks += 1
                else:
                    single_owner_ticks = 0

            assert env.is_terminal(), f"{label}: expected termination under 3s rule (steps={steps})"
            assert single_owner_ticks == 12, f"{label}: expected exactly 12 ticks (3.0s), got {single_owner_ticks}"
            # P1 owns planets (prod=100) while P2 has 0 planets (prod=0, 60 ships kiting) -> P1 MUST win!
            assert float(env.eval_score(False)) == 1.0, f"{label}: expected P1 win, got {env.eval_score(False)}"
            assert len([f for f in env.get_fleets() if int(f["owner"]) == 2]) > 0, (
                f"{label}: expected P2 kiting fleet to still be alive when 3s rule triggered"
            )


def test_phase2_multisize_10buckets_dynamic_horizon_gamma_and_fleet_ranking():
    """Verify Phase 2 universal multi-size/multi-shape env, 10 ETA buckets (38ch),
    dynamic T_max from D_max, horizon-matched gamma in MCTS + DataLoader, 35+15 fleet ranking,
    and TorchScript export for both 4L x d=80 and 6L x d=128 Entity Transformers."""
    from minizero.network.py.create_network import create_network

    cfg_p2 = MINIZERO_ROOT / "cfg" / "galcon_entity_tf_phase2_4l80.cfg"
    assert mz_py.load_config_file(str(cfg_p2))
    assert mz_py.get_nn_num_input_channels() == 38  # 16 + 2*10 + 2 turn planes
    assert mz_py.get_nn_input_channel_height() == 164

    env = mz_py.Environment()
    seen_counts = set()
    seen_horizons = set()
    seen_gammas = set()
    for seed in range(1, 101):
        env.reset_seed(seed)
        planets = env.get_planets()
        np_ = len(planets)
        assert 6 <= np_ <= 48 and np_ % 2 == 0, f"seed {seed}: unexpected planet count {np_}"
        seen_counts.add(np_)

        # Verify exact 180-deg rotational symmetry and dynamic T_max / gamma from D_max
        d_max = 0.0
        for i in range(np_):
            for j in range(i):
                d = math.hypot(planets[i]["x"] - planets[j]["x"], planets[i]["y"] - planets[j]["y"])
                if d > d_max:
                    d_max = d
        expected_t = max(80, min(600, int(round(4.5 * (d_max / 10.0) + 2.0 * np_))))
        expected_g = 0.60 ** (1.0 / expected_t)
        assert env.episode_max_steps() == expected_t, f"seed {seed}: got {env.episode_max_steps()} vs {expected_t}"
        assert abs(env.reward_discount() - expected_g) < 1e-6, f"seed {seed}: gamma mismatch"
        seen_horizons.add(expected_t)
        seen_gammas.add(round(expected_g, 5))

        feat = np.array(env.features(0), dtype=np.float32)
        assert feat.shape == (38, 164, 1)
        assert np.isfinite(feat).all()

    assert min(seen_counts) <= 8 and max(seen_counts) >= 40, f"Expected broad 6..48p spread, got {sorted(seen_counts)}"
    assert len(seen_horizons) >= 20 and len(seen_gammas) >= 20

    # Verify DataLoader uses per-episode dynamic gamma matching env.reward_discount()
    with tempfile.TemporaryDirectory(prefix="mz_p2_test_") as td:
        td_path = Path(td)
        cfg_dl = td_path / "p2_dl.cfg"
        cfg_dl.write_text(
            cfg_p2.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=8")
            .replace("learner_num_thread=4", "learner_num_thread=1"),
            encoding="utf-8",
        )
        assert mz_py.load_config_file(str(cfg_dl))
        env.reset_seed(77)
        expected_g77 = env.reward_discount()
        T = 10
        moves = "".join(f";{'B' if i % 2 == 0 else 'W'}[0]P[0:1]V[0]" for i in range(T))
        sgf_path = td_path / "1.sgf"
        sgf_path.write_text(f"(;GM[galcon_entity_6to48p_p64_f50]SD[77]SZ[19]RE[1.0]DLEN[0-{T - 1}]{moves})\n", encoding="utf-8")
        dl = mz_py.DataLoader(str(cfg_dl))
        dl.initialize()
        dl.load_data_from_file(str(sgf_path))
        bs = 8
        features = np.zeros(bs * 38 * 164, dtype=np.float32)
        action_features = np.empty(0, dtype=np.float32)
        policy = np.zeros(bs * 7297, dtype=np.float32)
        value = np.zeros(bs, dtype=np.float32)
        reward = np.empty(0, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        pct_idx = np.zeros(bs * 16, dtype=np.int32)
        pct_w = np.zeros(bs * 16, dtype=np.float32)
        pct_t = np.zeros(bs * 16 * 20, dtype=np.float32)
        dl.sample_data_pct(
            features, action_features, policy, value, reward, loss_scale, sampled_index,
            pct_idx, pct_w, pct_t, 16,
        )
        for b in range(bs):
            pos = int(sampled_index[2 * b + 1])
            expected_v = expected_g77 ** ((T // 2) - (pos // 2))
            assert abs(float(value[b]) - expected_v) < 1e-4, f"pos={pos}: got {value[b]} vs {expected_v}"

        # Verify TorchScript export and forward pass for both 4L x d=80 and 6L x d=128 with 38ch inputs
        for blocks, d_model, val_h in ((4, 80, 64), (6, 128, 96)):
            net = create_network(
                "galcon_entity_6to48p_p64_f50", 38, 164, 1, d_model, 64, 1, 4, blocks,
                85121, val_h, 1, "alphazero",
                norm_type="LN", policy_head_type="factored_spatial", policy_head_embed_dim=64,
                block_type="entity_transformer", num_send_pcts=20, pair_action_size=7297,
                pct_head_hidden_dim=64, max_planets=64, max_fleets_per_side=50,
            ).eval()
            ts_net = torch.jit.script(net)
            x = torch.from_numpy(features.reshape(bs, 38, 164, 1))
            out = ts_net(x)
            assert out["policy_logit"].shape == (bs, 7297)
            assert out["value"].shape == (bs, 1)
            assert torch.isfinite(out["policy_logit"]).all() and torch.isfinite(out["value"]).all()

    # Verify 35-largest + 15-most-urgent fleet ranking when >50 friendly fleets are active
    assert mz_py.load_config_file(str(cfg_p2))
    env = mz_py.Environment()
    # 4 planets: P1 home at (-600, 0) with 2000 ships, close target at (-540, 0), far target at (+600, 0), P2 home at (+660, 0)
    env.reset_with_planets(
        [0, 1, 2, 3],
        [1, 2, 0, 0],
        [2000.0, 200.0, 5000.0, 5000.0],
        [-600.0, 660.0, -540.0, 600.0],
        [0.0, 0.0, 0.0, 0.0],
        [100.0, 100.0, 50.0, 50.0],
        [24.0, 24.0, 16.0, 16.0],
        seed=999,
    )
    # Launch 55 fleets from P1 home toward far planet 3 (large flight time ~14s) so all 55 stay alive simultaneously,
    # then launch 1 smaller but urgent fleet toward close planet 2 (ETA ~0.5s).
    # First 35 fleets are larger (e.g. 5% of ~2000..400), next 20 are medium-small to far planet 3, last one is urgent to close planet 2.
    for k in range(55):
        pct = 5 if k < 35 else 1
        assert env.act_str(1, f"PS0->3@{pct}")
        assert env.act(0)
    # Now launch an urgent fleet to close planet 2 (planet 0 has ~100 ships left -> 5% = 5 ships, ETA ~0.4s -> urgency ~3.6 > far 1-ship urgency ~0.07!)
    assert env.act_str(1, "PS0->2@5")
    all_fr = [f for f in env.get_fleets() if int(f["owner"]) == 1]
    assert len(all_fr) > 50, f"Expected >50 friendly fleets, got {len(all_fr)}"
    ranked_ids = env.sorted_friendly_fleet_ids(1)
    assert len(ranked_ids) == 50
    close_fleets = [int(f["id"]) for f in all_fr if int(f["target_idx"]) == 2]
    assert close_fleets and close_fleets[0] in ranked_ids, "Urgent close fleet must be retained in top-50 (35+15) ranking"


def test_entity_transformer_optimizations_parity_and_unified():
    """Verify exact numerical parity for lossless optimizations (#1 precomputed biases,
    #2 zero-sync exact & bucketed forward_with_counts) and correctness/TorchScript/O(2)
    properties of #3 unified attention."""
    from minizero.network.py.create_network import create_network

    torch.manual_seed(42)
    kwargs = dict(
        game_name="galcon_entity_6p_p64_f50",
        num_input_channels=32,
        input_channel_height=164,
        input_channel_width=1,
        num_hidden_channels=80,
        hidden_channel_height=64,
        hidden_channel_width=1,
        num_action_feature_channels=4,
        num_blocks=4,
        action_size=85121,
        num_value_hidden_channels=64,
        discrete_value_size=1,
        network_type_name="alphazero",
        norm_type="LN",
        policy_head_type="factored_spatial",
        policy_head_embed_dim=64,
        num_send_pcts=20,
        pair_action_size=7297,
        pct_head_hidden_dim=64,
        max_planets=64,
        max_fleets_per_side=50,
    )
    net_base = create_network(block_type="entity_transformer", **kwargs).eval()
    net_fast = create_network(block_type="entity_transformer_fast", **kwargs).eval()
    net_uni = create_network(block_type="entity_transformer_unified", **kwargs).eval()

    # Give non-zero random weights to zero-initialized projections so every path is exercised
    with torch.no_grad():
        for p in net_base.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.05)

        # Copy exact weights from net_base -> net_fast
        base_sd = net_base.state_dict()
        fast_sd = net_fast.state_dict()
        for k, v in base_sd.items():
            if k in fast_sd:
                fast_sd[k].copy_(v)
        num_blocks = 4
        num_heads = 4
        pp_w_chunks = []
        fp_w_chunks = []
        pf_w_chunks = []
        for idx in range(num_blocks):
            src = net_base.layers[idx]
            dst = net_fast.fast_trunk.layers[idx]
            for name in ("norm_p_f2p", "norm_f_f2p", "norm_p_self", "ffn_p", "norm_f_p2f", "norm_p_p2f", "ffn_f"):
                getattr(dst, name).load_state_dict(getattr(src, name).state_dict())
            for aname in ("attn_f2p", "attn_p2p", "attn_p2f"):
                sa = getattr(src, aname)
                da = getattr(dst, aname)
                for sub in ("qkv", "q_proj", "kv_proj", "out_proj"):
                    getattr(da, sub).load_state_dict(getattr(sa, sub).state_dict())
            pp_w_chunks.append(src.attn_p2p.edge_bias.weight.data)
            fp_w_chunks.append(src.attn_p2f.edge_bias.weight.data)
            pf_w_chunks.append(src.attn_f2p.edge_bias.weight.data)
            net_fast.fast_trunk.pp_dist_slope.data[0, idx] = src.attn_p2p.dist_slope.data[0]
            net_fast.fast_trunk.fp_dist_slope.data[0, idx] = src.attn_p2f.dist_slope.data[0]
            net_fast.fast_trunk.pf_dist_slope.data[0, idx] = src.attn_f2p.dist_slope.data[0]
        net_fast.fast_trunk.pp_bias_proj.weight.data.copy_(torch.cat(pp_w_chunks, dim=0))
        net_fast.fast_trunk.fp_bias_proj.weight.data.copy_(torch.cat(fp_w_chunks + pf_w_chunks, dim=0))

    # Build two realistic synthetic entity batches: (A) mixed fleets, (B) 0 fleets
    def make_batch(has_fleets: bool) -> torch.Tensor:
        bsz = 4
        x = torch.zeros(bsz, 32, 164, 1)
        x[:, -2, :, 0] = 1.0  # P1 turn
        for b in range(bsz):
            n_p = 6 if b % 2 == 0 else 4
            x[b, 0, :n_p, 0] = 1.0
            x[b, 1:3, :n_p, 0] = torch.randn(2, n_p) * 0.5
            x[b, 3, 0, 0] = 1.0  # own planet
            x[b, 4:30, :n_p, 0] = torch.rand(26, n_p) * 0.5
            if has_fleets:
                n_fo = 3 if b != 1 else 0
                n_fe = 5 if b != 2 else 0
                if n_fo > 0:
                    x[b, 0, 64:64 + n_fo, 0] = 1.0
                    x[b, 1:3, 64:64 + n_fo, 0] = torch.randn(2, n_fo) * 0.5
                    x[b, 3:20, 64:64 + n_fo, 0] = torch.rand(17, n_fo) * 0.5
                    x[b, 13, 64:64 + n_fo, 0] = 1.0
                if n_fe > 0:
                    x[b, 0, 114:114 + n_fe, 0] = 1.0
                    x[b, 1:3, 114:114 + n_fe, 0] = torch.randn(2, n_fe) * 0.5
                    x[b, 3:20, 114:114 + n_fe, 0] = torch.rand(17, n_fe) * 0.5
                    x[b, 13, 114:114 + n_fe, 0] = 0.0
        return x

    for has_fleets in (True, False):
        x = make_batch(has_fleets)
        with torch.no_grad():
            o_base = net_base(x)
            o_fast = net_fast(x)
            for key in ("policy_logit", "policy", "value", "pct_feat"):
                diff = (o_base[key] - o_fast[key]).abs().max().item()
                assert diff < 1e-5, f"fast vs base mismatch ({key}, has_fleets={has_fleets}): {diff}"

            # Exact & bucketed forward_with_counts parity (zero-sync #2)
            counts_exact = (6, 3, 5) if has_fleets else (6, 0, 0)
            counts_bucket = (8, 8, 16) if has_fleets else (8, 0, 0)
            o_fast_ex = net_fast.forward_with_counts(x, *counts_exact)
            o_fast_bk = net_fast.forward_with_counts(x, *counts_bucket)
            for key in ("policy_logit", "policy", "value", "pct_feat"):
                assert (o_fast[key] - o_fast_ex[key]).abs().max().item() < 1e-5
                assert (o_fast[key] - o_fast_bk[key]).abs().max().item() < 1e-5

            o_uni = net_uni(x)
            o_uni_ex = net_uni.forward_with_counts(x, *counts_exact)
            o_uni_bk = net_uni.forward_with_counts(x, *counts_bucket)
            for key in ("policy_logit", "policy", "value", "pct_feat"):
                assert torch.isfinite(o_uni[key]).all()
                assert (o_uni[key] - o_uni_ex[key]).abs().max().item() < 1e-5
                assert (o_uni[key] - o_uni_bk[key]).abs().max().item() < 1e-5

    # TorchScript export & forward_with_counts on all 3 variants
    x_mix = make_batch(True)
    for net in (net_base, net_fast, net_uni):
        ts = torch.jit.script(net)
        assert ts.get_entity_dims() == (64, 50)
        o_ts = ts.forward_with_counts(x_mix, 6, 8, 8)
        o_py = net.forward_with_counts(x_mix, 6, 8, 8)
        for key in ("policy_logit", "value", "pct_feat"):
            assert (o_ts[key] - o_py[key]).abs().max().item() < 1e-5

    # Verify finite gradients on unified trunk (including pct_head)
    net_uni.train()
    o_tr = net_uni.forward_with_counts(x_mix, 6, 8, 8)
    src_i = torch.zeros((4, 2), dtype=torch.long)
    dst_i = torch.ones((4, 2), dtype=torch.long)
    pct_l = net_uni.score_pct(o_tr["pct_feat"], src_i, dst_i)
    loss = o_tr["policy_logit"].mean() + o_tr["value"].mean() + pct_l.mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net_uni.parameters() if p.requires_grad)

    # Verify exact 20p bucket parity (p_act=20 vs p_act=26) and C++/Python bucket table sync
    net_fast.eval()
    net_uni.eval()
    torch.manual_seed(99)
    x20 = torch.zeros((4, 32, 164, 1), dtype=torch.float32)
    x20[:, -2, :, :] = 1.0
    x20[:, 0, :20, 0] = 1.0
    x20[:, 1:3, :20, 0] = torch.randn(4, 2, 20) * 0.5
    x20[:, 3, :6, 0] = 1.0
    x20[:, 8, :20, 0] = 0.2
    x20[:, 0, 64:74, 0] = 1.0
    x20[:, 1:3, 64:74, 0] = torch.randn(4, 2, 10) * 0.5
    x20[:, 0, 114:124, 0] = 1.0
    x20[:, 1:3, 114:124, 0] = torch.randn(4, 2, 10) * 0.5
    with torch.no_grad():
        for net in (net_fast, net_uni):
            o20 = net.forward_with_counts(x20, 20, 16, 16)
            o26 = net.forward_with_counts(x20, 26, 16, 16)
            for key in ("policy_logit", "policy", "value", "pct_feat"):
                assert (o20[key] - o26[key]).abs().max().item() < 1e-5

    import re as _re
    from minizero.learner.train import _bucket_entity_p
    hdr_src = (Path(__file__).resolve().parents[1] / "minizero" / "network" / "alphazero_network.h").read_text()
    m_fn = _re.search(r"bucketEntityP\(int p_act, int p_max\)\s*\{(.*?)\n    \}", hdr_src, _re.S)
    assert m_fn is not None
    cpp_thresh = [int(v) for v in _re.findall(r"if \(p_act <= (\d+)\)", m_fn.group(1))]
    assert 20 in cpp_thresh
    for p_val in range(1, 65):
        cpp_b = next((t for t in cpp_thresh if p_val <= t), 64)
        assert _bucket_entity_p(p_val, 64) == cpp_b, f"bucketEntityP mismatch at p_act={p_val}"


def test_katago_aux_heads_jit_and_dataloader():
    """Verify training-only 3s/7s/12s KataGo auxiliary heads (network, TorchScript, and DataLoader)."""
    from minizero.network.py.create_network import create_network
    import minizero.learner.train as train_mod

    # 1. Network parity, TorchScript export, and zero SP inference overhead
    common_kw = dict(
        game_name="galcon_entity_20p_p64_f50",
        num_input_channels=38,
        input_channel_height=164,
        input_channel_width=1,
        num_hidden_channels=32,
        hidden_channel_height=164,
        hidden_channel_width=1,
        num_action_feature_channels=4,
        num_blocks=2,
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
    )
    torch.manual_seed(11)
    net_no_aux = create_network(**common_kw, use_aux_heads=False).eval()
    torch.manual_seed(11)
    net_aux = create_network(**common_kw, use_aux_heads=True).eval()
    assert net_no_aux.aux_own_head is None and net_no_aux.aux_prod_head is None
    assert net_aux.aux_own_head is not None and net_aux.aux_prod_head is not None

    x = torch.zeros((4, 38, 164, 1), dtype=torch.float32)
    x[:, -2, :, :] = 1.0
    x[:, 0, :20, 0] = 1.0
    x[:, 1:3, :20, 0] = torch.randn(4, 2, 20) * 0.5
    x[:, 3, :5, 0] = 1.0
    x[:, 4, 5:10, 0] = 1.0
    x[:, 5, 10:20, 0] = 1.0
    x[:, 8, :20, 0] = 0.2

    with torch.no_grad():
        o_no = net_no_aux.forward_with_counts(x, 20, 0, 0)
        assert "aux_own_logit" not in o_no and "aux_prod_logit" not in o_no
        o_sp = net_aux(x)
        assert "aux_own_logit" not in o_sp and "aux_prod_logit" not in o_sp
        o_op = net_aux.forward_with_counts(x, 20, 0, 0)
        assert o_op["aux_own_logit"].shape == (4, 20, 3, 3)
        assert o_op["aux_prod_logit"].shape == (4, 3)

    # TorchScript exportability + exact SP/OP parity
    ts_aux = torch.jit.script(net_aux)
    with torch.no_grad():
        o_ts_sp = ts_aux(x)
        assert "aux_own_logit" not in o_ts_sp
        torch.testing.assert_close(o_ts_sp["value"], o_sp["value"], atol=1e-5, rtol=1e-5)
        o_ts_op = ts_aux.forward_with_counts(x, 20, 0, 0)
        torch.testing.assert_close(o_ts_op["aux_own_logit"], o_op["aux_own_logit"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(o_ts_op["aux_prod_logit"], o_op["aux_prod_logit"], atol=1e-5, rtol=1e-5)

    # 2. C++ DataLoader sample_data_pct_aux on a 20p simultaneous SGF (enabled by default!)
    cfg_src = MINIZERO_ROOT / "cfg" / "galcon_20p_etf_4l80_sim025.cfg"
    with tempfile.TemporaryDirectory(prefix="mz_galcon_aux_") as td:
        td_p = Path(td)
        # First confirm omitting learner_aux_* lines still inherits C++ defaults (0.20 / 0.05)
        cfg_default_only = td_p / "aux_default_only.cfg"
        stripped = "\n".join(
            ln for ln in cfg_src.read_text(encoding="utf-8").splitlines()
            if not ln.startswith("learner_aux_")
        )
        cfg_default_only.write_text(stripped + "\n", encoding="utf-8")
        assert mz_py.load_config_file(str(cfg_default_only))
        assert abs(mz_py.get_aux_ownership_loss_scale() - 0.20) < 1e-6
        assert abs(mz_py.get_aux_prod_share_loss_scale() - 0.05) < 1e-6

        cfg_aux = td_p / "aux_20p.cfg"
        cfg_txt = (
            cfg_src.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=4")
            .replace("learner_num_thread=8", "learner_num_thread=2")
        )
        cfg_aux.write_text(cfg_txt, encoding="utf-8")
        assert mz_py.load_config_file(str(cfg_aux))
        assert abs(mz_py.get_aux_ownership_loss_scale() - 0.20) < 1e-6
        assert abs(mz_py.get_aux_prod_share_loss_scale() - 0.05) < 1e-6

        # Build a valid 60-tick (120-ply) simultaneous 20p SGF using legal moves
        env = mz_py.Environment()
        env.reset_seed(12345)
        moves_sgf = []
        for ply in range(120):
            if env.is_terminal():
                break
            player_ch = "B" if env.turn() == 1 else "W"
            legal = env.legal_actions()
            act = legal[1] if (ply % 6 == 0 and len(legal) > 1) else 0
            assert env.act(act)
            moves_sgf.append(f";{player_ch}[{act}]C[P:{act}:1.0]")
        sgf_dir = td_p / "sgf"
        sgf_dir.mkdir()
        (sgf_dir / "1.sgf").write_text(
            f"(;FF[4]GM[1]SZ[8]SD[12345]RE[1.000000]{''.join(moves_sgf)})\n",
            encoding="utf-8",
        )

        old_py = getattr(train_mod, "py", None)
        train_mod.py = mz_py
        try:
            dl = train_mod.MinizeroDadaLoader(str(cfg_aux))
            assert dl.use_aux_heads
            dl.load_data(str(td_p), 1, 1)
            batches = list(dl.iter_batches(2, device=torch.device("cpu"), prefetch=True))
            dl.close()
        finally:
            if old_py is not None:
                train_mod.py = old_py

        assert len(batches) == 2
        for batch in batches:
            features, _, _, _, _, loss_scale, _, _, ecounts, aux_batch, ms_batch = batch
            assert ms_batch is None
            assert aux_batch is not None
            aux_own, aux_prod = aux_batch
            assert aux_own.shape == (4, 64, 3)
            assert aux_prod.shape == (4, 3)
            assert ((aux_own[:, :20, :] >= 0) & (aux_own[:, :20, :] <= 2)).all()
            assert (aux_own[:, 20:, :] == -1).all()
            assert ((aux_prod >= 0.0) & (aux_prod <= 1.0)).all()

        # Verify finite aux loss + gradients flowing into both aux heads and trunk
        net_aux.train()
        features, _, _, _, _, loss_scale, _, _, ecounts, aux_batch, _ = batches[0]
        p_act, f_own, f_ene = ecounts
        out_tr = net_aux.forward_with_counts(features, p_act, f_own, f_ene)
        aux_own, aux_prod = aux_batch
        own_t = aux_own[:, :p_act, :].to(torch.long)
        ce = torch.nn.functional.cross_entropy(
            out_tr["aux_own_logit"].reshape(-1, 3), own_t.reshape(-1), ignore_index=-1
        )
        bce = torch.nn.functional.binary_cross_entropy_with_logits(out_tr["aux_prod_logit"], aux_prod)
        loss = out_tr["value"].mean() + 0.20 * ce + 0.05 * bce
        loss.backward()
        assert torch.isfinite(loss)
        assert net_aux.aux_own_head.weight.grad is not None and torch.isfinite(net_aux.aux_own_head.weight.grad).all()
        assert net_aux.aux_prod_head.weight.grad is not None and torch.isfinite(net_aux.aux_prod_head.weight.grad).all()
        assert net_aux.planet_in[0].weight.grad is not None and torch.isfinite(net_aux.planet_in[0].weight.grad).all()


def test_paired_simultaneous_tick_sampling():
    """Verify learner_paired_simultaneous_ticks=true emits exact (P1, P2) tick pairs with 50/50 win/loss balance."""
    import minizero.learner.train as train_mod

    cfg_src = MINIZERO_ROOT / "cfg" / "galcon_20p_v6_pcr_deep.cfg"
    assert cfg_src.is_file()
    with tempfile.TemporaryDirectory(prefix="mz_galcon_paired_") as td:
        td_p = Path(td)
        cfg_unpaired = td_p / "unpaired_20p_v6.cfg"
        cfg_unpaired.write_text(
            cfg_src.read_text(encoding="utf-8")
            + "\nlearner_paired_simultaneous_ticks=false\n",
            encoding="utf-8",
        )
        cfg_paired = td_p / "paired_20p_v6.cfg"
        cfg_txt = (
            cfg_src.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=16")
            .replace("learner_num_thread=10", "learner_num_thread=2")
            + "\nlearner_paired_simultaneous_ticks=true\n"
        )
        cfg_paired.write_text(cfg_txt, encoding="utf-8")

        # Default config must be true
        assert mz_py.load_config_file(str(cfg_src))
        assert mz_py.get_learner_paired_simultaneous_ticks() is True

        # Explicit false must disable it
        assert mz_py.load_config_file(str(cfg_unpaired))
        assert mz_py.get_learner_paired_simultaneous_ticks() is False

        # Paired config must be true
        assert mz_py.load_config_file(str(cfg_paired))
        assert mz_py.get_learner_paired_simultaneous_ticks() is True

        # Generate two valid simultaneous multiselect 20p games (one P1 win, one P2 win)
        sgf_lines = []
        for g_idx, (seed, ret_val) in enumerate([(12345, 1.0), (54321, -1.0)]):
            env = mz_py.Environment()
            env.reset_seed(seed)
            moves_sgf = []
            for tick in range(40):
                if env.is_terminal():
                    break
                toks = []
                for pl_ch, pl_id in (("B", 1), ("W", 2)):
                    env.set_turn(pl_id)
                    legal_t = env.legal_pair_actions()
                    tok = "PASS"
                    if tick % 3 == 0 and len(legal_t) > 1:
                        tgt = legal_t[1] - 1
                        pm, fm = env.legal_multiselect_masks(tgt)
                        if pm != 0:
                            # pick lowest set planet bit
                            bit = pm & -pm
                            tok = f"MS{tgt}_50_{bit:x}_0"
                    toks.append(tok)
                    moves_sgf.append(f";{pl_ch}[{tok}]P[{tok}:1.0]")
                assert env.step_simultaneous([toks[0]], [toks[1]])
            sgf_lines.append(
                f"(;GM[galcon_entity_20p_p64_f50_ms]RE[{ret_val:.6f}]OBS[]SD[{seed}]SZ[22]{''.join(moves_sgf)})\n"
            )

        sgf_dir = td_p / "sgf"
        sgf_dir.mkdir()
        (sgf_dir / "1.sgf").write_text("".join(sgf_lines), encoding="utf-8")

        old_py = getattr(train_mod, "py", None)
        train_mod.py = mz_py
        try:
            dl = train_mod.MinizeroDadaLoader(str(cfg_paired))
            assert dl.use_multiselect
            assert dl.use_aux_heads
            dl.load_data(str(td_p), 1, 1)
            batches = list(dl.iter_batches(4, device=torch.device("cpu"), prefetch=True))
            dl.close()
        finally:
            if old_py is not None:
                train_mod.py = old_py

        assert len(batches) == 4
        for batch in batches:
            features, _, _, value, _, loss_scale, sampled_idx, _, _, aux_batch, ms_batch = batch
            assert ms_batch is not None
            assert aux_batch is not None
            aux_own, aux_prod = aux_batch
            sidx = sampled_idx.reshape(16, 2)
            v = value.reshape(16)
            # Check every adjacent pair (2k, 2k+1) is (env_id, 2t) and (env_id, 2t+1)
            for k in range(8):
                ia, ib = 2 * k, 2 * k + 1
                assert int(sidx[ia, 0]) == int(sidx[ib, 0])
                assert int(sidx[ia, 1]) % 2 == 0
                assert int(sidx[ib, 1]) == int(sidx[ia, 1]) + 1
                # Same P1-perspective value target => opposite own-perspective targets (+|z| vs -|z|)
                assert math.isclose(float(v[ia]), float(v[ib]), abs_tol=1e-6)
                # Aux ownership swaps 0 <-> 1, preserves 2 and -1
                oa = aux_own[ia]
                ob = aux_own[ib]
                swapped = torch.where(oa == 0, torch.ones_like(oa), torch.where(oa == 1, torch.zeros_like(oa), oa))
                assert torch.equal(swapped, ob)
                # Aux production share sums to 1.0 across B and W
                np.testing.assert_allclose(
                    (aux_prod[ia] + aux_prod[ib]).numpy(), np.ones(3, dtype=np.float32), atol=1e-5
                )
            # Own-perspective targets across the entire batch sum to exactly 0.0 (exact 50/50 wins/losses)
            turn_signs = torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(16)])
            own_v = v * turn_signs
            assert abs(float(own_v.sum())) < 1e-5


def test_adamw_param_groups_exclude_norms_biases_and_dist_slopes():
    """Verify AdamW weight decay applies only to 2D+ weight matrices (not LayerNorm, biases, or dist_slope)
    and seamlessly migrates legacy 1-group .pkl optimizer snapshots without losing Adam moments."""
    from minizero.learner.train import _build_optimizer_param_groups, _load_optimizer_state_compat
    from minizero.network.py.create_network import create_network

    torch.manual_seed(0)
    net = create_network(
        "galcon",
        20, 1, 1, 64, 1, 1, 0,
        2, 1, 64, 1, "alphazero",
        norm_type="LN",
        block_type="entity_transformer_fast",
        num_send_pcts=20,
        max_planets=64,
        max_fleets_per_side=50,
        use_aux_heads=True,
        enable_multiselect=True,
        multiselect_hidden_dim=64,
    )

    groups = _build_optimizer_param_groups(net, weight_decay=0.01)
    assert len(groups) == 2
    assert math.isclose(groups[0]["weight_decay"], 0.01)
    assert math.isclose(groups[1]["weight_decay"], 0.0)

    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    all_trainable = [p for p in net.parameters() if p.requires_grad]
    assert len(decay_ids & no_decay_ids) == 0
    assert len(decay_ids | no_decay_ids) == len(all_trainable)

    named = dict(net.named_parameters())
    # Must be in no_decay: LayerNorm weights, biases, 1D params, and 5D dist_slope params
    for k in (
        "fast_trunk.pp_dist_slope",
        "fast_trunk.pf_dist_slope",
        "fast_trunk.fp_dist_slope",
        "fast_trunk.layers.0.norm_p_self.weight",
        "fast_trunk.layers.0.norm_p_self.bias",
        "final_norm_p.weight",
        "val_norm.weight",
        "val_fc1.bias",
        "ms_sel_head.fleet_bias",
    ):
        assert k in named, f"Missing expected parameter {k}"
        assert id(named[k]) in no_decay_ids, f"{k} should be excluded from weight decay"

    # Must be in decay: 2D weight matrices
    for k in (
        "val_fc1.weight",
        "val_fc2.weight",
        "fast_trunk.layers.0.ffn_p.fc1.weight",
        "ms_pct_head.out_fc.weight",
    ):
        assert k in named, f"Missing expected parameter {k}"
        assert id(named[k]) in decay_ids, f"{k} should receive weight decay"

    # Zero-gradient AdamW step decays 2D matrices only, leaving norms/biases/dist_slope exact
    opt = torch.optim.AdamW(groups, lr=1e-2)
    before_slope = named["fast_trunk.pp_dist_slope"].detach().clone()
    before_ln = named["final_norm_p.weight"].detach().clone()
    before_val = named["val_fc1.weight"].detach().clone()
    for p in all_trainable:
        p.grad = torch.zeros_like(p)
    opt.step()
    assert torch.equal(named["fast_trunk.pp_dist_slope"], before_slope)
    assert torch.equal(named["final_norm_p.weight"], before_ln)
    assert float(named["val_fc1.weight"].detach().norm()) < float(before_val.norm())

    # Legacy 1-group AdamW snapshot migrates cleanly into 2-group AdamW preserving Adam moments
    legacy_opt = torch.optim.AdamW(all_trainable, lr=3e-4, weight_decay=1e-4)
    for i, p in enumerate(all_trainable):
        p.grad = torch.full_like(p, 0.01 * ((i % 5) + 1))
    legacy_opt.step()
    legacy_state = legacy_opt.state_dict()
    assert len(legacy_state["param_groups"]) == 1

    new_groups = _build_optimizer_param_groups(net, weight_decay=0.01)
    new_opt = torch.optim.AdamW(new_groups, lr=3e-4)
    migrated = _load_optimizer_state_compat(new_opt, net, legacy_state)
    assert migrated is True
    assert len(new_opt.param_groups) == 2
    assert math.isclose(new_opt.param_groups[0]["weight_decay"], 0.01)
    assert math.isclose(new_opt.param_groups[1]["weight_decay"], 0.0)
    # Every parameter kept its exact exp_avg / exp_avg_sq from legacy_opt
    for p in all_trainable:
        assert torch.equal(new_opt.state[p]["exp_avg"], legacy_opt.state[p]["exp_avg"])
        assert torch.equal(new_opt.state[p]["exp_avg_sq"], legacy_opt.state[p]["exp_avg_sq"])


def test_expanding_replay_buffer_window():
    """Verify expanding replay window formula W(t) = clamp(round(offset + rate * t), W_min, W_max)
    and mainlined 4L (40->600 @ 0.20x) / 6L (80->600 @ 0.25x) defaults."""
    # Explicitly disabled (zero_replay_buffer_max=0) -> constant zero_replay_buffer
    assert mz_py.load_config_string(
        "zero_replay_buffer=60:zero_replay_buffer_max=0:zero_replay_buffer_growth_rate=0.20:zero_replay_buffer_offset=20.0"
    )
    for t in (1, 40, 200, 600, 1500):
        assert mz_py.get_effective_replay_buffer(t) == 60

    # Canonical 4L config: W(t) = clamp(round(20 + 0.20 * t), 40, 600)
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"))
    assert mz_py.get_zero_replay_buffer() == 40
    assert mz_py.get_zero_replay_buffer_max() == 600
    assert abs(mz_py.get_zero_replay_buffer_growth_rate() - 0.20) < 1e-6
    assert abs(mz_py.get_zero_replay_buffer_offset() - 20.0) < 1e-6
    expected_4l = {
        1: 40,
        40: 40,
        100: 40,
        105: 41,
        500: 120,
        1000: 220,
        1500: 320,
        2000: 420,
        2900: 600,
        4000: 600,
    }
    for t, w in expected_4l.items():
        assert mz_py.get_effective_replay_buffer(t) == w, f"4L iter={t}: expected {w}, got {mz_py.get_effective_replay_buffer(t)}"
    # Monotonic non-decreasing and start_iter = max(1, t - W(t) + 1) never moves backward
    prev_start = 1
    for t in range(1, 3500):
        w = mz_py.get_effective_replay_buffer(t)
        assert 40 <= w <= 600
        start = max(1, t - w + 1)
        assert start >= prev_start
        prev_start = start

    # Canonical 6L config: W(t) = clamp(round(40 + 0.25 * t), 80, 600)
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_20p_standard_6l.cfg"))
    assert mz_py.get_zero_replay_buffer() == 80
    assert mz_py.get_zero_replay_buffer_max() == 600
    assert abs(mz_py.get_zero_replay_buffer_growth_rate() - 0.25) < 1e-6
    assert abs(mz_py.get_zero_replay_buffer_offset() - 40.0) < 1e-6
    expected_6l = {
        1: 80,
        160: 80,
        164: 81,
        500: 165,
        1000: 290,
        1500: 415,
        2000: 540,
        2240: 600,
        4000: 600,
    }
    for t, w in expected_6l.items():
        assert mz_py.get_effective_replay_buffer(t) == w, f"6L iter={t}: expected {w}, got {mz_py.get_effective_replay_buffer(t)}"
    prev_start = 1
    for t in range(1, 3500):
        w = mz_py.get_effective_replay_buffer(t)
        assert 80 <= w <= 600
        start = max(1, t - w + 1)
        assert start >= prev_start
        prev_start = start


def test_galcon_timeout_margin_reward():
    """Verify env_galcon_timeout_margin_base scales timeout return by prod share while paying +-1.0 on 0-planet floating/conquest."""
    cfg_ent = MINIZERO_ROOT / "cfg" / "galcon_entity_transformer_64d_redir_pct5.cfg"
    base_txt = cfg_ent.read_text(encoding="utf-8")

    def make_cfg(td_path: Path, name: str, max_steps: int, margin_base: float) -> Path:
        lines = []
        for line in base_txt.splitlines():
            if line.startswith("env_galcon_max_episode_steps="):
                lines.append(f"env_galcon_max_episode_steps={max_steps}")
            elif line.startswith("env_galcon_timeout_margin_base="):
                continue
            else:
                lines.append(line)
        lines.append(f"env_galcon_timeout_margin_base={margin_base}")
        p = td_path / name
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return p

    with tempfile.TemporaryDirectory(prefix="mz_timeout_margin_") as td:
        td_p = Path(td)

        # 1. Legacy default (-1.0): narrow 52 vs 48 prod lead still pays exact +1.0 on timeout
        assert mz_py.load_config_file(str(make_cfg(td_p, "legacy.cfg", max_steps=2, margin_base=-1.0)))
        env = mz_py.Environment()
        env.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [52.0, 48.0], [16.0, 16.0], seed=1)
        assert env.step_simultaneous([], [])
        assert env.step_simultaneous([], [])
        assert env.is_terminal()
        assert abs(float(env.eval_score(False)) - 1.0) < 1e-6

        # 2. Margin-scaled (base=0.15): narrow lead, mirror lead, solid lead, prod tie, exact tie
        assert mz_py.load_config_file(str(make_cfg(td_p, "margin.cfg", max_steps=2, margin_base=0.15)))
        env = mz_py.Environment()
        cases = [
            # (p1_prod, p2_prod, p1_ships, p2_ships, expected_score)
            (52.0, 48.0, 50.0, 50.0, 0.15 + 0.85 * (4.0 / 100.0)),      # +0.184
            (48.0, 52.0, 50.0, 50.0, -(0.15 + 0.85 * (4.0 / 100.0))),   # -0.184 (exact zero-sum mirror)
            (70.0, 30.0, 50.0, 50.0, 0.15 + 0.85 * (40.0 / 100.0)),     # +0.49
            (50.0, 50.0, 80.0, 50.0, 0.15),                              # prod tie broken by ships -> +base
            (50.0, 50.0, 50.0, 50.0, 0.0),                               # exact tie -> 0.0
        ]
        for p1p, p2p, p1s, p2s, exp_score in cases:
            env.reset_with_planets([0, 1], [1, 2], [p1s, p2s], [-60.0, 60.0], [0.0, 0.0], [p1p, p2p], [16.0, 16.0], seed=2)
            assert env.step_simultaneous([], [])
            assert env.step_simultaneous([], [])
            assert env.is_terminal()
            got = float(env.eval_score(False))
            assert abs(got - exp_score) < 1e-5, f"case {(p1p, p2p, p1s, p2s)}: got {got}, expected {exp_score}"
            # Resign always remains +-1.0
            assert abs(abs(float(env.eval_score(True))) - 1.0) < 1e-6

        # 3. Floating blob (0 planets for P2) hitting timeout BEFORE 3.0s rule triggers -> exact +1.0 (zero discount!)
        assert mz_py.load_config_file(str(make_cfg(td_p, "float_timeout.cfg", max_steps=8, margin_base=0.15)))
        env = mz_py.Environment()
        env.reset_with_planets(
            [0, 1, 2], [1, 2, 0], [30.0, 60.0, 500.0],
            [-60.0, 60.0, 0.0], [0.0, 0.0, 80.0], [50.0, 50.0, 50.0], [16.0, 16.0, 16.0], seed=3,
        )
        # P1 takes P2's planet; P2 evacuates all 60 ships into space toward neutral (2)
        assert env.step_simultaneous(["PS0->1@80"], ["PS1->2@100"])
        for _ in range(7):
            if env.is_terminal():
                break
            assert env.step_simultaneous([], [])
        assert env.is_terminal()
        # P2 still has floating ships in space, 0 planets -> timeout score MUST be exact +1.0
        assert len([f for f in env.get_fleets() if int(f["owner"]) == 2]) > 0
        assert abs(float(env.eval_score(False)) - 1.0) < 1e-6

        # 4. SGF RE[] + DataLoader round-trip preserves fractional margin score with discount
        cfg_dl_p = make_cfg(td_p, "margin_dl.cfg", max_steps=10, margin_base=0.15)
        cfg_dl_p.write_text(
            cfg_dl_p.read_text(encoding="utf-8")
            .replace("learner_batch_size=256", "learner_batch_size=4")
            .replace("learner_num_thread=4", "learner_num_thread=1"),
            encoding="utf-8",
        )
        assert mz_py.load_config_file(str(cfg_dl_p))
        gamma = float(mz_py.Environment().reward_discount())
        T = 6
        moves = "".join(f";{'B' if i % 2 == 0 else 'W'}[0]P[0:1]V[0]" for i in range(T))
        sgf_path = td_p / "1.sgf"
        sgf_path.write_text(f"(;GM[galcon_entity_20p_p64_f50]SD[42]SZ[19]RE[0.49]DLEN[0-{T - 1}]{moves})\n", encoding="utf-8")
        dl = mz_py.DataLoader(str(cfg_dl_p))
        dl.initialize()
        dl.load_data_from_file(str(sgf_path))
        bs = 4
        c_in = mz_py.get_nn_num_input_channels()
        h_in = mz_py.get_nn_input_channel_height()
        w_in = mz_py.get_nn_input_channel_width()
        p_size = mz_py.get_nn_pair_action_size()
        features = np.zeros(bs * c_in * h_in * w_in, dtype=np.float32)
        action_features = np.empty(0, dtype=np.float32)
        policy = np.zeros(bs * p_size, dtype=np.float32)
        value = np.zeros(bs, dtype=np.float32)
        reward = np.empty(0, dtype=np.float32)
        loss_scale = np.zeros(bs, dtype=np.float32)
        sampled_index = np.zeros(bs * 2, dtype=np.int32)
        pct_idx = np.zeros(bs * 16, dtype=np.int32)
        pct_w = np.zeros(bs * 16, dtype=np.float32)
        pct_t = np.zeros(bs * 16 * 20, dtype=np.float32)
        dl.sample_data_pct(
            features, action_features, policy, value, reward, loss_scale, sampled_index,
            pct_idx, pct_w, pct_t, 16,
        )
        for b in range(bs):
            pos = int(sampled_index[2 * b + 1])
            expected_v = 0.49 * (gamma ** ((T // 2) - (pos // 2)))
            assert abs(float(value[b]) - expected_v) < 1e-4, f"pos={pos}: got {value[b]} vs {expected_v}"


def test_galcon_mcts_ignore_timeout():
    """Verify actor_mcts_ignore_timeout hides max-step timeout inside MCTS rollouts while outer game still truncates."""
    cfg_ent = MINIZERO_ROOT / "cfg" / "galcon_entity_transformer_64d_redir_pct5.cfg"
    base_txt = cfg_ent.read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="mz_ignore_timeout_") as td:
        td_p = Path(td)
        cfg_lines = [
            "env_galcon_max_episode_steps=3" if line.startswith("env_galcon_max_episode_steps=") else line
            for line in base_txt.splitlines()
        ]
        cfg_p = td_p / "ignore_to.cfg"
        cfg_p.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")
        assert mz_py.load_config_file(str(cfg_p))

        # 1. Direct GalconEnv: ignore_timeout=True steps past max_steps=3 without terminating
        env = mz_py.Environment()
        assert not env.get_ignore_timeout()
        env.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [70.0, 30.0], [16.0, 16.0], seed=1)
        env.set_ignore_timeout(True)
        assert env.get_ignore_timeout()
        for _ in range(6):
            assert env.step_simultaneous([], [])
            assert not env.is_terminal()

        # 2. Direct GalconEnv: real conquest/elimination STILL terminates even when ignore_timeout=True
        env.reset_with_planets([0, 1], [1, 2], [100.0, 1.0], [-15.0, 15.0], [0.0, 0.0], [50.0, 50.0], [10.0, 10.0], seed=2)
        env.set_ignore_timeout(True)
        assert env.step_simultaneous(["PS0->1@100"], [])
        for _ in range(10):
            if env.is_terminal():
                break
            assert env.step_simultaneous([], [])
        assert env.is_terminal()
        assert abs(float(env.eval_score(False)) - 1.0) < 1e-6

        # 3. Direct GalconEnv: reset() clears ignore_timeout back to False so outer game truncates at max_steps
        env.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [70.0, 30.0], [16.0, 16.0], seed=3)
        assert not env.get_ignore_timeout()
        for _ in range(3):
            assert env.step_simultaneous([], [])
        assert env.is_terminal()

        # 4. End-to-end C++ console MCTS test (CPU-only):
        #    Wrap a tiny AlphaZeroNetwork so it predicts constant -0.90 (P1 POV) on every
        #    non-terminal state regardless of turn, then run 24-sim MCTS at tick 1 of a 2-tick
        #    symmetric game (where PASS/PASS timeout at tick 2 pays 0.0 tie).
        #    - actor_mcts_ignore_timeout=false: MCTS hits tick-2 terminal (0.0) -> root value pulled near 0.0
        #    - actor_mcts_ignore_timeout=true:  MCTS ignores tick-2 timeout -> every leaf is -0.90 -> root value ~= -0.90
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        base_net = AlphaZeroNetwork(
            game_name="galcon_6p_8x8",
            num_input_channels=58,
            input_channel_height=8,
            input_channel_width=8,
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_blocks=2,
            action_size=4097,
            num_value_hidden_channels=32,
            discrete_value_size=1,
            norm_type="LN",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
        ).eval()

        class _ConstP1ValueNet(torch.nn.Module):
            def __init__(self, inner: AlphaZeroNetwork):
                super().__init__()
                self.inner = inner

            @torch.jit.export
            def get_type_name(self) -> str:
                return self.inner.get_type_name()

            @torch.jit.export
            def get_game_name(self) -> str:
                return self.inner.get_game_name()

            @torch.jit.export
            def get_num_input_channels(self) -> int:
                return self.inner.get_num_input_channels()

            @torch.jit.export
            def get_input_channel_height(self) -> int:
                return self.inner.get_input_channel_height()

            @torch.jit.export
            def get_input_channel_width(self) -> int:
                return self.inner.get_input_channel_width()

            @torch.jit.export
            def get_num_hidden_channels(self) -> int:
                return self.inner.get_num_hidden_channels()

            @torch.jit.export
            def get_hidden_channel_height(self) -> int:
                return self.inner.get_hidden_channel_height()

            @torch.jit.export
            def get_hidden_channel_width(self) -> int:
                return self.inner.get_hidden_channel_width()

            @torch.jit.export
            def get_num_blocks(self) -> int:
                return self.inner.get_num_blocks()

            @torch.jit.export
            def get_action_size(self) -> int:
                return self.inner.get_action_size()

            @torch.jit.export
            def get_num_value_hidden_channels(self) -> int:
                return self.inner.get_num_value_hidden_channels()

            @torch.jit.export
            def get_discrete_value_size(self) -> int:
                return self.inner.get_discrete_value_size()

            @torch.jit.export
            def get_num_send_pcts(self) -> int:
                return self.inner.get_num_send_pcts()

            @torch.jit.export
            def get_pair_action_size(self) -> int:
                return self.inner.get_pair_action_size()

            def forward(self, state: torch.Tensor) -> dict[str, torch.Tensor]:
                out = self.inner(state)
                # Force PASS logit highest so MCTS samples PASS/PASS -> exact 0.0 timeout tie at tick 2
                pl = torch.full_like(out["policy_logit"], -10.0)
                pl[:, 0] = 10.0
                return {
                    "policy_logit": pl,
                    "policy": torch.softmax(pl, dim=1),
                    "value": torch.full_like(out["value"], -0.9),
                }

        pt_neg = td_p / "neg_val.pt"
        torch.jit.script(_ConstP1ValueNet(base_net).eval()).save(str(pt_neg))

        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"

        def run_console_last_value(ignore_timeout: bool) -> float:
            conf_str = (
                f"nn_file_name={pt_neg}:"
                "nn_num_blocks=2:nn_num_hidden_channels=16:nn_num_value_hidden_channels=32:"
                "env_galcon_max_episode_steps=2:"
                "actor_num_simulation=24:actor_gumbel_sample_size=2:actor_sampled_action_size=2:"
                "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
                "actor_resign_threshold=-1.0:program_quiet=true:"
                f"actor_mcts_ignore_timeout={'true' if ignore_timeout else 'false'}"
            )
            res = subprocess.run(
                [
                    str(exe),
                    "-mode",
                    "console",
                    "-conf_file",
                    str(MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg"),
                    "-conf_str",
                    conf_str,
                ],
                input="set_seed 42\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nquit\n",
                text=True,
                capture_output=True,
                env=env_vars,
                check=True,
                timeout=30,
            )
            eq_lines = [ln.lstrip("= ").strip() for ln in res.stdout.splitlines() if ln.startswith("= ")]
            assert len(eq_lines) >= 4, f"Unexpected console output:\n{res.stdout}\n{res.stderr}"
            return float(eq_lines[-1].split()[0])

        val_with_timeout = run_console_last_value(ignore_timeout=False)
        val_ignore_timeout = run_console_last_value(ignore_timeout=True)
        assert val_with_timeout > -0.30, f"Expected MCTS to see tick-2 timeout (0.0), got {val_with_timeout}"
        assert abs(val_ignore_timeout - (-0.9)) < 0.05, (
            f"Expected MCTS to ignore tick-2 timeout (-0.90), got {val_ignore_timeout}"
        )


def test_galcon_timeout_is_draw():
    """Verify env_galcon_timeout_is_draw=true turns timeout into 0.0 draw while preserving +-1.0 conquest & 3s elimination."""
    with tempfile.TemporaryDirectory(prefix="mz_galcon_timeout_draw_") as td:
        base_cfg = (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()

        def make_env(timeout_is_draw: bool, max_steps: int = 4, margin_base: float = -1.0):
            cfg_p = Path(td) / f"draw_{int(timeout_is_draw)}_{max_steps}_{margin_base}.cfg"
            cfg_p.write_text(
                base_cfg
                + f"\nenv_galcon_max_episode_steps={max_steps}\n"
                + f"env_galcon_timeout_is_draw={'true' if timeout_is_draw else 'false'}\n"
                + f"env_galcon_timeout_margin_base={margin_base}\n"
            )
            assert mz_py.load_config_file(str(cfg_p))
            return mz_py.Environment()

        # 1. Default (false): 70 vs 30 prod timeout still yields legacy +1.0
        env_legacy = make_env(timeout_is_draw=False, max_steps=4)
        env_legacy.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [70.0, 30.0], [16.0, 16.0], seed=1)
        for _ in range(4):
            assert env_legacy.step_simultaneous([], [])
        assert env_legacy.is_terminal()
        assert abs(float(env_legacy.eval_score(False)) - 1.0) < 1e-6

        # 2. timeout_is_draw=true: 70 vs 30 prod timeout yields exact 0.0 draw (even if margin_base >= 0)
        env_draw = make_env(timeout_is_draw=True, max_steps=4, margin_base=0.15)
        env_draw.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [70.0, 30.0], [16.0, 16.0], seed=2)
        for _ in range(4):
            assert env_draw.step_simultaneous([], [])
        assert env_draw.is_terminal()
        assert abs(float(env_draw.eval_score(False)) - 0.0) < 1e-6

        # 3. timeout_is_draw=true: real conquest still pays +1.0
        env_draw.reset_with_planets([0, 1], [1, 2], [100.0, 1.0], [-15.0, 15.0], [0.0, 0.0], [50.0, 50.0], [10.0, 10.0], seed=3)
        assert env_draw.step_simultaneous(["PS0->1@100"], [])
        for _ in range(10):
            if env_draw.is_terminal():
                break
            assert env_draw.step_simultaneous([], [])
        assert env_draw.is_terminal()
        assert abs(float(env_draw.eval_score(False)) - 1.0) < 1e-6

        # 4. timeout_is_draw=true: 3.0s single-owner elimination still pays +1.0 (not 0.0 draw)
        env_3s = make_env(timeout_is_draw=True, max_steps=30)
        env_3s.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-80.0, 80.0], [0.0, 0.0], [50.0, 50.0], [16.0, 16.0], seed=4)
        # P2 empties its planet into a fleet heading toward P1, then P1 captures P2's planet?
        # Simpler: start P2 with 0 planets and 1 ship in flight? Use reset_with_planets where P1 captures P2's only planet while P2 launches a slow fleet away.
        env_3s.reset_with_planets(
            [0, 1, 2],
            [1, 2, 0],
            [100.0, 20.0, 200.0],
            [-15.0, 15.0, 140.0],
            [0.0, 0.0, 0.0],
            [50.0, 50.0, 10.0],
            [10.0, 10.0, 10.0],
            seed=4,
        )
        # P1 attacks P2's planet (1) while P2 floats ships toward far neutral (2) -> P2 has 0 planets for 3.0s -> P1 wins +1.0
        assert env_3s.step_simultaneous(["PS0->1@100"], ["PS1->2@95"])
        for _ in range(25):
            if env_3s.is_terminal():
                break
            assert env_3s.step_simultaneous([], [])
        assert env_3s.is_terminal()
        assert abs(float(env_3s.eval_score(False)) - 1.0) < 1e-6

        # 5. timeout_is_draw=true + ignore_timeout=true still suppresses timeout during MCTS
        env_draw.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [70.0, 30.0], [16.0, 16.0], seed=5)
        env_draw.set_ignore_timeout(True)
        for _ in range(6):
            assert env_draw.step_simultaneous([], [])
            assert not env_draw.is_terminal()


def test_wdl_value_head_and_margin_utility():
    """Verify 3-class WDL value head + KataGo 5% margin utility: TorchScript, P1/P2 sign flip, WDL CE loss, and C++ console."""
    import torch
    from minizero.network.py.create_network import create_network
    import minizero.learner.train as train_mod

    torch.manual_seed(7)
    base_cfg = (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()

    with tempfile.TemporaryDirectory(prefix="mz_galcon_wdl_test_") as td:
        td_p = Path(td)
        cfg_p = td_p / "wdl.cfg"
        cfg_p.write_text(
            base_cfg
            + "\nenv_galcon_max_episode_steps=20\n"
            + "env_galcon_timeout_is_draw=true\n"
            + "actor_mcts_ignore_timeout=true\n"
            + "nn_num_blocks=2\n"
            + "nn_num_hidden_channels=32\n"
            + "nn_num_value_hidden_channels=32\n"
            + "nn_multiselect_hidden_dim=32\n"
            + "nn_use_wdl_value_head=true\n"
            + "nn_margin_utility_weight=0.05\n"
        )
        assert mz_py.load_config_file(str(cfg_p))
        assert mz_py.get_nn_use_wdl_value_head() is True
        assert abs(float(mz_py.get_nn_margin_utility_weight()) - 0.05) < 1e-6
        assert mz_py.get_env_galcon_timeout_is_draw() is True

        env = mz_py.Environment()
        env.reset_seed(42)
        feat_p1 = torch.tensor(env.features(), dtype=torch.float32).view(
            1,
            mz_py.get_nn_num_input_channels(),
            mz_py.get_nn_input_channel_height(),
            mz_py.get_nn_input_channel_width(),
        )
        # Construct P2 twin with identical board features but flipped turn channels (-2, -1)
        feat_p2 = feat_p1.clone()
        feat_p2[:, -2, :, :] = 0.0
        feat_p2[:, -1, :, :] = 1.0
        batch_state = torch.cat([feat_p1, feat_p2], dim=0)

        net = create_network(
            game_name=mz_py.get_game_name(),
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
            discrete_value_size=1,
            network_type_name="alphazero",
            block_type="entity_transformer_fast",
            policy_head_embed_dim=16,
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            use_wdl_value_head=True,
            margin_utility_weight=0.05,
        ).eval()

        # 1. Exact formula + P1/P2 sign symmetry check
        out_eager = net.forward_with_counts(batch_state, 20, 0, 0)
        assert "wdl_logit" in out_eager and out_eager["wdl_logit"].shape == (2, 3)
        assert "aux_prod_logit" in out_eager and out_eager["aux_prod_logit"].shape == (2, 3)
        wdl_p = torch.softmax(out_eager["wdl_logit"], dim=-1)
        v_wdl = (wdl_p[:, 2] - wdl_p[:, 0]).unsqueeze(-1)
        p12 = torch.sigmoid(out_eager["aux_prod_logit"][:, 2:3])
        u_margin = torch.tanh(2.0 * (2.0 * p12 - 1.0))
        turn_sign = (batch_state[:, -2, 0, 0] - batch_state[:, -1, 0, 0]).unsqueeze(1)
        expected_val = ((0.95 * v_wdl + 0.05 * u_margin) * turn_sign).detach()
        assert torch.allclose(out_eager["value"], expected_val, atol=1e-5)
        assert torch.allclose(out_eager["value"][0], -out_eager["value"][1], atol=1e-5)

        # 2. TorchScript export/reload parity
        pt_path = td_p / "wdl_test.pt"
        scripted = torch.jit.script(net)
        scripted.save(str(pt_path))
        loaded = torch.jit.load(str(pt_path), map_location="cpu").eval()
        out_ts = loaded(batch_state)
        assert "wdl_logit" in out_ts
        assert torch.allclose(out_ts["value"], out_eager["value"], atol=1e-5)
        assert torch.allclose(out_ts["wdl_logit"], out_eager["wdl_logit"], atol=1e-5)

        # 3. WDL cross-entropy loss: exact target math, P1/P2 flipping, and gradient isolation from aux_prod_head
        net.train()
        train_mod.py = mz_py
        out_train = net.forward_with_counts(batch_state, 20, 0, 0)
        label_policy = torch.zeros_like(out_train["policy"])
        label_policy[:, 0] = 1.0
        # Batch item 0 (P1): P1 wins with z=+0.6 -> own z=+0.6 -> (L=0.0, D=0.4, W=0.6)
        # Batch item 1 (P2): P1 wins with z=+0.6 -> own z=-0.6 -> (L=0.6, D=0.4, W=0.0)
        label_value = torch.tensor([[0.6], [0.6]], dtype=torch.float32)
        loss_scale = torch.ones((2,), dtype=torch.float32)
        ts_1d = batch_state[:, -2, 0, 0] - batch_state[:, -1, 0, 0]
        _, loss_v, _ = train_mod.calculate_loss(out_train, label_policy, label_value, None, loss_scale, turn_sign=ts_1d)
        assert torch.isfinite(loss_v) and float(loss_v.item()) > 0.0

        # Manual verification of WDL CE loss
        log_p = torch.log_softmax(out_train["wdl_logit"], dim=-1)
        t_manual = torch.tensor([[0.0, 0.4, 0.6], [0.6, 0.4, 0.0]], dtype=torch.float32)
        expected_ce = -(t_manual * log_p).sum(dim=-1).mean()
        assert torch.allclose(loss_v, expected_ce, atol=1e-6)

        # Verify pure draw z=0.0 maps to (0, 1, 0)
        _, loss_draw, _ = train_mod.calculate_loss(
            out_train, label_policy, torch.zeros((2, 1)), None, loss_scale, turn_sign=ts_1d
        )
        expected_draw_ce = -log_p[:, 1].mean()
        assert torch.allclose(loss_draw, expected_draw_ce, atol=1e-6)

        # Backprop value loss only: val_fc2 must receive grad, aux_prod_head must NOT receive grad
        net.zero_grad()
        loss_v.backward()
        assert net.val_fc2.weight.grad is not None and float(net.val_fc2.weight.grad.abs().sum().item()) > 0.0
        assert net.aux_prod_head is not None
        assert net.aux_prod_head.weight.grad is None

        # 4. C++ console inference smoke test (CPU-only) with scripted WDL+margin .pt
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"
        conf_str = (
            f"nn_file_name={pt_path}:"
            "actor_num_simulation=8:actor_gumbel_sample_size=4:actor_sampled_action_size=4:"
            "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:program_quiet=true"
        )
        res = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", conf_str],
            input="set_seed 42\nreg_genmove B\nlast_value\nquit\n",
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=30,
        )
        eq_lines = [ln.lstrip("= ").strip() for ln in res.stdout.splitlines() if ln.startswith("= ")]
        assert len(eq_lines) >= 3, f"Unexpected console output:\n{res.stdout}\n{res.stderr}"
        v_cpp = float(eq_lines[-1].split()[0])
        assert math.isfinite(v_cpp) and -1.0 <= v_cpp <= 1.0


def test_galcon_timeout_reward_flat():
    """Verify env_galcon_timeout_reward (e.g. 0.5) pays flat +-0.5 on timeout while conquest & 3s elimination pay +-1.0."""
    with tempfile.TemporaryDirectory(prefix="mz_galcon_timeout_rew_") as td:
        base_cfg = (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()

        def make_env(timeout_reward: float, max_steps: int = 4):
            cfg_p = Path(td) / f"rew_{timeout_reward}_{max_steps}.cfg"
            cfg_p.write_text(
                base_cfg
                + f"\nenv_galcon_max_episode_steps={max_steps}\n"
                + "env_galcon_timeout_is_draw=false\n"
                + "env_galcon_timeout_margin_base=-1.0\n"
                + f"env_galcon_timeout_reward={timeout_reward}\n"
            )
            assert mz_py.load_config_file(str(cfg_p))
            return mz_py.Environment()

        # 1. Default 1.0: 90 vs 10 prod timeout pays +1.0
        env_def = make_env(1.0, max_steps=4)
        assert abs(float(mz_py.get_env_galcon_timeout_reward()) - 1.0) < 1e-6
        env_def.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [90.0, 10.0], [16.0, 16.0], seed=1)
        for _ in range(4):
            assert env_def.step_simultaneous([], [])
        assert env_def.is_terminal()
        assert abs(float(env_def.eval_score(False)) - 1.0) < 1e-6

        # 2. Flat 0.5: 90 vs 10 prod timeout pays exact +0.5 (and 10 vs 90 pays exact -0.5)
        env_half = make_env(0.5, max_steps=4)
        assert abs(float(mz_py.get_env_galcon_timeout_reward()) - 0.5) < 1e-6
        env_half.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [90.0, 10.0], [16.0, 16.0], seed=2)
        for _ in range(4):
            assert env_half.step_simultaneous([], [])
        assert env_half.is_terminal()
        assert abs(float(env_half.eval_score(False)) - 0.5) < 1e-6

        env_half.reset_with_planets([0, 1], [1, 2], [50.0, 50.0], [-60.0, 60.0], [0.0, 0.0], [10.0, 90.0], [16.0, 16.0], seed=3)
        for _ in range(4):
            assert env_half.step_simultaneous([], [])
        assert env_half.is_terminal()
        assert abs(float(env_half.eval_score(False)) - (-0.5)) < 1e-6

        # 3. Flat 0.5: real conquest STILL pays +1.0
        env_half.reset_with_planets([0, 1], [1, 2], [100.0, 1.0], [-15.0, 15.0], [0.0, 0.0], [50.0, 50.0], [10.0, 10.0], seed=4)
        assert env_half.step_simultaneous(["PS0->1@100"], [])
        for _ in range(10):
            if env_half.is_terminal():
                break
            assert env_half.step_simultaneous([], [])
        assert env_half.is_terminal()
        assert abs(float(env_half.eval_score(False)) - 1.0) < 1e-6

        # 4. Flat 0.5: 3.0s single-owner elimination STILL pays +1.0
        env_3s = make_env(0.5, max_steps=30)
        env_3s.reset_with_planets(
            [0, 1, 2],
            [1, 2, 0],
            [100.0, 20.0, 200.0],
            [-15.0, 15.0, 140.0],
            [0.0, 0.0, 0.0],
            [50.0, 50.0, 10.0],
            [10.0, 10.0, 10.0],
            seed=5,
        )
        assert env_3s.step_simultaneous(["PS0->1@100"], ["PS1->2@95"])
        for _ in range(25):
            if env_3s.is_terminal():
                break
            assert env_3s.step_simultaneous([], [])
        assert env_3s.is_terminal()
        assert abs(float(env_3s.eval_score(False)) - 1.0) < 1e-6


def test_categorical_hl_gauss_value_head():
    """Verify 21-bin HL-Gauss categorical value head: TorchScript, symmetry, KL loss, legacy strict load, and C++ console."""
    import torch
    from minizero.network.py.create_network import create_network
    import minizero.learner.train as train_mod

    torch.manual_seed(11)
    base_cfg = (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()

    with tempfile.TemporaryDirectory(prefix="mz_galcon_cat21_test_") as td:
        td_p = Path(td)
        cfg_p = td_p / "cat21.cfg"
        cfg_p.write_text(
            base_cfg
            + "\nenv_galcon_max_episode_steps=20\n"
            + "env_galcon_timeout_reward=0.5\n"
            + "nn_num_blocks=2\n"
            + "nn_num_hidden_channels=32\n"
            + "nn_num_value_hidden_channels=32\n"
            + "nn_multiselect_hidden_dim=32\n"
            + "nn_num_value_bins=21\n"
            + "nn_value_hl_gauss_sigma_ratio=0.75\n"
        )
        assert mz_py.load_config_file(str(cfg_p))
        assert mz_py.get_nn_num_value_bins() == 21
        assert abs(float(mz_py.get_nn_value_hl_gauss_sigma_ratio()) - 0.75) < 1e-6

        env = mz_py.Environment()
        env.reset_seed(42)
        feat_p1 = torch.tensor(env.features(), dtype=torch.float32).view(
            1,
            mz_py.get_nn_num_input_channels(),
            mz_py.get_nn_input_channel_height(),
            mz_py.get_nn_input_channel_width(),
        )
        feat_p2 = feat_p1.clone()
        feat_p2[:, -2, :, :] = 0.0
        feat_p2[:, -1, :, :] = 1.0
        batch_state = torch.cat([feat_p1, feat_p2], dim=0)

        net = create_network(
            game_name=mz_py.get_game_name(),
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
            discrete_value_size=1,
            network_type_name="alphazero",
            block_type="entity_transformer_fast",
            policy_head_embed_dim=16,
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            num_value_bins=21,
        ).eval()

        # 1. Non-persistent buffer ensures clean state_dict compatibility
        assert "value_bin_centers" not in net.state_dict()

        # 2. Exact expectation formula & P1/P2 sign symmetry
        out_eager = net.forward_with_counts(batch_state, 20, 0, 0)
        assert "value_cat_logit" in out_eager and out_eager["value_cat_logit"].shape == (2, 21)
        centers = torch.linspace(-1.0, 1.0, 21)
        probs = torch.softmax(out_eager["value_cat_logit"], dim=-1)
        turn_sign = (batch_state[:, -2, 0, 0] - batch_state[:, -1, 0, 0]).unsqueeze(1)
        expected_v = (probs * centers).sum(dim=-1, keepdim=True) * turn_sign
        assert torch.allclose(out_eager["value"], expected_v, atol=1e-5)
        assert torch.allclose(out_eager["value"][0], -out_eager["value"][1], atol=1e-5)

        # 3. HL-Gauss target properties: exact mirror symmetry & exact E[v] at interior points (0.0, +-0.5)
        z_test = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=torch.float32)
        t_hl = train_mod.hl_gauss_targets(z_test, 21, sigma_ratio=0.75)
        assert torch.allclose(t_hl.sum(dim=-1), torch.ones(5), atol=1e-6)
        assert torch.allclose(t_hl[0], torch.flip(t_hl[4], dims=[0]), atol=1e-6)
        assert torch.allclose(t_hl[1], torch.flip(t_hl[3], dims=[0]), atol=1e-6)
        exp_hl = (t_hl * centers).sum(dim=-1)
        assert abs(float(exp_hl[2].item()) - 0.0) < 1e-5
        assert abs(float(exp_hl[3].item()) - 0.5) < 1e-4
        assert abs(float(exp_hl[1].item()) - (-0.5)) < 1e-4

        # 4. TorchScript export/reload parity
        pt_path = td_p / "cat21_test.pt"
        torch.jit.script(net).save(str(pt_path))
        loaded = torch.jit.load(str(pt_path), map_location="cpu").eval()
        out_ts = loaded(batch_state)
        assert "value_cat_logit" in out_ts
        assert torch.allclose(out_ts["value"], out_eager["value"], atol=1e-5)
        assert torch.allclose(out_ts["value_cat_logit"], out_eager["value_cat_logit"], atol=1e-5)

        # 5. HL-Gauss KL loss + backward + diagnostics
        net.train()
        train_mod.py = mz_py
        out_train = net.forward_with_counts(batch_state, 20, 0, 0)
        label_policy = torch.zeros_like(out_train["policy"])
        label_policy[:, 0] = 1.0
        label_value = torch.tensor([[0.5], [0.5]], dtype=torch.float32)
        loss_scale = torch.ones((2,), dtype=torch.float32)
        ts_1d = batch_state[:, -2, 0, 0] - batch_state[:, -1, 0, 0]
        _, loss_v, _ = train_mod.calculate_loss(out_train, label_policy, label_value, None, loss_scale, turn_sign=ts_1d)
        assert torch.isfinite(loss_v) and float(loss_v.item()) > 0.0
        net.zero_grad()
        loss_v.backward()
        assert net.val_fc2.weight.grad is not None and float(net.val_fc2.weight.grad.abs().sum().item()) > 0.0
        diag = train_mod.calculate_policy_and_value_diagnostics(out_train, label_policy, label_value, True)
        assert "cat_value_entropy" in diag and math.isfinite(float(diag["cat_value_entropy"].item()))

        # 6. C++ console inference smoke test (CPU-only) with scripted 21-bin .pt
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        env_vars = os.environ.copy()
        env_vars["CUDA_VISIBLE_DEVICES"] = ""
        env_vars["OMP_NUM_THREADS"] = "1"
        env_vars["MKL_NUM_THREADS"] = "1"
        conf_str = (
            f"nn_file_name={pt_path}:"
            "actor_num_simulation=8:actor_gumbel_sample_size=4:actor_sampled_action_size=4:"
            "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:program_quiet=true"
        )
        res = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", conf_str],
            input="set_seed 42\nreg_genmove B\nlast_value\nquit\n",
            text=True,
            capture_output=True,
            env=env_vars,
            check=True,
            timeout=30,
        )
        eq_lines = [ln.lstrip("= ").strip() for ln in res.stdout.splitlines() if ln.startswith("= ")]
        assert len(eq_lines) >= 3, f"Unexpected console output:\n{res.stdout}\n{res.stderr}"
        v_cpp = float(eq_lines[-1].split()[0])
        assert math.isfinite(v_cpp) and -1.0 <= v_cpp <= 1.0


def test_learner_lr_schedule_parsing_and_resolution():
    """Verify learner_lr_schedule config binding and iter/step piecewise-constant LR resolution."""
    import minizero.learner.train as train_mod

    # Default empty schedule leaves base LR unchanged
    assert mz_py.load_config_string("learner_learning_rate=0.0003:learner_lr_schedule=")
    assert mz_py.get_learner_lr_schedule() == ""
    assert abs(train_mod.resolve_scheduled_lr(3e-4, "", training_step=500000, current_iter=5000) - 3e-4) < 1e-12

    # Iteration-keyed schedule (conf_str safe: no ':' or '=' inside value)
    sched_iter = "iter/1600@1e-4,2000@3e-5"
    assert mz_py.load_config_string(f"learner_learning_rate=0.0003:learner_lr_schedule={sched_iter}")
    assert mz_py.get_learner_lr_schedule() == sched_iter
    assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_iter, training_step=999999, current_iter=1599) - 3e-4) < 1e-12
    assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_iter, training_step=0, current_iter=1600) - 1e-4) < 1e-12
    assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_iter, training_step=0, current_iter=1999) - 1e-4) < 1e-12
    assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_iter, training_step=0, current_iter=2000) - 3e-5) < 1e-12

    # Step-keyed schedule (explicit and bare forms)
    for sched_step in ("step/160000@1e-4,200000@3e-5", "160000@1e-4,200000@3e-5", "160000s@1e-4,200000s@3e-5"):
        assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_step, training_step=159999, current_iter=9999) - 3e-4) < 1e-12
        assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_step, training_step=160000, current_iter=0) - 1e-4) < 1e-12
        assert abs(train_mod.resolve_scheduled_lr(3e-4, sched_step, training_step=200000, current_iter=0) - 3e-5) < 1e-12

    # Malformed schedules raise loudly
    for bad in ("bad/100@1e-4", "100=1e-4", "100i@1e-4,200s@3e-5", "iter/100@-0.001"):
        with pytest.raises(ValueError):
            train_mod.parse_lr_schedule(bad)

    # Restore empty default for downstream tests
    assert mz_py.load_config_string("learner_lr_schedule=")


def test_canonical_20p_modern_tfmix_configs():
    """Verify canonical 4L and 6L 20p configs default to entity_transformer_modern + tf_mix + cat21/m005 and TorchScript cleanly."""
    import torch
    from minizero.network.py.create_network import create_network

    cases = [
        ("galcon_20p_standard.cfg", 4, 80, 2),
        ("galcon_20p_standard_6l.cfg", 6, 128, 4),
    ]
    for cfg_name, exp_blocks, exp_dim, exp_mix in cases:
        cfg_path = MINIZERO_ROOT / "cfg" / cfg_name
        assert mz_py.load_config_file(str(cfg_path))
        assert mz_py.get_nn_block_type() == "entity_transformer_modern"
        assert mz_py.get_nn_num_blocks() == exp_blocks
        assert mz_py.get_nn_num_hidden_channels() == exp_dim
        assert mz_py.get_nn_multiselect_hidden_dim() == exp_dim
        assert mz_py.get_nn_multiselect_mix_components() == exp_mix
        assert mz_py.get_nn_num_value_bins() == 21
        assert abs(float(mz_py.get_nn_margin_utility_weight()) - 0.05) < 1e-6
        assert int(mz_py.get_env_galcon_feature_version()) == 7

        net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=mz_py.get_nn_num_hidden_channels(),
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=mz_py.get_nn_num_blocks(),
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type=mz_py.get_nn_block_type(),
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=mz_py.get_nn_multiselect_hidden_dim(),
            multiselect_mix_components=mz_py.get_nn_multiselect_mix_components(),
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()

        env = mz_py.Environment()
        env.reset_seed(7)
        obs = torch.tensor(env.features(), dtype=torch.float32).view(
            1,
            mz_py.get_nn_num_input_channels(),
            mz_py.get_nn_input_channel_height(),
            mz_py.get_nn_input_channel_width(),
        )
        scripted = torch.jit.script(net)
        assert int(scripted.get_multiselect_mix_components()) == exp_mix
        assert int(scripted.get_feature_version()) == 7
        out = scripted(obs)
        assert torch.isfinite(out["value"]).all()
        assert torch.isfinite(out["policy_logit"]).all()
        z_sel, z_mix = scripted.score_multiselect_mix(out["ms_feat"], torch.tensor([[0]], dtype=torch.long), 20, 0)
        assert z_sel.shape == (1, 1, 20, exp_mix)
        assert z_mix.shape == (1, 1, exp_mix)


def test_galcon_v7_symmetric_features():
    """Verify v7 entity schema achieves exact P1<->P2 symmetry on ch 63/66/73 while preserving v6 compatibility."""
    cfg_path = MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"
    assert mz_py.load_config_file(str(cfg_path))
    assert int(mz_py.get_env_galcon_feature_version()) == 7
    env = mz_py.Environment()
    env.reset_seed(404)
    planets = env.get_planets()
    p1_home = next(i for i, p in enumerate(planets) if p["owner"] == 1)
    p2_home = next(i for i, p in enumerate(planets) if p["owner"] == 2)
    neutrals = [i for i, p in enumerate(planets) if p["owner"] == 0]
    assert env.step_simultaneous([f"MS{p2_home}_40_{1 << p1_home:x}_0"], [f"MS{p1_home}_50_{1 << p2_home:x}_0"])
    assert env.step_simultaneous([f"MS{neutrals[0]}_30_{1 << p1_home:x}_0"], [f"MS{neutrals[1]}_35_{1 << p2_home:x}_0"])
    for _ in range(8):
        assert env.step_simultaneous([], [])

    C, H, W = env.input_shape()
    assert C == 76
    P = len(planets)
    env.set_turn(1)
    f1 = np.array(env.features(0), dtype=np.float32).reshape(C, H, W)[:, :P, 0]
    env.set_turn(2)
    f2 = np.array(env.features(0), dtype=np.float32).reshape(C, H, W)[:, :P, 0]

    np.testing.assert_allclose(f1[63], -f2[63], atol=1e-5)
    np.testing.assert_allclose(f1[65], f2[65], atol=1e-5)
    np.testing.assert_allclose(f1[66], f2[66], atol=1e-5)
    np.testing.assert_allclose(f1[73], f2[73], atol=1e-5)
    for i in range(P):
        if f1[65, i] > 1e-6:  # still neutral at horizon -> negative neutral ships for both POVs
            assert abs(float(f1[64, i] - f2[64, i])) < 1e-5
        else:
            assert abs(float(f1[64, i] + f2[64, i])) < 1e-5
        for k in range(6):
            v1, v2 = float(f1[67 + k, i]), float(f2[67 + k, i])
            assert abs(v1 + v2) < 1e-5 or (v1 <= 1e-6 and abs(v1 - v2) < 1e-5)
    assert abs(float(f1[73, p2_home])) > 1e-3

    # Verify v6 compatibility remains intact
    assert mz_py.load_config_string("env_galcon_feature_version=6")
    e6 = mz_py.Environment()
    e6.reset_seed(404)
    assert e6.step_simultaneous([f"MS{p2_home}_40_{1 << p1_home:x}_0"], [f"MS{p1_home}_50_{1 << p2_home:x}_0"])
    assert e6.step_simultaneous([f"MS{neutrals[0]}_30_{1 << p1_home:x}_0"], [f"MS{neutrals[1]}_35_{1 << p2_home:x}_0"])
    for _ in range(8):
        assert e6.step_simultaneous([], [])
    e6.set_turn(1)
    f1_v6 = np.array(e6.features(0), dtype=np.float32).reshape(C, H, W)[:, :P, 0]
    assert abs(float(f1_v6[73, p2_home])) < 1e-6
    np.testing.assert_allclose(f1_v6[:63], f1[:63], atol=1e-5)


def test_mcts_leaf_cache_fast_replay_and_avx2_fma_multiselect_parity():
    """Verify AVX2+FMA multiselect heads (sel/mix/pct), leaf-cached fast replay, pending-root genmove, and SP mode."""
    import re
    from minizero.network.py.create_network import create_network

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.exists(), f"Missing binary: {exe}"

    # Build a deterministic mid-game opening on seed 42 where P1 owns >=3 planets AND has >=2 fleets in flight,
    # guaranteeing multi-planet (cnt > 1) pct averaging, odd/even entity counts, and fleet redirects in MCTS.
    assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"))
    sim_env = mz_py.Environment()
    sim_env.reset_seed(42)
    planets0 = sim_env.get_planets()
    p1_h = next(i for i, p in enumerate(planets0) if p["owner"] == 1)
    p2_h = next(i for i, p in enumerate(planets0) if p["owner"] == 2)
    neutrals_near_p1 = sorted(
        [i for i, p in enumerate(planets0) if p["owner"] == 0],
        key=lambda i: math.hypot(planets0[i]["x"] - planets0[p1_h]["x"], planets0[i]["y"] - planets0[p1_h]["y"])
        + 2.0 * planets0[i]["ships"],
    )
    neutrals_near_p2 = sorted(
        [i for i, p in enumerate(planets0) if p["owner"] == 0 and i not in neutrals_near_p1[:2]],
        key=lambda i: math.hypot(planets0[i]["x"] - planets0[p2_h]["x"], planets0[i]["y"] - planets0[p2_h]["y"])
        + 2.0 * planets0[i]["ships"],
    )
    # Use multiples of 10% so all moves are legal for both num_send_pcts=10 and num_send_pcts=20.
    # 40% of 100 = 40 ships (> max neutral cost 35); 70% of remaining ~60 = 42 ships (> 35).
    opening_pairs = [
        (f"MS{neutrals_near_p1[0]}_40_{1 << p1_h:x}_0", f"MS{neutrals_near_p2[0]}_40_{1 << p2_h:x}_0"),
        (f"MS{neutrals_near_p1[1]}_70_{1 << p1_h:x}_0", f"MS{neutrals_near_p2[1]}_70_{1 << p2_h:x}_0"),
    ]
    for b_act, w_act in opening_pairs:
        assert sim_env.step_simultaneous([b_act], [w_act])
    for _ in range(80):
        if sum(1 for p in sim_env.get_planets() if p["owner"] == 1) >= 3:
            break
        opening_pairs.append(("pass", "pass"))
        assert sim_env.step_simultaneous([], [])
    p1_owned = [i for i, p in enumerate(sim_env.get_planets()) if p["owner"] == 1]
    assert len(p1_owned) >= 3, f"Expected P1 to own >=3 planets in opening, got {len(p1_owned)}"
    # Launch 2 fresh fleets for both sides so fleets are actively in flight alongside >=3 owned planets
    extra_pairs = [
        (f"MS{p2_h}_20_{1 << p1_owned[0]:x}_0", f"MS{p1_h}_20_{1 << p2_h:x}_0"),
        (f"MS{neutrals_near_p2[0]}_20_{1 << p1_owned[1]:x}_0", f"MS{neutrals_near_p1[0]}_20_{1 << p2_h:x}_0"),
    ]
    for b_act, w_act in extra_pairs:
        assert sim_env.step_simultaneous([b_act], [w_act])
    opening_pairs.extend(extra_pairs)

    opening_cmds = ["set_seed 42"]
    for b_act, w_act in opening_pairs:
        opening_cmds.append(f"play B {b_act}")
        opening_cmds.append(f"play W {w_act}")
    n_open = len(opening_cmds)
    cmds = opening_cmds + [
        "reg_genmove B",  # n_open + 0 (pre-tick, hasPendingAction()==false)
        "last_value",     # n_open + 1
        "genmove B",      # n_open + 2 (sets pending B action)
        "last_value",     # n_open + 3
        "genmove W",      # n_open + 4 (pending-root genmove, hasPendingAction()==true)
        "last_value",     # n_open + 5
        "genmove B",      # n_open + 6 (second tick, checks commitSearchAction cache invalidation)
        "last_value",     # n_open + 7
        "genmove W",      # n_open + 8
        "last_value",     # n_open + 9
        "quit",
    ]

    # Cover all AVX2 tile/tail/padding/mixture/pct/batch branches:
    # (d_model, h_dim, M, num_send_pcts, think_batch_size)
    cases = [
        (36, 37, 2, 10, 1),  # d%8!=0, h%8!=0 (padded zeros), M=2, p_pad=16 != 24 else-branch
        (40, 40, 6, 20, 1),  # 32+8 tail, M=6 > 4 (sel_out_w_T4==nullptr scalar fallback), p_pad=24
        (80, 80, 4, 20, 4),  # 32+32+16 tail, M=4 __m128 FMA, multi-slot leaf_env_cache_
        (48, 48, 1, 20, 1),  # 32+16 tail, unified M=1 (evalMultiselectSelLogits -> AVX2+FMA)
    ]
    sp_case = None
    with tempfile.TemporaryDirectory() as tmpdir:
        for dim, h_dim, n_mix, num_pcts, think_bs in cases:
            torch.manual_seed(100 + dim * 7 + h_dim * 3 + n_mix)
            cfg_p = Path(tmpdir) / f"ms_avx2_d{dim}_h{h_dim}_m{n_mix}_p{num_pcts}.cfg"
            cfg_p.write_text(
                (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
                + f"\nnn_num_blocks=1\nnn_num_hidden_channels={dim}\n"
                + f"nn_multiselect_hidden_dim={h_dim}\nnn_multiselect_mix_components={n_mix}\n"
                + f"env_galcon_num_send_pcts={num_pcts}\n"
                + "env_galcon_max_episode_steps=16\n"
            )
            assert mz_py.load_config_file(str(cfg_p))
            net = create_network(
                game_name=mz_py.get_game_name(),
                num_input_channels=mz_py.get_nn_num_input_channels(),
                input_channel_height=mz_py.get_nn_input_channel_height(),
                input_channel_width=mz_py.get_nn_input_channel_width(),
                num_hidden_channels=dim,
                hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
                hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
                num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
                num_blocks=1,
                action_size=mz_py.get_nn_action_size(),
                num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
                discrete_value_size=1,
                network_type_name=mz_py.get_nn_type_name(),
                block_type=mz_py.get_nn_block_type(),
                policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
                num_send_pcts=num_pcts,
                pair_action_size=mz_py.get_nn_pair_action_size(),
                max_planets=mz_py.get_env_galcon_max_planets(),
                max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
                use_aux_heads=True,
                enable_multiselect=True,
                multiselect_hidden_dim=h_dim,
                multiselect_mix_components=n_mix,
                num_value_bins=mz_py.get_nn_num_value_bins(),
                margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
                feature_version=int(mz_py.get_env_galcon_feature_version()),
            ).eval()

            # Randomize zero-initialized output heads so mix_out, pct_out, sel_out, and target_out
            # all produce non-degenerate logits (prevents vacuous 0==0 parity checks).
            with torch.no_grad():
                for pname, param in net.named_parameters():
                    if (
                        pname.endswith(".out_fc.weight")
                        or pname.endswith(".out_fc.bias")
                        or pname.endswith(".mix_out.weight")
                        or pname.endswith(".mix_out.bias")
                        or pname.endswith(".tgt_out.weight")
                        or pname.endswith(".tgt_out.bias")
                        or pname.endswith(".pass_fc2.weight")
                        or pname.endswith(".pass_fc2.bias")
                    ):
                        torch.nn.init.normal_(param, mean=0.0, std=0.25)
                net.ms_sel_head.out_fc.bias.add_(0.6)
                net.ms_sel_head.fleet_bias.fill_(0.2)

            scripted = torch.jit.script(net)
            # Verify heads genuinely produce non-trivial, non-zero logit spread before exporting
            obs_chk = torch.tensor(sim_env.features(), dtype=torch.float32).view(
                1,
                mz_py.get_nn_num_input_channels(),
                mz_py.get_nn_input_channel_height(),
                mz_py.get_nn_input_channel_width(),
            )
            with torch.no_grad():
                out_chk = scripted(obs_chk)
                z_sel, z_mix = scripted.score_multiselect_mix(
                    out_chk["ms_feat"], torch.tensor([[p2_h]], dtype=torch.long), 20, 2
                )
                pm_bits = torch.zeros((1, 1, 20), dtype=torch.float32)
                for pi in p1_owned[:3]:
                    pm_bits[0, 0, pi] = 1.0
                z_pct = scripted.score_multiselect_pct(
                    out_chk["ms_feat"], torch.tensor([[p2_h]], dtype=torch.long), pm_bits
                )
            assert float(z_sel.std()) > 0.05, f"Degenerate sel logits for {(dim, h_dim, n_mix)}"
            assert float(z_pct.std()) > 0.05, f"Degenerate pct logits for {(dim, h_dim, n_mix, num_pcts)}"
            if n_mix > 1:
                assert float(z_mix.std()) > 0.05, f"Degenerate mix logits for {(dim, h_dim, n_mix)}"

            pt_path = Path(tmpdir) / f"net_d{dim}_h{h_dim}_m{n_mix}_p{num_pcts}.pt"
            scripted.save(str(pt_path))
            if sp_case is None:
                sp_case = (cfg_p, pt_path)

            conf_str = (
                f"nn_file_name={pt_path}:program_quiet=true:program_auto_seed=false:program_seed=123:"
                f"actor_num_simulation=16:actor_gumbel_sample_size=4:actor_sampled_action_size=8:"
                f"actor_mcts_think_batch_size={think_bs}:"
                "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
                "actor_gumbel_root_use_eq14=true:actor_multiselect_prop_draw_mode=1"
            )

            def _run_console(disable_avx2: bool) -> list[str]:
                ev = os.environ.copy()
                ev["CUDA_VISIBLE_DEVICES"] = ""
                ev["OMP_NUM_THREADS"] = "1"
                ev["MKL_NUM_THREADS"] = "1"
                if disable_avx2:
                    ev["MINIZERO_DISABLE_AVX2"] = "1"
                else:
                    ev.pop("MINIZERO_DISABLE_AVX2", None)
                proc = subprocess.run(
                    [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", conf_str],
                    input="\n".join(cmds) + "\n",
                    text=True,
                    capture_output=True,
                    env=ev,
                    check=True,
                    timeout=60,
                )
                return [ln.lstrip("= ").strip() for ln in proc.stdout.splitlines() if ln.startswith("= ")]

            out_scalar = _run_console(disable_avx2=True)
            out_avx2 = _run_console(disable_avx2=False)
            assert len(out_scalar) == len(out_avx2) and len(out_avx2) >= n_open + 10, (
                f"Unexpected console response counts: scalar={len(out_scalar)} avx2={len(out_avx2)}"
            )
            # Deterministic reg_genmove/genmove moves and root values must agree closely under FMA
            for offset in (0, 2, 4, 6, 8):
                idx = n_open + offset
                assert out_avx2[idx] == out_scalar[idx], (
                    f"d={dim}, h={h_dim}, M={n_mix}, pcts={num_pcts}, bs={think_bs}: "
                    f"move mismatch at offset {offset}: avx2={out_avx2[idx]} vs scalar={out_scalar[idx]}"
                )
            for offset in (1, 3, 5, 7, 9):
                idx = n_open + offset
                v_av = float(out_avx2[idx].split()[0])
                v_sc = float(out_scalar[idx].split()[0])
                assert math.isfinite(v_av) and abs(v_av - v_sc) < 1e-4, (
                    f"d={dim}, h={h_dim}, M={n_mix}, pcts={num_pcts}, bs={think_bs}: "
                    f"value diff at offset {offset}: avx2={v_av} vs scalar={v_sc}"
                )

        # Exercise multi-thread, multi-episode -mode sp (reset + commitSearchAction + PCR + noise + thread_local)
        sp_cfg, sp_pt = sp_case
        sp_conf = (
            f"nn_file_name={sp_pt}:program_quiet=true:program_auto_seed=false:program_seed=77:"
            "zero_num_parallel_games=4:zero_num_threads=2:"
            "actor_use_playout_cap_randomization=true:actor_pcr_full_search_prob=0.5:"
            "actor_pcr_full_simulations=16:actor_pcr_fast_simulations=8:"
            "actor_use_gumbel_noise=true:env_galcon_max_episode_steps=12"
        )
        for disable_avx2 in (False, True):
            ev = os.environ.copy()
            ev["CUDA_VISIBLE_DEVICES"] = ""
            ev["OMP_NUM_THREADS"] = "1"
            ev["MKL_NUM_THREADS"] = "1"
            if disable_avx2:
                ev["MINIZERO_DISABLE_AVX2"] = "1"
            else:
                ev.pop("MINIZERO_DISABLE_AVX2", None)
            proc = subprocess.Popen(
                [str(exe), "-mode", "sp", "-conf_file", str(sp_cfg), "-conf_str", sp_conf],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=ev,
            )
            try:
                proc.stdin.write("reset_actors\nstart\n")
                proc.stdin.flush()
                games = []
                for ln in proc.stdout:
                    if ln.startswith("SelfPlay "):
                        games.append(ln.strip())
                        if len(games) >= 4:
                            break
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                proc.wait(timeout=15)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            assert len(games) == 4, f"Expected 4 SP games (disable_avx2={disable_avx2}), got {len(games)}"
            for g in games:
                assert "SD[" in g and "RE[" in g, f"Malformed SGF: {g[:120]}"
                m_re = re.search(r"RE\[([^\]]+)\]", g)
                assert m_re and math.isfinite(float(m_re.group(1))), f"Non-finite RE in SGF: {g[:120]}"

        # Verify loadModel() fails fast in Release builds on out-of-bounds head dims (M > 16)
        cfg_bad = Path(tmpdir) / "ms_bad_m17.cfg"
        cfg_bad.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
            + "\nnn_num_blocks=1\nnn_num_hidden_channels=32\n"
            + "nn_multiselect_hidden_dim=32\nnn_multiselect_mix_components=17\n"
        )
        assert mz_py.load_config_file(str(cfg_bad))
        bad_net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=1,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type=mz_py.get_nn_block_type(),
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            multiselect_mix_components=17,
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()
        bad_pt = Path(tmpdir) / "bad_m17.pt"
        torch.jit.script(bad_net).save(str(bad_pt))
        ev_bad = os.environ.copy()
        ev_bad["CUDA_VISIBLE_DEVICES"] = ""
        ev_bad["OMP_NUM_THREADS"] = "1"
        bad_proc = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_bad), "-conf_str", f"nn_file_name={bad_pt}:program_quiet=true"],
            input="quit\n",
            text=True,
            capture_output=True,
            env=ev_bad,
            timeout=30,
        )
        assert bad_proc.returncode != 0, "Expected non-zero exit for unsupported M=17 model"
        assert "Unsupported multiselect head dimensions" in (bad_proc.stderr + bad_proc.stdout)


def test_batched_relabel_mode_parity_and_distill_pipeline():
    """Verify C++ -mode relabel (with sync barrier) matches -mode console P1/P2 moves & P1-POV values, and runs end-to-end in distill_mcts200.py."""
    from minizero.network.py.create_network import create_network

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    distill_py = MINIZERO_ROOT / "tools" / "distill_mcts200.py"
    assert exe.exists(), f"Missing binary: {exe}"
    assert distill_py.exists(), f"Missing script: {distill_py}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg_p = tmp / "relabel_test.cfg"
        cfg_p.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
            + "\nnn_num_blocks=1\nnn_num_hidden_channels=32\n"
            + "nn_multiselect_hidden_dim=32\nnn_multiselect_mix_components=2\n"
            + "actor_use_random_rotation_features=false\n"
            + "env_galcon_max_episode_steps=40\n"
        )
        assert mz_py.load_config_file(str(cfg_p))

        torch.manual_seed(321)
        net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=1,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type=mz_py.get_nn_block_type(),
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            multiselect_mix_components=2,
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()
        with torch.no_grad():
            for pname, param in net.named_parameters():
                if any(
                    pname.endswith(suf)
                    for suf in (".out_fc.weight", ".out_fc.bias", ".mix_out.weight", ".mix_out.bias", ".tgt_out.weight", ".tgt_out.bias", ".pass_fc2.weight", ".pass_fc2.bias")
                ):
                    torch.nn.init.normal_(param, mean=0.0, std=0.25)
            # Bias value head slightly asymmetric so P1 vs P2 sign flip is clearly non-zero!
            net.val_fc2.bias.add_(torch.linspace(-0.4, 0.7, net.val_fc2.bias.numel()))

        pt_path = tmp / "master.pt"
        pkl_path = tmp / "master.pkl"
        torch.jit.script(net).save(str(pt_path))
        torch.save({"network": net.state_dict()}, str(pkl_path))

        # Build 3 valid 22-tick SGFs (44 plies >= 40) with non-trivial opening moves
        sgf_dir = tmp / "sgf"
        sgf_dir.mkdir()
        sgf_lines = []
        env = mz_py.Environment()
        for seed in (42, 43, 44):
            env.reset_seed(seed)
            planets = env.get_planets()
            p1_h = next(i for i, p in enumerate(planets) if p["owner"] == 1)
            p2_h = next(i for i, p in enumerate(planets) if p["owner"] == 2)
            n0 = next(i for i, p in enumerate(planets) if p["owner"] == 0)
            n1 = next(i for i, p in enumerate(planets) if p["owner"] == 0 and i != n0)
            nodes = [
                (f"MS{n0}_40_{1 << p1_h:x}_0", f"MS{n1}_40_{1 << p2_h:x}_0"),
                (f"MS{p2_h}_25_{1 << p1_h:x}_0", f"MS{p1_h}_25_{1 << p2_h:x}_0"),
            ] + [("PASS", "PASS")] * 20
            body = "".join(f";B[{b}];W[{w}]" for b, w in nodes)
            sgf_lines.append(f"(;GM[galcon]SD[{seed}]{body})")
        (sgf_dir / "1.sgf").write_text("\n".join(sgf_lines) + "\n")

        # 1a. Exact deterministic parity (sims=1, 0 RNG draws): -mode relabel vs -mode console on game 0 tick 4 (P1 & P2)
        # Proves identical SGF fast-replay board state, setTurn, feature encoding, and P1-POV value sign!
        ev = os.environ.copy()
        ev["CUDA_VISIBLE_DEVICES"] = ""
        ev["OMP_NUM_THREADS"] = "1"
        ev["MKL_NUM_THREADS"] = "1"
        base_conf = (
            f"nn_file_name={pt_path}:program_quiet=true:program_auto_seed=false:program_seed=123:"
            "actor_mcts_think_batch_size=1:actor_gumbel_sample_size=4:"
            "actor_sampled_action_size=4:actor_sampled_root_action_size=8:"
            "actor_sampled_root_apply_without_noise=true:actor_use_gumbel=true:"
            "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_select_action_by_count=true:actor_select_action_by_softmax_count=false"
        )
        det_conf = base_conf + ":actor_num_simulation=1:actor_sampled_root_temperature=1.0"
        det_rel_proc = subprocess.run(
            [str(exe), "-mode", "relabel", "-conf_file", str(cfg_p), "-conf_str", det_conf + ":zero_num_parallel_games=1:zero_num_threads=1"],
            input=f"relabel_sgf 0 4 4 {sgf_lines[0]}\nflush\n",
            text=True,
            capture_output=True,
            env=ev,
            check=True,
            timeout=60,
        )
        det_rel_map = {}
        for ln in det_rel_proc.stdout.splitlines():
            if ln.startswith("RELABEL "):
                parts = ln.strip().split(" ", 6)
                det_rel_map[(int(parts[1]), int(parts[2]), int(parts[3]))] = (parts[4], float(parts[5]), parts[6])

        env.reset_seed(42)
        planets0 = env.get_planets()
        p1_h0 = next(i for i, p in enumerate(planets0) if p["owner"] == 1)
        p2_h0 = next(i for i, p in enumerate(planets0) if p["owner"] == 2)
        n0_0 = next(i for i, p in enumerate(planets0) if p["owner"] == 0)
        n1_0 = next(i for i, p in enumerate(planets0) if p["owner"] == 0 and i != n0_0)
        con_cmds = [
            "set_seed 42",
            f"play B MS{n0_0}_40_{1 << p1_h0:x}_0",
            f"play W MS{n1_0}_40_{1 << p2_h0:x}_0",
            f"play B MS{p2_h0}_25_{1 << p1_h0:x}_0",
            f"play W MS{p1_h0}_25_{1 << p2_h0:x}_0",
            "play B pass", "play W pass",
            "play B pass", "play W pass",
            "reg_genmove B",
            "last_value",
            "reg_genmove W",
            "last_value",
            "quit",
        ]
        det_con_proc = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", det_conf],
            input="\n".join(con_cmds) + "\n",
            text=True,
            capture_output=True,
            env=ev,
            check=True,
            timeout=60,
        )
        con_out = [ln.lstrip("= ").strip() for ln in det_con_proc.stdout.splitlines() if ln.startswith("= ")]
        con_act_b, con_val_b = con_out[9], float(con_out[10].split()[0])
        con_act_w, con_val_w_mover = con_out[11], float(con_out[12].split()[0])
        con_val_w_p1 = -con_val_w_mover

        rel_act_b, rel_val_b, _ = det_rel_map[(0, 4, 1)]
        rel_act_w, rel_val_w, _ = det_rel_map[(0, 4, 2)]
        assert rel_act_b == con_act_b, f"P1 move mismatch: relabel={rel_act_b} vs console={con_act_b}"
        assert rel_act_w == con_act_w, f"P2 move mismatch: relabel={rel_act_w} vs console={con_act_w}"
        # Console `last_value` reports root->getNormalizedMean(..., discount=0.998) = discount * root->getMean() (5dp),
        # whereas `-mode relabel` reports exact undiscounted P1-perspective root->getMean().
        gamma = float(mz_py.get_actor_mcts_reward_discount()) if hasattr(mz_py, "get_actor_mcts_reward_discount") else 0.998
        assert abs(rel_val_b * gamma - con_val_b) < 2e-5, f"P1 value mismatch: relabel={rel_val_b} (x{gamma}) vs console={con_val_b}"
        assert abs(rel_val_w * gamma - con_val_w_p1) < 2e-5, f"P2 P1-POV value sign mismatch: relabel={rel_val_w} (x{gamma}) vs console={con_val_w_p1}"
        assert rel_val_b > 0.05 and rel_val_w < -0.05, f"Expected non-zero asymmetric values, got P1={rel_val_b} P2={rel_val_w}"

        # 1b. Multi-sim MCTS (sims=12, K_root=8 > K_int=4) with persistent `sync` barrier + `quit`
        rel_conf = base_conf + ":actor_num_simulation=12:zero_num_parallel_games=4:zero_num_threads=2"
        rel_in = (
            f"relabel_sgf 0 4 4 {sgf_lines[0]}\n"
            "sync\n"
            f"relabel_sgf 1 4 4 {sgf_lines[1]}\n"
            "quit\n"
        )
        rel_proc = subprocess.run(
            [str(exe), "-mode", "relabel", "-conf_file", str(cfg_p), "-conf_str", rel_conf],
            input=rel_in,
            text=True,
            capture_output=True,
            env=ev,
            check=True,
            timeout=60,
        )
        rel_lines = [ln.strip() for ln in rel_proc.stdout.splitlines() if ln.strip()]
        assert "RELABEL_SYNC" in rel_lines and rel_lines[-1] == "RELABEL_DONE", f"Bad relabel barriers: {rel_lines}"
        rel_map = {}
        for ln in rel_lines:
            if ln.startswith("RELABEL "):
                parts = ln.split(" ", 6)
                rel_map[(int(parts[1]), int(parts[2]), int(parts[3]))] = (parts[4], float(parts[5]), parts[6])
        assert (0, 4, 1) in rel_map and (0, 4, 2) in rel_map and (1, 4, 1) in rel_map
        assert ":" in rel_map[(0, 4, 1)][2] and rel_map[(0, 4, 1)][1] > 0.05 and rel_map[(0, 4, 2)][1] < -0.05

        # 2. End-to-end distill_mcts200.py: multi-worker batched relabel -> hard & soft + antisym train
        data_npz = tmp / "relabel_data.npz"
        subprocess.run(
            [
                sys.executable, str(distill_py),
                "--stage", "relabel",
                "--relabel-mode", "relabel",
                "--cfg", str(cfg_p),
                "--sgf-dir", str(sgf_dir),
                "--teacher-pt", str(pt_path),
                "--data-npz", str(data_npz),
                "--num-games", "3",
                "--chunk-games", "2",
                "--tick-stride", "8",
                "--min-tick", "4",
                "--sims", "8",
                "--k-root", "4",
                "--k-int", "4",
                "--m-gumbel", "4",
                "--workers", "2",
                "--parallel-slots", "4",
                "--sp-threads", "1",
                "--gpu", "-1",
                "--minizero-dir", str(MINIZERO_ROOT),
            ],
            env=ev,
            check=True,
            timeout=90,
        )
        assert data_npz.exists()
        with np.load(str(data_npz)) as z:
            assert len(z["val"]) >= 6
            assert "soft_tgt_cls" in z and "soft_weight" in z
            np.testing.assert_allclose(z["soft_weight"].sum(axis=1), 1.0, atol=1e-4)
            assert int(z["meta_p_cap"][0]) == 20 and int(z["meta_num_pcts"][0]) == 20

        for target_mode, asym in (("hard", "0.0"), ("soft", "0.02")):
            out_pref = tmp / f"distilled_{target_mode}"
            subprocess.run(
                [
                    sys.executable, str(distill_py),
                    "--stage", "train",
                    "--target-mode", target_mode,
                    "--cfg", str(cfg_p),
                    "--data-npz", str(data_npz),
                    "--master-pkl", str(pkl_path),
                    "--out-prefix", str(out_pref),
                    "--steps", "4",
                    "--batch-size", "4",
                    "--antisym-lambda", asym,
                    "--gpu", "-1",
                    "--train-threads", "2",
                    "--minizero-dir", str(MINIZERO_ROOT),
                ],
                env=ev,
                check=True,
                timeout=90,
            )
            assert out_pref.with_suffix(".pkl").exists() and out_pref.with_suffix(".pt").exists()
            loaded = torch.jit.load(str(out_pref.with_suffix(".pt")), map_location="cpu")
            obs_chk = torch.tensor(env.features(), dtype=torch.float32).view(
                1,
                mz_py.get_nn_num_input_channels(),
                mz_py.get_nn_input_channel_height(),
                mz_py.get_nn_input_channel_width(),
            )
            out_chk = loaded(obs_chk)
            assert torch.isfinite(out_chk["value"]).all() and torch.isfinite(out_chk["policy_logit"]).all()


def test_compact_simstate_snapshot_roundtrip_all_modes():
    """Verify 0-ULP roundtrip + 10-tick rollout of compact SimState snapshots across G2, G3, all 7 official G3 modes, deep mode transitions, and atomic rejection."""
    import struct

    base_cfg = str(MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg")
    reset_mode_keys = (
        "env_galcon_rules_profile=g2:env_galcon_game_mode=classic:"
        "env_galcon_map_generator=auto:env_galcon_mode_clock=0.0:"
        "env_galcon_use_mode_timer=false:env_galcon_mcts_fast_spawn=false"
    )
    mode_cases = [
        ("g2_classic_20p", "env_galcon_rules_profile=g2:env_galcon_game_mode=classic:env_galcon_num_planets=20:env_galcon_map_generator=legacy"),
        ("g2_classic_6p", "env_galcon_rules_profile=g2:env_galcon_game_mode=classic:env_galcon_num_planets=6:env_galcon_map_generator=legacy"),
        ("g3_classic_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=classic:env_galcon_num_planets=24:env_galcon_map_generator=auto"),
        ("g3_elim_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=elim:env_galcon_num_planets=24:env_galcon_use_mode_timer=true"),
        ("g3_ffa_28p", "env_galcon_rules_profile=g3:env_galcon_game_mode=ffa:env_galcon_num_planets=28:env_galcon_use_mode_timer=true"),
        ("g3_zap_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=zap:env_galcon_num_planets=24:env_galcon_mode_clock=1.0:env_galcon_use_mode_timer=true"),
        ("g3_king_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=king:env_galcon_num_planets=24:env_galcon_mode_clock=1.0:env_galcon_use_mode_timer=true"),
        ("g3_teams_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=teams:env_galcon_num_planets=24:env_galcon_use_mode_timer=true"),
        ("g3_empires_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=empires:env_galcon_num_planets=24:env_galcon_use_mode_timer=true"),
        ("g3_divide_24p", "env_galcon_rules_profile=g3:env_galcon_game_mode=divide:env_galcon_num_planets=24:env_galcon_mode_clock=1.5:env_galcon_use_mode_timer=true"),
    ]
    try:
        for name, conf_str in mode_cases:
            assert mz_py.load_config_file(base_cfg)
            assert mz_py.load_config_string(reset_mode_keys)
            assert mz_py.load_config_string(conf_str + ":env_galcon_max_episode_steps=200")
            env_ref = mz_py.Environment()
            env_ref.reset_seed(1337)
            env_slot = env_ref.clone_for_search(False)

            planets0 = env_ref.get_planets()
            p1_idx = next(i for i, p in enumerate(planets0) if p["owner"] == 1)
            p2_idx = next(i for i, p in enumerate(planets0) if p["owner"] == 2)
            n_indices = [i for i, p in enumerate(planets0) if p["owner"] == 0]
            if "zap" in name:
                hill_idx = next((i for i, p in enumerate(planets0) if p["production"] >= 199.0), len(planets0) - 1)
            elif "king" in name:
                hill_idx = next((i for i, p in enumerate(planets0) if p["owner"] == 0 and p["production"] <= 0.0), len(planets0) - 1)
            else:
                hill_idx = len(planets0) - 1

            # Deep step horizons to guarantee crossing mode triggers:
            # - Empires: >15.0s (60+ ticks) unlocks shielded/no-enemy-target homes & Voronoi prod
            # - Zap/King: capture hill & hold past 1.0s clock to fire Zap laser (mutating RNG/zap_line_t) or King nuke (mutating king_nuked/fleets)
            if "empires" in name:
                total_ticks = 68
                snap_ticks = (10, 58, 66)
                slot_diverge_ticks = 72
            elif "zap" in name or "king" in name:
                total_ticks = 48
                snap_ticks = (4, 24, 46)
                slot_diverge_ticks = 30
            else:
                total_ticks = 18
                snap_ticks = (1, 9, 17)
                slot_diverge_ticks = 12

            snaps = []
            hill_captured_tick = None
            zap_or_king_triggered = False
            empires_pre_prod = None
            empires_post_prod = None
            empires_pre_nlegal = None
            empires_post_nlegal = None
            empires_closest_neuts = sorted(
                n_indices,
                key=lambda i: (planets0[i]["x"] - planets0[p1_idx]["x"]) ** 2 + (planets0[i]["y"] - planets0[p1_idx]["y"]) ** 2,
            )
            prev_p1_owned = sum(1 for p in planets0 if p["owner"] == 1)
            for t in range(total_ticks):
                if env_ref.is_terminal():
                    break
                p1_toks, p2_toks = [], []
                if "zap" in name or "king" in name:
                    if t in (0, 2, 4, 8):
                        p1_toks = [f"PS{p1_idx}->{hill_idx}@85"]
                    if t in (0, 12, 20) and n_indices:
                        tgt2 = next((i for i in n_indices if i != hill_idx), n_indices[0])
                        p2_toks = [f"PS{p2_idx}->{tgt2}@30"]
                elif "empires" in name:
                    if t in (0, 10, 20, 30) and len(empires_closest_neuts) >= 4:
                        p1_toks = [f"PS{p1_idx}->{empires_closest_neuts[t // 10]}@45"]
                    elif t == 62:
                        # Send toward P2 home after 15s unlock (only legal once shield/no-enemy-target clears)
                        p1_toks = [f"PS{p1_idx}->{p2_idx}@30"]
                elif t % 3 == 0 and n_indices and t < 18:
                    tgt1 = n_indices[t % len(n_indices)]
                    tgt2 = n_indices[(t + 1) % len(n_indices)]
                    p1_toks = [f"PS{p1_idx}->{tgt1}@40"]
                    p2_toks = [f"PS{p2_idx}->{tgt2}@40"]
                elif t == 5:
                    p1_toks = [f"PR0->{p2_idx}"]
                    p2_toks = [f"PR0->{p1_idx}"]
                env_ref.step_simultaneous(p1_toks, p2_toks)
                after_p = env_ref.get_planets()
                if "zap" in name or "king" in name:
                    if hill_captured_tick is None and after_p[hill_idx]["owner"] == 1:
                        hill_captured_tick = t
                    if hill_captured_tick is not None:
                        if "zap" in name and sum(1 for p in after_p if p["owner"] == 1) > prev_p1_owned + 1:
                            zap_or_king_triggered = True
                        if "king" in name and sum(1 for p in after_p if p["owner"] == 2) == 0:
                            zap_or_king_triggered = True
                if "empires" in name:
                    if t == 10:
                        empires_pre_prod = [p["production"] for p in after_p]
                    elif t == 58:
                        empires_pre_nlegal = len(env_ref.legal_actions())
                    elif t == 66:
                        empires_post_prod = [p["production"] for p in after_p]
                        empires_post_nlegal = len(env_ref.legal_actions())
                if t in snap_ticks or env_ref.is_terminal():
                    snap_b = env_ref.save_compact_search_state()
                    assert 0 < len(snap_b) < 32768, f"{name} t={t}: unexpected snapshot size {len(snap_b)}"
                    snaps.append((t, snap_b, env_ref.clone_for_search(True)))

            assert len(snaps) >= 2, f"{name}: expected >=2 snapshots"
            if "empires" in name:
                assert empires_pre_prod is not None and empires_post_prod is not None
                assert empires_post_prod != empires_pre_prod, "Empires failed to mutate Voronoi production"
                assert empires_pre_nlegal is not None and empires_post_nlegal is not None
                assert empires_post_nlegal > empires_pre_nlegal, "Empires failed to unlock shielded/no-enemy-target home after 15s"
            if "zap" in name or "king" in name:
                assert hill_captured_tick is not None, f"{name}: P1 never captured hill {hill_idx}"
                assert zap_or_king_triggered, f"{name}: failed to trigger Zap laser / King nuke within {total_ticks} ticks"

            # Advance env_slot along a divergent trajectory (past divide wall drop / empires 15s unlock)
            for _ in range(slot_diverge_ticks):
                if env_slot.is_terminal():
                    break
                env_slot.step_simultaneous([], [])

            # Restore in reverse order to test rolling backward across mode transitions
            for t, snap_b, expected_env in reversed(snaps):
                assert env_slot.restore_compact_search_state(snap_b), f"{name} t={t}: restore failed"
                assert env_slot.step_count() == expected_env.step_count()
                assert env_slot.turn() == expected_env.turn()
                assert env_slot.is_terminal() == expected_env.is_terminal()
                assert env_slot.eval_score() == expected_env.eval_score()
                assert np.array_equal(env_slot.features(), expected_env.features()), f"{name} t={t}: features mismatch"
                assert env_slot.get_planets() == expected_env.get_planets(), f"{name} t={t}: planets mismatch"
                assert env_slot.get_fleets(True) == expected_env.get_fleets(True), f"{name} t={t}: fleets/units mismatch"
                assert env_slot.legal_actions() == expected_env.legal_actions(), f"{name} t={t}: legal actions mismatch"

                # Roll forward 10 more ticks with sends to verify hidden physics/mode state (next_uid, u_age, slide, mode RNG/timers)
                for k in range(10):
                    if env_slot.is_terminal() or expected_env.is_terminal():
                        break
                    cur_p = expected_env.get_planets()
                    p1s = [i for i, p in enumerate(cur_p) if p["owner"] == 1 and p["ships"] >= 5.0]
                    p2s = [i for i, p in enumerate(cur_p) if p["owner"] == 2 and p["ships"] >= 5.0]
                    t1 = [f"PS{p1s[0]}->{(p1s[0] + 1 + k) % len(cur_p)}@35"] if (p1s and k % 2 == 0) else []
                    t2 = [f"PS{p2s[0]}->{(p2s[0] + 2 + k) % len(cur_p)}@35"] if (p2s and k % 2 == 0) else []
                    env_slot.step_simultaneous(t1, t2)
                    expected_env.step_simultaneous(t1, t2)
                    assert env_slot.is_terminal() == expected_env.is_terminal()
                    assert env_slot.eval_score() == expected_env.eval_score()
                    assert np.array_equal(env_slot.features(), expected_env.features())
                    assert env_slot.get_planets() == expected_env.get_planets()
                    assert env_slot.get_fleets(True) == expected_env.get_fleets(True)

        # Negative/defensive + atomic-rejection checks:
        # Advance env_a with live fleets/units so failed restores must leave every planet, fleet, unit & feature untouched!
        assert mz_py.load_config_file(base_cfg)
        assert mz_py.load_config_string(reset_mode_keys)
        assert mz_py.load_config_string("env_galcon_num_planets=20:env_galcon_map_generator=legacy")
        env_a = mz_py.Environment()
        env_a.reset_seed(42)
        p0 = env_a.get_planets()
        p1_i = next(i for i, p in enumerate(p0) if p["owner"] == 1)
        p2_i = next(i for i, p in enumerate(p0) if p["owner"] == 2)
        n_i = next(i for i, p in enumerate(p0) if p["owner"] == 0)
        valid_snap_t0 = env_a.save_compact_search_state()
        assert len(valid_snap_t0) > 72
        env_a.step_simultaneous([f"PS{p1_i}->{n_i}@45"], [f"PS{p2_i}->{n_i}@45"])
        env_a.step_simultaneous([], [])
        valid_snap = env_a.save_compact_search_state()
        assert len(env_a.get_fleets(True)) >= 2

        # Create cross-mode snapshots with identical n_planets=20 (G3 classic & G3 elim & G3 zap)
        assert mz_py.load_config_string("env_galcon_rules_profile=g3:env_galcon_game_mode=classic:env_galcon_num_planets=20:env_galcon_map_generator=auto")
        env_g3_classic_20 = mz_py.Environment()
        env_g3_classic_20.reset_seed(42)
        snap_g3_classic_20 = env_g3_classic_20.save_compact_search_state()

        assert mz_py.load_config_string("env_galcon_rules_profile=g3:env_galcon_game_mode=elim:env_galcon_num_planets=20:env_galcon_use_mode_timer=true")
        env_g3_elim_20 = mz_py.Environment()
        env_g3_elim_20.reset_seed(42)
        snap_g3_elim_20 = env_g3_elim_20.save_compact_search_state()

        assert mz_py.load_config_string("env_galcon_rules_profile=g3:env_galcon_game_mode=teams:env_galcon_num_planets=20:env_galcon_use_mode_timer=true")
        env_g3_teams_20 = mz_py.Environment()
        env_g3_teams_20.reset_seed(42)
        snap_g3_teams_20 = env_g3_teams_20.save_compact_search_state()

        # Corrupt header fields: bad turn=0, bad done=2, unknown flag bit (0x80), and out-of-bounds fl_unit_count
        bad_turn_snap = bytearray(valid_snap)
        bad_turn_snap[20] = 0  # GalconEnvCompactHeader::turn (offset 20)
        bad_done_snap = bytearray(valid_snap)
        bad_done_snap[21] = 2  # GalconEnvCompactHeader::done (offset 21)
        bad_flags_snap = bytearray(valid_snap)
        bad_flags_snap[24 + 5] |= 0x80  # SimCompactHeader::flags (offset 24+5)
        bad_fleet_bounds_snap = bytearray(valid_snap)
        # Offset to fl_unit_count[0]: 24 (GENV) + 48 (SCMP) + 20*(4+8) planets + 5*nf*4
        nf_a = struct.unpack_from("<i", valid_snap, 24 + 32)[0]
        assert nf_a >= 2
        ucount_off = 24 + 48 + 20 * 12 + 5 * nf_a * 4
        struct.pack_into("<i", bad_fleet_bounds_snap, ucount_off, 999999)

        # Capture exact pre-rejection state of env_a
        before_planets = env_a.get_planets()
        before_fleets = env_a.get_fleets(True)
        before_feats = env_a.features().copy()
        before_step = env_a.step_count()
        before_turn = env_a.turn()

        rejected_inputs = [
            b"",
            valid_snap[:-4],
            valid_snap + b"\x00",
            b"BAD!" + valid_snap[4:],
            bytes(bad_turn_snap),
            bytes(bad_done_snap),
            bytes(bad_flags_snap),
            bytes(bad_fleet_bounds_snap),
            snap_g3_classic_20,  # same n_planets=20, different SLIDE_STATE flag (G3 vs G2)
            snap_g3_elim_20,     # same n_planets=20, different game_mode & flags
        ]
        for bad_buf in rejected_inputs:
            assert not env_a.restore_compact_search_state(bad_buf)
            assert env_a.step_count() == before_step
            assert env_a.turn() == before_turn
            assert env_a.get_planets() == before_planets
            assert env_a.get_fleets(True) == before_fleets
            assert np.array_equal(env_a.features(), before_feats)

        # Cross-mode rejection with identical SIM_COMPACT_FLAG_MODE_TIMERS flags (elim vs teams, same n_planets=20)
        elim_planets_before = env_g3_elim_20.get_planets()
        elim_feats_before = env_g3_elim_20.features().copy()
        assert not env_g3_elim_20.restore_compact_search_state(snap_g3_teams_20)
        assert env_g3_elim_20.get_planets() == elim_planets_before
        assert np.array_equal(env_g3_elim_20.features(), elim_feats_before)

        # Pending half-ply state refuses compact save
        assert env_a.act(0)
        assert env_a.has_pending_action()
        assert env_a.save_compact_search_state() == b""

        # Mismatched planet count refuses restore cleanly
        assert mz_py.load_config_string(reset_mode_keys)
        assert mz_py.load_config_string("env_galcon_num_planets=6:env_galcon_map_generator=legacy")
        env_6p = mz_py.Environment()
        env_6p.reset_seed(42)
        p6_before = env_6p.get_planets()
        assert not env_6p.restore_compact_search_state(valid_snap)
        assert env_6p.get_planets() == p6_before
    finally:
        assert mz_py.load_config_file(base_cfg)
        assert mz_py.load_config_string(reset_mode_keys)


def test_simstate_cache_mcts_bit_exact_parity():
    """Verify 0-ULP bit-for-bit MCTS parity (MINIZERO_DISABLE_SIMSTATE_CACHE=1 vs enabled) across SP, Console (entity + grid CNN, bs=1/4, pending-root, varp, G3 modes, alternating), and -mode relabel (1-thread & 2-thread)."""
    import re
    from minizero.network.py.create_network import create_network

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.exists(), f"Missing binary: {exe}"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cfg_p = tmp / "simstate_cache_test.cfg"
        cfg_p.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
            + "\nnn_num_blocks=1\nnn_num_hidden_channels=32\n"
            + "nn_multiselect_hidden_dim=32\nnn_multiselect_mix_components=2\n"
            + "actor_use_random_rotation_features=false\n"
            + "env_galcon_max_episode_steps=24\n"
        )
        assert mz_py.load_config_file(str(cfg_p))

        torch.manual_seed(789)
        net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=1,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type=mz_py.get_nn_block_type(),
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            multiselect_mix_components=2,
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()
        with torch.no_grad():
            for pname, param in net.named_parameters():
                if any(
                    pname.endswith(suf)
                    for suf in (".out_fc.weight", ".out_fc.bias", ".mix_out.weight", ".mix_out.bias", ".tgt_out.weight", ".tgt_out.bias")
                ):
                    torch.nn.init.normal_(param, mean=0.0, std=0.25)
            net.val_fc2.bias.add_(torch.linspace(-0.3, 0.5, net.val_fc2.bias.numel()))

        pt_path = tmp / "model.pt"
        torch.jit.script(net).save(str(pt_path))

        def make_env(disable_cache: bool) -> dict[str, str]:
            ev = os.environ.copy()
            ev["CUDA_VISIBLE_DEVICES"] = ""
            ev["OMP_NUM_THREADS"] = "1"
            ev["MKL_NUM_THREADS"] = "1"
            ev["MINIZERO_PROFILE_SIMSTATE_CACHE"] = "1"
            if disable_cache:
                ev["MINIZERO_DISABLE_SIMSTATE_CACHE"] = "1"
            else:
                ev.pop("MINIZERO_DISABLE_SIMSTATE_CACHE", None)
            return ev

        def parse_prof(stderr: str) -> dict[str, float]:
            m = re.search(r"\[SIMSTATE_CACHE_PROFILE\](.+)", stderr)
            assert m, f"Missing [SIMSTATE_CACHE_PROFILE] in stderr: {stderr[:300]}"
            return {kv.split("=")[0]: float(kv.split("=")[1]) for kv in m.group(1).strip().split()}

        eval_base = (
            f"nn_file_name={pt_path}:program_quiet=true:program_auto_seed=false:program_seed=42:"
            "actor_use_gumbel=true:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_select_action_by_count=true:actor_select_action_by_softmax_count=false:"
            "actor_sampled_action_size=6:actor_gumbel_sample_size=8"
        )

        # 1. Console bit-exact parity across bs=1/4, pending-root, timeout boundary, varp, G3 modes, alternating
        mid_cmds = (
            "set_seed 101\nstep_sim PS0->2@50 PS1->3@50\nstep_sim PASS PASS\n"
            "reg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n"
        )
        console_cases = [
            ("g2_s48_bs1", f"{eval_base}:actor_num_simulation=48:actor_mcts_think_batch_size=1", mid_cmds, True),
            ("g2_s48_bs4", f"{eval_base}:actor_num_simulation=48:actor_mcts_think_batch_size=4", mid_cmds, True),
            ("pending_root_bs4", f"{eval_base}:actor_num_simulation=32:actor_mcts_think_batch_size=4",
             "set_seed 202\nstep_sim PS0->2@50 PS1->3@50\ngenmove B\nlast_value\ngenmove W\nlast_value\nquit\n", False),
            ("ignore_timeout_false", f"{eval_base}:actor_num_simulation=32:actor_mcts_ignore_timeout=false:env_galcon_max_episode_steps=4", mid_cmds, True),
            ("varp_6to16_bs4", f"{eval_base}:actor_num_simulation=32:actor_mcts_think_batch_size=4:env_galcon_min_planets=6:env_galcon_max_planets_gen=16",
             "set_seed 11\nstep_sim PS0->2@50 PS1->3@50\nreg_genmove B\nset_seed 22\nstep_sim PS0->2@50 PS1->3@50\nreg_genmove W\nquit\n", True),
            ("g3_elim", f"{eval_base}:actor_num_simulation=40:actor_mcts_think_batch_size=2:env_galcon_rules_profile=g3:env_galcon_game_mode=elim:env_galcon_num_planets=24:env_galcon_use_mode_timer=true",
             "set_seed 303\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n", True),
            ("g3_zap", f"{eval_base}:actor_num_simulation=40:actor_mcts_think_batch_size=2:env_galcon_rules_profile=g3:env_galcon_game_mode=zap:env_galcon_num_planets=24:env_galcon_mode_clock=1.5:env_galcon_use_mode_timer=true",
             "set_seed 303\nstep_sim PASS PASS\nstep_sim PASS PASS\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n", True),
            ("g3_empires", f"{eval_base}:actor_num_simulation=40:actor_mcts_think_batch_size=2:env_galcon_rules_profile=g3:env_galcon_game_mode=empires:env_galcon_num_planets=24:env_galcon_use_mode_timer=true",
             "set_seed 303\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n", True),
            ("g3_divide", f"{eval_base}:actor_num_simulation=40:actor_mcts_think_batch_size=2:env_galcon_rules_profile=g3:env_galcon_game_mode=divide:env_galcon_num_planets=24:env_galcon_mode_clock=1.5:env_galcon_use_mode_timer=true",
             "set_seed 303\nstep_sim PASS PASS\nstep_sim PASS PASS\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n", True),
            ("alternating_bs2", f"{eval_base}:actor_num_simulation=32:actor_mcts_think_batch_size=2:env_galcon_simultaneous_moves=false",
             "set_seed 404\ngenmove B\nlast_value\ngenmove W\nlast_value\nquit\n", True),
        ]
        for tag, conf, inp, expect_reduction in console_cases:
            p_off = subprocess.run([str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", conf], input=inp, text=True, capture_output=True, env=make_env(True), check=True, timeout=60)
            p_on = subprocess.run([str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", conf], input=inp, text=True, capture_output=True, env=make_env(False), check=True, timeout=60)
            assert p_on.stdout == p_off.stdout, f"Console {tag} bit-exact mismatch!\nOFF={p_off.stdout}\nON={p_on.stdout}"
            pr_off, pr_on = parse_prof(p_off.stderr), parse_prof(p_on.stderr)
            if expect_reduction:
                assert pr_on["cache_hits"] > 0, f"Console {tag}: expected cache hits > 0"
                assert pr_on["sim_step_calls"] < pr_off["sim_step_calls"] * 0.65, (
                    f"Console {tag}: expected >35% physics call reduction, got {pr_off['sim_step_calls']} -> {pr_on['sim_step_calls']}"
                )

        # Also verify actor_use_simstate_cache=false config parameter matches MINIZERO_DISABLE_SIMSTATE_CACHE=1
        p_cfg_off = subprocess.run(
            [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", f"{eval_base}:actor_num_simulation=48:actor_use_simstate_cache=false"],
            input=mid_cmds, text=True, capture_output=True, env=make_env(False), check=True, timeout=60,
        )
        pr_cfg_off = parse_prof(p_cfg_off.stderr)
        assert pr_cfg_off["cache_hits"] == 0 and pr_cfg_off["cache_saves"] == 0

        # 1b. CNN / grid-mode (env_galcon_obs_mode=grid) console bit-exact parity
        grid_cfg_p = tmp / "grid_simstate_cache.cfg"
        grid_cfg_p.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg").read_text()
            + "\nnn_num_blocks=1\nnn_num_hidden_channels=16\nnn_policy_head_embed_dim=16\n"
            + "actor_use_random_rotation_features=false\nenv_galcon_max_episode_steps=24\n"
        )
        grid_net = AlphaZeroNetwork(
            game_name="galcon_6p_8x8",
            num_input_channels=78,
            input_channel_height=8,
            input_channel_width=8,
            num_hidden_channels=16,
            hidden_channel_height=8,
            hidden_channel_width=8,
            num_blocks=1,
            action_size=4097,
            num_value_hidden_channels=64,
            discrete_value_size=1,
            norm_type="LN",
            block_type="global_pool",
            policy_head_type="factored_spatial",
            policy_head_embed_dim=16,
        ).eval()
        with torch.no_grad():
            for pname, param in grid_net.named_parameters():
                if "policy" in pname:
                    torch.nn.init.normal_(param, mean=0.0, std=0.15)
        grid_pt_path = tmp / "grid_model.pt"
        torch.jit.script(grid_net).save(str(grid_pt_path))
        grid_conf = (
            f"nn_file_name={grid_pt_path}:program_quiet=true:program_auto_seed=false:program_seed=42:"
            "actor_use_gumbel=true:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
            "actor_use_random_rotation_features=false:actor_select_action_by_count=true:"
            "actor_select_action_by_softmax_count=false:actor_num_simulation=40:"
            "actor_gumbel_sample_size=8:actor_mcts_think_batch_size=2"
        )
        grid_cmds = "set_seed 101\nstep_sim PASS PASS\nreg_genmove B\nlast_value\nreg_genmove W\nlast_value\nquit\n"
        gp_off = subprocess.run([str(exe), "-mode", "console", "-conf_file", str(grid_cfg_p), "-conf_str", grid_conf], input=grid_cmds, text=True, capture_output=True, env=make_env(True), check=True, timeout=60)
        gp_on = subprocess.run([str(exe), "-mode", "console", "-conf_file", str(grid_cfg_p), "-conf_str", grid_conf], input=grid_cmds, text=True, capture_output=True, env=make_env(False), check=True, timeout=60)
        assert gp_on.stdout == gp_off.stdout, f"Console grid CNN bit-exact mismatch!\nOFF={gp_off.stdout}\nON={gp_on.stdout}"
        gpr_off, gpr_on = parse_prof(gp_off.stderr), parse_prof(gp_on.stderr)
        assert gpr_on["cache_hits"] > 0 and gpr_on["sim_step_calls"] < gpr_off["sim_step_calls"] * 0.65

        # 2. CPU SP bit-exact parity (4 PCR+noise games, deterministic 1-thread)
        sp_conf = (
            f"nn_file_name={pt_path}:program_quiet=true:program_auto_seed=false:program_seed=55:"
            "zero_num_parallel_games=4:zero_num_threads=1:"
            "actor_use_playout_cap_randomization=true:actor_pcr_full_search_prob=0.5:"
            "actor_pcr_full_simulations=32:actor_pcr_fast_simulations=8:"
            "actor_use_gumbel_noise=true:env_galcon_max_episode_steps=16"
        )
        sp_out = {}
        for disable in (True, False):
            proc = subprocess.Popen([str(exe), "-mode", "sp", "-conf_file", str(cfg_p), "-conf_str", sp_conf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=make_env(disable))
            try:
                proc.stdin.write("reset_actors\nstart\n")
                proc.stdin.flush()
                games = []
                for ln in proc.stdout:
                    if ln.startswith("SelfPlay "):
                        games.append(ln.strip())
                        if len(games) >= 4:
                            break
                proc.stdin.write("quit\n")
                proc.stdin.flush()
                serr = proc.stderr.read()
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            assert len(games) == 4
            sp_out[disable] = (games, parse_prof(serr))
        assert sp_out[True][0] == sp_out[False][0], "SP bit-exact SGF mismatch!"
        assert sp_out[False][1]["cache_hits"] > 0 and sp_out[False][1]["sim_step_calls"] < sp_out[True][1]["sim_step_calls"] * 0.65

        # 3. -mode relabel bit-exact parity:
        # 3a. Entity multiselect (S=48, 4 parallel slots, 1-thread deterministic)
        sgfs = [g[g.find("(;") : g.rfind(")") + 1] for g in sp_out[False][0][:2]]
        rel_in = f"relabel_sgf 0 4 4 {sgfs[0]}\nrelabel_sgf 1 4 4 {sgfs[1]}\nflush\n"
        rel_conf = f"{eval_base}:actor_num_simulation=48:zero_num_parallel_games=4:zero_num_threads=1"
        r_off = subprocess.run([str(exe), "-mode", "relabel", "-conf_file", str(cfg_p), "-conf_str", rel_conf], input=rel_in, text=True, capture_output=True, env=make_env(True), check=True, timeout=60)
        r_on = subprocess.run([str(exe), "-mode", "relabel", "-conf_file", str(cfg_p), "-conf_str", rel_conf], input=rel_in, text=True, capture_output=True, env=make_env(False), check=True, timeout=60)
        lines_off = sorted(ln.strip() for ln in r_off.stdout.splitlines() if ln.startswith("RELABEL "))
        lines_on = sorted(ln.strip() for ln in r_on.stdout.splitlines() if ln.startswith("RELABEL "))
        assert len(lines_on) >= 4 and lines_on == lines_off, "Relabel (entity 1-thread) bit-exact mismatch!"
        pr_r_off, pr_r_on = parse_prof(r_off.stderr), parse_prof(r_on.stderr)
        assert pr_r_on["cache_hits"] > 0 and pr_r_on["sim_step_calls"] < pr_r_off["sim_step_calls"] * 0.55

        # 3b. 2-thread concurrent -mode relabel parity (Grid CNN, RNG-free across 2 worker threads)
        # Note: dynamic 2-thread pushBack() order can permute NN batch rows and cause 1e-6 oneDNN Conv2d ULP rounding,
        # so verify exact move & candidate-set parity and <=1e-5 value/policy agreement (plus exact 0-ULP at 1 thread).
        grid_sgf_0 = "(;GM[galcon_6p_8x8]SD[101];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0])"
        grid_sgf_1 = "(;GM[galcon_6p_8x8]SD[202];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0];B[0];W[0])"
        grid_rel_in = f"relabel_sgf 0 2 2 {grid_sgf_0}\nrelabel_sgf 1 2 2 {grid_sgf_1}\nflush\n"
        grid_rel_conf = (
            f"nn_file_name={grid_pt_path}:program_quiet=true:program_auto_seed=false:program_seed=42:"
            "actor_use_gumbel=true:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
            "actor_use_random_rotation_features=false:actor_select_action_by_count=true:"
            "actor_select_action_by_softmax_count=false:actor_num_simulation=40:"
            "actor_gumbel_sample_size=8:zero_num_parallel_games=4:zero_num_threads=2"
        )
        gr_off = subprocess.run([str(exe), "-mode", "relabel", "-conf_file", str(grid_cfg_p), "-conf_str", grid_rel_conf], input=grid_rel_in, text=True, capture_output=True, env=make_env(True), check=True, timeout=60)
        gr_on = subprocess.run([str(exe), "-mode", "relabel", "-conf_file", str(grid_cfg_p), "-conf_str", grid_rel_conf], input=grid_rel_in, text=True, capture_output=True, env=make_env(False), check=True, timeout=60)

        def _parse_relabel(stdout: str):
            out = {}
            for ln in stdout.splitlines():
                if not ln.startswith("RELABEL "):
                    continue
                parts = ln.strip().split(" ", 6)
                key = (int(parts[1]), int(parts[2]), int(parts[3]))
                pol = {kv.split(":")[0]: float(kv.split(":")[1]) for kv in parts[6].split(",") if ":" in kv}
                out[key] = (parts[4], float(parts[5]), pol)
            return out

        gmap_off, gmap_on = _parse_relabel(gr_off.stdout), _parse_relabel(gr_on.stdout)
        assert len(gmap_on) >= 8 and set(gmap_on.keys()) == set(gmap_off.keys())
        for key, (act_on, val_on, pol_on) in gmap_on.items():
            act_off, val_off, pol_off = gmap_off[key]
            assert act_on == act_off, f"Relabel 2-thread {key} action mismatch: {act_on} vs {act_off}"
            assert abs(val_on - val_off) <= 1e-5, f"Relabel 2-thread {key} value mismatch: {val_on} vs {val_off}"
            assert set(pol_on.keys()) == set(pol_off.keys()), f"Relabel 2-thread {key} policy keys mismatch"
            for ak, pv_on in pol_on.items():
                assert abs(pv_on - pol_off[ak]) <= 1e-5, f"Relabel 2-thread {key} policy[{ak}] mismatch: {pv_on} vs {pol_off[ak]}"
        gpr_r_off, gpr_r_on = parse_prof(gr_off.stderr), parse_prof(gr_on.stderr)
        assert gpr_r_on["cache_hits"] > 0 and gpr_r_on["sim_step_calls"] < gpr_r_off["sim_step_calls"] * 0.55


def test_galcon_mcts_fast_spawn_flag_isolation_and_console_parity():
    """Verify env_galcon_mcts_fast_spawn defaults false (100% exact G3) and when true flips
    use_g3_fleet_spawn=0 ONLY inside MCTS lookahead clones (cloneForSearch / copyForSearchFrom)
    while normal copy/operator= and the outer real GalconEnv always keep 100% exact G3 spawn."""
    from galcon_bot_arena.sim.sim import GalconSim, SendOrder
    from minizero.network.py.create_network import create_network

    try:
        # 1. Default value must be false
        assert mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"))
        assert mz_py.get_env_galcon_mcts_fast_spawn() is False

        base_g3_conf = (
            "env_galcon_obs_mode=entity:env_galcon_rules_profile=g3:env_galcon_game_mode=elim:"
            "env_galcon_num_planets=20:env_galcon_max_planets=20:env_galcon_enable_multiselect=true:"
            "env_galcon_simultaneous_moves=true:env_galcon_feature_version=7"
        )

        # Helper: pick a deterministic large legal multiselect send for both players on tick 0
        def _tick0_ms_tokens(env):
            planets = env.get_planets()
            p1_h = next(i for i, p in enumerate(planets) if p["owner"] == 1)
            p2_h = next(i for i, p in enumerate(planets) if p["owner"] == 2)
            n0 = next(i for i, p in enumerate(planets) if p["owner"] == 0)
            n1 = next(i for i, p in enumerate(planets) if p["owner"] == 0 and i != n0)
            # 50% of 100-ship home => 50 ships (29 physical units), clearly distinct between G3 settle vs G2 spiral
            return f"MS{n0}_50_{1 << p1_h:x}_0", f"MS{n1}_50_{1 << p2_h:x}_0"

        # 2. When env_galcon_mcts_fast_spawn=false: outer env AND both search-clone paths stay 100% bit-exact G3
        assert mz_py.load_config_string(base_g3_conf + ":env_galcon_mcts_fast_spawn=false")
        assert mz_py.get_env_galcon_mcts_fast_spawn() is False
        env_exact = mz_py.Environment()
        env_exact.reset_seed(12345)
        assert env_exact.is_g3_rules() is True
        assert env_exact.is_mcts_fast_spawn() is False
        assert env_exact.uses_g3_fleet_spawn() is True

        clone_exact = env_exact.clone_for_search(False)
        assert clone_exact.uses_g3_fleet_spawn() is True

        reused_exact = env_exact.clone_for_search(False)
        reused_exact.copy_for_search_from(env_exact, False)
        assert reused_exact.uses_g3_fleet_spawn() is True

        tok_b, tok_w = _tick0_ms_tokens(env_exact)

        # 3. When env_galcon_mcts_fast_spawn=true: outer real env AND normal copy/operator= MUST keep exact G3,
        #    while cloneForSearch() and copyForSearchFrom() flip use_g3_fleet_spawn=0 ONLY on search clones!
        assert mz_py.load_config_string(base_g3_conf + ":env_galcon_mcts_fast_spawn=true")
        assert mz_py.get_env_galcon_mcts_fast_spawn() is True
        env_fast = mz_py.Environment()
        env_fast.reset_seed(12345)
        assert env_fast.is_g3_rules() is True
        assert env_fast.is_mcts_fast_spawn() is True
        assert env_fast.uses_g3_fleet_spawn() is True  # Outer real game MUST keep exact G3 spawn!

        # (a) Regression test: normal copy ctor & operator= (e.g. BaseActor::setEnvironment) MUST keep exact G3!
        copied_outer = env_fast.copy()
        assert copied_outer.is_mcts_fast_spawn() is True
        assert copied_outer.uses_g3_fleet_spawn() is True

        assigned_outer = mz_py.Environment()
        assigned_outer.reset_seed(999)
        assigned_outer.assign_from(env_fast)
        assert assigned_outer.is_mcts_fast_spawn() is True
        assert assigned_outer.uses_g3_fleet_spawn() is True

        # Even assigning env_fast onto an already-flipped search clone restores exact G3 via operator=!
        flipped_then_assigned = env_fast.clone_for_search(False)
        assert flipped_then_assigned.uses_g3_fleet_spawn() is False
        flipped_then_assigned.assign_from(env_fast)
        assert flipped_then_assigned.uses_g3_fleet_spawn() is True

        # (b) Search clones: cloneForSearch(), same-config_generation_ repeated copyForSearchFrom(),
        #     and reverse restoration copyForSearchFrom(env_exact) (False -> True)!
        clone_fast = env_fast.clone_for_search(False)
        assert clone_fast.uses_g3_fleet_spawn() is False
        assert env_fast.uses_g3_fleet_spawn() is True

        # Repeated same-config_generation_ copy_for_search_from(env_fast) stays False (and leaves outer True)
        for _ in range(3):
            clone_fast.copy_for_search_from(env_fast, False)
            assert clone_fast.uses_g3_fleet_spawn() is False
            assert env_fast.uses_g3_fleet_spawn() is True

        # Reverse restoration: copy_for_search_from(env_exact) restores True on a previously-False clone!
        clone_fast.copy_for_search_from(env_exact, False)
        assert clone_fast.uses_g3_fleet_spawn() is True
        # And flipping back via copy_for_search_from(env_fast) sets False again!
        clone_fast.copy_for_search_from(env_fast, False)
        assert clone_fast.uses_g3_fleet_spawn() is False

        reused_fast = env_exact.clone_for_search(False)
        assert reused_fast.uses_g3_fleet_spawn() is True
        reused_fast.copy_for_search_from(env_fast, False)
        assert reused_fast.uses_g3_fleet_spawn() is False
        assert env_fast.uses_g3_fleet_spawn() is True

        # Step outer envs (exact, fast, copied_outer, assigned_outer): ALL must be 100% bit-for-bit identical!
        assert env_exact.act_str(1, tok_b) and env_exact.act_str(2, tok_w)
        assert clone_exact.act_str(1, tok_b) and clone_exact.act_str(2, tok_w)
        assert reused_exact.act_str(1, tok_b) and reused_exact.act_str(2, tok_w)
        assert env_fast.act_str(1, tok_b) and env_fast.act_str(2, tok_w)
        assert copied_outer.act_str(1, tok_b) and copied_outer.act_str(2, tok_w)
        assert assigned_outer.act_str(1, tok_b) and assigned_outer.act_str(2, tok_w)
        assert flipped_then_assigned.act_str(1, tok_b) and flipped_then_assigned.act_str(2, tok_w)

        fl_outer_exact = env_exact.get_fleets(True)
        assert len(fl_outer_exact) == 2
        assert fl_outer_exact == clone_exact.get_fleets(True) == reused_exact.get_fleets(True)
        assert fl_outer_exact == env_fast.get_fleets(True)
        assert fl_outer_exact == copied_outer.get_fleets(True)
        assert fl_outer_exact == assigned_outer.get_fleets(True)
        assert fl_outer_exact == flipped_then_assigned.get_fleets(True)
        assert env_fast.get_planets() == env_exact.get_planets()

        # Step fast search clones: match each other bit-for-bit, keep exact G3 unit count & ships,
        # and differ in spawned unit placement from exact G3 settle!
        assert clone_fast.act_str(1, tok_b) and clone_fast.act_str(2, tok_w)
        assert reused_fast.act_str(1, tok_b) and reused_fast.act_str(2, tok_w)
        fl_clone_fast = clone_fast.get_fleets(True)
        assert fl_clone_fast == reused_fast.get_fleets(True)
        assert len(fl_clone_fast) == 2
        for f_ex, f_fs in zip(fl_outer_exact, fl_clone_fast):
            assert f_ex["num_units"] == f_fs["num_units"] == 29
            assert abs(f_ex["ships"] - f_fs["ships"]) < 1e-12
            assert f_ex["units"] != f_fs["units"], "Expected fast-spawn search clone to use G2 spiral, not G3 settle"

        # (d) Tier 1 spawn boundary sizes: parts = 1, 24, 25, 64, 65, 512, 513 (exercises insertion-sort cutoff,
        #     <=64 small stack, 65..512 medium stack, and >512 heap fallback) verified vs pure-Python G3 GalconSim!
        assert mz_py.load_config_string(base_g3_conf + ":env_galcon_mcts_fast_spawn=false")
        b_env = mz_py.Environment()
        for target_parts in (1, 24, 25, 64, 65, 512, 513):
            send_ships = (float(target_parts) + 0.25) if target_parts <= 17 else (
                0.5 * ((target_parts * target_parts) / 17.0 + ((target_parts + 1) * (target_parts + 1)) / 17.0)
            )
            b_env.reset_with_planets(
                [1, 2],
                [1, 2],
                [send_ships, 100.0],
                [-120.0, 140.0],
                [-35.0, 55.0],
                [100.0, 100.0],
                [18.0, 18.0],
                seed=target_parts,
            )
            assert b_env.act_str(1, "MS1_100_1_0") and b_env.act_str(2, "PASS")
            mz_fls = b_env.get_fleets(True)
            assert len(mz_fls) == 1
            mf = mz_fls[0]
            assert mf["num_units"] == target_parts
            assert math.isfinite(mf["x"]) and math.isfinite(mf["y"]) and math.isfinite(mf["radius"])

            # Cross-check bit-tight parity against pure-Python G3 GalconSim (use_cpp=False)
            py_sim = GalconSim(
                [
                    ArenaPlanet(1, 1, send_ships, -120.0, -35.0, 100.0, 18.0),
                    ArenaPlanet(2, 2, 100.0, 140.0, 55.0, 100.0, 18.0),
                ],
                rules_profile="g3_standard",
                tick_dt=0.25,
                physics_substeps=5,
                use_cpp=False,
            )
            py_sim.next_fleet_id = mf["id"]
            py_sim.step({1: [SendOrder(1, 2, 100.0)]})
            assert len(py_sim.fleets) == 1
            pf = next(iter(py_sim.fleets.values()))
            assert pf.num_units == target_parts
            assert abs(mf["x"] - pf.x) < 1e-12 and abs(mf["y"] - pf.y) < 1e-12
            assert abs(mf["radius"] - pf.radius) < 1e-12
            for mu, pu in zip(mf["units"], pf.units):
                assert abs(mu[0] - pu[0]) < 1e-12 and abs(mu[1] - pu[1]) < 1e-12

        # (c) End-to-end CPU-only -mode console test:
        #     Verifies post-reg_genmove outer-env state (showboard + eval_value after another step_sim)
        #     is 100% identical between env_galcon_mcts_fast_spawn=false and true!
        exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
        assert exe.exists()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cfg_p = tmp / "g3_fast_spawn.cfg"
            cfg_p.write_text(
                (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
                + "\nnn_num_blocks=1\nnn_num_hidden_channels=32\n"
                + "nn_multiselect_hidden_dim=32\nnn_multiselect_mix_components=2\n"
                + "env_galcon_rules_profile=g3\nenv_galcon_game_mode=elim\n"
                + "actor_use_random_rotation_features=false\n"
            )
            assert mz_py.load_config_file(str(cfg_p))
            torch.manual_seed(77)
            net = create_network(
                game_name=mz_py.get_game_name(),
                num_input_channels=mz_py.get_nn_num_input_channels(),
                input_channel_height=mz_py.get_nn_input_channel_height(),
                input_channel_width=mz_py.get_nn_input_channel_width(),
                num_hidden_channels=32,
                hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
                hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
                num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
                num_blocks=1,
                action_size=mz_py.get_nn_action_size(),
                num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
                discrete_value_size=1,
                network_type_name=mz_py.get_nn_type_name(),
                block_type=mz_py.get_nn_block_type(),
                policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
                num_send_pcts=mz_py.get_nn_num_send_pcts(),
                pair_action_size=mz_py.get_nn_pair_action_size(),
                max_planets=mz_py.get_env_galcon_max_planets(),
                max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
                use_aux_heads=True,
                enable_multiselect=True,
                multiselect_hidden_dim=32,
                multiselect_mix_components=2,
                num_value_bins=mz_py.get_nn_num_value_bins(),
                margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
                feature_version=int(mz_py.get_env_galcon_feature_version()),
            ).eval()
            pt_p = tmp / "tiny_g3.pt"
            torch.jit.script(net).save(str(pt_p))

            ev = os.environ.copy()
            ev["CUDA_VISIBLE_DEVICES"] = ""
            ev["OMP_NUM_THREADS"] = "1"
            ev["MKL_NUM_THREADS"] = "1"

            cmds = (
                "set_seed 12345\n"
                f"step_sim {tok_b} {tok_w}\n"
                "reg_genmove B\n"
                "last_value\n"
                "reg_genmove W\n"
                "last_value\n"
                f"step_sim {tok_b} {tok_w}\n"
                "eval_value\n"
                "showboard\n"
                "quit\n"
            )
            common_conf = (
                f"nn_file_name={pt_p}:program_quiet=true:program_auto_seed=false:program_seed=9:"
                "actor_num_simulation=16:actor_sampled_action_size=4:actor_gumbel_sample_size=4:"
                "actor_use_gumbel=true:actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
                "actor_use_playout_cap_randomization=false:actor_multiselect_prop_draw_mode=1"
            )

            def _run_console(flag: str):
                proc = subprocess.run(
                    [
                        str(exe), "-mode", "console",
                        "-conf_file", str(cfg_p),
                        "-conf_str", common_conf + f":env_galcon_mcts_fast_spawn={flag}",
                    ],
                    input=cmds,
                    text=True,
                    capture_output=True,
                    env=ev,
                    check=True,
                    timeout=60,
                )
                blocks = [b.strip() for b in proc.stdout.split("\n\n") if b.strip().startswith("=")]
                assert len(blocks) >= 9, f"Unexpected console output for flag={flag}: {proc.stdout}\n{proc.stderr}"
                return blocks

            blk_false = _run_console("false")
            blk_true = _run_console("true")
            blk_false_rep = _run_console("false")
            assert blk_false_rep == blk_false

            for blk in (blk_false, blk_true):
                v_b = float(blk[3].lstrip("= ").strip().split()[0])
                v_w = float(blk[5].lstrip("= ").strip().split()[0])
                assert math.isfinite(v_b) and math.isfinite(v_w)

            # Outer-env post-reg_genmove eval_value (blk[7]) and showboard (blk[8]) MUST be 100% identical!
            assert blk_true[7] == blk_false[7], f"Outer eval_value drifted after reg_genmove: {blk_true[7]} vs {blk_false[7]}"
            assert blk_true[8] == blk_false[8], f"Outer showboard drifted after reg_genmove:\n{blk_true[8]}\nvs\n{blk_false[8]}"
    finally:
        mz_py.load_config_string("env_galcon_mcts_fast_spawn=false")


def test_cuda_graphs_bf16_pure_parity_and_reload():
    """Verify CUDA Graphs + bf16_pure default across M=1/tf_mix2/tf_mix4 + non-multiselect pct_head,
    zero/mixed/full fleets, need_policy=true/false, padded/exact/capped batch buckets, TF32,
    nn_entity_slice_mode=none, cg_max_graphs overflow fallback, load_model reload, and >=98% BF16 top-1 agreement."""
    import re
    import select
    from minizero.network.py.create_network import create_network

    exe = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert exe.exists(), f"Missing binary: {exe}"

    def _make_modern_ms_model(tmpdir: Path, name: str, n_mix: int, seed: int, val_bias_slope: float = 1.0) -> tuple[Path, Path]:
        cfg_p = tmpdir / f"{name}.cfg"
        cfg_p.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
            + "\nnn_num_blocks=2\nnn_num_hidden_channels=32\n"
            + f"nn_multiselect_hidden_dim=32\nnn_multiselect_mix_components={n_mix}\n"
            + "actor_use_random_rotation_features=false\n"
            + "env_galcon_max_episode_steps=40\n"
        )
        assert mz_py.load_config_file(str(cfg_p))
        torch.manual_seed(seed)
        net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type=mz_py.get_nn_block_type(),
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=True,
            enable_multiselect=True,
            multiselect_hidden_dim=32,
            multiselect_mix_components=n_mix,
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()
        with torch.no_grad():
            for pname, param in net.named_parameters():
                if pname.endswith(".tgt_out.weight"):
                    torch.nn.init.normal_(param, mean=0.0, std=1.2)
                elif any(
                    pname.endswith(suf)
                    for suf in (
                        ".out_fc.weight", ".out_fc.bias", ".mix_out.weight", ".mix_out.bias",
                        ".tgt_out.bias", ".pass_fc2.weight", ".pass_fc2.bias",
                        ".out_proj.weight", ".w3.weight",
                    )
                ):
                    torch.nn.init.normal_(param, mean=0.0, std=0.35)
            # Clear categorical value slope so Model A (> +0.2) and Model B (< -0.2) have opposite sign!
            net.val_fc2.bias.add_(torch.linspace(-1.5, 1.5, net.val_fc2.bias.numel()) * val_bias_slope)
        pt_p = tmpdir / f"{name}.pt"
        torch.jit.script(net).save(str(pt_p))
        return cfg_p, pt_p

    def _make_fast_pct_model(tmpdir: Path, name: str, seed: int) -> tuple[Path, Path]:
        cfg_p = tmpdir / f"{name}.cfg"
        cfg_p.write_text(
            (MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg").read_text()
            + "\nnn_block_type=entity_transformer_fast\nnn_num_blocks=2\nnn_num_hidden_channels=32\n"
            + "env_galcon_enable_multiselect=false\nenv_galcon_enable_fleet_redirection=true\n"
            + "env_galcon_num_send_pcts=20\nnn_pct_head_hidden_dim=32\n"
            + "actor_use_random_rotation_features=false\nenv_galcon_max_episode_steps=40\n"
        )
        assert mz_py.load_config_file(str(cfg_p))
        torch.manual_seed(seed)
        net = create_network(
            game_name=mz_py.get_game_name(),
            num_input_channels=mz_py.get_nn_num_input_channels(),
            input_channel_height=mz_py.get_nn_input_channel_height(),
            input_channel_width=mz_py.get_nn_input_channel_width(),
            num_hidden_channels=32,
            hidden_channel_height=mz_py.get_nn_hidden_channel_height(),
            hidden_channel_width=mz_py.get_nn_hidden_channel_width(),
            num_action_feature_channels=mz_py.get_nn_num_action_feature_channels(),
            num_blocks=2,
            action_size=mz_py.get_nn_action_size(),
            num_value_hidden_channels=mz_py.get_nn_num_value_hidden_channels(),
            discrete_value_size=1,
            network_type_name=mz_py.get_nn_type_name(),
            block_type="entity_transformer_fast",
            policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
            num_send_pcts=mz_py.get_nn_num_send_pcts(),
            pair_action_size=mz_py.get_nn_pair_action_size(),
            pct_head_hidden_dim=32,
            max_planets=mz_py.get_env_galcon_max_planets(),
            max_fleets_per_side=mz_py.get_env_galcon_max_fleets_per_side(),
            use_aux_heads=False,
            enable_multiselect=False,
            num_value_bins=mz_py.get_nn_num_value_bins(),
            margin_utility_weight=float(mz_py.get_nn_margin_utility_weight()),
            feature_version=int(mz_py.get_env_galcon_feature_version()),
        ).eval()
        with torch.no_grad():
            for pname, param in net.named_parameters():
                if any(pname.endswith(s) for s in (".out_fc.weight", ".out_fc.bias", ".pass_fc2.weight", ".send_dst_proj.weight")):
                    torch.nn.init.normal_(param, mean=0.0, std=0.25)
        pt_p = tmpdir / f"{name}.pt"
        torch.jit.script(net).save(str(pt_p))
        return cfg_p, pt_p

    def _parse_relabel(stdout_txt: str) -> dict[tuple[int, int, int], tuple[str, float, str]]:
        m = {}
        for ln in stdout_txt.splitlines():
            if ln.startswith("RELABEL "):
                parts = ln.strip().split(" ", 6)
                m[(int(parts[1]), int(parts[2]), int(parts[3]))] = (parts[4], float(parts[5]), parts[6])
        return m

    def _readline_timeout(stream, deadline: float) -> str:
        rem = max(0.0, deadline - time.monotonic())
        if rem <= 0.0:
            raise TimeoutError("Timed out reading stdout from child process")
        rlist, _, _ = select.select([stream], [], [], rem)
        if not rlist:
            raise TimeoutError("Timed out waiting for line from child process")
        return stream.readline()

    try:
        with tempfile.TemporaryDirectory(prefix="mz_cg_bf16_test_") as td:
            tmp = Path(td)
            cfg_m1, pt_m1 = _make_modern_ms_model(tmp, "m1", 1, seed=101, val_bias_slope=0.5)
            cfg_m2_a, pt_m2_a = _make_modern_ms_model(tmp, "m2_a", 2, seed=202, val_bias_slope=1.5)
            _, pt_m2_b = _make_modern_ms_model(tmp, "m2_b", 2, seed=303, val_bias_slope=-1.5)
            cfg_m4, pt_m4 = _make_modern_ms_model(tmp, "m4", 4, seed=404, val_bias_slope=0.5)
            cfg_fast_pct, pt_fast_pct = _make_fast_pct_model(tmp, "fast_pct", seed=505)

            # Build 6 SGFs covering 0-fleet, mixed zero-fleet (P1-only / P2-only), and full-fleet ticks
            assert mz_py.load_config_file(str(cfg_m2_a))
            env = mz_py.Environment()
            sgf_lines = []
            for seed in range(500, 506):
                env.reset_seed(seed)
                pls = env.get_planets()
                p1_h = next(i for i, p in enumerate(pls) if p["owner"] == 1)
                p2_h = next(i for i, p in enumerate(pls) if p["owner"] == 2)
                neuts = [i for i, p in enumerate(pls) if p["owner"] == 0]
                nodes = [
                    (f"MS{neuts[0]}_40_{1 << p1_h:x}_0", "PASS"),
                    ("PASS", f"MS{neuts[1]}_40_{1 << p2_h:x}_0"),
                    (f"MS{neuts[2]}_30_{1 << p1_h:x}_0", f"MS{neuts[3]}_30_{1 << p2_h:x}_0"),
                    (f"MS{p2_h}_25_{1 << p1_h:x}_0", f"MS{p1_h}_25_{1 << p2_h:x}_0"),
                    ("PASS", "PASS"),
                    ("PASS", "PASS"),
                    ("PASS", "PASS"),
                ]
                body = "".join(f";B[{b}];W[{w}]" for b, w in nodes)
                sgf_lines.append(f"(;GM[galcon]SD[{seed}]{body})")

            # 1. CPU-only regression check across M=1, tf_mix2, tf_mix4, and entity_transformer_fast+pct_head
            ev_cpu = os.environ.copy()
            ev_cpu["CUDA_VISIBLE_DEVICES"] = ""
            ev_cpu["OMP_NUM_THREADS"] = "1"
            ev_cpu["MKL_NUM_THREADS"] = "1"
            for cfg_p, pt_p in ((cfg_m1, pt_m1), (cfg_m2_a, pt_m2_a), (cfg_m4, pt_m4), (cfg_fast_pct, pt_fast_pct)):
                res_cpu = subprocess.run(
                    [
                        str(exe), "-mode", "console", "-conf_file", str(cfg_p),
                        "-conf_str", f"nn_file_name={pt_p}:program_quiet=true:actor_num_simulation=2:actor_use_gumbel_noise=false",
                    ],
                    input="set_seed 500\neval_value B\ngenmove B\nquit\n",
                    text=True, capture_output=True, env=ev_cpu, check=True, timeout=30,
                )
                outs = [ln.lstrip("= ").strip() for ln in res_cpu.stdout.splitlines() if ln.startswith("= ")]
                assert len(outs) >= 3 and math.isfinite(float(outs[1]))

            def _gpu_env(**extra: str) -> dict[str, str]:
                ev = os.environ.copy()
                ev["PATH"] = "/usr/lib/wsl/lib:" + ev.get("PATH", "")
                ev["CUDA_VISIBLE_DEVICES"] = "0"
                ev["OMP_NUM_THREADS"] = "1"
                ev["MKL_NUM_THREADS"] = "1"
                for k in (
                    "MINIZERO_SP_PRECISION", "MINIZERO_SP_FP32", "MINIZERO_SP_TF32",
                    "MINIZERO_SP_BF16", "MINIZERO_DISABLE_CUDA_GRAPHS", "MINIZERO_CG_MIN_BATCH",
                    "MINIZERO_CG_MAX_BATCH", "MINIZERO_CG_MAX_GRAPHS", "MINIZERO_PINNED_TRANSFER",
                    "MINIZERO_SP_LOG_BACKEND",
                ):
                    ev.pop(k, None)
                ev.update(extra)
                return ev

            # Probe GPU availability & compute capability in a short child subprocess so parent pytest NEVER opens a CUDA context!
            probe = subprocess.run(
                [
                    sys.executable, "-c",
                    "import torch; ok = torch.cuda.is_available(); "
                    "cap = torch.cuda.get_device_capability(0) if ok else (0, 0); "
                    "print(int(ok), cap[0], cap[1])",
                ],
                text=True, capture_output=True, env=_gpu_env(), check=True, timeout=30,
            )
            has_cuda_i, sm_major, sm_minor = (int(x) for x in probe.stdout.strip().split())
            if not has_cuda_i:
                pytest.skip("CUDA unavailable; skipping GPU CUDA Graph / bf16_pure checks")
            is_sm80_plus = (sm_major, sm_minor) >= (8, 0)

            base_det_conf = (
                "program_quiet=true:program_auto_seed=false:program_seed=123:"
                "actor_num_simulation=1:actor_mcts_think_batch_size=1:"
                "actor_gumbel_sample_size=4:actor_sampled_action_size=4:"
                "actor_sampled_with_replacement=false:actor_use_gumbel=true:"
                "actor_use_gumbel_noise=false:actor_use_dirichlet_noise=false:"
                "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
                "actor_select_action_by_count=true:actor_select_action_by_softmax_count=false"
            )

            # 2. Backend logging & env selection verification (MINIZERO_SP_LOG_BACKEND=1 with program_quiet=false)
            def _probe_backend_log(extra_env: dict[str, str], extra_conf: str = "") -> str:
                cstr = f"nn_file_name={pt_m2_a}:program_quiet=false:actor_num_simulation=1:actor_use_gumbel_noise=false"
                if extra_conf:
                    cstr += ":" + extra_conf
                p = subprocess.run(
                    [str(exe), "-mode", "console", "-conf_file", str(cfg_m2_a), "-conf_str", cstr],
                    input="set_seed 500\neval_value B\nquit\n",
                    text=True, capture_output=True, env=_gpu_env(MINIZERO_SP_LOG_BACKEND="1", **extra_env),
                    check=True, timeout=60,
                )
                return p.stderr

            err_def = _probe_backend_log({})
            if is_sm80_plus:
                assert "precision=bf16_pure" in err_def and "cuda_graphs=on" in err_def, err_def
            else:
                assert "precision=fp32" in err_def and "cuda_graphs=on" in err_def, err_def

            err_tf32 = _probe_backend_log({"MINIZERO_SP_PRECISION": "tf32"})
            if is_sm80_plus:
                assert "precision=tf32" in err_tf32 and "cuda_graphs=on" in err_tf32, err_tf32
            else:
                assert "precision=fp32" in err_tf32 and "Warning:" in err_tf32, err_tf32

            err_dis = _probe_backend_log({"MINIZERO_DISABLE_CUDA_GRAPHS": "1"})
            assert "cuda_graphs=off" in err_dis, err_dis

            err_zero = _probe_backend_log({"MINIZERO_CG_MAX_GRAPHS": "0"})
            assert "cuda_graphs=off" in err_zero, err_zero

            err_none = _probe_backend_log({}, extra_conf="nn_entity_slice_mode=none")
            assert "precision=fp32" in err_none and "cuda_graphs=off" in err_none, err_none

            err_bad = _probe_backend_log({"MINIZERO_SP_PRECISION": "fp16"})
            assert "Warning: unrecognized MINIZERO_SP_PRECISION" in err_bad and "precision=fp32" in err_bad, err_bad

            # 3. Exact CG+FP32 vs Eager FP32 parity across:
            #    - M=1, tf_mix2, tf_mix4, and non-multiselect entity_transformer_fast (+redirect +pct_head)
            #    - 0-fleet, mixed-fleet (P1-only / P2-only), and full-fleet buckets
            #    - need_policy=true (console eval_value) and need_policy=false (console reg_genmove + relabel)
            env.reset_seed(500)
            pls0 = env.get_planets()
            p1_h0 = next(i for i, p in enumerate(pls0) if p["owner"] == 1)
            p2_h0 = next(i for i, p in enumerate(pls0) if p["owner"] == 2)
            neuts0 = [i for i, p in enumerate(pls0) if p["owner"] == 0]
            con_cmds = [
                "set_seed 500",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                f"step_sim MS{neuts0[0]}_40_{1 << p1_h0:x}_0 PASS",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                f"step_sim PASS MS{neuts0[1]}_40_{1 << p2_h0:x}_0",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                "quit",
            ]
            for label, cfg_p, pt_p in (("m1", cfg_m1, pt_m1), ("tf_mix2", cfg_m2_a, pt_m2_a), ("tf_mix4", cfg_m4, pt_m4)):
                p_eager = subprocess.run(
                    [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", f"nn_file_name={pt_p}:{base_det_conf}"],
                    input="\n".join(con_cmds) + "\n", text=True, capture_output=True,
                    env=_gpu_env(MINIZERO_SP_PRECISION="fp32", MINIZERO_DISABLE_CUDA_GRAPHS="1"), check=True, timeout=60,
                )
                p_cg = subprocess.run(
                    [str(exe), "-mode", "console", "-conf_file", str(cfg_p), "-conf_str", f"nn_file_name={pt_p}:{base_det_conf}"],
                    input="\n".join(con_cmds) + "\n", text=True, capture_output=True,
                    env=_gpu_env(MINIZERO_SP_PRECISION="fp32"), check=True, timeout=60,
                )
                out_e = [ln.lstrip("= ").strip() for ln in p_eager.stdout.splitlines() if ln.startswith("= ")]
                out_c = [ln.lstrip("= ").strip() for ln in p_cg.stdout.splitlines() if ln.startswith("= ")]
                assert out_e == out_c, f"Console CG+FP32 vs Eager FP32 mismatch ({label}):\n  eager={out_e}\n  cg={out_c}"

            # Non-multiselect entity_transformer_fast + pct_head + redirect (0-fleet -> mid-game)
            pct_cmds = [
                "set_seed 500",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                f"step_sim PS{p1_h0}->{neuts0[0]}@40 PASS",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                f"step_sim PASS PS{p2_h0}->{neuts0[1]}@40",
                "eval_value B", "eval_value W", "reg_genmove B", "reg_genmove W",
                "quit",
            ]
            p_pct_e = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_fast_pct), "-conf_str", f"nn_file_name={pt_fast_pct}:{base_det_conf}"],
                input="\n".join(pct_cmds) + "\n", text=True, capture_output=True,
                env=_gpu_env(MINIZERO_SP_PRECISION="fp32", MINIZERO_DISABLE_CUDA_GRAPHS="1"), check=True, timeout=60,
            )
            p_pct_c = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_fast_pct), "-conf_str", f"nn_file_name={pt_fast_pct}:{base_det_conf}"],
                input="\n".join(pct_cmds) + "\n", text=True, capture_output=True,
                env=_gpu_env(MINIZERO_SP_PRECISION="fp32"), check=True, timeout=60,
            )
            p_pct_bf = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_fast_pct), "-conf_str", f"nn_file_name={pt_fast_pct}:{base_det_conf}"],
                input="\n".join(pct_cmds) + "\n", text=True, capture_output=True,
                env=_gpu_env(), check=True, timeout=60,
            )
            po_e = [ln.lstrip("= ").strip() for ln in p_pct_e.stdout.splitlines() if ln.startswith("= ")]
            po_c = [ln.lstrip("= ").strip() for ln in p_pct_c.stdout.splitlines() if ln.startswith("= ")]
            po_bf = [ln.lstrip("= ").strip() for ln in p_pct_bf.stdout.splitlines() if ln.startswith("= ")]
            assert po_e == po_c, f"entity_transformer_fast+pct_head CG+FP32 mismatch: {po_e} vs {po_c}"
            assert len(po_bf) == len(po_e)
            for idx in (1, 2, 6, 7, 11, 12):
                assert math.isfinite(float(po_bf[idx])) and abs(float(po_bf[idx]) - float(po_e[idx])) < 0.05

            # Batched -mode relabel parity on exact (slots=8), padded (slots=5 -> 8),
            # cg_max_graphs=1 overflow fallback, cg_max_batch=4 cap fallback, and nn_entity_slice_mode=none!
            rel_in = "".join(f"relabel_sgf {i} 1 0 {sgf}\n" for i, sgf in enumerate(sgf_lines)) + "quit\n"
            for label, slots, extra_cg_env, extra_conf in (
                ("exact_8", 8, {"MINIZERO_SP_PRECISION": "fp32"}, ""),
                ("padded_5", 5, {"MINIZERO_SP_PRECISION": "fp32"}, ""),
                ("max_graphs_1_overflow", 8, {"MINIZERO_SP_PRECISION": "fp32", "MINIZERO_CG_MAX_GRAPHS": "1"}, ""),
                ("max_batch_4_cap", 8, {"MINIZERO_SP_PRECISION": "fp32", "MINIZERO_CG_MAX_BATCH": "4"}, ""),
                ("slice_none", 8, {}, "nn_entity_slice_mode=none"),
            ):
                r_conf = f"nn_file_name={pt_m2_a}:{base_det_conf}:zero_num_parallel_games={slots}:zero_num_threads=2"
                if extra_conf:
                    r_conf += ":" + extra_conf
                r_eager = subprocess.run(
                    [str(exe), "-mode", "relabel", "-conf_file", str(cfg_m2_a), "-conf_str", r_conf],
                    input=rel_in, text=True, capture_output=True,
                    env=_gpu_env(MINIZERO_SP_PRECISION="fp32", MINIZERO_DISABLE_CUDA_GRAPHS="1"), check=True, timeout=60,
                )
                r_cg = subprocess.run(
                    [str(exe), "-mode", "relabel", "-conf_file", str(cfg_m2_a), "-conf_str", r_conf],
                    input=rel_in, text=True, capture_output=True,
                    env=_gpu_env(**extra_cg_env), check=True, timeout=60,
                )
                map_e = _parse_relabel(r_eager.stdout)
                map_c = _parse_relabel(r_cg.stdout)
                assert len(map_e) >= 48 and set(map_e.keys()) == set(map_c.keys())
                for k, (act_e, val_e, pol_e) in map_e.items():
                    act_c, val_c, pol_c = map_c[k]
                    assert act_e == act_c, f"{label} key={k}: act eager={act_e} vs cg={act_c}"
                    assert abs(val_e - val_c) <= 2e-6, f"{label} key={k}: val eager={val_e} vs cg={val_c}"
                    assert pol_e == pol_c, f"{label} key={k}: pol eager={pol_e} vs cg={pol_c}"

            # 4. load_model reload parity (Model A -> Model B): console AND in-place -mode sp reload!
            reload_cmds = [
                "set_seed 500",
                "eval_value B",
                f"load_model {pt_m2_b}",
                "set_seed 500",
                "eval_value B",
                "quit",
            ]
            rc_eager = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_m2_a), "-conf_str", f"nn_file_name={pt_m2_a}:{base_det_conf}"],
                input="\n".join(reload_cmds) + "\n", text=True, capture_output=True,
                env=_gpu_env(MINIZERO_SP_PRECISION="fp32", MINIZERO_DISABLE_CUDA_GRAPHS="1"), check=True, timeout=60,
            )
            rc_cg = subprocess.run(
                [str(exe), "-mode", "console", "-conf_file", str(cfg_m2_a), "-conf_str", f"nn_file_name={pt_m2_a}:{base_det_conf}"],
                input="\n".join(reload_cmds) + "\n", text=True, capture_output=True,
                env=_gpu_env(MINIZERO_SP_PRECISION="fp32"), check=True, timeout=60,
            )
            ro_e = [ln.lstrip("= ").strip() for ln in rc_eager.stdout.splitlines() if ln.startswith("= ")]
            ro_c = [ln.lstrip("= ").strip() for ln in rc_cg.stdout.splitlines() if ln.startswith("= ")]
            v_a_e, v_b_e = float(ro_e[1]), float(ro_e[4])
            v_a_c, v_b_c = float(ro_c[1]), float(ro_c[4])
            assert abs(v_a_e - v_b_e) > 0.1, f"Models A & B should differ clearly: {v_a_e} vs {v_b_e}"
            assert abs(v_a_c - v_a_e) <= 1e-6 and abs(v_b_c - v_b_e) <= 1e-6, f"Reload mismatch: ({v_a_c},{v_b_c}) vs ({v_a_e},{v_b_e})"

            # In-place ActorGroup (-mode sp) reload on the SAME AlphaZeroNetwork instance (both CG+FP32 and default CG+BF16)
            sp_conf = (
                f"nn_file_name={pt_m2_a}:program_quiet=true:program_auto_seed=false:program_seed=77:"
                "zero_actor_ignored_command=:"
                "zero_num_parallel_games=8:zero_num_threads=1:actor_num_simulation=4:"
                "actor_use_playout_cap_randomization=false:actor_use_gumbel_noise=false:"
                "actor_sampled_with_replacement=false:env_galcon_max_episode_steps=8"
            )
            sp_post_reload_v = {}
            for mode_tag, extra in (
                ("eager_fp32", {"MINIZERO_SP_PRECISION": "fp32", "MINIZERO_DISABLE_CUDA_GRAPHS": "1"}),
                ("cg_fp32", {"MINIZERO_SP_PRECISION": "fp32"}),
                ("cg_default", {}),
            ):
                proc = subprocess.Popen(
                    [str(exe), "-mode", "sp", "-conf_file", str(cfg_m2_a), "-conf_str", sp_conf],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, env=_gpu_env(**extra),
                )
                try:
                    assert proc.stdin and proc.stdout
                    proc.stdin.write("start\n")
                    proc.stdin.flush()
                    g1 = []
                    deadline = time.monotonic() + 30.0
                    while len(g1) < 2:
                        ln = _readline_timeout(proc.stdout, deadline)
                        if not ln:
                            break
                        if ln.startswith("SelfPlay ") and "EV[m2_a.pt]" in ln:
                            g1.append(ln.strip())
                    proc.stdin.write(f"stop\nload_model {pt_m2_b}\nreset_actors\nstart\n")
                    proc.stdin.flush()
                    g2 = []
                    deadline = time.monotonic() + 30.0
                    while len(g2) < 2:
                        ln = _readline_timeout(proc.stdout, deadline)
                        if not ln:
                            break
                        if ln.startswith("SelfPlay ") and "EV[m2_b.pt]" in ln:
                            g2.append(ln.strip())
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                    proc.wait(timeout=30)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
                assert len(g1) == 2 and len(g2) == 2, f"{mode_tag} sp reload failed: {len(g1)}, {len(g2)}"
                for g in g1 + g2:
                    m_re = re.search(r"RE\[([^\]]+)\]", g)
                    assert m_re and math.isfinite(float(m_re.group(1))), f"Non-finite RE in {mode_tag}: {g[:120]}"
                v1 = [float(re.search(r"\]V\[([^\]]+)\]", g).group(1)) for g in g1]
                v2 = [float(re.search(r"\]V\[([^\]]+)\]", g).group(1)) for g in g2]
                assert all(x > 0.05 for x in v1), f"{mode_tag} pre-reload values expected >0.05, got {v1}"
                assert all(x < -0.05 for x in v2), f"{mode_tag} post-reload values expected <-0.05 (stale weights?), got {v2}"
                sp_post_reload_v[mode_tag] = (v1, v2)
            assert all(x < -0.05 for x in sp_post_reload_v["cg_fp32"][1]) and all(x < -0.05 for x in sp_post_reload_v["cg_default"][1])

            # 5. Direct C++ CG+BF16_pure (default) & CG+TF32 vs Eager FP32 sanity parity on -mode relabel
            r_m4_conf = f"nn_file_name={pt_m4}:{base_det_conf}:zero_num_parallel_games=8:zero_num_threads=2"
            r_m4_e = _parse_relabel(
                subprocess.run(
                    [str(exe), "-mode", "relabel", "-conf_file", str(cfg_m4), "-conf_str", r_m4_conf],
                    input=rel_in, text=True, capture_output=True,
                    env=_gpu_env(MINIZERO_SP_PRECISION="fp32", MINIZERO_DISABLE_CUDA_GRAPHS="1"), check=True, timeout=60,
                ).stdout
            )
            r_m4_tf32 = _parse_relabel(
                subprocess.run(
                    [str(exe), "-mode", "relabel", "-conf_file", str(cfg_m4), "-conf_str", r_m4_conf],
                    input=rel_in, text=True, capture_output=True,
                    env=_gpu_env(MINIZERO_SP_PRECISION="tf32"), check=True, timeout=60,
                ).stdout
            )
            r_m4_bf = _parse_relabel(
                subprocess.run(
                    [str(exe), "-mode", "relabel", "-conf_file", str(cfg_m4), "-conf_str", r_m4_conf],
                    input=rel_in, text=True, capture_output=True,
                    env=_gpu_env(), check=True, timeout=60,
                ).stdout
            )
            assert len(r_m4_e) >= 48 and set(r_m4_e.keys()) == set(r_m4_tf32.keys()) == set(r_m4_bf.keys())
            tf32_diffs = [abs(r_m4_e[k][1] - r_m4_tf32[k][1]) for k in r_m4_e]
            bf_diffs = [abs(r_m4_e[k][1] - r_m4_bf[k][1]) for k in r_m4_e]
            assert all(math.isfinite(r_m4_tf32[k][1]) and math.isfinite(r_m4_bf[k][1]) for k in r_m4_e)
            assert float(np.mean(tf32_diffs)) < 0.005, f"TF32 val_mae too large: {np.mean(tf32_diffs):.5f}"
            assert float(np.mean(bf_diffs)) < 0.02, f"BF16 val_mae too large: {np.mean(bf_diffs):.5f}"

            # 6. Direct 64-state bf16_pure vs FP32 top-1 agreement in an isolated child subprocess
            #    (keeps parent pytest free of WSL2 CUDA contexts, and skips BF16 cleanly on < sm_80 T4!)
            assert mz_py.load_config_file(str(cfg_m4))
            env_chk = mz_py.Environment()
            feats = []
            rng = np.random.RandomState(77)
            for s in range(16):
                env_chk.reset_seed(6000 + s)
                feats.append(np.array(env_chk.features(0), dtype=np.float32))
                for step in range(12):
                    if env_chk.is_terminal():
                        break
                    pls = env_chk.get_planets()
                    p1s = [i for i, p in enumerate(pls) if p["owner"] == 1 and p["ships"] >= 10]
                    p2s = [i for i, p in enumerate(pls) if p["owner"] == 2 and p["ships"] >= 10]
                    t1 = int(rng.randint(len(pls)))
                    t2 = int(rng.randint(len(pls)))
                    m1 = f"MS{t1}_50_{1 << p1s[0]:x}_0" if (p1s and p1s[0] != t1) else "PASS"
                    m2 = "PASS" if step == 0 else (f"MS{t2}_50_{1 << p2s[0]:x}_0" if (p2s and p2s[0] != t2) else "PASS")
                    env_chk.step_simultaneous([] if m1 == "PASS" else [m1], [] if m2 == "PASS" else [m2])
                    if step in (0, 3, 8):
                        feats.append(np.array(env_chk.features(0), dtype=np.float32))

            feats_npy = tmp / "bf16_feats.npy"
            np.save(str(feats_npy), np.stack(feats))
            child_code = (
                "import sys, numpy as np, torch\n"
                "if torch.cuda.get_device_capability(0) < (8, 0):\n"
                "    sys.exit(0)\n"
                "x_gpu = torch.from_numpy(np.load(sys.argv[1])).to('cuda:0')\n"
                "m_fp32 = torch.jit.load(sys.argv[2], map_location='cuda:0').eval()\n"
                "m_bf16 = torch.jit.load(sys.argv[2], map_location='cuda:0').eval()\n"
                "if hasattr(m_bf16, 'value_bin_centers'):\n"
                "    vbc = m_bf16.value_bin_centers.to(torch.float32).clone()\n"
                "    m_bf16.to(torch.bfloat16)\n"
                "    m_bf16.value_bin_centers = vbc\n"
                "else:\n"
                "    m_bf16.to(torch.bfloat16)\n"
                "with torch.inference_mode():\n"
                "    o32 = m_fp32.forward_with_counts(x_gpu, 20, 16, 16)\n"
                "    obf = m_bf16.forward_with_counts(x_gpu.to(torch.bfloat16), 20, 16, 16)\n"
                "    obf0 = m_bf16.forward_with_counts(x_gpu[::4].to(torch.bfloat16), 20, 0, 0)\n"
                "for d_out in (obf, obf0):\n"
                "    for k in ('policy_logit', 'policy', 'value', 'ms_feat'):\n"
                "        assert torch.isfinite(d_out[k]).all(), f'Non-finite {k} in bf16_pure'\n"
                "top1 = (o32['policy_logit'].argmax(dim=1) == obf['policy_logit'].float().argmax(dim=1)).float().mean().item()\n"
                "vmae = (o32['value'] - obf['value'].float()).abs().mean().item()\n"
                "assert vmae < 0.01, f'Expected bf16_pure val_mae < 0.01, got {vmae:.5f}'\n"
                "assert top1 >= 0.98, f'Expected >=98% bf16_pure top-1 agreement, got {top1*100:.2f}%'\n"
            )
            subprocess.run(
                [sys.executable, "-c", child_code, str(feats_npy), str(pt_m4)],
                text=True, capture_output=True, env=_gpu_env(), check=True, timeout=60,
            )
    finally:
        # Restore default grid config so no global C++ mz_py state leaks into subsequent tests
        mz_py.load_config_file(str(MINIZERO_ROOT / "cfg" / "galcon_gaz.cfg"))
        mz_py.load_config_string(
            "env_galcon_obs_mode=grid:env_galcon_enable_fleet_redirection=false:"
            "env_galcon_num_send_pcts=1:nn_pct_head_hidden_dim=64"
        )


def test_train_release_idle_cuda_cache_clears_grads_and_invokes_empty_cache(monkeypatch):
    """Verify train._release_idle_cuda_cache clears grads with set_to_none=True and calls empty_cache on CUDA."""
    import minizero.learner.train as mz_train

    lin = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(lin.parameters(), lr=0.1)
    lin(torch.ones(2, 4)).sum().backward()
    assert all(p.grad is not None for p in lin.parameters())

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: calls.append(("sync", dev)))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(("empty_cache", None)))

    class _DummyModel:
        def __init__(self, device):
            self.optimizer = opt
            self.device = torch.device(device)

    # CPU model clears grads without touching CUDA APIs
    mz_train._release_idle_cuda_cache(_DummyModel("cpu"))
    assert all(p.grad is None for p in lin.parameters())
    assert calls == []

    # CUDA model clears grads, syncs before empty_cache (plus _GpuProcessLock exit sync)
    lin(torch.ones(2, 4)).sum().backward()
    assert all(p.grad is not None for p in lin.parameters())
    mz_train._release_idle_cuda_cache(_DummyModel("cuda:0"))
    assert all(p.grad is None for p in lin.parameters())
    names = [c[0] for c in calls]
    assert names[0] == "sync" and names.count("empty_cache") == 1 and names.index("sync") < names.index("empty_cache")

