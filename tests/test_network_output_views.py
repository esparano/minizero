"""Unit/integration tests for zero-copy FloatView NetworkOutput buffers and conditional
policy/policy_logit D2H transfers across AlphaZero, MuZero, and Console raw-policy modes.
"""

import subprocess
import sys
from pathlib import Path

import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from build.galcon import minizero_py as mz_py
from minizero.network.py.create_network import create_network


def _export_temp_model(tmp_path: Path, cfg_path: Path, name: str) -> Path:
    mz_py.load_config_file(str(cfg_path))
    torch.manual_seed(7)
    net = create_network(
        mz_py.get_game_name(),
        mz_py.get_nn_num_input_channels(),
        mz_py.get_nn_input_channel_height(),
        mz_py.get_nn_input_channel_width(),
        mz_py.get_nn_num_hidden_channels(),
        mz_py.get_nn_hidden_channel_height(),
        mz_py.get_nn_hidden_channel_width(),
        mz_py.get_nn_num_action_feature_channels(),
        mz_py.get_nn_num_blocks(),
        mz_py.get_nn_action_size(),
        mz_py.get_nn_num_value_hidden_channels(),
        mz_py.get_nn_discrete_value_size(),
        mz_py.get_nn_type_name(),
        norm_type=mz_py.get_nn_norm_type(),
        policy_head_type=mz_py.get_nn_policy_head_type(),
        policy_head_embed_dim=mz_py.get_nn_policy_head_embed_dim(),
    )
    net.eval()
    pt_path = tmp_path / f"{name}.pt"
    torch.jit.script(net).save(str(pt_path))
    return pt_path


def _run_sp_games(cfg_path: Path, model_path: Path, extra_conf: str, n_games: int = 2, threads: int = 1, batch: int = 2):
    binary = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    assert binary.is_file()
    env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"}
    conf = (
        f"nn_file_name={model_path}:program_auto_seed=false:program_seed=42"
        f":zero_num_threads={threads}:zero_num_parallel_games={batch}"
        f":actor_num_simulation=6:env_galcon_max_episode_steps=20:program_quiet=true"
    )
    if extra_conf:
        conf += ":" + extra_conf
    cmd = [str(binary), "-mode", "sp", "-conf_file", str(cfg_path), "-conf_str", conf]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    p.stdin.write("start\n")
    p.stdin.flush()
    games = []
    for line in p.stdout:
        if line.startswith("SelfPlay "):
            games.append(line.strip())
            if len(games) >= n_games:
                break
    p.stdin.write("quit\n")
    p.stdin.flush()
    _, err = p.communicate(timeout=30)
    assert p.returncode == 0, f"SP failed (rc={p.returncode}):\n{err}"
    assert len(games) == n_games
    return games


def _run_console_genmove(cfg_path: Path, model_path: Path, sims: int, extra_conf: str = "") -> str:
    binary = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
    env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "PATH": "/usr/local/bin:/usr/bin:/bin"}
    conf = (
        f"nn_file_name={model_path}:actor_num_simulation={sims}"
        f":program_auto_seed=false:program_seed=42:env_galcon_map_seed=1001:program_quiet=true"
    )
    if extra_conf:
        conf += ":" + extra_conf
    cmd = [str(binary), "-mode", "console", "-conf_file", str(cfg_path), "-conf_str", conf]
    res = subprocess.run(cmd, input="genmove B\nquit\n", capture_output=True, text=True, env=env, timeout=30)
    assert res.returncode == 0, f"Console failed:\n{res.stderr}"
    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("=")]
    assert lines, f"No console reply in stdout:\n{res.stdout}"
    return lines[0]


def test_zero_copy_views_all_az_and_mz_modes_deterministic(tmp_path):
    az_cfg = MINIZERO_ROOT / "cfg" / "galcon_sampled_gaz_matched.cfg"
    mz_cfg = MINIZERO_ROOT / "cfg" / "galcon_sampled_gmz_matched.cfg"
    az_pt = _export_temp_model(tmp_path, az_cfg, "az")
    mz_pt = _export_temp_model(tmp_path, mz_cfg, "mz")

    # Verify every branch of conditional policy/policy_logit D2H skipping runs cleanly
    # and is 100% deterministically reproducible (zero dangling-view / UB reads):
    modes = [
        (az_cfg, az_pt, "actor_use_sampled_actions=true:actor_sampled_with_replacement=true"),
        (az_cfg, az_pt, "actor_use_sampled_actions=false"),
        (mz_cfg, mz_pt, "actor_use_sampled_actions=true:actor_sampled_with_replacement=true"),
        (mz_cfg, mz_pt, "actor_use_sampled_actions=true:actor_sampled_with_replacement=false"),
        (mz_cfg, mz_pt, "actor_use_sampled_actions=false"),
    ]
    for cfg_path, pt_path, extra in modes:
        g1 = _run_sp_games(cfg_path, pt_path, extra, n_games=2, threads=1, batch=2)
        g2 = _run_sp_games(cfg_path, pt_path, extra, n_games=2, threads=1, batch=2)
        assert g1 == g2, f"Non-deterministic output for {cfg_path.name} ({extra})"
        # Also test multi-threaded batching across shared batch_buffers_
        gm = _run_sp_games(cfg_path, pt_path, extra, n_games=2, threads=2, batch=4)
        assert len(gm) == 2

    # Verify Console::calculatePolicyValue (--simulations 0) still receives full policy_ even
    # when actor_use_sampled_actions=true (must default need_policy=true in Console)
    az_raw_1 = _run_console_genmove(az_cfg, az_pt, sims=0, extra_conf="actor_use_sampled_actions=true")
    az_raw_2 = _run_console_genmove(az_cfg, az_pt, sims=0, extra_conf="actor_use_sampled_actions=true")
    assert az_raw_1 == az_raw_2 and len(az_raw_1) > 1

    mz_raw_1 = _run_console_genmove(mz_cfg, mz_pt, sims=0, extra_conf="actor_use_sampled_actions=true")
    mz_raw_2 = _run_console_genmove(mz_cfg, mz_pt, sims=0, extra_conf="actor_use_sampled_actions=true")
    assert mz_raw_1 == mz_raw_2 and len(mz_raw_1) > 1

    # Verify Console with search (sims > 0) across both AZ and MZ
    az_sim = _run_console_genmove(az_cfg, az_pt, sims=8, extra_conf="actor_use_sampled_actions=true")
    mz_sim = _run_console_genmove(mz_cfg, mz_pt, sims=8, extra_conf="actor_use_sampled_actions=true")
    assert len(az_sim) > 1 and len(mz_sim) > 1
