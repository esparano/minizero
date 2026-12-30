#!/usr/bin/env python3
"""CPU-only end-to-end tests for ONNX Runtime C++ backend and tools/export_onnx.py.

Covers:
  - tools/export_onnx.py across all 5 variants (modern, fast, swiglu, bipartite, unified),
    value head modes (cat21+m005, WDL+m005, scalar tanh), multiselect (mix=1 & mix=2),
    non-multiselect (with & without redirect/pct_head), clamped small max_planets/fleets,
    and .pkl + .cfg loading (stacked module._orig_mod. prefixes, --use-ema, --also-save-pt).
  - C++ minizero_galcon -mode console parity across all variants & head modes,
    B > 1 batched MCTS parity (think_batch_size=4) and batched deterministic -mode sp (B=8),
    in-process load_model reloads (.onnx -> .onnx -> non-.onnx & MINIZERO_ORT_MODEL guard),
    and graceful fallback on missing/corrupt/mismatched .onnx/.nofleet.onnx & CNN models.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

from minizero.network.py.alphazero_network import AlphaZeroNetwork
from minizero.network.py.entity_transformer_network import GalconEntityTransformerNetwork
from tools.export_onnx import (
    _make_synthetic_state,
    export_entity_network_to_onnx,
    load_entity_network_from_pkl,
    load_entity_network_from_pt,
)

EXE = MINIZERO_ROOT / "build" / "galcon" / "minizero_galcon"
BASE_CFG = MINIZERO_ROOT / "cfg" / "galcon_20p_standard.cfg"


def _cpu_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(MINIZERO_ROOT)
    env.pop("MINIZERO_DISABLE_ORT", None)
    env.pop("MINIZERO_ORT_MODEL", None)
    env.pop("MINIZERO_ORT_VERBOSE", None)
    if extra:
        env.update(extra)
    return env


def _make_small_entity_net(
    variant: str = "modern",
    enable_multiselect: bool = True,
    mix_components: int = 2,
    num_value_bins: int = 21,
    use_wdl_value_head: bool = False,
    margin_utility_weight: float = 0.05,
    num_send_pcts: int = 20,
    has_redirect: bool = True,
    d_model: int = 32,
    max_planets: int = 64,
    max_fleets_per_side: int = 50,
    seed: int = 123,
) -> GalconEntityTransformerNetwork:
    torch.manual_seed(seed)
    p_max = max_planets
    f_side = max_fleets_per_side
    pair_action_size = (
        1 + p_max
        if enable_multiselect
        else (1 + p_max * p_max + (f_side * p_max if has_redirect else 0))
    )
    action_size = pair_action_size if enable_multiselect else (1 + (pair_action_size - 1) * num_send_pcts)
    suffix = "_ms" if enable_multiselect else ""
    net = GalconEntityTransformerNetwork(
        game_name=f"galcon_entity_20p_p{p_max}_f{f_side}{suffix}",
        num_input_channels=76,
        input_channel_height=p_max + 2 * f_side,
        input_channel_width=1,
        num_hidden_channels=d_model,
        hidden_channel_height=p_max,
        hidden_channel_width=1,
        num_blocks=2,
        action_size=action_size,
        num_value_hidden_channels=32,
        discrete_value_size=1,
        max_planets=p_max,
        max_fleets_per_side=f_side,
        policy_head_embed_dim=16,
        num_send_pcts=num_send_pcts,
        pair_action_size=pair_action_size,
        pct_head_hidden_dim=32,
        variant=variant,
        use_aux_heads=(margin_utility_weight > 0.0),
        enable_multiselect=enable_multiselect,
        multiselect_hidden_dim=d_model,
        multiselect_mix_components=mix_components,
        use_wdl_value_head=use_wdl_value_head,
        num_value_bins=num_value_bins,
        margin_utility_weight=margin_utility_weight,
        feature_version=7,
    ).float().eval()
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "norm" not in name and "slope" not in name:
                p.normal_(0.0, 0.15)
    return net


def _run_console(
    cfg_file: Path,
    conf_str: str,
    commands: list[str],
    env: dict[str, str],
) -> tuple[list[str], str]:
    res = subprocess.run(
        [str(EXE), "-mode", "console", "-conf_file", str(cfg_file), "-conf_str", conf_str],
        input="\n".join(commands) + "\n",
        text=True,
        capture_output=True,
        env=env,
        check=True,
        timeout=60,
    )
    replies = [ln.strip() for ln in res.stdout.splitlines() if ln.startswith("=") or ln.startswith("?")]
    return replies, res.stderr


def _build_ply_commands(seed: int, n_plies: int) -> list[str]:
    cmds = [f"set_seed {seed}"]
    for i in range(n_plies):
        cmds.append(f"genmove {'B' if i % 2 == 0 else 'W'}")
        cmds.append("last_value")
        cmds.append("eval_value")
    cmds.append("quit")
    return cmds


def _assert_console_parity(rep_a: list[str], rep_b: list[str], n_plies: int, val_tol: float = 1e-4) -> None:
    assert len(rep_a) == len(rep_b) == 1 + n_plies * 3
    for ply in range(n_plies):
        mv_a, lv_a, ev_a = rep_a[1 + ply * 3 : 1 + (ply + 1) * 3]
        mv_b, lv_b, ev_b = rep_b[1 + ply * 3 : 1 + (ply + 1) * 3]
        assert mv_a == mv_b, f"Move mismatch on ply {ply}: {mv_a} vs {mv_b}"
        assert abs(float(lv_a.split()[-1]) - float(lv_b.split()[-1])) < val_tol
        assert abs(float(ev_a.split()[-1]) - float(ev_b.split()[-1])) < val_tol


@pytest.mark.parametrize("variant", ["modern", "fast", "swiglu", "bipartite", "unified"])
def test_export_onnx_and_cpp_parity_all_variants(variant: str):
    """Verify tools/export_onnx.py + C++ ORT console parity across all 5 Entity Transformer variants."""
    assert EXE.is_file(), f"Missing {EXE}"
    torch.set_num_threads(1)
    net = _make_small_entity_net(variant=variant, enable_multiselect=True, mix_components=2)
    with tempfile.TemporaryDirectory(prefix=f"mz_ort_var_{variant}_") as td:
        td_path = Path(td)
        pt_path = td_path / "model.pt"
        onnx_path = td_path / "model.onnx"
        torch.jit.script(net).save(str(pt_path))

        reconstructed, jm = load_entity_network_from_pt(pt_path)
        f_out, nf_out, diffs = export_entity_network_to_onnx(
            reconstructed, onnx_path, opset_version=17, ref_module=jm, verify=True
        )
        assert f_out.is_file() and f_out.stat().st_size > 1000
        assert nf_out.is_file() and nf_out.stat().st_size > 1000
        assert all(v < 1e-5 for v in diffs.values()), f"Variant {variant} parity diffs: {diffs}"

        conf = (
            f"nn_file_name={pt_path}:program_seed=19:program_auto_seed=false:program_quiet=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_use_gumbel_noise=false:actor_mcts_think_batch_size=1:"
            "actor_num_simulation=8:actor_sampled_action_size=4:actor_sampled_root_action_size=6:"
            "actor_gumbel_sample_size=4"
        )
        cmds = _build_ply_commands(19, 8)
        rep_pt, err_pt = _run_console(BASE_CFG, conf, cmds, _cpu_env({"MINIZERO_DISABLE_ORT": "1", "MINIZERO_ORT_VERBOSE": "1"}))
        rep_or, err_or = _run_console(BASE_CFG, conf, cmds, _cpu_env({"MINIZERO_ORT_VERBOSE": "1"}))
        assert "ONNX Runtime CPU enabled" not in err_pt
        assert "ONNX Runtime CPU enabled" in err_or
        _assert_console_parity(rep_pt, rep_or, 8)


def test_export_onnx_from_pkl_ema_prefixes_and_small_dims():
    """Verify .pkl + .cfg loading infers architecture from weights, strips stacked prefixes,
    distinguishes --use-ema from live weights, creates nested output dirs before --also-save-pt,
    and clamps dummy/parity dims for small max_planets/max_fleets_per_side."""
    torch.set_num_threads(1)
    net_live = _make_small_entity_net(
        variant="modern",
        enable_multiselect=True,
        mix_components=2,
        max_planets=10,
        max_fleets_per_side=3,
        seed=11,
    )
    net_ema = _make_small_entity_net(
        variant="modern",
        enable_multiselect=True,
        mix_components=2,
        max_planets=10,
        max_fleets_per_side=3,
        seed=22,
    )

    with tempfile.TemporaryDirectory(prefix="mz_ort_pkl_") as td:
        td_path = Path(td)
        # Deliberately omit/mislead nn_* keys in cfg to verify weights are authoritative!
        cfg_path = td_path / "minimal.cfg"
        cfg_path.write_text(
            "env_galcon_max_planets=10\n"
            "env_galcon_max_fleets_per_side=3\n"
            "env_galcon_num_planets=8\n"
            "env_galcon_feature_version=7\n"
            "nn_margin_utility_weight=0.05\n",
            encoding="utf-8",
        )

        # Wrap state_dict keys with stacked prefixes in both orders + non-persistent value_bin_centers
        wrapped_live = {}
        for i, (k, v) in enumerate(net_live.state_dict().items()):
            pref = "module._orig_mod." if (i % 2 == 0) else "_orig_mod.module."
            wrapped_live[pref + k] = v
        wrapped_live["module.value_bin_centers"] = net_live.value_bin_centers.clone()

        pkl_path = td_path / "weight_iter_10.pkl"
        torch.save(
            {
                "training_step": 10,
                "network": wrapped_live,
                "ema_network": net_ema.state_dict(),
            },
            str(pkl_path),
        )

        # Non-existent nested output directory with --use-ema --also-save-pt (tests M1 + M2)
        out_onnx = td_path / "nested" / "sub" / "ema.onnx"
        subprocess.run(
            [
                sys.executable,
                str(MINIZERO_ROOT / "tools" / "export_onnx.py"),
                "--model", str(pkl_path),
                "--cfg", str(cfg_path),
                "--output", str(out_onnx),
                "--use-ema",
                "--also-save-pt",
            ],
            env=_cpu_env(),
            check=True,
            capture_output=True,
            text=True,
        )
        assert out_onnx.is_file()
        assert (out_onnx.parent / "ema.nofleet.onnx").is_file()
        assert (out_onnx.parent / "ema.pt").is_file()

        # Verify live load_entity_network_from_pkl inferred game_name & all weights cleanly
        loaded_live = load_entity_network_from_pkl(pkl_path, cfg_path, use_ema=False)
        assert loaded_live.game_name == "galcon_entity_8p_p10_f3_ms"
        for k, v in net_live.state_dict().items():
            torch.testing.assert_close(loaded_live.state_dict()[k], v)

        # Verify --also-save-pt actually exported EMA weights (not live weights!)
        loaded_ema_pt = torch.jit.load(str(out_onnx.parent / "ema.pt"), map_location="cpu").eval()
        state = _make_synthetic_state(net_ema, bsz=2, p_act=8, f_own_act=2, f_ene_act=2, seed=5)
        with torch.no_grad():
            o_pt = loaded_ema_pt.forward_with_counts(state, 8, 2, 2)
            o_ema = net_ema.forward_with_counts(state, 8, 2, 2)
            o_live = net_live.forward_with_counts(state, 8, 2, 2)
        torch.testing.assert_close(o_pt["policy_logit"], o_ema["policy_logit"], atol=1e-5, rtol=0.0)
        torch.testing.assert_close(o_pt["value"], o_ema["value"], atol=1e-5, rtol=0.0)
        assert float((o_pt["policy_logit"] - o_live["policy_logit"]).abs().max()) > 1e-2


def test_ort_cpp_head_modes_and_cnn_non_entity_ignore():
    """Verify C++ ORT parity for WDL, scalar tanh, mix=1, non-multiselect (with & without redirect/pct),
    and clean ignore on non-entity CNN models with a sibling .onnx file."""
    assert EXE.is_file(), f"Missing {EXE}"
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory(prefix="mz_ort_modes_") as td:
        td_path = Path(td)
        cases = [
            (
                "wdl_mix1",
                _make_small_entity_net(variant="modern", enable_multiselect=True, mix_components=1, num_value_bins=1, use_wdl_value_head=True, margin_utility_weight=0.05),
                "nn_num_value_bins=1:nn_use_wdl_value_head=true:nn_multiselect_mix_components=1",
            ),
            (
                "scalar_tanh",
                _make_small_entity_net(variant="fast", enable_multiselect=True, mix_components=1, num_value_bins=1, use_wdl_value_head=False, margin_utility_weight=0.0),
                "nn_num_value_bins=1:nn_use_wdl_value_head=false:nn_margin_utility_weight=0.0:nn_multiselect_mix_components=1",
            ),
            (
                "nonms_redir_pct",
                _make_small_entity_net(variant="fast", enable_multiselect=False, num_send_pcts=20, has_redirect=True, num_value_bins=1, margin_utility_weight=0.0),
                "env_galcon_enable_multiselect=false:env_galcon_enable_fleet_redirection=true:env_galcon_num_send_pcts=20:nn_pct_head_hidden_dim=32",
            ),
            (
                "nonms_noredir",
                _make_small_entity_net(variant="modern", enable_multiselect=False, num_send_pcts=1, has_redirect=False, num_value_bins=1, margin_utility_weight=0.0),
                "env_galcon_enable_multiselect=false:env_galcon_enable_fleet_redirection=false:env_galcon_num_send_pcts=1",
            ),
        ]
        cmds = _build_ply_commands(23, 8)
        for cname, net, extra_cfg in cases:
            pt_p = td_path / f"{cname}.pt"
            onnx_p = td_path / f"{cname}.onnx"
            torch.jit.script(net).save(str(pt_p))
            export_entity_network_to_onnx(net, onnx_p, opset_version=17, verify=True)

            conf = (
                f"nn_file_name={pt_p}:program_seed=23:program_auto_seed=false:program_quiet=false:"
                "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
                "actor_use_gumbel_noise=false:actor_mcts_think_batch_size=1:"
                "actor_num_simulation=8:actor_sampled_action_size=4:actor_sampled_root_action_size=6:"
                "actor_gumbel_sample_size=4:" + extra_cfg
            )
            rep_pt, err_pt = _run_console(BASE_CFG, conf, cmds, _cpu_env({"MINIZERO_DISABLE_ORT": "1", "MINIZERO_ORT_VERBOSE": "1"}))
            rep_or, err_or = _run_console(BASE_CFG, conf, cmds, _cpu_env({"MINIZERO_ORT_VERBOSE": "1"}))
            assert "ONNX Runtime CPU enabled" not in err_pt
            assert "ONNX Runtime CPU enabled" in err_or, f"{cname} did not enable ORT!"
            _assert_console_parity(rep_pt, rep_or, 8)

        # Non-entity CNN model with sibling .onnx decoy must ignore ORT silently
        cnn = AlphaZeroNetwork(
            game_name="galcon_6p_8x8",
            num_input_channels=78,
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
        cnn_pt = td_path / "cnn.pt"
        torch.jit.script(cnn).save(str(cnn_pt))
        (td_path / "cnn.onnx").write_bytes(b"decoy bytes should never be touched for CNN")
        rep_cnn, err_cnn = _run_console(
            MINIZERO_ROOT / "cfg" / "galcon_gaz_matched.cfg",
            f"nn_file_name={cnn_pt}:program_seed=7:program_auto_seed=false:program_quiet=false:actor_num_simulation=4:actor_gumbel_sample_size=4",
            ["set_seed 7", "genmove B", "quit"],
            _cpu_env({"MINIZERO_ORT_VERBOSE": "1"}),
        )
        assert len(rep_cnn) == 2 and rep_cnn[1].startswith("=")
        assert "ONNX Runtime CPU enabled" not in err_cnn
        assert "Warning: failed to load ONNX" not in err_cnn


def test_ort_cpp_fallbacks_and_schema_rejection():
    """Verify graceful LibTorch fallback for missing .onnx, missing .nofleet.onnx, corrupt .onnx,
    schema-mismatched .nofleet.onnx (error prints nofleet path), missing MINIZERO_ORT_MODEL,
    and empty MINIZERO_ORT_MODEL=''."""
    assert EXE.is_file(), f"Missing {EXE}"
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory(prefix="mz_ort_fb_") as td:
        td_path = Path(td)
        net32 = _make_small_entity_net(variant="modern", d_model=32, seed=101)
        net48 = _make_small_entity_net(variant="modern", d_model=48, seed=202)

        pt32 = td_path / "m32.pt"
        onnx32 = td_path / "m32.onnx"
        torch.jit.script(net32).save(str(pt32))
        export_entity_network_to_onnx(net32, onnx32, opset_version=17, verify=True)

        onnx48 = td_path / "m48.onnx"
        export_entity_network_to_onnx(net48, onnx48, opset_version=17, verify=True)

        base_conf = (
            "program_seed=17:program_auto_seed=false:program_quiet=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_use_gumbel_noise=false:actor_mcts_think_batch_size=1:"
            "actor_num_simulation=10:actor_sampled_action_size=4:actor_sampled_root_action_size=6:"
            "actor_gumbel_sample_size=4"
        )
        cmds = _build_ply_commands(17, 10)
        rep_ref, _ = _run_console(BASE_CFG, f"nn_file_name={pt32}:" + base_conf, cmds, _cpu_env({"MINIZERO_DISABLE_ORT": "1"}))

        # 1. Empty MINIZERO_ORT_MODEL="" uses sibling .onnx
        rep_empty_env, err_empty_env = _run_console(
            BASE_CFG, f"nn_file_name={pt32}:" + base_conf, cmds, _cpu_env({"MINIZERO_ORT_MODEL": "", "MINIZERO_ORT_VERBOSE": "1"})
        )
        assert "ONNX Runtime CPU enabled" in err_empty_env
        _assert_console_parity(rep_ref, rep_empty_env, 10)

        # 2. Missing sibling .onnx -> silent fallback
        only_pt = td_path / "only.pt"
        only_pt.write_bytes(pt32.read_bytes())
        rep_no, err_no = _run_console(BASE_CFG, f"nn_file_name={only_pt}:" + base_conf, cmds[:7] + ["quit"], _cpu_env({"MINIZERO_ORT_VERBOSE": "1"}))
        assert "ONNX Runtime CPU enabled" not in err_no
        assert "Warning:" not in err_no
        _assert_console_parity(rep_ref[:7], rep_no, 2)

        # 3. Non-existent MINIZERO_ORT_MODEL -> warns & falls back
        rep_missing, err_missing = _run_console(
            BASE_CFG,
            f"nn_file_name={only_pt}:" + base_conf,
            cmds[:7] + ["quit"],
            _cpu_env({"MINIZERO_ORT_MODEL": str(td_path / "nope.onnx")}),
        )
        assert "not found; falling back to LibTorch" in err_missing
        _assert_console_parity(rep_ref[:7], rep_missing, 2)

        # 4. Single .onnx without .nofleet.onnx -> 0f uses LibTorch, fleet calls use ORT
        single_onnx = td_path / "single_override.onnx"
        single_onnx.write_bytes(onnx32.read_bytes())
        rep_single, err_single = _run_console(
            BASE_CFG,
            f"nn_file_name={only_pt}:" + base_conf,
            cmds,
            _cpu_env({"MINIZERO_ORT_MODEL": str(single_onnx), "MINIZERO_ORT_VERBOSE": "1"}),
        )
        assert "0-fleet uses LibTorch" in err_single
        _assert_console_parity(rep_ref, rep_single, 10)

        # 5. Corrupt .onnx -> warns & falls back
        bad_onnx = td_path / "corrupt.onnx"
        bad_onnx.write_bytes(b"corrupt onnx bytes")
        rep_bad, err_bad = _run_console(
            BASE_CFG, f"nn_file_name={only_pt}:" + base_conf, cmds[:7] + ["quit"], _cpu_env({"MINIZERO_ORT_MODEL": str(bad_onnx)})
        )
        assert "falling back to LibTorch" in err_bad
        _assert_console_parity(rep_ref[:7], rep_bad, 2)

        # 6. Valid fleet .onnx + schema-mismatched .nofleet.onnx (d=48 vs d=32) -> rejected, error names .nofleet.onnx!
        mix_dir = td_path / "mismatch"
        mix_dir.mkdir()
        mix_pt = mix_dir / "m.pt"
        mix_pt.write_bytes(pt32.read_bytes())
        (mix_dir / "m.onnx").write_bytes(onnx32.read_bytes())
        (mix_dir / "m.nofleet.onnx").write_bytes((td_path / "m48.nofleet.onnx").read_bytes())
        rep_mm, err_mm = _run_console(
            BASE_CFG, f"nn_file_name={mix_pt}:" + base_conf, cmds[:7] + ["quit"], _cpu_env({"MINIZERO_ORT_VERBOSE": "1"})
        )
        assert "m.nofleet.onnx" in err_mm and "falling back to LibTorch" in err_mm
        assert "ONNX Runtime CPU enabled" not in err_mm
        _assert_console_parity(rep_ref[:7], rep_mm, 2)


def test_ort_cpp_batched_parity_and_inprocess_reloads():
    """Verify B > 1 batched MCTS parity (console think_batch_size=4 & deterministic -mode sp B=8)
    and in-process load_model reloads (.onnx A -> .onnx B -> non-.onnx C + MINIZERO_ORT_MODEL guard)."""
    assert EXE.is_file(), f"Missing {EXE}"
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory(prefix="mz_ort_batch_reload_") as td:
        td_path = Path(td)
        net_a = _make_small_entity_net(variant="modern", d_model=32, seed=301)
        net_b = _make_small_entity_net(variant="modern", d_model=32, seed=402)

        pt_a = td_path / "a.pt"
        onnx_a = td_path / "a.onnx"
        torch.jit.script(net_a).save(str(pt_a))
        export_entity_network_to_onnx(net_a, onnx_a, opset_version=17, verify=True)

        pt_b = td_path / "b.pt"
        onnx_b = td_path / "b.onnx"
        torch.jit.script(net_b).save(str(pt_b))
        export_entity_network_to_onnx(net_b, onnx_b, opset_version=17, verify=True)

        pt_c = td_path / "c_only.pt"
        pt_c.write_bytes(pt_b.read_bytes())  # no c_only.onnx sibling

        # 1. Batched console (think_batch_size=4, B > 1) parity vs LibTorch
        conf_b4 = (
            f"nn_file_name={pt_a}:program_seed=41:program_auto_seed=false:program_quiet=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_use_gumbel_noise=false:actor_mcts_think_batch_size=4:"
            "actor_num_simulation=16:actor_sampled_action_size=4:actor_sampled_root_action_size=6:"
            "actor_gumbel_sample_size=4"
        )
        cmds_b4 = _build_ply_commands(41, 10)
        rep_b4_pt, _ = _run_console(BASE_CFG, conf_b4, cmds_b4, _cpu_env({"MINIZERO_DISABLE_ORT": "1"}))
        rep_b4_or, err_b4_or = _run_console(BASE_CFG, conf_b4, cmds_b4, _cpu_env({"MINIZERO_ORT_VERBOSE": "1"}))
        assert "ONNX Runtime CPU enabled" in err_b4_or
        _assert_console_parity(rep_b4_pt, rep_b4_or, 10)

        # 2. Deterministic batched -mode sp (b=8, t=1 -> B=8 mixed fleet/0f batches) SGF parity
        def _run_det_sp(disable_ort: bool) -> tuple[list[str], str]:
            conf_sp = (
                f"nn_file_name={pt_a}:program_seed=31:program_auto_seed=false:program_quiet=false:"
                "zero_num_parallel_games=8:zero_num_threads=1:env_galcon_max_episode_steps=12:"
                "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
                "actor_use_gumbel_noise=false:"
                "actor_num_simulation=6:actor_sampled_action_size=4:actor_sampled_root_action_size=4:"
                "actor_gumbel_sample_size=4"
            )
            err_p = td_path / f"det_sp_{int(disable_ort)}.err"
            env = _cpu_env({"MINIZERO_ORT_VERBOSE": "1", **({"MINIZERO_DISABLE_ORT": "1"} if disable_ort else {})})
            sgfs = []
            with open(err_p, "w") as ef:
                proc = subprocess.Popen(
                    [str(EXE), "-mode", "sp", "-conf_file", str(BASE_CFG), "-conf_str", conf_sp],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ef, text=True, env=env, bufsize=1,
                )
                try:
                    assert proc.stdin and proc.stdout
                    proc.stdin.write("start\n")
                    proc.stdin.flush()
                    deadline = time.monotonic() + 45.0
                    while len(sgfs) < 8 and time.monotonic() < deadline:
                        line = proc.stdout.readline()
                        if not line:
                            break
                        if line.startswith("SelfPlay ") and "(;GM[galcon" in line:
                            sgfs.append(line.strip())
                    proc.stdin.write("stop\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                    proc.terminate()
                    proc.wait(timeout=10)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            return sgfs, err_p.read_text(encoding="utf-8")

        sgfs_pt, err_sp_pt = _run_det_sp(disable_ort=True)
        sgfs_or, err_sp_or = _run_det_sp(disable_ort=False)
        assert len(sgfs_pt) == 8 and len(sgfs_or) == 8
        assert "ONNX Runtime CPU enabled" not in err_sp_pt
        assert "ONNX Runtime CPU enabled" in err_sp_or
        # Check same game returns & move sequences across all 8 batched games
        for idx, (s1, s2) in enumerate(zip(sgfs_pt, sgfs_or)):
            p1, p2 = s1.split(), s2.split()
            assert p1[1:4] == p2[1:4], f"Game {idx} metadata mismatch: {p1[:5]} vs {p2[:5]}"
            assert abs(float(p1[4]) - float(p2[4])) < 1e-4

        # 3. Console in-process load_model: a.pt (.onnx) -> b.pt (.onnx) -> c_only.pt (LibTorch)
        #    AND verify MINIZERO_ORT_MODEL is ignored when reloading to different .pt!
        conf_rl = (
            f"nn_file_name={pt_a}:program_seed=5:program_auto_seed=false:program_quiet=false:"
            "actor_use_playout_cap_randomization=false:actor_use_random_rotation_features=false:"
            "actor_use_gumbel_noise=false:actor_num_simulation=4:actor_gumbel_sample_size=4"
        )
        rep_b_ref, _ = _run_console(BASE_CFG, conf_rl.replace(str(pt_a), str(pt_b)), ["set_seed 5", "eval_value", "quit"], _cpu_env({"MINIZERO_DISABLE_ORT": "1"}))
        val_b_ref = float(rep_b_ref[1].split()[-1])

        reload_cmds = [
            "set_seed 5",
            "eval_value",
            f"load_model {pt_b}",
            "set_seed 5",
            "eval_value",
            f"load_model {pt_c}",
            "set_seed 5",
            "eval_value",
            "quit",
        ]
        rep_rl, err_rl = _run_console(
            BASE_CFG,
            conf_rl,
            reload_cmds,
            _cpu_env({"MINIZERO_ORT_MODEL": str(onnx_a), "MINIZERO_ORT_VERBOSE": "1"}),
        )
        assert "ignoring MINIZERO_ORT_MODEL" in err_rl
        assert str(onnx_b) in err_rl  # b.pt used its own sibling b.onnx!
        # eval_value replies are at indices 1 (a), 4 (b), 7 (c_only == b weights)
        val_a = float(rep_rl[1].split()[-1])
        val_b = float(rep_rl[4].split()[-1])
        val_c = float(rep_rl[7].split()[-1])
        assert abs(val_b - val_b_ref) < 1e-4, f"Reloaded b.pt mixed weights! got {val_b} vs {val_b_ref}"
        assert abs(val_c - val_b_ref) < 1e-4, f"Reloaded c_only.pt mixed weights! got {val_c} vs {val_b_ref}"
        assert abs(val_a - val_b_ref) > 1e-3, "Test setup sanity: a.pt and b.pt must have distinct values"

        # 4. In-place -mode sp load_model reload on the SAME AlphaZeroNetwork instance (a -> b -> c_only)
        sp_reload_conf = (
            f"nn_file_name={pt_a}:program_seed=9:program_auto_seed=false:program_quiet=false:"
            "zero_num_parallel_games=4:zero_num_threads=2:env_galcon_max_episode_steps=10:"
            "actor_use_playout_cap_randomization=false:"
            "actor_num_simulation=4:actor_sampled_action_size=4:actor_sampled_root_action_size=4:"
            "actor_gumbel_sample_size=4"
        )
        err_sp_rl = td_path / "sp_reload.err"
        sgfs_rl = []
        with open(err_sp_rl, "w") as ef:
            proc = subprocess.Popen(
                [str(EXE), "-mode", "sp", "-conf_file", str(BASE_CFG), "-conf_str", sp_reload_conf],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=ef, text=True,
                env=_cpu_env({"MINIZERO_ORT_MODEL": str(onnx_a), "MINIZERO_ORT_VERBOSE": "1"}),
                bufsize=1,
            )
            try:
                assert proc.stdin and proc.stdout
                proc.stdin.write("start\n")
                proc.stdin.flush()
                deadline = time.monotonic() + 30.0
                while len(sgfs_rl) < 2 and time.monotonic() < deadline:
                    ln = proc.stdout.readline()
                    if not ln:
                        break
                    if ln.startswith("SelfPlay ") and "(;GM[galcon" in ln:
                        sgfs_rl.append(ln)
                # Reload in-place to b.pt (has sibling b.onnx), then c_only.pt (LibTorch only)
                proc.stdin.write(f"stop\nload_model {pt_b}\nstart\n")
                proc.stdin.flush()
                while len(sgfs_rl) < 4 and time.monotonic() < deadline:
                    ln = proc.stdout.readline()
                    if not ln:
                        break
                    if ln.startswith("SelfPlay ") and "(;GM[galcon" in ln:
                        sgfs_rl.append(ln)
                proc.stdin.write(f"stop\nload_model {pt_c}\nstart\n")
                proc.stdin.flush()
                while len(sgfs_rl) < 6 and time.monotonic() < deadline:
                    ln = proc.stdout.readline()
                    if not ln:
                        break
                    if ln.startswith("SelfPlay ") and "(;GM[galcon" in ln:
                        sgfs_rl.append(ln)
                proc.stdin.write("stop\n")
                proc.stdin.flush()
                proc.stdin.close()
                proc.terminate()
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

        assert len(sgfs_rl) >= 6
        err_sp_rl_txt = err_sp_rl.read_text(encoding="utf-8")
        assert err_sp_rl_txt.count("ignoring MINIZERO_ORT_MODEL") >= 2
        assert str(onnx_b) in err_sp_rl_txt
