"""CPU-only unit tests for KataGo-style Exponential Moving Average (EMA) in minizero.learner.train."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

MINIZERO_ROOT = Path(__file__).resolve().parent.parent
if str(MINIZERO_ROOT) not in sys.path:
    sys.path.insert(0, str(MINIZERO_ROOT))

import minizero.learner.train as train_mod
from minizero.learner.train import Model, _sanitize_ema_decay, _unwrap_network, train


def _make_fake_py(
    *,
    ema_decay=0.0,
    ema_use_warmup=True,
    ema_export_as_pt=False,
    norm_type="LN",
    block_type="resnet",
    policy_head_type="flat",
    num_input_channels=6,
    input_h=4,
    input_w=4,
    num_hidden_channels=8,
    num_blocks=1,
    action_size=17,
    pair_action_size=17,
    num_send_pcts=1,
    max_planets=6,
    max_fleets_per_side=4,
    enable_multiselect=False,
    aux_own_scale=0.0,
    aux_prod_scale=0.0,
    training_step=4,
    training_display_step=2,
    batch_size=2,
    learning_rate=1e-2,
    optimizer="AdamW",
    weight_decay=0.01,
    grad_clip_value=0.0,
):
    return SimpleNamespace(
        get_game_name=lambda: "galcon",
        get_nn_num_input_channels=lambda: num_input_channels,
        get_nn_input_channel_height=lambda: input_h,
        get_nn_input_channel_width=lambda: input_w,
        get_nn_num_hidden_channels=lambda: num_hidden_channels,
        get_nn_hidden_channel_height=lambda: input_h,
        get_nn_hidden_channel_width=lambda: input_w,
        get_nn_num_action_feature_channels=lambda: 1,
        get_nn_num_blocks=lambda: num_blocks,
        get_nn_action_size=lambda: action_size,
        get_nn_num_value_hidden_channels=lambda: 16,
        get_nn_discrete_value_size=lambda: 1,
        get_nn_type_name=lambda: "alphazero",
        get_nn_norm_type=lambda: norm_type,
        get_nn_block_type=lambda: block_type,
        get_nn_policy_head_type=lambda: policy_head_type,
        get_nn_policy_head_embed_dim=lambda: 8,
        get_nn_pct_head_hidden_dim=lambda: 16,
        get_nn_num_send_pcts=lambda: num_send_pcts,
        get_nn_pair_action_size=lambda: pair_action_size,
        get_nn_multiselect_hidden_dim=lambda: 16,
        get_env_galcon_max_planets=lambda: max_planets,
        get_env_galcon_max_fleets_per_side=lambda: max_fleets_per_side,
        get_env_galcon_enable_multiselect=lambda: enable_multiselect,
        get_aux_ownership_loss_scale=lambda: aux_own_scale,
        get_aux_prod_share_loss_scale=lambda: aux_prod_scale,
        get_multiselect_sel_loss_scale=lambda: 1.0,
        get_multiselect_pct_loss_scale=lambda: 0.5,
        get_optimizer=lambda: optimizer,
        get_learning_rate=lambda: learning_rate,
        get_momentum=lambda: 0.9,
        get_weight_decay=lambda: weight_decay,
        get_value_loss_scale=lambda: 1.0,
        get_grad_clip_value=lambda: grad_clip_value,
        get_nn_use_bf16=lambda: False,
        get_learner_torch_compile=lambda: "",
        get_learner_ema_decay=lambda: ema_decay,
        get_learner_ema_use_warmup=lambda: ema_use_warmup,
        get_learner_ema_export_as_pt=lambda: ema_export_as_pt,
        get_training_step=lambda: training_step,
        get_training_display_step=lambda: training_display_step,
        get_batch_size=lambda: batch_size,
        use_gumbel=lambda: True,
        use_per=lambda: False,
        use_playout_cap_randomization=lambda: False,
    )


class _DummyTBWriter:
    def __init__(self):
        self.scalars = []
        self.writer = self

    def add_scalar(self, tag, value, step):
        self.scalars.append((tag, float(value), int(step)))

    def log_training_info(self, info, step, denom):
        pass

    def log_selfplay_metrics(self, end_iter):
        pass

    def flush(self):
        pass


class _ScriptedDataLoader:
    def __init__(self, batches):
        self._batches = list(batches)

    def load_data(self, training_dir, start_iter, end_iter):
        pass

    def iter_batches(self, num_steps, device="cpu", prefetch=True):
        assert num_steps == len(self._batches)
        for batch in self._batches:
            yield batch


def test_pybind_ema_config_defaults_and_overrides():
    from build.galcon import minizero_py

    assert minizero_py.load_config_string(
        "learner_ema_decay=0.0:learner_ema_use_warmup=true:learner_ema_export_as_pt=false"
    )
    assert minizero_py.get_learner_ema_decay() == pytest.approx(0.0)
    assert minizero_py.get_learner_ema_use_warmup() is True
    assert minizero_py.get_learner_ema_export_as_pt() is False

    assert minizero_py.load_config_string(
        "learner_ema_decay=0.999:learner_ema_use_warmup=false:learner_ema_export_as_pt=true"
    )
    assert minizero_py.get_learner_ema_decay() == pytest.approx(0.999, rel=1e-6)
    assert minizero_py.get_learner_ema_use_warmup() is False
    assert minizero_py.get_learner_ema_export_as_pt() is True

    # Restore defaults so later tests see clean global C++ config state
    assert minizero_py.load_config_string(
        "learner_ema_decay=0.0:learner_ema_use_warmup=true:learner_ema_export_as_pt=false"
    )


def test_sanitize_ema_decay_bounds():
    assert _sanitize_ema_decay(0.0) == 0.0
    assert _sanitize_ema_decay(-0.5) == 0.0
    assert _sanitize_ema_decay(float("nan")) == 0.0
    assert _sanitize_ema_decay(float("inf")) == 0.0
    assert _sanitize_ema_decay(0.999) == pytest.approx(0.999)
    clamped = _sanitize_ema_decay(1.0)
    assert 0.999 < clamped < 1.0
    assert _sanitize_ema_decay(1.5) == clamped


@pytest.mark.parametrize("decay", [0.0, -0.25])
def test_ema_disabled_creates_no_shadow_and_saves_standard_files(monkeypatch, tmp_path, decay):
    torch.manual_seed(11)
    monkeypatch.setattr(train_mod, "py", _make_fake_py(ema_decay=decay), raising=False)
    (tmp_path / "model").mkdir(parents=True, exist_ok=True)

    model = Model()
    assert model.device.type == "cpu"
    model.load_model(str(tmp_path), "")

    assert model.ema_decay == 0.0
    assert model.ema_network is None
    assert model.ema_updates == 0

    model.update_ema()
    assert model.ema_network is None
    assert model.ema_updates == 0

    model.training_step = 5
    model.save_model(str(tmp_path))

    saved_files = sorted(p.name for p in (tmp_path / "model").iterdir())
    assert saved_files == ["weight_iter_5.pkl", "weight_iter_5.pt"]

    snapshot = torch.load(tmp_path / "model" / "weight_iter_5.pkl", map_location="cpu")
    assert "ema_network" not in snapshot
    assert "ema_updates" not in snapshot

    scripted = torch.jit.load(str(tmp_path / "model" / "weight_iter_5.pt"), map_location="cpu")
    scripted.eval()
    model.network.eval()
    x = torch.randn(2, 6, 4, 4)
    with torch.no_grad():
        out_live = model.network(x)
        out_pt = scripted(x)
    assert torch.allclose(out_live["policy_logit"], out_pt["policy_logit"], atol=1e-5)
    assert torch.allclose(out_live["value"], out_pt["value"], atol=1e-5)


def test_ema_math_warmup_and_buffers(monkeypatch, tmp_path):
    torch.manual_seed(23)
    # Use BN so the network contains both float buffers (running_mean/running_var) and int64 buffer (num_batches_tracked)
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.99, ema_use_warmup=True, norm_type="BN"),
        raising=False,
    )
    model = Model()
    model.load_model(str(tmp_path), "")

    assert model.ema_network is not None
    assert model.ema_network is not model.network
    assert model.ema_network.training is False
    assert all(not p.requires_grad for p in model.ema_network.parameters())
    assert all(p.dtype == torch.float32 for p in model.ema_network.parameters() if p.is_floating_point())

    # Set known initial values on both live and EMA
    with torch.no_grad():
        for p in model.network.parameters():
            p.fill_(1.0)
        for p in model.ema_network.parameters():
            p.fill_(1.0)
        for b in model.network.buffers():
            b.fill_(0.0 if b.is_floating_point() else 0)
        for b in model.ema_network.buffers():
            b.fill_(0.0 if b.is_floating_point() else 0)

    expected_w = 1.0
    expected_fbuf = 0.0
    step_values = [2.0, 4.0, -1.0, 3.5, 5.0]
    fbuf_values = [0.5, 1.5, -0.5, 2.0, 1.0]

    for n, (w_val, b_val) in enumerate(zip(step_values, fbuf_values)):
        eff_decay = min(0.99, (1.0 + n) / (10.0 + n))
        assert model.get_ema_effective_decay() == pytest.approx(eff_decay, abs=1e-12)
        with torch.no_grad():
            for p in model.network.parameters():
                p.fill_(w_val)
            for b in model.network.buffers():
                if b.is_floating_point():
                    b.fill_(b_val)
                else:
                    b.fill_(n + 1)

        model.update_ema()
        expected_w = eff_decay * expected_w + (1.0 - eff_decay) * w_val
        expected_fbuf = eff_decay * expected_fbuf + (1.0 - eff_decay) * b_val

        assert model.ema_updates == n + 1
        for p in model.ema_network.parameters():
            assert torch.allclose(p, torch.full_like(p, expected_w), atol=1e-6)
        for b in model.ema_network.buffers():
            if b.is_floating_point():
                assert torch.allclose(b, torch.full_like(b, expected_fbuf), atol=1e-6)
            else:
                assert torch.equal(b, torch.full_like(b, n + 1))


def test_ema_math_without_warmup_and_small_decay_cap(monkeypatch, tmp_path):
    torch.manual_seed(29)
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.8, ema_use_warmup=False),
        raising=False,
    )
    model = Model()
    model.load_model(str(tmp_path), "")

    with torch.no_grad():
        for p in model.network.parameters():
            p.fill_(0.0)
        for p in model.ema_network.parameters():
            p.fill_(0.0)

    expected = 0.0
    for n, w_val in enumerate([1.0, 2.0, 3.0, -4.0]):
        assert model.get_ema_effective_decay() == pytest.approx(0.8, abs=1e-12)
        with torch.no_grad():
            for p in model.network.parameters():
                p.fill_(w_val)
        model.update_ema()
        expected = 0.8 * expected + 0.2 * w_val
        assert model.ema_updates == n + 1
        for p in model.ema_network.parameters():
            assert torch.allclose(p, torch.full_like(p, expected), atol=1e-6)

    # Also verify warmup respects small decay < 1/10 on n=0
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.05, ema_use_warmup=True),
        raising=False,
    )
    model_small = Model()
    model_small.load_model(str(tmp_path), "")
    assert model_small.get_ema_effective_decay() == pytest.approx(0.05, abs=1e-12)


def test_ema_not_updated_on_nan_loss_or_nan_grad(monkeypatch, tmp_path):
    torch.manual_seed(31)
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(
            ema_decay=0.9,
            ema_use_warmup=True,
            training_step=4,
            training_display_step=2,
            batch_size=2,
            learning_rate=5e-2,
        ),
        raising=False,
    )
    (tmp_path / "model").mkdir(parents=True, exist_ok=True)
    (tmp_path / "sgf").mkdir(parents=True, exist_ok=True)

    model = Model()
    model.load_model(str(tmp_path), "")

    def make_batch(nan_value=False):
        feats = torch.randn(2, 6, 4, 4)
        pol = torch.full((2, 1, 17), 1.0 / 17.0)
        val = torch.tensor([[[float("nan")]], [[0.5]]]) if nan_value else torch.tensor([[[0.5]], [[-0.5]]])
        loss_scale = torch.ones(2)
        sampled_idx = np.zeros(4, dtype=np.int32)
        return (feats, None, pol, val, None, loss_scale, sampled_idx, None, None, None, None)

    batches = [
        make_batch(nan_value=False),  # step 0 -> finite
        make_batch(nan_value=True),   # step 1 -> NaN loss -> SKIP
        make_batch(nan_value=False),  # step 2 -> finite
        make_batch(nan_value=False),  # step 3 -> NaN grad injected -> SKIP
    ]

    # Inject a NaN gradient specifically on step 3 via a backward hook
    first_param = next(model.network.parameters())

    def _corrupt_grad_on_step_3(grad):
        if model.training_step == 3:
            return torch.full_like(grad, float("nan"))
        return grad

    first_param.register_hook(_corrupt_grad_on_step_3)

    # Spy on update_ema to record exact call steps and snapshot EMA weights after each step
    ema_call_steps = []
    orig_update_ema = model.update_ema

    def _spy_update_ema():
        ema_call_steps.append(model.training_step)
        orig_update_ema()

    monkeypatch.setattr(model, "update_ema", _spy_update_ema)

    tb_writer = _DummyTBWriter()
    data_loader = _ScriptedDataLoader(batches)
    train(model, str(tmp_path), data_loader, tb_writer, start_iter=1, end_iter=1)

    assert model.training_step == 4
    assert model.nan_guard_skips == 2
    assert model.ema_updates == 2
    assert ema_call_steps == [0, 2]

    # Verify all EMA weights remain finite after the mixed finite/NaN steps
    for p in model.ema_network.parameters():
        assert torch.isfinite(p).all()

    # Check TensorBoard recorded ema_updates and ema_effective_decay at display steps
    tags = {tag for tag, _, _ in tb_writer.scalars}
    assert "train/ema_updates" in tags
    assert "train/ema_effective_decay" in tags

    # Directly verify calling a skipped batch leaves EMA weights bit-for-bit identical
    ema_before = {k: v.clone() for k, v in model.ema_network.state_dict().items()}
    monkeypatch.setattr(train_mod.py, "get_training_step", lambda: 1)
    train(model, str(tmp_path), _ScriptedDataLoader([make_batch(nan_value=True)]), tb_writer, start_iter=1, end_iter=1)
    assert model.ema_updates == 2
    for k, v in model.ema_network.state_dict().items():
        assert torch.equal(v, ema_before[k]), f"EMA tensor {k} changed on skipped NaN step"


@pytest.mark.parametrize(
    "arch_kwargs,input_shape",
    [
        (
            dict(
                norm_type="LN",
                block_type="global_pool",
                policy_head_type="factored_spatial",
                num_input_channels=6,
                input_h=4,
                input_w=4,
                num_hidden_channels=8,
                num_blocks=1,
                action_size=1 + 16 * 16 * 4,
                pair_action_size=1 + 16 * 16,
                num_send_pcts=4,
            ),
            (2, 6, 4, 4),
        ),
        (
            dict(
                norm_type="LN",
                block_type="entity_transformer_fast",
                policy_head_type="factored_spatial",
                num_input_channels=36,
                input_h=6 + 2 * 4,
                input_w=1,
                num_hidden_channels=16,
                num_blocks=1,
                action_size=1 + 6,
                pair_action_size=1 + 6,
                num_send_pcts=4,
                max_planets=6,
                max_fleets_per_side=4,
                enable_multiselect=True,
                aux_own_scale=0.2,
                aux_prod_scale=0.05,
            ),
            (2, 36, 14, 1),
        ),
    ],
)
def test_ema_passive_and_active_pt_export_and_torchscript_parity(
    monkeypatch, tmp_path, arch_kwargs, input_shape
):
    torch.manual_seed(41)
    (tmp_path / "model").mkdir(parents=True, exist_ok=True)

    # Build a valid input tensor (with valid entity channel 0 > 0.5 for entity transformer)
    x = torch.randn(*input_shape)
    if arch_kwargs["block_type"] == "entity_transformer_fast":
        x[:, 0, :4, 0] = 1.0  # 4 active planets
        x[:, 0, 4:6, 0] = 0.0
        x[:, 0, 6:8, 0] = 1.0  # 2 active own fleets
        x[:, 0, 8:10, 0] = 0.0
        x[:, 0, 10:12, 0] = 1.0  # 2 active enemy fleets
        x[:, 0, 12:14, 0] = 0.0

    # --- Passive mode (export_as_pt=False): weight_iter_N.pt = live, weight_iter_N_ema.pt = EMA ---
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.95, ema_use_warmup=False, ema_export_as_pt=False, **arch_kwargs),
        raising=False,
    )
    model = Model()
    model.load_model(str(tmp_path), "")

    # Diverge live weights strongly from EMA weights via explicit perturbation + 1 EMA update
    with torch.no_grad():
        for p in model.network.parameters():
            p.add_(0.25)
    model.update_ema()
    with torch.no_grad():
        for p in model.network.parameters():
            p.add_(0.50)

    model.training_step = 42
    model.save_model(str(tmp_path))

    passive_files = sorted(p.name for p in (tmp_path / "model").iterdir())
    assert passive_files == [
        "weight_iter_42.pkl",
        "weight_iter_42.pt",
        "weight_iter_42_ema.pt",
    ]

    model.network.eval()
    with torch.no_grad():
        expected_live = model.network(x)
        expected_ema = model.ema_network(x)
    # Sanity: live and EMA outputs must meaningfully differ
    assert not torch.allclose(expected_live["value"], expected_ema["value"], atol=1e-4)

    pt_primary = torch.jit.load(str(tmp_path / "model" / "weight_iter_42.pt"), map_location="cpu")
    pt_ema = torch.jit.load(str(tmp_path / "model" / "weight_iter_42_ema.pt"), map_location="cpu")
    pt_primary.eval()
    pt_ema.eval()
    with torch.no_grad():
        out_primary = pt_primary(x)
        out_ema = pt_ema(x)

    assert torch.allclose(out_primary["policy_logit"], expected_live["policy_logit"], atol=1e-5)
    assert torch.allclose(out_primary["value"], expected_live["value"], atol=1e-5)
    assert torch.allclose(out_ema["policy_logit"], expected_ema["policy_logit"], atol=1e-5)
    assert torch.allclose(out_ema["value"], expected_ema["value"], atol=1e-5)

    # --- Active mode (export_as_pt=True): weight_iter_N.pt = EMA, weight_iter_N_live.pt = live ---
    model.ema_export_as_pt = True
    model.training_step = 43
    model.save_model(str(tmp_path))

    active_files = sorted(p.name for p in (tmp_path / "model").glob("weight_iter_43*"))
    assert active_files == [
        "weight_iter_43.pkl",
        "weight_iter_43.pt",
        "weight_iter_43_live.pt",
    ]

    pt_active_primary = torch.jit.load(str(tmp_path / "model" / "weight_iter_43.pt"), map_location="cpu")
    pt_active_live = torch.jit.load(str(tmp_path / "model" / "weight_iter_43_live.pt"), map_location="cpu")
    pt_active_primary.eval()
    pt_active_live.eval()
    with torch.no_grad():
        out_act_primary = pt_active_primary(x)
        out_act_live = pt_active_live(x)

    assert torch.allclose(out_act_primary["policy_logit"], expected_ema["policy_logit"], atol=1e-5)
    assert torch.allclose(out_act_primary["value"], expected_ema["value"], atol=1e-5)
    assert torch.allclose(out_act_live["policy_logit"], expected_live["policy_logit"], atol=1e-5)
    assert torch.allclose(out_act_live["value"], expected_live["value"], atol=1e-5)


def test_ema_checkpoint_roundtrip_and_legacy_resume(monkeypatch, tmp_path, capsys):
    torch.manual_seed(53)
    (tmp_path / "model").mkdir(parents=True, exist_ok=True)

    # 1. Save with EMA active after 7 updates
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.99, ema_use_warmup=True, ema_export_as_pt=False),
        raising=False,
    )
    model1 = Model()
    model1.load_model(str(tmp_path), "")
    for step in range(7):
        with torch.no_grad():
            for p in model1.network.parameters():
                p.add_(0.05 * (step + 1))
        model1.update_ema()
    # Add one more live shift so live != EMA at save time
    with torch.no_grad():
        for p in model1.network.parameters():
            p.add_(0.3)
    model1.training_step = 7
    model1.save_model(str(tmp_path))

    # 2. Resume into a fresh Model and verify exact roundtrip
    model2 = Model()
    model2.load_model(str(tmp_path), "weight_iter_7.pkl")

    assert model2.training_step == 7
    assert model2.ema_updates == 7
    assert model2.ema_network is not None
    assert model2.ema_network.training is False
    assert all(not p.requires_grad for p in model2.ema_network.parameters())
    assert model2.get_ema_effective_decay() == pytest.approx(min(0.99, (1.0 + 7.0) / (10.0 + 7.0)), abs=1e-12)

    for (k1, v1), (k2, v2) in zip(model1.network.state_dict().items(), model2.network.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    for (k1, v1), (k2, v2) in zip(model1.ema_network.state_dict().items(), model2.ema_network.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    # Verify live and EMA remained distinct across roundtrip
    assert any(
        not torch.equal(p_live, p_ema)
        for p_live, p_ema in zip(model2.network.parameters(), model2.ema_network.parameters())
    )

    # 3. Create a legacy checkpoint (no 'ema_network' / 'ema_updates') and resume with EMA enabled
    legacy_snapshot = torch.load(tmp_path / "model" / "weight_iter_7.pkl", map_location="cpu")
    legacy_snapshot.pop("ema_network")
    legacy_snapshot.pop("ema_updates")
    torch.save(legacy_snapshot, tmp_path / "model" / "weight_iter_7_legacy.pkl")

    capsys.readouterr()  # clear previous stderr
    model_legacy = Model()
    model_legacy.load_model(str(tmp_path), "weight_iter_7_legacy.pkl")
    err = capsys.readouterr().err

    assert model_legacy.training_step == 7
    assert model_legacy.ema_network is not None
    assert model_legacy.ema_updates == 0
    assert model_legacy.ema_network.training is False
    assert all(not p.requires_grad for p in model_legacy.ema_network.parameters())
    assert "Legacy checkpoint" in err and "ema_network" in err

    # EMA must be initialized exactly from the loaded live weights
    for (kl, vl), (ke, ve) in zip(
        model_legacy.network.state_dict().items(),
        model_legacy.ema_network.state_dict().items(),
    ):
        assert kl == ke and torch.equal(vl, ve)


def test_ema_unwrap_wrapper_compatibility(monkeypatch, tmp_path):
    torch.manual_seed(61)
    (tmp_path / "model").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        train_mod,
        "py",
        _make_fake_py(ema_decay=0.5, ema_use_warmup=False, ema_export_as_pt=True),
        raising=False,
    )
    model = Model()
    model.load_model(str(tmp_path), "")
    base_net = model.network

    # Simulate a torch.compile OptimizedModule wrapper via _orig_mod
    class _FakeCompiledWrapper(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self._orig_mod = mod

        def forward(self, *args, **kwargs):
            return self._orig_mod(*args, **kwargs)

    wrapped = _FakeCompiledWrapper(base_net)
    assert _unwrap_network(wrapped) is base_net

    model.network = wrapped
    with torch.no_grad():
        for p in base_net.parameters():
            p.add_(1.0)
    model.update_ema()
    assert model.ema_updates == 1

    model.training_step = 1
    model.save_model(str(tmp_path))
    assert (tmp_path / "model" / "weight_iter_1.pt").is_file()
    assert (tmp_path / "model" / "weight_iter_1_live.pt").is_file()
    assert torch.jit.load(str(tmp_path / "model" / "weight_iter_1.pt"), map_location="cpu") is not None
    assert torch.jit.load(str(tmp_path / "model" / "weight_iter_1_live.pt"), map_location="cpu") is not None
