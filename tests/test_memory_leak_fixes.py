"""Regression tests for learner/analysis memory leak fixes."""

import os
import subprocess
import sys
from pathlib import Path

MINIZERO_ROOT = Path(__file__).resolve().parent.parent


def _write_synthetic_logs(run_dir: Path) -> None:
    """Create minimal Training.log and op.log covering 3 iterations."""
    op_lines = []
    tr_lines = []
    step = 0
    for it in range(1, 4):
        tr_lines.append(f"[2026/12/01_00:0{it}:00.000] [Iteration] ====={it}=====")
        tr_lines.append(f"[2026/12/01_00:0{it}:01.000] [SelfPlay] Start {step}")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.000] [SelfPlay] Finished.")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.001] [SelfPlay # Finished Games] 10")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.002] [SelfPlay Min. Game Lengths] 50")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.003] [SelfPlay Max. Game Lengths] 100")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.004] [SelfPlay Avg. Game Lengths] 75.5")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.005] [SelfPlay Min. Game Returns] -1.0")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.006] [SelfPlay Max. Game Returns] 1.0")
        tr_lines.append(f"[2026/12/01_00:0{it}:05.007] [SelfPlay Avg. Game Returns] 0.1")
        tr_lines.append(f"[2026/12/01_00:0{it}:06.000] [Optimization] Start.")

        op_lines.append(f"[2026-12-01 00:0{it}:06] [Iteration] ====={it}=====")
        for s in range(50, 151, 50):
            step += 50
            op_lines.append(f"[2026-12-01 00:0{it}:07] nn step {step}, lr: 0.0003.")
            op_lines.append("\tloss_total: 1.5")
            op_lines.append("\tloss_policy: 1.0")
            op_lines.append("\taccuracy_policy: 0.45")
            op_lines.append("\tloss_value: 0.5")
        op_lines.append(f"Optimization_Done {step}")
        tr_lines.append(f"[2026/12/01_00:0{it}:10.000] [Optimization] Finished.")

    (run_dir / "op.log").write_text("\n".join(op_lines) + "\n", encoding="utf-8")
    (run_dir / "Training.log").write_text("\n".join(tr_lines) + "\n", encoding="utf-8")


def test_train_import_does_not_load_matplotlib_or_tkagg():
    env = os.environ.copy()
    env["DISPLAY"] = ":0"
    env.pop("MPLBACKEND", None)
    env["PYTHONPATH"] = str(MINIZERO_ROOT)
    code = (
        "import sys; "
        "import minizero.learner.train; "
        "assert 'matplotlib' not in sys.modules, 'train.py should not import matplotlib eagerly'; "
        "assert '_tkinter' not in sys.modules, 'train.py should not load tkinter'"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr: {res.stderr}"


def test_analysis_defaults_to_agg_even_with_display_set():
    env = os.environ.copy()
    env["DISPLAY"] = ":0"
    env.pop("MPLBACKEND", None)
    env["PYTHONPATH"] = str(MINIZERO_ROOT)
    code = (
        "import sys, matplotlib; "
        "import tools.analysis; "
        "be = matplotlib.get_backend().lower(); "
        "assert be == 'agg', f'expected agg backend, got {be}'; "
        "assert '_tkinter' not in sys.modules, 'analysis.py should not load tkinter'"
    )
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stderr: {res.stderr}"


def test_analysis_closes_figures_and_does_not_leak_rss(tmp_path):
    run_dir = tmp_path / "dummy_run"
    run_dir.mkdir()
    _write_synthetic_logs(run_dir)
    out_dir = run_dir / "analysis"
    out_dir.mkdir()

    env = os.environ.copy()
    env["DISPLAY"] = ":0"
    env.pop("MPLBACKEND", None)
    env["PYTHONPATH"] = str(MINIZERO_ROOT)
    script = f"""
import ctypes, gc
from pathlib import Path
import matplotlib.pyplot as plt
from tools.analysis import analysis_

libc = ctypes.CDLL('libc.so.6')
def rss_mb():
    for ln in open('/proc/self/status'):
        if ln.startswith('VmRSS:'):
            return int(ln.split()[1]) / 1024.0

run_dir = {str(run_dir)!r}
out_dir = {str(out_dir)!r}

# Warmup + check files generated
analysis_(run_dir, out_dir, -1, all=False)
assert plt.get_fignums() == [], f'leaked open figures: {{plt.get_fignums()}}'
pngs = sorted(p.name for p in Path(out_dir).glob('*.png'))
assert len(pngs) >= 5, f'expected analysis PNGs, got {{pngs}}'

gc.collect()
libc.malloc_trim(0)
r0 = rss_mb()

for _ in range(6):
    analysis_(run_dir, out_dir, -1, all=False)
    assert plt.get_fignums() == []

gc.collect()
libc.malloc_trim(0)
r1 = rss_mb()
delta = r1 - r0
assert delta < 15.0, f'unexpected RSS growth across 6 analysis_() calls: {{r0:.1f}} -> {{r1:.1f}} MB (delta={{delta:+.1f}} MB)'

# Also verify all=True closes its composite figure cleanly
analysis_(run_dir, out_dir, -1, all=True)
assert plt.get_fignums() == []
assert (Path(out_dir) / 'dummy_run.png').is_file()
print(f'OK: r0={{r0:.1f}} MB, r1={{r1:.1f}} MB, delta={{delta:+.1f}} MB, pngs={{len(pngs)}}')
"""
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_train_skips_analysis_by_default_and_honors_opt_in(tmp_path, monkeypatch):
    """Verify train() skips tools.analysis by default and runs it when MINIZERO_RUN_ANALYSIS=1."""
    if str(MINIZERO_ROOT) not in sys.path:
        sys.path.insert(0, str(MINIZERO_ROOT))
    from minizero.learner import train as train_mod

    run_dir = tmp_path / "dummy_run"
    run_dir.mkdir()
    _write_synthetic_logs(run_dir)

    class _FakePy:
        @staticmethod
        def get_training_step():
            return 0

        @staticmethod
        def use_per():
            return False

    class _FakeDataLoader:
        def load_data(self, *args, **kwargs):
            pass

        def iter_batches(self, num_steps, *args, **kwargs):
            return iter(())

    class _FakeModel:
        training_step = 0
        device = "cpu"

        def save_model(self, *args, **kwargs):
            pass

    class _FakeWriter:
        def add_scalar(self, *args, **kwargs):
            pass

    class _FakeTB:
        writer = _FakeWriter()

        def log_selfplay_metrics(self, *args, **kwargs):
            pass

        def flush(self):
            pass

    monkeypatch.setattr(train_mod, "py", _FakePy, raising=False)
    monkeypatch.delenv("MINIZERO_RUN_ANALYSIS", raising=False)

    train_mod.train(_FakeModel(), str(run_dir), _FakeDataLoader(), _FakeTB(), start_iter=1, end_iter=1)
    assert not (run_dir / "analysis").exists()

    monkeypatch.setenv("MINIZERO_RUN_ANALYSIS", "1")
    train_mod.train(_FakeModel(), str(run_dir), _FakeDataLoader(), _FakeTB(), start_iter=1, end_iter=1)
    assert (run_dir / "analysis").is_dir()
    assert list((run_dir / "analysis").glob("*.png"))
