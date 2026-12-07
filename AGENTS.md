# MiniZero (Galcon Fork) — Agent Guide

High-signal notes for building, running, testing, and modifying Galcon in this repository (`esparano/minizero`, forked from `rlglab/minizero`).

## 1. Architecture & Dependencies

- **Zero LightZero dependency:** The C++ Galcon environment (`minizero/environment/galcon/galcon.{h,cpp}`) compiles `galcon-bot-arena`'s C++17 `sim_core.cpp` directly (configured via `GALCON_BOT_ARENA_DIR`, default `/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena`).
- **Two conda environments (do not mix or mutate `lightzero`):**
  - **Runtime Python / PyTorch / Pytest:** `/home/evan/miniconda3/envs/lightzero/bin/python3` & `pytest` (PyTorch 2.12+cu130, pybind11 3.0.4). Active LightZero runs use this env — keep it read-only.
  - **Isolated C++ build toolchain:** `/home/evan/miniconda3/envs/minizero_deps`
    - Pins `libboost-devel=1.85.*` (**Boost 1.87+ breaks MiniZero** because `boost::asio::io_service` and `deadline_timer` were removed).
    - Provides `cuda-nvcc=13.0.*`, `cuda-libraries-dev=13.0.*`, `cuda-driver-dev=13.0.*`, and `g++ 15.2` with a glibc 2.39 sysroot (avoids Ubuntu glibc 2.41+ `rsqrt` vs. CUDA 13.0 `nvcc` compile errors via `-DCMAKE_CUDA_HOST_COMPILER`).

## 2. Build & Test Commands

- **Full configure + build:**
  ```bash
  ./scripts/build-conda.sh galcon release
  ```
- **Incremental C++ rebuild (polite alongside GPU runs):**
  ```bash
  nice -n 19 make -C build/galcon -j4
  ```
- **WSL `PATH` gotcha:**
  - CMake hangs (>60s) if Windows `/mnt/c/...` paths are in `PATH` (`scripts/build-conda.sh` strips `/mnt/c`).
  - Runtime GPU scripts need `/usr/lib/wsl/lib` in `PATH` so `nvidia-smi` works (`scripts/train-galcon.sh` handles this).
- **Atari/OpenCV guard:** Galcon builds without OpenCV. Keep any Atari/OpenCV code behind `#if ATARI`.
- **Regression test suite (6 tests: sim parity, D4 symmetry, TorchScript/LibTorch LN+GN, GPU e2e, CPU-only e2e):**
  ```bash
  /home/evan/miniconda3/envs/lightzero/bin/pytest tests/test_galcon_minizero.py -q
  ```

## 3. Training, CPU-Only Mode & Bot Evaluation

- **One-command local training (`zero-server` + `sp` + `op`):**
  ```bash
  # GPU mode (gpu=0)
  ./scripts/train-galcon.sh <run_name> 200 cfg/galcon_gaz_matched.cfg 0 9999

  # 100% CPU-only mode (gpu=cpu, zero CUDA usage)
  SP_BATCH=32 SP_THREADS=4 nice -n 19 ./scripts/train-galcon.sh <run_name> 200 cfg/galcon_gaz_matched.cfg cpu 9998

  # Resume an existing run non-interactively from the latest checkpoint (keeps models/SGFs/Elo state, trims any partial iter)
  RESUME=1 ENABLE_ELO=1 SP_BATCH=16 SP_THREADS=2 nice -n 19 ./scripts/train-galcon.sh <run_name> 500 cfg/galcon_gaz_matched.cfg cpu 9998
  ```
- **Resuming runs & `zero_start_iteration=0` gotcha:**
  - `scripts/zero-server.sh` supports continuing an existing run directory (loading the latest `weight_iter_<step>.pkl` + `.pt` and trimming any partial/stale tail from `Training.log` and `op.log`), **but** only `zero_start_iteration=0` (or unset) means *"continue from the latest model"*. Because `cfg/galcon_gaz_matched.cfg` has `zero_start_iteration=1`, calling `zero-server.sh` directly without `-conf_str "...:zero_start_iteration=0"` will rewind to iteration 1 instead of resuming from the latest checkpoint.
  - `RESUME=1 ./scripts/train-galcon.sh ...` handles this automatically: it sets `ZERO_SERVER_CONTINUE=1` (non-interactive) and injects `zero_start_iteration=0` unless explicitly overridden. Without `RESUME=1`, `train-galcon.sh` refuses to launch onto an existing run directory so it won't hang on interactive prompts or accidentally wipe a run.
- **LightZero-compatible TensorBoard mirror, Frozen Benchmark Elo & behavioral metrics (`tools/elo_ladder_galcon.py` + `tools/benchmark_pool.py` + `tools/galcon_behavior_metrics.py`):**
  - `ENABLE_ELO=1` runs `tools/elo_ladder_galcon.py` alongside training, writing LightZero-compatible scalars under `<run_dir>/log/{learner,evaluator,elo_evaluator}` (`learner_iter/policy_entropy_avg`, `learner_iter/action0_taken_rate_avg`, `learner_iter/policy_action0_prob_avg`, `learner_iter/total_grad_norm_before_clip_avg`, `async_learner/actor_learner_balance`, all 23+ `async_learner/behavior_*`, `evaluator_iter/behavior_*`, and `elo_iter/behavior_*`) so MiniZero and LightZero overlay directly on the same TensorBoard charts.
  - **Canonical `galcon-bot-arena` Calibration Ladder (default, ruleset-keyed, read-only):** By default (`--benchmark-pool auto`), `elo_ladder_galcon.py` and `benchmark_pool.py` resolve directly to the ruleset-matched canonical ladder in `galcon-bot-arena/ladders/` (e.g., `g2_200x200_6p_sym_ns0-10_np15-100_t100_noredir.json` or `_redir.json`), validating the full normalized `sim_config` so redirect/no-redirect or different map sizes never mix Elo scales. `FrozenBenchmarkPool.load()` automatically applies `CanonicalLadder.curate_benchmark_rungs()` (keeping 1 bot per Elo band + distinct personality anchors `sparky`/`waffleopt`/`wafflenn`/`hivemind` + top-2 bots, and 1 neural checkpoint per ~115 Elo band + top-2 neural checkpoints — e.g. 25 raw → 11 curated rungs on 6p noredir, 15 → 6 on 6p redir; pass `--all-rungs` to `benchmark_pool.py show` to view all raw calibrated rungs). `elo_iter/rating` is fit via 1D Bradley-Terry MLE against the frozen external rungs on fixed held-out map seeds — eliminating cross-run anchor drift and self-play ladder inflation. Arena bot ratings are strictly read-only in MiniZero (`save()` and `sync-bots` refuse to overwrite canonical ladders; recalibrate bots or add a new ruleset in `galcon-bot-arena` via `python -m galcon_bot_arena ladder calibrate ...`). To append a stronger future MiniZero champion without shifting existing ratings, run `PYTHONPATH=. python3 tools/benchmark_pool.py add-rung --id <rung_id> --model <pt> --cfg <cfg> --games 60` (delegates to `galcon_bot_arena.ladders.register_external_checkpoint()`). Self-play ladder Elo is **off by default**; set `ELO_ENABLE_SELF_PLAY=1` (or `--enable-self-play-elo`) to also log self-play Elo under `elo_iter/self_rating` (with arena bot Elos pinned via `fit_bradley_terry_elo_fixed_anchors`). All MiniZero bot benchmark tools (`eval_galcon_bots.py --opponents`, `elo_ladder_galcon.py --anchor-bots`) default to `'all'` (`galcon_bot_arena.bots.list_bots()`) and mirror the active `.cfg` ruleset (including `allow_redirect` / `RedirOrder`) while keeping MiniZero at 1 action per tick.
  - To backfill `log/learner` on an existing run without running Elo matches, clear `<run_dir>/log/learner/events.*`, set `"last_mirrored_op_step": -1` in `<run_dir>/elo_ladder/state.json`, and run `tools/elo_ladder_galcon.py --run-dir <run_dir> --mirror-only` (or restart the Elo daemon).
  - Always link TensorBoard as a clean Markdown hyperlink using the `?pinnedCards=...#timeseries` format so key metrics auto-pin:
    `[Open TensorBoard (Pinned Key Metrics)](http://localhost:6006/?pinnedCards=%5B%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22elo_iter/rating%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22elo_iter/self_rating%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22evaluator_iter/eval/episode_length%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/behavior_send_fraction_mean%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_mean_send_pct_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/value_loss_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_loss_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/consistency_loss_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_entropy_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/action0_taken_rate_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22learner_iter/policy_action0_prob_avg%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/actor_learner_balance%22%7D%2C%7B%22plugin%22%3A%22scalars%22%2C%22tag%22%3A%22async_learner/replay_ratio%22%7D%5D#timeseries)`
- **Configs:**
  - **Simultaneous `0.25s` moves default (`env_galcon_simultaneous_moves=true`):** Mainlined as the C++/Python default and explicitly set in all `cfg/galcon_*.cfg` (`0.25s` ticks, `5` substeps = `20 Hz`, `zero_num_games_per_iteration=50` for `T=100` to keep `~10k` max plies/iter and `rr ≈ 0.0375`; legacy alternating checkpoints require explicit `env_galcon_simultaneous_moves=false`). Validated via `1,200`-game unified simultaneous BT tournament (`sim_025_vs_050_tournament.json`, `50` sims, native multi-order `0.25s` bots): **`sim025_252k` #1 (`1323.1 ± 29.6`, `63.4%` vs neurals)** beat `sim050_236k` (`1277.3`, `23-4-13` = `62.5%`, `+45.8 ± 30.9 Elo`) and `alt_etf_450k` (`1201.7`, `23-2-15`, `+121.4 Elo`), while `sim050_236k` also crushed `alt_etf_450k` (`22-12-6` = `70.0%`, `+75.6 Elo`) at matched `0.50s` cadence. Optional `0.50s` preset kept in `cfg/galcon_entity_tf_sim_050s.cfg` (evaluate on `0.25s` canonical ladders with `--eval-tick-dt 0.25`).
  - `cfg/galcon_sampled_gaz_64ch.cfg`: **promoted 64ch GlobalPool + 5% sends + fleet-redirection production baseline** (`~573k` params: `6` blocks × `64`ch, `emb=64`, `nn_norm_type=LN`, **`nn_block_type=global_pool`**, **`env_galcon_num_send_pcts=20` (5%..100%)**, **`env_galcon_enable_fleet_redirection=true`** [`86,017` actions], `nn_pct_head_hidden_dim=64`, `fleet_top_k=3`, `zero_replay_buffer=40`, `γ=0.995`, `overlap=true`). Validated via unified cross-arm BT tournaments: `64ch` beat `16ch@417k` by **`+105–116 Elo`** (`1,680g`); **`global_pool`** (mainlined across all `cfg/galcon_*.cfg`) added **`+77.1 Elo`** over plain `64ch` ResNet (`400g`, `90–70` sweeping all 4 arms for `+19k` params); **`5%` send increments (`num_send_pcts=20`)** added **`+209.1 Elo` (`6.5σ`)** over `50%`-only `ft_510k` (`560g`, `overnight_pct5_vs_10bgp_tournament.json`, `120–5–35` vs `50%`-only models, `37–3` vs `wafflenn`, neural game length `92t → 62t`). Stage-2 LR decay (`3e-4 → 1e-4`) added **`+45.6 Elo`** (`40–24` combined H2H). **Not necessary on `6p 8×8` (deferred until larger maps/planet counts):** **`10b` depth** (`scale_10b64ch_gp`, `860.9k` params) was dead even at matched `405k` (`18–2–20` vs `6b` GlobalPool) and only `+31 Elo` at `845k` (`~3.3×` learner compute), and plain **`128ch` width** (`1.89M`, `3.5×` params; `128ch+GlobalPool` untested) gave only `+42–46 Elo` over `64ch` ResNet.
  - `cfg/galcon_gaz_matched.cfg`: `73.2k` params (`6` blocks × `16`ch, `nn_norm_type=LN` = `GroupNorm(1, C)`), `50` sims, Gumbel `m=8`, `batch=256`, `AdamW 3e-4`, ~160k transition window (`20 × 100` games), `rr ≈ 0.0375`. Matched to LightZero `main_5_landing7_GN`.
  - `cfg/galcon_sampled_gaz_matched.cfg`: same matched budget with Sampled GAZ (`K=8` with replacement, `tau_root=1.25`).
  - `cfg/galcon_sampled_gmz_matched.cfg`: matched Sampled Gumbel MuZero (`104.0k` params: `6b × 16ch` repr + `6b × 16ch` dyn + `factored_spatial`, `K=8`, `tau_root=1.25`, `unroll=5`). For Classic Sampled PUCT (AZ or MZ), flip `actor_use_gumbel=false` + `actor_use_dirichlet_noise=true` and scale `actor_dirichlet_noise_alpha ~= min(1.0, 10 / K)` (since Dirichlet noise is drawn over the `<= K` expanded root children, not the full action space; use `actor_sampled_root_temperature` `1.2–1.5` or larger `K` to explore unsampled moves).
  - **Replay buffer default (`zero_replay_buffer=20`):** Validated via 5-arm sweep (`rb ∈ {5, 10, 20, 40, 80}`, 3,540-game unified BT tournament): `rb ∈ {10, 20, 40, 80}` form a flat plateau within `7 Elo` (`rb=20` #1 at `1226.8`, `53.0%` H2H), while `rb=5` loses `-39.4 Elo`. Keep `zero_replay_buffer=20` (~160k transitions) at `73.2k` params / `6p`; scaling up to **`40–80`** (~320k–640k transitions) is likely fine/beneficial for larger networks or bigger maps (`rb=80` showed zero staleness drag in exact-sim AlphaZero and went `40-0` vs `waffleopt`).
  - **Discount factor default (`actor_mcts_reward_discount=0.995`):** Validated via 6-arm sweep (`γ ∈ {0.990, 0.992, 0.995, 0.997, 0.998, 1.000}`, 1,680g unified BT + 3,360g 2-run avg): `γ=0.995` mainlined across all `cfg/galcon_*.cfg` to curb endgame stalling (`waffleopt` win length `78.7 → 59.3` ticks, timeout `47.5% → 32.5%`, `33-7` H2H, ~`-23` to `-30` Elo vs `γ=1.000`); `γ=0.998` keeps full Elo but doesn't curb stalling, while `γ=0.990` loses `-86` to `-121` Elo.
  - `cfg/galcon_gaz.cfg`: `297.0k` params (`3` blocks × `64`ch, `nn_norm_type=GN` = `GroupNorm(8, C)`).
- **Worker & Thread Sizing (`zero_server_overlap_sp_op=true`, `SP_BATCH`/`SP_THREADS`, `learner_num_thread`):**
  - `zero_server_overlap_sp_op=true` (default) overlaps SP and OP (capped at `<= 1` iter lag) and `train.py` double-buffers C++ `DataLoader` sampling behind GPU forward/backward. Tune the two loops separately:
    1. **`learner_num_thread` (inner loop: CPU `DataLoader` vs. GPU step):** Fixed at startup (requires `RESUME=1` to change). Set just high enough that CPU batch replay finishes before the GPU step: **`8–12`** for GPU AlphaZero (fast 1-step OP), **`4–8`** for GPU MuZero (`unroll=5` has a heavier GPU floor).
    2. **`SP_BATCH` / `SP_THREADS` (outer loop: `sp_time` vs. `op_time`):** Target `async_learner/actor_learner_balance` near `0` or slightly `> 0` (`sp_time <= op_time`) so OP runs back-to-back without idle SP wait. On GPU `sp`, keep `SP_BATCH=128–256` with `~32–48` parallel games per `SP_THREAD` (`SP_BATCH=256, SP_THREADS=5–6` or `SP_BATCH=128, SP_THREADS=4`); on CPU `sp`, keep `SP_BATCH ≈ 6–8 × SP_THREADS` (1 single-threaded CPU network per thread). Extra `sp` workers can be hot-attached live via `zero-worker.sh` if `actor_learner_balance < 0`.
- **CPU OpenMP oversubscription trap (65× slowdown if ignored):**
  - LibTorch defaults to all CPU cores (e.g. 16 OpenMP threads), causing severe spin-wait contention on small `8×8` conv batches.
  - Keep `OMP_NUM_THREADS=1` / `at::set_num_threads(1)` for CPU `sp` and `console` (handled automatically in `ActorGroup`, `Console`, `zero-worker.sh`, and `eval_galcon_bots.py`), and let `ActorGroup` spawn one single-threaded CPU network per worker thread (`zero_num_threads`).
  - In `train.py` on CPU, PyTorch threads are capped at `min(4, cpu_count)` (33 ms/step @ `bs=256` vs. 254 ms/step at 16 threads).
- **Google Colab Cloud GPU Training (`galcon_bot_arena.colab_runner`):**
  - Offload extra MiniZero Galcon runs to Google Colab GPUs (Google AI Ultra Compute Units via `/home/evan/.local/bin/colab`, zero overage billing) using the shared runner in `galcon-bot-arena`:
    ```bash
    /home/evan/miniconda3/envs/lightzero/bin/python3 -m galcon_bot_arena.colab_runner run \
      --backend minizero --session mz-l4-1 --gpu L4 \
      --repo-dir /home/evan/MiniZero --sync-interval 300 --max-hours 22.5 \
      --run 'name=mz_colab_1,config=/home/evan/MiniZero/cfg/galcon_sampled_gaz_64ch.cfg,local_dir=/home/evan/minizero_runs/mz_colab_1,end_iter=500,gpu_id=0,sp_batch=256,sp_threads=5,enable_elo=0,extra_conf=learner_num_thread=4' \
      --run 'name=mz_colab_2,config=/home/evan/MiniZero/cfg/galcon_sampled_gaz_64ch.cfg,local_dir=/home/evan/minizero_runs/mz_colab_2,end_iter=500,gpu_id=0,sp_batch=256,sp_threads=5,enable_elo=0,extra_conf=learner_num_thread=4'
    ```
  - Automatically packages `MiniZero` + `galcon-bot-arena` (with canonical `ladders/`), installs Boost + `iproute2` + `pybind11`, compiles `build/galcon/minizero_galcon` with C++20 against Colab's PyTorch 2.14 LibTorch + CUDA 13.0, and launches `scripts/train-galcon.sh` detached (supports multiple `--run` entries on one VM with auto-assigned unique ports `9999`, `9998`, ...). Use `;` inside `extra_conf=...` as the separator for MiniZero `-conf_str` colons `:`.
  - **Benchmarked MiniZero Colab packing & eval best practices (`2026-12-03`, `6b×64ch` `78ch` `fleet_top_k=3`):**
    - **Always run Elo evaluation locally (`enable_elo=0` on Colab):** MiniZero on Colab is SP/vCPU-bound (each `64ch` run uses only `~685 MiB` VRAM, while `sp_time > op_time`). Run `tools/elo_ladder_galcon.py --run-dir <local_dir> --gpu -1 --benchmark-pool auto --min-step-gap 6000` locally on free desktop CPU threads against `colab_runner`'s atomically synced checkpoints so Colab vCPUs stay 100% dedicated to SP+OP and VMs can shut down immediately at `end_iter`.
    - **Pack `2` runs per Colab GPU VM with `SP_BATCH=256`:** On `T4+HighRAM` (8 vCPUs, `2.17 CU/hr`), `SP_BATCH=256` beat `128` by `+10%` (`537` vs `488 st/m`), and **`2×` packed (`SP_BATCH=256, SP_THREADS=3, learner_num_thread=3`)** hit the sweet spot (`609 st/m` total, `5.93 CU/100k`, `75%` GPU / `80%` CPU / `1.37 GiB` VRAM) while `3×` hit the saturation knee (`615 st/m`, `+1%` total for `-33%` per-run speed). `nn_block_type=se` added only `+6.6%` overhead (`572 st/m`), and heavy search (`sims=100, K=16, m=16`) ran at `391 st/m` (`9.26 CU/100k`, `61%` GPU because `op=39.5s` waited on `sp=92.1s`).
    - **Recommended `L4` (`2.73 CU/hr`, 12 vCPUs) settings:** Target `--gpu L4` first (much better CU/step than `T4+HighRAM` when available); pack **`2` runs per L4** with **`sp_batch=256, sp_threads=5, enable_elo=0, extra_conf=learner_num_thread=4`** (giving extra vCPUs to SP, especially on `sims=100`). If Colab's `POST /tun/m/assign` returns transient HTTP `503` on L4, wait/retry or fall back to `T4 --high-mem` (`sp_batch=256, sp_threads=3, learner_num_thread=3`).
  - **Crash & 24h cutoff protection:** Incrementally syncs `model/`, `sgf/`, `cfg/`, `*.cfg`, `elo_ladder/`, `log/`, `tensorboard/`, `Training.log`, `op.log`, and worker logs every `--sync-interval` seconds via atomic merge into `local_dir` (compatible with local TensorBoard `localhost:6006`). At `--max-hours 22.5` (or `Ctrl-C`), it gracefully `SIGTERM`s the run, performs a final sync, and calls `colab stop`. Add `--resume` to upload synced state and continue with `RESUME=1` (`zero_start_iteration=0` automatic) on a fresh Colab VM or locally.
  - **Compute Unit guardrail:** Always default strictly to `--gpu L4` (`2.73 CU/hr`) — **never** use or fall back to higher-tier GPUs (`A100` `9.59 CU/hr`, `H100`, `G4`) unless the user explicitly asks. Colab charges the full hourly rate (`L4`: `2.73 CU/hr`, `T4+HighRAM`: `2.17 CU/hr`, `T4`: `1.32 CU/hr`, High-RAM CPU: `0.26 CU/hr`) while a VM is allocated even when idle. Use `status`/`sync`/`stop` subcommands as needed and always verify `/home/evan/.local/bin/colab usage` reports `Active assignments: 0` after teardown.
- **Bot evaluation against `galcon-bot-arena` (`--gpu -1` for CPU, `--simulations 0` for fast raw-policy eval):**
  ```bash
  PYTHONPATH=. /home/evan/miniconda3/envs/lightzero/bin/python3 tools/eval_galcon_bots.py     --model <run_dir>/model/weight_iter_<step>.pt     --cfg <run_dir>/<run_name>.cfg     --simulations 50 --num-seeds 8 [--gpu -1]
  ```
- **Replays (always official 20 Hz viewer):** Never hand-roll custom/hacky HTML5 canvas replay viewers for Galcon. Always record 20 Hz multi-ship replays via `galcon_bot_arena.replay.render_replay_html(..., g2_data_dir=find_g2_data_dir())` (following the global `galcon-replays` skill for exact MiniZero parity) and deliver as a standalone HTML artifact. When comparing models or bots across seeds, always normalize perspective so the hero/experiment bot is **P1 (Blue, left `home_x < 0`)** and the comparison bot (e.g. `wafflenn`) is **P2 (Red, right `home_x > 0`)** (rotate 180° around `(0, 0)` + swap P1↔P2 colors/labels as needed).
- **Playing bots live in Galcon Playtest (g3) (`galcon-bot-arena/g3_mod/`):**
  - Extended Waffle `galcon_nn_mod` with standalone pure-VEX MiniZero Entity Transformer (`MZ ETF`, 1–5 ms/move) plus a SQLite IPC bridge (`MZ MCTS` 50-sim, AClaybrook `GEN 6.5` / `GEN 6.5+`, `HIVEMIND`, and all 15 `galcon-bot-arena` bots via `ARENA BOT`).
  - **Launch Galcon Playtest through Steam** (AppID `5155210`; running `galcon.exe` directly exits cleanly via Steam's restart check):
    ```powershell
    Start-Process "C:\Program Files (x86)\Steam\steam.exe" -ArgumentList @("-applaunch", "5155210", "-mod", "C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\nnarcade")
    ```
  - **Start the external bot bridge** (WSL2 full-C++ worker + Windows native SQLite WAL relay; defaults to CPU so GPU training runs aren't disrupted):
    ```powershell
    C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\start_bridge.ps1
    ```
  - **Re-export a newer Entity Transformer `.pt` to pure VEX:**
    ```powershell
    python -m galcon_bot_arena.g3_bridge.export_minizero_vex --model <pt> --out C:\Users\Evan\Documents\GitHub\galcon-bot-arena\g3_mod\mznet --parity
    ```

## 4. Critical Invariants & Upstream Gotchas

1. **Normalization naming vs. LightZero:**
   - MiniZero `nn_norm_type=LN` → `nn.GroupNorm(1, C)` (**exact match** to LightZero's `norm_type='GN'` in `main_5_landing7_GN`; spatially D4-equivariant).
   - MiniZero `nn_norm_type=GN` → `nn.GroupNorm(min_div(8, C), C)` (multi-group GroupNorm, e.g. `GroupNorm(8, 16)` / `GroupNorm(8, 64)`).
   - MiniZero `nn_norm_type=BN` → `nn.BatchNorm2d(C)`.
2. **P1-perspective value sign convention:**
   - MiniZero MCTS stores values in Player 1 (`B`) perspective and negates when `action.getPlayer() == 'W'` (`actor_mcts_value_flipping_player='W'`).
   - Galcon inputs default to `env_galcon_fleet_top_k=3` (`78×8×8` = `76` current-player-relative channels + `2` turn-indicator planes `[1,0]` for P1, `[0,1]` for P2; verified Elo-neutral and compute/VRAM-neutral vs `top_k=1` `58×8×8` via 1,790g direct H2H tournament `topk3_verification_tournament_results.json`, `+11.2 ± 16.6 Elo`, `45-2-43`). `AlphaZeroNetwork` feeds only `x[:, :-2]` to the shared ResNet trunk and multiplies the scalar value by `turn_sign = x[:, -2] - x[:, -1]` so P1/P2 share identical weights while outputting P1-perspective values; `MuZeroNetwork` preserves the same exact P1/P2 weight sharing across unroll depths via sign-packed hidden states `(core_h + 1e-3) * turn_sign`.
3. **Random-map replay (`SD[]` SGF tag):**
   - `GalconEnv` persists `SD[<map_seed>]` in SGF records so the C++ `DataLoader` reconstructs exact maps on-the-fly with 8-fold D4 augmentation. Never drop `SD[]` from `getRecord()` or `loadFromString()`.
4. **TorchScript exportability & live-edit hazard:**
   - `AlphaZeroNetwork`, `MuZeroNetwork`, `FactoredSpatialPolicyNetwork`, and `GalconEntityTransformerNetwork` (`minizero/network/py/`) are exported via `torch.jit.script` to `.pt` for C++ LibTorch; keep all forward ops TorchScript-compatible.
   - **Never edit `.py` network files in-place inside a worktree with a live running `op` learner:** `torch.jit.script()` calls `inspect.getsource()` on every checkpoint save and crashes if line numbers shift mid-run. Always create a fresh git worktree for code changes.
5. **Entity Transformer (`entity_transformer*`), `torch.compile`, BF16 & `NaN-Guard`:**
   - **Default (`entity_transformer_fast` + `nn_entity_slice_mode=bucket` + `nn_use_bf16=true`):** Stage 2.A `2,400g` BT (`stage2a_et_opt_fast_vs_unified_300k_tournament.json`) confirmed `_fast` is strictly Elo-neutral vs `entity_transformer` (`-1.9 Elo` @ `300k`, `121-2-117` = `50.8%`, `0` NaNs) with `+40%` e2e (`~7.5×` compiled OP) and bipartite $O(P^2+PF)$ scaling for `26p+`. `entity_transformer_unified` (`1.90×` SP) hit statistical parity (`-11.6 Elo` @ `300k`, `19-0-21`; `47.1%` over `360g` vs `_fast`) — keep as opt-in speed preset for `6p–16p`, and benchmark $O((P+F)^2)$ SP latency before using on `26p+`. Both plateaued by `150k` on `6p`.
   - **`torch.compile` gotchas:** Never use `reduce-overhead` on multi-shape buckets (PyTorch `2.14` CUDA Graph pool aliasing corrupts backward buffers on shape switch → `gnorm=nan` while eager is finite); use **`learner_torch_compile=default`** on PyTorch `2.14+` and **`""`** on local PyTorch `2.12` (Inductor `CantSplit` on multi-shape buckets).
   - **Split precision & `NaN-Guard`:** Keep SP FP32 (`MINIZERO_SP_BF16=1` off; eager SP BF16 is `1.7–2.0×` slower at `d=80`) and use `nn_use_bf16=true` for OP. `train.py`'s `NaN-Guard` skips non-finite steps, logs `[EntityShape]`/`[NaN-Guard]` + 1-shot FP32/BF16 probe + `train/nan_guard_{skips,fallback}`, and auto-falls back after `3` consecutive (`10` total) skips.
6. **Fixed upstream MiniZero bugs (do not regress):**
   - `ActorGroup::handleCommand()` must lock `mutex_` before reading `commands_.empty()` (GCC 15 `-O3 -flto` hoisted the unlocked read into an infinite loop) and flush + `_exit(0)` on `quit` (avoids CUDA/Boost teardown deadlock).
   - `DataLoaderThread::runJob()` uses an explicit `is_loading_data_` flag instead of `!env_strings_.empty()` to prevent load/sample race SIGSEGVs.
7. **Git remotes & shared GPU coordination:**
   - `origin` = `esparano/minizero`, `upstream` = `rlglab/minizero`. Always keep atomic commits with LF line endings and targeted tests.
   - Before launching GPU runs on this machine, check `nvidia-smi` and `/home/evan/LightZero/data_sez/experiments_registry.md` so live LightZero runs are not disrupted.
8. **WSL2 GPU Anti-TDR, SP Cluster & Colab Kernel Guardrails:**
   - **Never run 2+ concurrent local WSL2 CUDA contexts:** Simultaneous CUDA kernel execution across processes on the local RTX 5080 triggers Windows `0x117/0x141/0x193` GPU TDR crashes. Keep the SP Cluster Hub at `max_concurrent_ops=1`, max `1` local GPU SP worker (auto-paused by the Hub's SP↔OP mutex), and `_OpGpuPacer` (`Fast-Safe 15ms/85%`); always run standalone bot evals and replay recordings CPU-only (`--gpu -1`, `OMP_NUM_THREADS=1`, `nice -n 15`) while training/SP is active.
   - **Never kill/timeout WSL `/usr/lib/wsl/lib/nvidia-smi` from daemons:** Aborting in-flight `dxgvmb_send_sync_msg` VMBus ioctls wedges Windows `dxgkrnl` for 20–45s. Query native Windows `/mnt/c/Windows/System32/nvidia-smi.exe` using PID 1's persistent `WSL_INTEROP=/run/WSL/1_interop` socket from a background thread (`tools/sp_cluster/hub.py`).
   - **Colab live-VM rebuilds (`tools/sp_cluster`):** Jupyter executes cells sequentially on a single kernel, so never run a long blocking `colab exec` (e.g., C++ `make`) on a live Colab SP VM — launch it detached (`nohup ... &`) so `SpoolBridge` heartbeats aren't starved (`colab_fleet.py` only reaps after both `≥ 100` consecutive bridge errors and `≥ 30` min silence).
