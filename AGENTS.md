# MiniZero (Galcon Fork) — Agent Guide

High-signal invariants for building, running, testing, and modifying Galcon in this repository (`esparano/minizero`, forked from `rlglab/minizero`).

> **Companion Global Skills** (loaded on demand — use these instead of improvising):
> - `galcon-replays`: Official 20 Hz multi-ship HTML5 replays + bundled CPU-only CLI recorder (`scripts/record_minizero_replays.py`) with P1-Blue-left / P2-Red-right normalization.
> - `minizero-sp-cluster`: SP Cluster Hub (`localhost:8788`), Colab L4 fleet & `colab_runner` packing, graceful Hub restarts (`scripts/restart_hub.sh`), and WSL2 TensorBoard (`scripts/start_tensorboard.sh`).
> - `galcon-g3-playtest`: Launching Galcon Playtest (g3) via Steam, starting the SQLite bot bridge, and exporting `.pt` checkpoints to pure VEX.

## 1. Architecture & Dependencies

- **Zero LightZero dependency:** `minizero/environment/galcon/galcon.{h,cpp}` compiles `galcon-bot-arena`'s C++17 `sim_core.cpp` directly (`GALCON_BOT_ARENA_DIR`, default `/mnt/c/Users/Evan/Documents/GitHub/galcon-bot-arena`).
- **Two conda environments (do not mix or mutate `lightzero`):**
  - **Runtime Python / PyTorch / Pytest:** `/home/evan/miniconda3/envs/lightzero/bin/python3` & `pytest` (PyTorch 2.12+cu130, pybind11 3.0.4). Active LightZero runs use this env — keep read-only.
  - **Isolated C++ build toolchain:** `/home/evan/miniconda3/envs/minizero_deps` — pins `libboost-devel=1.85.*` (**Boost 1.87+ breaks MiniZero**; `io_service`/`deadline_timer` removed), `cuda-nvcc=13.0.*`, and `g++ 15.2` + glibc 2.39 sysroot (`-DCMAKE_CUDA_HOST_COMPILER`).

## 2. Build & Test Commands

- **Full configure + build:** `./scripts/build-conda.sh galcon release`
- **Incremental C++ rebuild (polite alongside GPU runs):** `nice -n 19 make -C build/galcon -j4`
- **WSL `PATH` gotcha:** CMake hangs (>60s) if `/mnt/c/...` is in `PATH` (`build-conda.sh` strips `/mnt/c`); runtime GPU scripts need `/usr/lib/wsl/lib` in `PATH` (`train-galcon.sh` handles this).
- **Atari/OpenCV guard:** Galcon builds without OpenCV — keep any Atari/OpenCV code behind `#if ATARI`.
- **Tests:**
  - Core Galcon regression (`6` tests): `/home/evan/miniconda3/envs/lightzero/bin/pytest tests/test_galcon_minizero.py -q`
  - SP Cluster (`9` tests): `PYTHONPATH=. /home/evan/miniconda3/envs/lightzero/bin/pytest tests/test_sp_cluster.py -q`

## 3. Training, Configs & Bot Evaluation

- **Local training (`zero-server` + `sp` + `op`):**
  ```bash
  ./scripts/train-galcon.sh <run_name> 200 cfg/galcon_gaz_matched.cfg 0 9999                                   # GPU 0
  SP_BATCH=32 SP_THREADS=4 nice -n 19 ./scripts/train-galcon.sh <run_name> 200 cfg/galcon_gaz_matched.cfg cpu 9998  # CPU-only
  RESUME=1 ENABLE_ELO=1 SP_BATCH=16 SP_THREADS=2 nice -n 19 ./scripts/train-galcon.sh <run_name> 500 cfg/galcon_gaz_matched.cfg cpu 9998
  ```
- **Resuming & `zero_start_iteration=0` gotcha:** Only `zero_start_iteration=0` (or unset) means *"continue from latest checkpoint"*. Always use `RESUME=1 ./scripts/train-galcon.sh ...` (sets `ZERO_SERVER_CONTINUE=1` and injects `zero_start_iteration=0`). Without `RESUME=1`, `train-galcon.sh` refuses to overwrite an existing run dir.
- **Canonical `galcon-bot-arena` Elo Ladder (default, ruleset-keyed, read-only):**
  - `ENABLE_ELO=1` runs `tools/elo_ladder_galcon.py` (`--benchmark-pool auto`), resolving to the ruleset-matched canonical ladder in `galcon-bot-arena/ladders/` (`curate_benchmark_rungs()`), fitting 1D Bradley-Terry `elo_iter/rating` on held-out seeds, and mirroring LightZero-compatible scalars under `<run_dir>/log/{learner,evaluator,elo_evaluator}`.
  - Arena bot Elos are strictly read-only in MiniZero (`save()`/`sync-bots` refuse to overwrite canonical ladders; recalibrate in `galcon-bot-arena`). Append a new MiniZero champion via `PYTHONPATH=. python3 tools/benchmark_pool.py add-rung --id <rung_id> --model <pt> --cfg <cfg> --games 60`.
  - Standalone bot eval (use `--gpu -1` while local GPU training/SP is active):
    `PYTHONPATH=. /home/evan/miniconda3/envs/lightzero/bin/python3 tools/eval_galcon_bots.py --model <pt> --cfg <cfg> --simulations 50 --num-seeds 8 --gpu -1`
- **Validated Config Defaults & Key Baselines:**
  - **Simultaneous `0.25s` ticks (`env_galcon_simultaneous_moves=true`):** Default (`5` substeps = 20 Hz, `zero_num_games_per_iteration=50` on `T=100`, `γ=0.995` to curb stalling). Legacy alternating checkpoints require explicit `env_galcon_simultaneous_moves=false`.
  - **CNN baseline (`cfg/galcon_sampled_gaz_64ch.cfg`):** `6b×64ch` `GlobalPool` (`nn_norm_type=LN`), 5% sends (`num_send_pcts=20`), fleet redirection (`86,017` actions), `fleet_top_k=3`, `rb=40`, `γ=0.995`. (`cfg/galcon_{gaz,sampled_gaz,sampled_gmz}_matched.cfg` are `6b×16ch` LightZero-matched baselines with `rb=20`.)
  - **Entity Transformer (`entity_transformer_fast` + `nn_entity_slice_mode=bucket` + `nn_use_bf16=true`):** Production 20p+ architecture (`O(P^2+PF)` bipartite scaling; Elo-neutral vs `entity_transformer` with `+40%` e2e and 0 NaNs).
  - **MCTS Simulation Scaling & PCR Sizing (398-game anchored tournament on `weight_iter_346500.pt`):**
    - **Log-linear scaling (un-saturated to 400 sims):** Default `Gumbel K=8, m=8` scales as `Elo(S) ≈ 1703 + 32.8·log₂(S)` (`R²=0.82`, `+306 Elo` from `1 → 400` sims); raw policy (`1` sim, `1.8 ms/move`) already hits `~1717 Elo`.
    - **Keep `actor_use_gumbel=true`:** Gumbel crushed `PUCT` (`actor_use_gumbel=false`) `10–2` (`+142 Elo`) at `16` sims and matched/edged it at `50–100` sims; essential for low-sim self-play and fast PCR plies.
    - **Match `m` (`actor_gumbel_sample_size`) to simulation budget (`S / m ≥ 2–6`):** At `8` sims, `K=4, m=4` beat `K=8, m=8` `9–3` (75%) and matched `16–32`-sim quality (`~1849 Elo`, `10.7 ms/move`); `m=8` is optimal for `16–50` sims (`5–3` over `m=16` at `50` sims); `m=16` only pays off at `≥100` sims (`4–2` over `m=8` at `100` sims; keep internal `K=8`).
    - **PCR recipe (validated by `pcr_deep` vs `pcr_fast` vs `ms_explore_v2_pcr` A/B runs):**
      - Prefer deep full-search plies (`full=128–160`, `full_m=16`, `K_root=24`, internal `K=8`) with **`p_full=0.35–0.40`** (`exp_20p_ms_pcr_deep` hit `1880 Elo` at `8.0M`/`9.7M` steps, `+220 Elo` ahead of flat `50`-sim `ms_explore_v2_pct` at `9.3M`).
      - Avoid shallow full-search (`exp_20p_ms_pcr_fast` with `full=64, m=8` peaked at `1826` @ `12.1M` then flatlined at `1674–1766` through `19.8M`) and avoid low `p_full` / narrow `full_m` (`exp_20p_ms_explore_v2_pcr` with `p_full=0.25, full_m=8` peaked at `1800` @ `14.0M`).
      - For fast value-rollout plies, `fast=8` with `K=4, m=4` (requires adding `actor_pcr_fast_{gumbel,sampled}_action_size` overrides in C++) matches `16`-sim rollout quality at 2× faster fast-ply speed (`~50–56` avg sims/ply at `p_full=0.35–0.40`). Late-stage runs (`150k+` iters) also benefit from ramping into deep PCR once flat `50`-sim targets bottleneck policy improvement.
- **Worker/Thread Sizing & OpenMP Trap (65× slowdown if ignored):**
  - `zero_server_overlap_sp_op=true` overlaps SP/OP (`<= 1` iter lag). Size `learner_num_thread` to `8–12` (GPU AZ) or `4–8` (GPU MZ); target `actor_learner_balance >= 0`.
  - Always keep `OMP_NUM_THREADS=1` / `at::set_num_threads(1)` for CPU `sp` and `console` (1 single-threaded CPU net per `SP_THREAD`, `SP_BATCH ≈ 6–8 × SP_THREADS`). CPU `train.py` caps PyTorch threads at `min(4, cpu_count)`.

## 4. Critical Invariants & Upstream Gotchas

1. **Normalization naming vs. LightZero:** `nn_norm_type=LN` → `GroupNorm(1, C)` (exact match to LightZero's `GN`, D4-equivariant); `GN` → `GroupNorm(min_div(8, C), C)`; `BN` → `BatchNorm2d(C)`.
2. **P1-perspective value sign:** MCTS stores values in P1 (`B`) perspective and negates on `'W'` (`actor_mcts_value_flipping_player='W'`). CNN inputs (`78×8×8`, `fleet_top_k=3`) feed `x[:, :-2]` to the shared trunk and multiply value by `turn_sign = x[:, -2] - x[:, -1]`.
3. **Random-map replay (`SD[]` SGF tag):** `GalconEnv` persists `SD[<map_seed>]` so C++ `DataLoader` reconstructs exact maps with 8-fold D4 augmentation. Never drop `SD[]`.
4. **TorchScript export & no live `.py` edits:** All `minizero/network/py/` models export via `torch.jit.script`. **Never edit `.py` network/train files in-place inside a worktree with a live running `op` learner** (`inspect.getsource()` crashes on shifted line numbers) — always use a separate git worktree.
5. **`torch.compile`, BF16 & `NaN-Guard`:** Never use `reduce-overhead` on multi-shape entity buckets (PyTorch 2.14 CUDA Graph pool aliasing → `gnorm=nan`); use `learner_torch_compile=default` on PyTorch `2.14+` and `""` on local PyTorch `2.12`. Keep SP FP32 and OP `nn_use_bf16=true` (`NaN-Guard` auto-falls back after 3 consecutive / 10 total skips).
6. **Fixed upstream bugs (do not regress):** `ActorGroup::handleCommand()` locks `mutex_` before reading `commands_.empty()` and uses `_exit(0)` on `quit`; `DataLoaderThread::runJob()` uses explicit `is_loading_data_`.
7. **WSL2 GPU Anti-TDR, SP Cluster & Colab Kernel Guardrails:**
   - **Zero concurrent local WSL2 CUDA contexts:** Running 2+ CUDA processes simultaneously on the RTX 5080 triggers Windows `0x117/0x141/0x193` GPU TDR crashes. Keep Hub `max_concurrent_ops=1`, max `1` local GPU SP worker (auto-paused by Hub SP↔OP mutex), and `_OpGpuPacer` (`Fast-Safe 15ms/85%`); run all standalone evals and replays CPU-only (`--gpu -1`, `OMP_NUM_THREADS=1`, `nice -n 15`) while training/SP is active.
   - **Never timeout/kill WSL `/usr/lib/wsl/lib/nvidia-smi` from daemons:** Aborting in-flight `dxgvmb_send_sync_msg` ioctls wedges Windows `dxgkrnl` for 20–45s. Query Windows `/mnt/c/Windows/System32/nvidia-smi.exe` via `/run/WSL/1_interop` in a background thread.
   - **Colab live-VM rebuilds:** Never run long blocking `colab exec` commands (like C++ `make`) on a live Colab SP VM — Jupyter runs cells sequentially on one kernel and starves `SpoolBridge`. Launch rebuilds detached (`nohup ... &`).
8. **Git remotes & shared GPU coordination:** `origin` = `esparano/minizero`, `upstream` = `rlglab/minizero`. Keep atomic commits with LF endings. Before launching standalone GPU runs, check `nvidia-smi` and `/home/evan/LightZero/data_sez/experiments_registry.md`.
