# MiniZero Galcon Training & Final Checkpoint Playbook

Validates the end-to-end recipe for taking a Galcon Entity Transformer (`entity_transformer_modern` + `tf_mix`, v6 multiselect) from launch through final **50-sim**, **50ms (`14`-sim)**, and **0-sim / Pure-VEX** production checkpoints.

> **Units & Guidelines Note (`cfg/galcon_20p_standard.cfg`):** `1 iter = 50 games = 100 learner steps` (`W_max = 200` iters = `10,000` games = `20,000` steps per full buffer turnover). Iteration counts, EMA decay, and diagnostic numbers below are **rough starting guidelines from current 20p data** — trigger transitions from actual Elo/loss plateaus and sweep checkpoint-specific thresholds empirically rather than hardcoding them.

---

## Stage 1 — Main RL Exploration & Scaling (`lr = 3e-4`, noise ON)

- **Recipe:** Canonical 20p standard config (`cfg/galcon_20p_standard.cfg`):
  - KataGo `~1.3×` replay ratio (`learner_batch_size=256`, `learner_training_step=100`, `zero_num_games_per_iteration=50`).
  - Expanding replay window (mainlined defaults):
    - **4L (`cfg/galcon_20p_standard.cfg`):** `W(t) = clamp(round(20 + 0.20·t), 40, 600)` (hits `600` at iter `2,900`; `W_min = 150–200` + `lr = 1e-4` when warm-starting from distilled BC).
    - **6L (`cfg/galcon_20p_standard_6l.cfg`):** `W(t) = clamp(round(40 + 0.25·t), 80, 600)` (`steps=60`, `wd=0.02`; hits `600` at iter `2,240`, or raise `zero_replay_buffer_max=1000` for a solo flagship to grow smoothly to `1,000` at iter `3,840`).
  - 2-group AdamW (`learner_weight_decay=0.01`, `grad_clip=2.5`), paired simultaneous-tick sampling ON, BF16 OP (`nn_use_bf16=true`), FP32 SP.
  - Deep PCR: `p_full = 0.40`, `full = 128` (`m=16, K_root=24`), `fast = 8` (`K=4, m=4`), aux ownership/prod heads ON (`0.2 / 0.05`).
- **Exploration Noise:** **Keep ON throughout Stages 1–3** (`actor_use_gumbel_noise=true`, `root_temp=1.25`, `mask_temp=1.5`, `pct_temp=2.5`, `flip_on_collision=true`). Never disable SP noise during RL — noise is what drives discovery of stronger lines.
- **EMA Shadow Weights (merged into `main` @ `b4db73c`):**
  ```ini
  learner_ema_decay=0.999          # ~1k-step (10-iter) running average; 0.0 disables
  learner_ema_use_warmup=true      # eff_decay = min(decay, (1 + n) / (10 + n))
  learner_ema_export_as_pt=false   # false = passive (live->.pt, EMA->_ema.pt); true = active KataGo (EMA->.pt, live->_live.pt)
  ```
  - **Passive EMA (`false`):** Exports both `weight_iter_N.pt` (live) and `weight_iter_N_ema.pt` (EMA) without altering gradients or SP — smooths high-LR bounce continuously during Stage 1 and lets you A/B live vs. EMA directly.
  - **Active KataGo EMA (`true`, optional):** Feeds EMA weights to SP workers and Elo ladder while gradients still update live weights (`weight_iter_N_live.pt` is still exported alongside for H2H verification).
  - Resumes seamlessly from legacy `.pkl` checkpoints lacking `'ema_network'` (initializes EMA from loaded live weights).
- **When to advance to Stage 2:** Stay at `lr = 3e-4` as long as MCTS50 Elo is climbing (typically **`1,500–2,500` iters** from scratch, or `400+` iters when bootstrapped). Hub `auto_lr_cooldown` triggers after `iter >= 1,000` (`400` bootstrapped) AND **`8` consecutive stale rolling-3 mean Elo evals** (`< best + 20`).

---

## Stage 2 — First LR Cooldown (`lr = 1e-4`, noise STILL ON)

- **Change ONLY:** `learner_learning_rate = 0.0001`. Keep SP noise ON, `0.40 / 0.60` PCR, aux heads ON, expanding `W(t)`.
- **Duration:** **`max(600, 2 × effective_rb)` iters** (at least **`2` full replay-buffer turnovers**, e.g. `800–1,200` iters at `rb = 400–600`).
  - First `20–50` iters (`2k–5k` steps): rapid weight-settling jump as AdamW stops bouncing around at `3e-4` (captures most of the pure-policy settling bump plus cleaner value estimates).
  - Next `600–1,200+` iters: online compounding as `>= 2` full replay buffers turn over with stronger `1e-4` self-play games.
- **When to advance to Stage 3:** Hub `auto_lr_cooldown` triggers once `iters_in_stage >= max(600, 2 × effective_rb)` AND **`8` consecutive stale rolling-3 mean Elo evals**.

---

## Stage 3 — Final LR Polish & Master Checkpoint (`lr = 3e-5`, noise STILL ON)

- **Change ONLY:** `learner_learning_rate = 0.00003` (all other settings unchanged).
- **Duration:** **`max(400, 1 × effective_rb)` iters** (at least `1` full replay-buffer turnover) until **`8` consecutive stale rolling-3 mean Elo evals** (`cooldown_complete = True`).
- **Default Master (`final_live`):** After a full Stage 3 `3e-5` cooldown on a large replay buffer, promote **`final_live.pkl` / `final_live.pt`** directly as **`master.pkl` / `master.pt`**. Do **not** run a 3–5 checkpoint Weight Soup (SWA) release gate after Stage 3 cooldown — low LR + large buffer already removes gradient noise, while equal-weight averaging across a 100+ iter RL tail pulls weights backward toward older policies (`-10` to `-15` Elo vs. `final_live` in `v0.10.1` at both `0`-sim and `50`-sim).
- **Optional Verification Gates (Never Promote Blindly — Require >= 95% Confidence):**
  1. **If passive EMA (`learner_ema_decay > 0`) was enabled:** run a **direct paired-seed H2H match** (see *Statistical Promotion Protocol* below) comparing `final_ema.pt` vs. `final_live.pt` (a slow EMA can lag right after a late Elo jump). Promote `final_ema` only at **>= 95% LOS** (otherwise keep `final_live.pt`).
  2. **Only if a run stopped *without* a Stage 3 `3e-5` cooldown** (e.g. halted at `lr = 3e-4` or `1e-4`): optionally build a 3–5 checkpoint `weight_soup.pt` (`scripts/soup_checkpoints.py`) and verify it H2H against `final_live.pt` at **>= 95% LOS** before promoting.

---

## Stage 4 — Offline MCTS200 Relabeling & Policy Distillation (Forking Final Checkpoints)

> **Why Step 4a + 4b does NOT lose position diversity:**
> - **Board states (`s`)** come from your **already-saved noisy Stage 2/3 replay games (`sgf/`)** — retaining full opening, midgame, and tactical chaos diversity.
> - **Target labels (`a*`)** replace each noisy SP `P[...]` (which averages ~6.6 competing masks per target under `gumbel_noise=true, mask_temp=1.5, pct_temp=2.5`) with the single cleanest move chosen by **noise-free MCTS200**.
> - **Never** generate brand-new 0-noise self-play games from scratch (deterministic self-play collapses onto repetitive lines). Always **relabel** diverse noisy-SP states!

### Step 4a — Generate Clean Relabeled Dataset *(Data Only — No Training Yet)*
- **Source states:** Sample **`500–2,000+` diverse games** from your Stage 2/3 `<run_dir>/sgf/` replay buffer (`--tick-stride 8`, `--min-tick 4` → **`50k–200k+` unique board states**).
- **Teacher search (`master.pt`):** Run **noise-free MCTS200 / MCTS400 / MCTS1000** via C++ GPU-batched `-mode relabel` (`tools/distill_mcts200.py`, exact `think_batch_size=1`, Sequential Halving):
  - `actor_num_simulation = 200` (or `400`/`1000` on GPU via `-mode relabel`)
  - `actor_sampled_action_size = 16`, `actor_sampled_root_action_size = 16`, `actor_gumbel_sample_size = 32` (`K_root=16, K_int=16, m=32`)
  - `actor_use_gumbel_noise = false`, `actor_use_dirichlet_noise = false`, `actor_select_action_by_count = true`
  - **Colab L4 (3 persistent workers overlap CPU & GPU across 12 vCPUs):** `python3 tools/distill_mcts200.py --stage relabel --gpu 0 --workers 3 --parallel-slots 64 --sp-threads 4 ...`
  - **Local WSL2 RTX 5080 (with Hub active — single CUDA context + `op_gate`):** `python3 tools/distill_mcts200.py --stage relabel --gpu 0 --hub-url http://127.0.0.1:8788 --parallel-slots 128 --sp-threads 8 ...`
  - *(Note: `MCTS200` with `K=16, m=32` is `+60–90 Elo` stronger than `m=16` and `+100+ Elo` stronger than `MCTS64`; `S=400`/`S=1000` further improved `0-sim` and `50-sim` in Exp 6D.)*
- **Output:** Saved `(board state -> hard top-1 + soft top-8 MCTS policy + P1-perspective V_mcts)` dataset on disk; no network weights are modified in Step 4a.

### Step 4b — Supervised Distillation Fine-Tune *(Train on the Step 4a Dataset)*
- **Starting weights:** Forked copy of `master.pkl`.
- **CRITICAL — Train the FULL network (do NOT freeze the trunk!):**
  - Empirically verified: freezing the trunk (`arm4_polonly`) lost gains across **every** inference budget (`+10.9` vs. `+77.2` at 0-sim; `-58.5` vs. `+29.0` at 14-sim; `-29.0` vs. `+154.1` at 50-sim). The shared Transformer trunk must adapt to the cleaner targets.
- **Loss & Schedule:**
  - **100% full-search plies**, **aux heads OFF**, `val_scale = 0.1` (using MCTS200 backed-up root values `V_mcts` on relabeled states).
  - **Top-1 clean mode targets** on the relabeled MCTS200 moves (eliminates competing-mask mean-field averaging so `logit > 0.0` is natively calibrated without needing a negative mask-threshold workaround).
  - **Mix ratio:** If relabeled set is small (`<20k` plies), mix **50/50** with recent Stage 2/3 SP plies (sharpened `T=0.5` target, top-1 mask/pct) to keep entropy healthy (`H(π) ≈ 1.21` vs. `1.26` baseline) and prevent overfitting. With **`50k–200k+` MCTS200 relabeled plies**, you can run **70–100% relabeled** (optionally keeping 10–25% soft SP targets if preserving broader entropy for MCTS50).
  - **LR & Epochs:** `lr = 1e-4` → `3e-5` cosine decay, `bs = 128–256`, **`1.25–2.5` epochs max** (do NOT overfit a static buffer!).
  - **`4L` Student Distillation Antisymmetry Check (`nnarcade` Step 4):** Keep **`--antisym-lambda 0.0` for `6L` models** (`λ=0.02` hurt `6L128` at both `0-sim` and `50ms`). When distilling a **`4L` student** (`modern_4l80 + tf_mix2`, standard 2-group AdamW `wd_excl=False`) from a `6L` teacher dataset, run a quick 2-arm A/B with `distill_mcts200.py --antisym-lambda 0.0` vs `--antisym-lambda 0.02` (zero architectural difference; `λ=0.02` gained `+31.7` `0-sim` / `+24.4` `50-sim` on `4L80` in Step 2.5b) and promote at `>= 95%` LOS.

### Step 4c — Fork Promotion Matrix (Empirical Results + Verification Rules)

| Deployment Target | Recommended Inference Settings | Candidate Checkpoints to A/B | Reference Empirical Signal (`weight_iter_210600` + MCTS64 relabel) |
| :--- | :--- | :--- | :--- |
| **`0`-sim Pure / Pure-VEX** | Greedy target, `mask_thresh = 0.0`, argmax `%`; export via `export_minizero_vex --parity` | **Distilled (`Step 4b`)** *(clear default)* vs. `master.pt` | **`+144.8 Elo`** anchored ladder (`2123.9 → 2268.7 ± 33.3`, `59.4%` vs `gen8_7d_soup3_pure`); `+77.2 ± 44.5` H2H (`39W–25L`) |
| **`50ms` Real-Time (`14`-sim)** | `S=14, K=4, m=4, c_scale=0.55, think_batch_size=1`, `think_time_limit=0.045` | A/B **Distilled (`Step 4b`)** vs. `master.pt` | **`+29.0 ± 58.1`** H2H (`19W–1D–16L`) for `arm4_full`; `-58.5` if trunk frozen |
| **`50`-sim / High-sim MCTS** | `S=50, K=8, m=8` (or `S=200, K=16, m=32`) | A/B **Distilled (`Step 4b`)** vs. `master.pt` *(check after Stage 3 `3e-5` cooldown!)* | **`+154.1 ± 78.0`** H2H (`17W–7L`, `70.8%`) for `arm4_full` over `3e-4` frozen `210600`! *(Verify marginal gain over a `3e-5`-cooled `master.pt` before promoting!)* |

> **Legacy undistilled 0-sim note (do NOT hardcode a threshold):** Only if evaluating an *un-distilled* SP checkpoint at 0-sim without Step 4b, competing-mask averaging can under-select at the default `0.0` greedy mask logit cutoff — run a quick 0-sim threshold sweep rather than hardcoding a number *(for example, on `weight_iter_210600` in our 20p sweep, `-0.35` happened to recover `+34.4 Elo`, but the optimal offset depends on the specific checkpoint and SP temperatures)*. Distilled checkpoints from Step 4b do not need this workaround.

---

## Statistical Promotion Protocol (>= 95% Confidence)

### Why Direct Paired H2H Beats Comparing Two Ladder Scores (`4×` Fewer Games)
- Near `50%` win rate, 1 standard error in Elo over `N` games is `SE_E ≈ 347.4 / sqrt(N)`.
- **Direct H2H (`A vs. B`, `N` total games):** Uncertainty of `ΔE` is `SE_E`.
- **Two separate anchored ladder ratings (`E_A ± SE` vs. `E_B ± SE`, `N/2` games each):** Errors add in quadrature: `SE(ΔE) = sqrt(SE_A^2 + SE_B^2) = 2 * 347.4 / sqrt(N)`. For the same total game budget `N`, comparing two independent ladder ratings has **`2×` larger SE** — meaning you need **`4×` as many games** to hit the same 95% confidence threshold!
- **Rule:** Always use **Direct Paired-Seed H2H** (each map seed played twice, swapping P1/P2) to decide *which* checkpoint wins (`live` vs. `EMA`, or `master` vs. `distilled`), then run **1 final anchored ladder eval** (`>= 200` games, `SE <= ±25 Elo`) on the winner to confirm external strength.

### Exact Required Elo Gap & Game Counts (Direct H2H)
Using paired seed-pair scores `s_i ∈ {0, 0.25, 0.5, 0.75, 1.0}` across `M = N/2` seeds (Stockfish pentanomial / paired t-test): compute `s_bar`, empirical `SE_p = sqrt(sum((s_i - s_bar)^2) / (M * (M - 1)))`, `z = (s_bar - 0.5) / SE_p`, and **Likelihood of Superiority** `LOS = Phi(z)`.

| Direct H2H Games `N` (`Seeds`) | Conservative `SE_E` | Min Observed `ΔE` for **95% LOS** (`z >= 1.645`) | Min Observed `ΔE` for **97.5% LOS** (`z >= 1.96`, 2-sided 95%) | True Edge Detected w/ 80% Power (95% LOS) |
| :---: | :---: | :---: | :---: | :---: |
| `100` (`50` paired) | `±34.7` | **`+57` Elo** (`54.1%`, ~`55–45`) | **`+68` Elo** (`54.9%`, ~`55–45`) | `+86` Elo |
| `200` (`100` paired) | `±24.6` | **`+40` Elo** (`52.9%`, ~`106–94`) | **`+48` Elo** (`53.5%`, ~`107–93`) | `+61` Elo |
| `400` (`200` paired) | `±17.4` | **`+29` Elo** (`52.1%`, ~`209–191`) | **`+34` Elo** (`52.5%`, ~`210–190`) | `+43` Elo |
| `800` (`400` paired) | `±12.3` | **`+20` Elo** (`51.5%`, ~`412–388`) | **`+24` Elo** (`51.7%`, ~`414–386`) | `+31` Elo |
| `1,600` (`800` paired) | `±8.7` | **`+14` Elo** (`51.0%`, ~`817–783`) | **`+17` Elo** (`51.2%`, ~`820–780`) | `+22` Elo |

### Practical Promotion Budgets & Hard Max Caps (No Infinite Runs)
To prevent endless matches on identical/near-tied checkpoints AND keep the true overall false-promotion rate strictly `<= 5%` across the 2-stage peek (O'Brien-Fleming style), use a stricter early-stop threshold (`z >= 1.96` / **97.5% LOS**) at Stage A and **`z >= 1.645` (95% LOS)** at the hard cap `N_max`:

- **`0`-sim Pure / VEX (`~10–15` games/sec on 4–6 CPU workers):**
  - Run **`400`** paired H2H games (`~35s` CPU); early-promote if `z >= 1.96` (`ΔE >= +34` Elo) or early-reject if `z <= -1.96`.
  - **Hard cap `N_max = 1,000` games** (`500` seeds, `~90s` CPU total) → promote if `z >= 1.645` (`ΔE >= +18` Elo).
  - Final external ladder sanity check on winner: `256` games (`SE ≈ ±22` Elo, `~20s` CPU).
- **`14`-sim `50ms` (`~4s/game` on 4 CPU workers, `~0.5s/game` on idle GPU):**
  - **Stage A (`200` paired H2H games):** early-promote at `z >= 1.96` (`ΔE >= +48` Elo), early-reject at `z <= -1.96`.
  - **Hard cap `N_max = 800` games** (`400` seeds, `~6 min` idle GPU) → promote if `z >= 1.645` (`ΔE >= +20` Elo); stop unconditionally at `800`.
- **`50`-sim MCTS (`~11s/game` on 5 CPU workers, `~1.5s/game` on idle GPU):**
  - **Stage A (`200` paired H2H games):** early-promote at `z >= 1.96` (`ΔE >= +48` Elo), early-reject at `z <= -1.96`.
  - **Hard cap `N_max = 400` games (CPU)** or **`800` games (idle RTX 5080 after pausing Hub SP/OP, ~20 min)** → promote if `z >= 1.645` (`ΔE >= +29` at `400`, `>= +20` at `800`); stop unconditionally at `N_max`.
  - Final external ladder sanity check on the H2H winner: `>= 200` games (`SE <= ±25` Elo).

> **Hard-cap tie-break rule (when still `< 95%` LOS at `N_max`):** Stop immediately — any true gap is `< 18–29` Elo (effectively tied). Keep the simpler baseline (`final_live.pt` / `master.pt`) or tie-break by **anchored external ladder Elo**.

---

## Replay Buffer Scaling, WSL RAM Caps & Warm-Start RL Rules (Dec 2026)

### Replay Buffer Cap & WSL2 RAM Budget (`39 GiB` WSL host)
- **Measured `train.py` RSS scaling:** `RSS ≈ 0.5 GiB base + 20.5 MB per replay-buffer iter` (`~2.05 GiB` per `100` iters at `50` games/iter). Fixed non-learner overhead (`3` local RTX 5080 SP workers + Elo consoles + Hub + OS) is `~10 GiB`, leaving `~29 GiB` for learners.
- **Why raising `rb_max` and lowering early slope matters:** With the old `0.25–0.35×` growth capped at `200` / `350`, runs hit their ceiling around `iter 718–885` (leaving **~80%** of a 4,000-iter run pinned at a flat cap, while `0.35×` spanned ~400 Elo early). Mainlined defaults (`4L: 20 + 0.20·t`, `6L: 40 + 0.25·t`, `rb_max = 600`) keep early games fresher (`~21–33%` of `current_iter`) while expanding continuously through `iter 2,240–2,900` (and up to `3,840` at `rb_max = 1,000` solo). Raising `6l96_reg` from `rb = 350 → 500` at `iter ~4,000` (even at `lr = 3e-5`) drove a sustained **`+100–150` Elo breakout** (`~2472 → ~2555–2625`); raising `4l80` from `200 → 350` added `+45` Elo (`2386 → 2431`).
- **Safe `zero_replay_buffer_max` caps on `39 GiB` WSL:**
  - **2 concurrent full-grown runs:** **`rb_max = 600`** (`~12.8 GiB`/learner → `~35.6 GiB` total; or `500` if also running 1–2 small warmup runs alongside).
  - **Solo flagship run (1 full run):** **`rb_max = 1,000`** (`~21.0 GiB`/learner → `~31.0 GiB` total; **do NOT** run 2 full runs at `1,000` — exceeds `39 GiB` and triggers OOM/swap thrash).
- **Staleness rule of thumb:** Keep expanding `rb` while `rb <= 20–30%` of `current_iter` and the oldest iter in the buffer (`current_iter - rb`) is within `~150–200` Elo of current.

### Warm-Starting Live RL From Offline-Distilled Checkpoints
- **Avoid `lr = 3e-4` on a tiny `rb = 40` buffer:** Warm-starting a converged 10k-game distilled checkpoint (`~2130` Elo from a `~2550`-Elo teacher) at full `lr = 3e-4` on `rb = 40` (`2,000` games of noisier `~2100`-Elo self-play) causes an initial **`-80` to `-150` Elo unlearning/memorization trough** (`exp_20p_s2_baseline_4l80` and `exp_20p_s2_modern_4l80_tfmix2`).
- **Warm-start recipe:** Start warm-started RL runs with **`learner_learning_rate = 0.0001`** (`1e-4`, not `3e-4`) and **`zero_replay_buffer = 150–200`** (pre-filled or larger initial window) so high-LR small-buffer noise doesn't overwrite the warm-started representations.

### Verified Architecture & Action-Head Defaults
- **Multiselect (`entity_transformer_modern` + `tf_mix2`/`tf_mix4`):** `SwiGLU + Fused QK-RMSNorm + 2L EdgeMLP(64)` + `nn_multiselect_mix_components=2` (`4L`) / `4` (`6L`). Step 1 10k-game gate: `+70.4` Elo (`S=0`) / `+58.5` Elo (`S=50`) over `entity_transformer_fast` (`+0.6%` C++ MCTS latency); `6L×128d + tf_mix4` hit `+104.4` Elo (`S=50`).
- **No-Multiselect + Redirects (`entity_transformer_modern` + `joint_pair_mlp`):** `joint_pair_mlp` (`ReLU(src + dst + src⊙dst + edge)` joint softmax over PASS + all legal `(s, d)`) won #1 in 6-arm `fact_bench_single_select` (`4.1467` NLL, `16.71%` Top-1), beating `src_first` (`4.1516`), `tf_mix2` (`4.1658`), `tgt_first` (`4.1683`), and old bilinear `joint_pair` (`4.1802`).
- **Bipartite `O(P² + PF)` vs. `unified` (`F↔F`):** Bipartite beat `unified` in both a live 300k-step 2,400-game no-multiselect tournament (`190–1–169`, `+11.6` Elo) and 20p multiselect offline bench (`0.7629` vs `0.7875`). Do not add `F↔F` attention.

---

## Ruled-Out Dead Ends (Do Not Spend Compute On)
1. **Atari-style 3–5 frame stacking / hidden fleet-shape features:** Omniscient ground-truth ship physics (`true_hx/hy`, heading dispersion, front/tail ETA errors, spread, split flags) gave **`-0.0015` total loss (`0.1%`)** in fine-tuning and **`+0.0016` (no gain)** from scratch, even on turning (`>=45°`), skewed (`>=0.40s`), and split-fleet subsets.
2. **Capacity-aware `MultiselectPctHead` re-architecture (for now):** Adding `sel_cnt`, `total_sel_ships`, and overkill ratio did not improve `%` accuracy or 0-sim Elo (`2259.2` vs. `2268.7`), as nearby `%` buckets have flat Q-values and SP explores `%` at `pct_temp=2.5`.
3. **Freezing the Transformer trunk during Stage 4 distillation:** Fails across all search budgets (`+10.9` vs. `+77.2` at 0-sim; `-58.5` vs. `+29.0` at 14-sim; `-29.0` vs. `+154.1` at 50-sim).

---

## Low-Priority Experiment Ideas (Backlog)
1. **Network-predicted search / exploration hyperparameters (value uncertainty or adaptive compute):** Add a lightweight auxiliary head predicting state-dependent MCTS exploration scaling (e.g., per-state `actor_gumbel_sigma_scale_c` or value-variance / sharpness) or adaptive simulation budget for real-time play (spending fewer sims on quiet ticks and more on sharp tactical frames). Low priority until higher-leverage training/G3 milestones are done.
