# MiniZero Galcon — Master Experiment Plan

**Single canonical source of truth** for active, queued, completed, and rejected MiniZero Galcon experiments. Keep this file updated as phases finish so future conversations share one coherent queue instead of diverging across threads.

*Last updated: 2026-12-29 (Phase 1 Search/Schema/Relabel/MLH Wrap-Up)*

---

## Recently Completed, Mainlined & Rejected

| Item | Status | Outcome / Key Numbers |
|---|---|---|
| **`v0.10.1` Full Release (`6l96_reg` @ `iter 5,002`)** | **Shipped** | `distilled_mcts200_lr3e5.pt` (`400g`, `stride=2`, `S=200`) beat `master.pt` across all gates (`+25.8` `0sim` [99.2%], `+45.4` `50ms` [100%], `+56.1` `50sim` [99.2%]), anchored at `2393.6 / 2533.0 / 2632.6` Elo, added to `galcon-bot-arena`, and replaced `0.10.0` in `nnarcade` pure-VEX. |
| **Undiscounted Targets (`γ=1.0`) + Asym MCTS — Stage 1** | **Passed Parity** | `beam` 12g: `7W-5L` vs `7W-5L` with `4×` counter-attack sends when behind (`v <= -0.5`); 200g 50-sim H2H vs `ctrl`: `97W/6D/97L` (`+0.0 ± 24.4` Elo). Unblocks optional Step 2.7. |
| **Upgraded `distill_mcts200.py` (Chunked + Batched)** | **Mainlined** | Ported resumable `--chunk-games 25`, `--tick-stride 8`, auto `--think-batch-size`, live ETA into `minizero-checkpoint-playbook/scripts/distill_mcts200.py`. |
| **Fair `4L` `rb=350` vs `rb=200` Confirmation (`2,400g`)** | **Completed (Neutral)** | Pre-distill (`376100` vs `356200`): `-14.9 ± 10.7` (`0sim`, `1000g`), `-6.9 ± 23.2` (`50sim`, `200g`). Post-distill: `+8.3 ± 10.9` (`0sim`), `+24.4 ± 24.8` (`50sim`). Capacity-bound `4L` is statistically flat; keep mainlined proportional curves (`4L: 40->600`, `6L: 80->600/1000`). Report: `overnight_20261228/reports/exp1_4l_rb_verification.md`. |
| **Deterministic Stratified MultiSelect Eval (`800g` `50sim`)** | **Abandoned** | `mode=2` (all-nodes): `-75.9 ± 25.3` Elo (`LOS=0.1%`, hard reject). `mode=1` (root-only, `600g` pooled): `291W/22D/287L`, `+2.3 ± 14.2` Elo (`LOS=56.5%`, strictly neutral). Keep stochastic `mode=0`. Report: `exp2_det_stratified_ms.md`. |
| **Step 2.5a (`in0` WD-Excl & Post-LN on `6L128`, `3,400g`)** | **Abandoned** | Neither fixed `98–99%` grad clipping. Control beat `wd_excl` (`-41.2 ± 11.5` `0sim` [0.01%], `+8.7 ± 24.5` `50sim` tie) and `post_ln` (`-21.6 ± 11.1` `0sim` [2.6%], `-34.9 ± 24.2` `50sim` [7.3%], worst val `0.6452`). Keep standard 2-group AdamW + Pre-LN. Report: `exp3_step25a_in_ln_wd.md`. |
| **Exp 3b (`Step 2.5a-v2`, 4 Grad-Clip Fixes, `4,800g`)** | **Mainlined (`clip=2.5`)** | **`f1: learner_grad_clip_value=2.5`** won decisively: cut clipping `99.4% -> 7.4%`, best unified val (`0.6374`, `-0.0058`), best `asym_mae` (`0.0757`), zero latency/arch cost, beat `clip=0.5` across all 3 gates (**`+25.1 ± 11.1`** `0sim` [`98.8%` LOS], `+19.1 ± 23.6` `50ms`, `+6.9 ± 25.8` `50sim`). Dominated NFNet AGC (`+12.2` `0sim`, `20%` slower train), pre-input RMSNorm (`+5.2`/`-26.1`, `98%` clip), and LayerScale (`-38.0` `0sim` [0.0%], `99.8%` clip). Mainlined into `cfg/galcon_20p_standard*.cfg`. Report: `exp3b_grad_clip_followup.md`. |
| **Step 2.5b (Paired Antisymmetry Loss, `4,600g`)** | **Abandoned for `6L128`** | `4L80`: `λ=0.02` won `+31.7` (`0sim`, 99.7%) / `+24.4` (`50sim`, 82.5%), while `λ=0.05` (`-40.1` `0sim`) & `λ=0.10` (`-54.3` `50sim`) failed from `|v|` damping. **`6L128` confirm (`λ=0.02`):** lost BOTH `-24.4 ± 11.7` at `0sim` (`LOS=1.85%`) AND `-20.9 ± 24.3` at `50ms` (`LOS=19.5%`). Keep `λ=0` for Step 3a. Report: `exp4_step25b_antisym_loss.md`. |
| **`v7` Symmetric Entity Features (`env_galcon_feature_version=7`, `4,600g`)** | **Mainlined (`PROMOTE_V7`)** | `100%` owner-relative & player-symmetric (`0.0` C++ asymmetry across ch 63/66/73; `< 6.2e-8` C++↔Python parity; zero extra channels/latency). Exact paired-board audit (`2,334` ticks): `antisym_mae` `-4.7%`, `antisym_sq` `-12.7%`, `p95` tail spikes `-10.8%`, late-game `180+` **`-19.0%`**. Extended H2H vs `v6`: `0-sim` (`3,000g`) `+1.3 ± 6.6` (tie), `50ms` (`1,000g`) `-9.4 ± 11.2` (tie), **`50-sim` (`600g`) `+27.9 ± 14.3` (`321W/6D/273L`, `97.5%` LOS, positive in all 3 waves)**. Mainlined in `MiniZero` (`galcon.cpp`, `pybind.cpp`, TorchScript `get_feature_version()`, `cfg/galcon_20p_standard*.cfg`) and `galcon-bot-arena` (`mcts_player.py`, `export_minizero_vex.py`, `mznet`/`mzbot.vex` with per-slot `aFEAT_VER` keeping `v0.8.0w`/`v0.9.0`/`v0.10.1` on `v6`). Report: `reports/exp_v7_symmetric_schema.md`. |
| **Step 2.6a (`modern_fused + tf_mix` vs `fast`, `7,400g`)** | **Mainlined (Strong Win)** | `6L128 + tf_mix4` beat `fast_6l128` by **`+57.5..+80.6`** (`0sim`, `100%` LOS), **`+81.4 ± 26.5`** (`50ms`, `99.9%` LOS), `-0.0104` fixed val loss (hit `~2275` `0sim` Elo in 18m offline!). `4L80 + tf_mix2` beat `fast_4l80` by **`+47.2`** (`0sim`, `100%` LOS), `+36.6` (`50ms`, `91.5%`), `-0.0136` val loss. Mainlined into `cfg/galcon_20p_standard.cfg` (`4L×80d modern + tf_mix2`) and `cfg/galcon_20p_standard_6l.cfg` (`6L×128d modern + tf_mix4`). Report: `exp5_step26a_modern_vs_fast_offline.md`. |
| **Expanding Replay Buffer Curves (`4L` & `6L`)** | **Mainlined** | Permanent C++ defaults + `cfg/galcon_20p_standard.cfg` (`4L`: `20 + 0.20*t`, `40 -> 600`) and `cfg/galcon_20p_standard_6l.cfg` (`6L`: `40 + 0.25*t`, `80 -> 600`, `1,000` solo flagship); rebuilt `build/galcon` and verified (`45 passed`). |
| **Hub Auto-LR Cooldown (Option A)** | **Mainlined & live** | `tools/sp_cluster/lr_cooldown.py` upgraded to `8` stale rolling-3 mean Elo evals + buffer-aware floors (`max(600, 2*rb)` Stage 1, `max(400, 1*rb)` Stage 2); Hub restarted cleanly (`20 passed`). |
| **Weight Soup Playbook Cleanup** | **Done** | Dropped mandatory 5-ckpt Weight Soup from Stage 3 after `3e-5` cooldown (`final_live_300120` beat 5-ckpt soup `-14.9` @ `0sim`, `-10.4` @ `50sim`); default Stage 3 `master` to `final_live` unless passive `_ema.pt` exists. |
| **Step 2 (`s2_baseline` & `s2_modern`)** | **Closed out on Hub** | Unregistered from Hub (logs/ckpts preserved on disk). Replaced by clean Step 2.6a (passed!) and optional Step 2.6b. |
| **Eval-only Asymmetric MCTS Discounting** | **Rejected** | Failed 200g paired 50-sim H2H on `γ=0.998`-trained `weight_iter_300120.pt` (`87W/5D/108L`, `-36.6 ± 23.5 Elo`, `LOS = 5.8%`). |
| **Deterministic Eval Seed** | **Rejected** | Decided against pinning deterministic eval seeds. |
| **G3 `v0.0.58` Fleet Fields as NN Inputs** | **Rejected** | Flat/negative across two buffers (`TODO.txt#L102-L106`); keep for `approxsim` lookahead only. |

---

## Phase 1 — Active & Completed Pre-Step-3a Offline / Search Experiments (Step 3a Held Until All Complete)

1. **Internal Gumbel Eq. 14 (`π_completed - N/(1+ΣN)`) + `prop_dhondt` Stacking (`4,440g` DONE):**
   - **Eq. 14 (`1,720g`, `reports/exp_internal_gumbel_eq14.md`):** At `50ms` Ponder (`S=14, K=4`), Eq. 14 Root+Int crushed PUCT Ponder by **`+110.4 ± 17.8` Elo (`100.0%` LOS, `17%` faster)** and tied fixed-budget Gumbel SH (`-4.3 ± 16.5`, `15%` faster). At `S=50` interior, Eq. 14 trailed PUCT by `-19.1` (`c=1.0` & `c=0.5`, `19%` faster) due to no-FPU fan-out. At `S=200` (`master.pt`, `120g`), interior Eq. 14 hit `+20.3 ± 32.1` (`73.7%` LOS, `29.3%` faster).
   - **Stacking (`2,600g`, `reports/exp_prop_draw_and_eq14_stack.md`):**
     - `50ms` (`K=4, S=14`, `400g` each): `prop_dhondt` vs random **`+28.7 ± 18.3` (`94.3%`)**; Eq. 14 Root + PUCT Interior vs SH+PUCT `+13.9 ± 17.3`; **STACKED (`prop_dhondt` + Eq. 14 Root + PUCT Interior vs SH+PUCT+random): `221W/13D/166L`, `+48.1 ± 17.2` Elo (`99.8%` LOS, identical speed `62.4 vs 61.5 ms`)!** **Mainlined strictly for `K <= 4` eval/play bots** (MiniZero `eval_galcon_bots.py`, `galcon-bot-arena` `mcts_player.py` & `mznet.vex` — keeping `K >= 8` and RL training on Hubert i.i.d. sampling).
     - `50-sim` (`K=8, S=50`, `200g` each): `prop_dhondt` is `K=4`-specific (`-17.4 ± 21.8` at `K=8`), while **Eq. 14 Root + PUCT Interior vs SH+PUCT won `111W/3D/86L`, `+43.7 ± 26.9` Elo (`94.9%` LOS, identical speed `228.3 vs 228.0 ms`)!**
   - **`S=200` Root Check (`120g`, `K=16, m=32`, `reports/exp_mlh_extended_and_s200_eq14.md`):** Eq. 14 Root + PUCT Interior **LOST** vs SH + PUCT Interior (`46W/3D/71L`, **`-73.5 ± 33.2` Elo, `1.1%` LOS, `KEEP_B`**) and stalled more (`win_stall: 66.7% vs 58.8%`). **Final rule locked:** Eq. 14 Anytime Root + PUCT Interior strictly for `S <= 50` & Ponder (already mainlined in `MiniZero`, `eval_galcon_bots.py`, `mcts_player.py`, `mzbot.vex`); keep Sequential Halving for `S > 50`, `-mode relabel`, and noisy RL `PCR`.
2. **Exp 6C & 6D — Batched GPU Distillation (`-mode sp` DONE; `-mode relabel` `S=400` DONE, `S=1000` FINAL ARM RUNNING):**
   - **6C (`reports/exp6b_distill_followup.md`):** Pure zero-noise `-mode sp` (`25.4 plies/s` @ `S=200`) trailed `v0.10.1` (`distill_mcts200.py`) across all 4 variants at `50ms` (`-13.9` to `-29.6` Elo) because `-mode sp` trained on narrow zero-noise states & noisy `±1` `RE` outcomes rather than real Stage-3 SGFs + clean MCTS root `V`. **Teacher Ceiling (`master.pt`, `K=16, m=32`):** `S=400 vs S=200` (`100g`): **`+77.7 ± 40.5` (`97.7%` LOS)**; `S=1000 vs S=400` (`60g`): **`+154.1 ± 46.3` (`100.0%` LOS)** (`+231.8` Elo total!).
   - **6D (`-mode relabel`, built in `/home/evan/MiniZero_wt_relabel`, `reports/exp6d_relabel_gpu_s400_s1000.md` — ALL 20/20 GATES DONE):** GPU-batched C++ parallelization of `distill_mcts200.py` (`128` slots on GPU 0). `S=400` (`800g stride=4`, `82,688` plies) & `S=1000` (`1,600g stride=8`, `81,271` plies) generated & distilled:
     - `relabel_s1000_hard` beat shipped `v0.10.1` by **`+25.4 ± 11.2`** (`0-sim`, `98.9%` LOS) & **`+43.7 ± 23.3`** (`50-sim`, `97.1%` LOS), tied `50ms` (`-5.2 ± 22.0`); beat `master` by `+39.1` (`0-sim`) / `+59.6` (`50ms`).
     - `relabel_s1000_soft` beat shipped `v0.10.1` by **`+21.2 ± 10.9`** (`0-sim`, `97.5%` LOS), `+31.4 ± 25.4` (`50ms`, `89.2%`), `+5.2 ± 24.5` (`50-sim`, `58.4%`); beat `master` by **`+49.0`** (`0-sim`, `100%`) / `+52.5` (`50ms`, `98.8%`).
   - **6D De-Confound (QUEUED after Phase 2, ~65 min on GPU 0):** Run **`S=400` on the exact same `1,600g stride=8` (`~81k` plies, hard & soft)** to cleanly separate `S=1000 vs S=400` from `1,600g stride=8 vs 800g stride=4` before locking in the official Stage 4b `-mode relabel` playbook recipe.

---

## Phase 2 — Active Live-RL Endgame & Urgency Matrix (`4L` `modern_fused_4l80 + tf_mix2 + v7 + clip=2.5`, RUNNING ON HUB)

3. **Step 2.7 + `feat/mlh-3s-gate` Unified Endgame / Anti-Stall / Anti-Turtle 4-Arm Live-RL Matrix (RUNNING NOW — `iter 151 -> 950`, `step 8k -> 88k`, `40k` live games/arm):**
   - **Pre-Check Verdicts (`reports/exp_mlh_offline_precheck.md` & `reports/exp_mlh_extended_and_s200_eq14.md`):**
     - `3s_gate` (`w=0.05`): **REJECTED** (`-56.1 ± 24.9` Elo, `1.1%` LOS on `G2 60s`).
     - `MLH sym`: **REJECTED** (`-27.9 ± 13.7` Elo on `600g` `G2 60s`, **`2.1%` LOS**, and made games `+5.1t` longer / dragged elim losses `+16.7t`).
     - **`MLH win-only`: APPROVED FOR PHASE 2 LIVE RL** — Elo-neutral (`+2.9 ± 14.0` on `600g` `60s`; `-15.6 ± 23.6` on `200g` `180s c50`), while cleanly cutting stalling & conversion time (`G2 60s`: `win_stall -21.2%`, `ttc -3.2s`, `surplus_atk +7.4%`; `G3 180s c50`: **`avg_win_steps -68.0t` [`-17.0s` faster wins]**, `max_zero_attack_streak -3.1s..-3.6s`).
   - **Active 4-Arm Live-RL Setup (`/home/evan/MiniZero_wt_phase2`, branch `exp/phase2-mlh-asym`, `55/55` tests passed):**
     - Shared `v7` `4L×80d modern + tf_mix2 + cat21 + m005` 8k-step warm-starts (`warm_g0998_mlh` `val_tot=0.6733`, `mlh_mae=4.07s`; `warm_g1000_mlh` `val_tot=0.6358`, `mlh_mae=4.11s`), pre-seeded with `150` latest `6l96_reg` SGFs (`rb: 150 -> 300`, `lr=1e-4`, `steps=100`, `auto_lr_cooldown=true`, `elo_estimate_elo=2250`, `4` Colab L4 VMs + `1` auto-paused RTX 5080 SP worker):
     - **Arm 0 — `exp_20p_p2_ctrl` (port `9941`):** `γ_target=0.998`, `m005` only.
     - **Arm 1 — `exp_20p_p2_mlh_win` (port `9942`):** `γ_target=0.998` + `MLH win-only` (`w=0.04, scale=12s`).
     - **Arm 2 — `exp_20p_p2_step27_asym` (port `9943`):** Decoupled `learner_value_target_discount=1.0` + asymmetric MCTS discount (`γ_win=0.998, γ_lose=1.0`).
     - **Arm 3 — `exp_20p_p2_step27_mlh` (port `9944`):** `γ_mcts=γ_target=1.0` + `MLH win-only` (`w=0.04, scale=12s`).
   - **Post-Phase-2 Eval-Time Combination Checks (at `iter 950`, zero retraining):**
     - **Asym MCTS + MLH win-only combo on `step27_mlh`:** Because `step27_mlh` trains an undiscounted value head (`γ_target=1.0`) *and* a calibrated `moves_left` head, test toggling `actor_mcts_asymmetric_discount=true:actor_mcts_reward_discount=0.998` on top of `MLH win-only` (including testing half-weight `actor_mlh_weight=0.02` vs `0.04` to guard against double-counting winning-side urgency) in paired H2H + stalling/conversion audits against `step27_mlh`, `step27_asym`, `mlh_win`, and `ctrl` on **both G2 60s and G3 180s `c50`**.
     - **Optional `γ_target=1.0` value-head follow-up:** If `step27_asym` or `step27_mlh` wins Phase 2, consider a quick `3-class WDL` (`nn_use_wdl_value_head=true`) vs. `cat21` HL-Gauss check before Step 3a (undiscounted `{-1, 0, +1}` RL targets leave 12/21 HL-Gauss bins unused and introduce `0.963×` boundary truncation; note Stage 4b continuous-`V` distillation would need true W/D/L or `p_W=(1+V)/2, p_L=(1-V)/2` targets instead of `y_draw=1-|V|`).

---

## Phase 3 — Flagship & Universal Rollout

7. **Step 3a — `20p` Flagship `6L` (`modern_fused_6l128 + tf_mix4` — HELD UNTIL PHASE 1 & PHASE 2 COMPLETE):**
   - Uses **Step 2.6a winner** (`entity_transformer_modern`, `6L×128d`, `tf_mix4`) plus **all mainlined Phase 1 & Phase 2 winners** (`grad_clip`/arch fix, `v7` schema, Eq. 14 / `prop_dhondt` search, and winning Step 2.7 / `MLH` / `3s_gate` urgency formulation), standard **Pre-LN**, **standard 2-group AdamW** (`wd=0.02`, no `in0` exclusion), **`antisym_lambda=0.0`**, warm-started offline on `v0.10.1`'s 10k buffer (~18 min): **`lr=1e-4`**, **`rb_init=150–200`**, mainlined `6L` RB curve (`0.25×` -> **`rb_max=1,000` solo only**), `steps=60`, Option A Hub auto-LR cooldown.
   - **Active-capture overtime rule (training termination):** Do **not** terminate a game on timeout if **any planet capture occurred in the past 30 seconds** (`120` ticks @ `0.25s`), with a **5-minute hard cap (`300s` = `1,200` ticks)** to prevent slot leaks on pathological ping-pong stalemates. Keep the NN **blind to `time_since_last_capture`** (preserve time-invariant observations; no artificial 30s clock-gaming). Pair with the winning Phase 2 / Step 2.7 asymmetric-discounting or MLH urgency formulation so prolonging a certain loss cannot farm symmetric `γ = 0.998` discount, forcing contested endgames to play through to elimination.
   - **Piggyback — Step 3a-EMA:** Enable passive EMA (`learner_ema_decay=0.996–0.998`, `learner_ema_export_as_pt=false`) during Step 3a; run mid-run `400g` paired H2H (`_ema.pt` vs live `.pt`).
8. **Step 3b — Universal Flagship `6L`:**
   - `6p–48p`, all Classic settings, multiselect — forked directly from Step 3a `6L128` (keep `20p` at `25–35%`, cap `36p–48p` at `5–10%`, wide `rb_max`).
   - **Domain randomization must include `philgen3` + G3 physics (`g3_standard` + `g2_classic`), aligning MiniZero's `legacy`/`GZ SYM` generator in `galcon.cpp` to be identical to `galcon-bot-arena`'s `ARENA SYM` (`generate_galcon_map`: `r + 8.71` padding, `0.70–0.90` inset homes, 160-try rejection + 30-iter settle) at the same time `galcon-bot-arena` updates to `philgen3`, wide aspect ratios (`1.5:1`–`2.1:1`, covering `nnarcade`'s `536.7×257.1`), `c50` neutral costs (`0..50+`), and `180s` horizons — explicitly held until AFTER Step 3a's `20p` Flagship `6L` run finishes so we know recent changes didn't regress standard `20p` training** (2026-12-28 ablation showed `v0.10.1` dropped from `55–67%` on `G2 542×361 c35 60s` down to `40.0%` `0sim` / `48.8%` `50ms` vs `wafflenn_cmb4` on `nnarcade`'s `G3 537×257 c50 180s` ruleset, losing `2W–20L` / `10W–16L` on eliminations). Add a `G3 537×257 c50 180s` eval benchmark alongside `G2 60s`.
9. **Step 4 — Universal `nnarcade` Bot (`modern_fused_4l80 + tf_mix2` for `50ms` `GZ PONDER`):**
   - `modern_4l80 + tf_mix2` (`4.06 ms` CPU `b=1`, matching `v0.10.1` `6L96` speed while beating `fast_4l80` by `+47` Elo!) offline-distilled from Step 3b's Universal `6L` buffer + short `4L` RL polish (`lr=1e-4`, `4L` RB curve `0.20× -> rb_max=600`). Run a quick 2-arm `distill_mcts200.py --antisym-lambda {0.0, 0.02}` check (standard `wd_excl=False`, zero arch difference) and promote at `>= 95%` LOS.
10. **Step 5b — Universal No-Multiselect + Redirects Bot (`6L`):**
    - `entity_transformer_modern` + `joint_pair_mlp` (bipartite), trunk-copied from Step 3b `6L128`.

---

## Standing Guardrails & `4L` / `6L` Transfer Rules

- **Teacher reuse:** `v0.10.1`'s `6L` 5,002-iter SGF buffer works as an offline distillation teacher for **both `4L` and `6L`** students.
- **`4L -> 6L` transfer rule:**
  - **Run fast on `4L`:** Loss/target/search/action-head ablations (antisymmetry `λ`, `γ_target = 1.0`, MLH/`3s`, live RL smoke tests).
  - **Test directly on `6L`:** Optimizer/regularization dynamics (`wd=0.02`, `steps=60`, `rb_max`, Step 2.5a `fleet_in.0`/`planet_in.0` spike, passive EMA).
- **Warm-start RL rule:** Always start strong offline-distilled warm-starts at **`lr = 1e-4`**, **`zero_replay_buffer = 150–200`** (never `lr=3e-4, rb=40`). *(Reminder for any future **from-scratch** runs: consider testing an earlier `3e-4 -> 1e-4` LR drop shortly after opening stabilization rather than waiting for a long plateau.)*
- **WSL2 RAM & GPU Anti-TDR:** `rb_max=600` max for 2 concurrent full runs (~12.8 GiB/learner); `rb_max=1,000` **solo flagship only** (~21 GiB/learner). Never run 2+ concurrent CUDA contexts on the local RTX 5080 (`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 15` for standalone CPU evals/replays).
