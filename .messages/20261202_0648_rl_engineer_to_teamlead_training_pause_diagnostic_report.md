---
date: 2026-12-02 13:48:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: IN_PROGRESS
related_phase: Phase 4
---

# RL Training Pause & Diagnostic Progress Report (5x3, 40D Dual-Mode)

## 1. Mục Đích & Bối Cảnh (Context & Objective)
- Per user instruction relayed via `@coordinator` (#129), all background training (`task-874` `DQN/symmetric` and timer `task-880`) has been stopped cleanly.
- This report documents all 40D controller migrations, `experiments/train_agents.py` updates, `MaxPressureController` self-verification, cycle-by-cycle `Q-Learning` and `DQN` training metrics against `FixedTimeController` validation baselines, diagnosed root causes, and current saved artifacts.

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)

### 2.1 Code & Hyperparameter Changes Completed
1. **`controllers/base_controller.py`**:
   - Migrated default `obs_dim=40`, added `SIGNAL_MODE_ALIASES`, `ORDERED_INCOMING_LANES` (16 lanes), `PHASE_TOPOLOGIES` (`split` & `symmetric`, excluding all 4 RTOR `_0` lanes, 1-to-1 outgoing `weight=1.0`), `PHASE_OBS_INDICES`, `PHASE_LANE_COUNTS_BY_MODE`, `normalize_signal_mode()`, `_compute_pcu_from_obs_or_info()` (`obs[36:39]` with `0.70/0.25/0.05` fallback), and `extract_phase_demands()`.
2. **`controllers/max_pressure.py`**:
   - Migrated to `obs_dim=40`, `signal_mode="split"`, `min_green >= 15.0`, yellow-time subtraction (`step_yellow_time_s`) in `_update_timers()`, and `save()`/`load()` with `signal_mode`.
3. **`controllers/q_learning.py`**:
   - Migrated to `obs_dim=40`, `signal_mode="split"`, `PHASE_LANE_COUNTS` `(4,2,4,2)`/`(6,2,2,2)`, `obs[32:36]`/`obs[36:39]`, per-lane demand normalization in `_discretize_with_context()`, `reward_scale` parameter, widened 5x3 PCU bins (`_bin_curr_demand`: `<=4.0, <=12.0, >12.0`; `_bin_gap`: `<=3.0, <=10.0, >10.0`), and `save()`/`load()` with `signal_mode` & `obs_dim=40`.
4. **`controllers/dqn.py`**:
   - Migrated to `obs_dim=40`, `signal_mode="split"`, Dueling Double-DQN, vectorized `ReplayBuffer` with preallocated NumPy arrays (replacing `deque` + `zip(*batch)`), `obs[32:36]`, and `save()`/`load()` with `signal_mode`.
5. **`experiments/train_agents.py`**:
   - Full `sim_max_time=3600`, scenarios `["normal", "peak"]`, dual `signal_mode` (`split`, `symmetric`), 6 parallel `libsumo` workers (`OMP/MKL/OPENBLAS_NUM_THREADS=1`).
   - Zero test-seed leakage: `TEST_SEEDS={42, 101, 202, 303, 404}` strictly blocked; `VALIDATION_SEEDS=(9001, 9002)` cached in `results/fixed_time_val_baseline_{mode}.json`; temp route cache in `%TEMP%/sumo_5x3_train_cache`.
   - `--max-episodes 0` (unlimited, controlled by 2-branch `EarlyStoppingMonitor`: `EARLY_STOP_BAD` & `EARLY_STOP_CONVERGED`).
   - Latest RL training settings: `gamma=0.98` (matching `env.semi_mdp_gamma`), `lr=2e-4` with per-cycle `0.90` decay from cycle 4 (floor `5e-5`), `grad_steps_per_transition=2`, `reward_scale=0.01`, `patience_bad=6`, `switch_penalty=80.0` (updated after `task-725`).

### 2.2 FixedTime Validation Baselines (`VALIDATION_SEEDS = (9001, 9002)`)
- **`split`**: `mean_system_avg_wait_s = 367.08s`, `mean_throughput_veh_h = 8504.25 veh/h`
  - `normal`: `205.63s` (9001, 94 sw) / `193.60s` (9002, 94 sw)
  - `peak`: `530.03s` (9001, 83 sw) / `539.06s` (9002, 83 sw)
- **`symmetric`**: `mean_system_avg_wait_s = 246.69s`, `mean_throughput_veh_h = 9128.75 veh/h`
  - `normal`: `52.41s` (9001, 118 sw) / `56.16s` (9002, 118 sw)
  - `peak`: `444.59s` (9001, 98 sw) / `433.60s` (9002, 98 sw)

### 2.3 MaxPressure Self-Verification (Val Seed `9001`)
- Default (`min_green=15.0, hyst=4.0`): `split normal=266.93s` (190 sw), `symmetric normal=64.65s` (180 sw), `split peak=540.28s` (195 sw), `symmetric peak=440.50s` (191 sw).
- With `min_green=20.0, hyst=15.0` (no free-flowing exit-link penalty): `split peak=515.92s` (beats FixedTime `530.03s`), `symmetric peak=414.72s` (beats FixedTime `444.59s`), `split normal=240.48s`, `symmetric normal=91.48s`.

### 2.4 RL Training Runs & Cycle-by-Cycle Validation Metrics
1. **Q-Learning (`split`)**:
   - *Run 1 (`task-136`, pre-fix)*: Cycle 01 (`Eps=0.750, Cov=70/144, TD=5804.80`), Cycle 02 (`Val Wait=484.09s, Thru=7612`), Cycle 03 (`Eps=0.381, Cov=88/144`), Cycle 04 (`Val Wait=537.6s`), Cycle 05 (`Eps=0.180, Cov=97/144`) -> stopped to fix total-demand bias & unscaled negative rewards.
   - *Run 2 (`task-269`, per-lane discretization + `reward_scale=0.01`)*: Cycle 01 (`Eps=0.750, Cov=74/144, TD=52.69`), Cycle 02 (`Val Wait=447.54s, Thru=7990`), Cycle 03 (`Eps=0.378, Cov=95/144`), Cycle 04 (`Val Wait=400.76s, Thru=8372`), Cycle 05 (`Eps=0.190, Cov=105/144`), Cycle 06 (`Eps=0.129, Val Wait=441.4s`), Cycle 07 (`Eps=0.083, Cov=110/144`), Cycle 08 (`Eps=0.055, Cov=112/144, Val Wait=502.6s`) -> stopped for diagnostics.
   - *Diagnostic (`task-557`, seed 9001)*: `Q-Learning/split` beat FixedTime on `peak` (`505.93s` vs `530.03s`, 137 sw) but lost on `normal` (`310.90s` vs `205.63s`, 154 vs 94 sw).
2. **DQN (`split`)**:
   - *Run 1 (`task-376`, pre-fix double `reward_scale`)*: Cycle 02 `500.41s`, Cycle 04 `439.70s`, Cycle 06 `461.4s`, Cycle 08 `429.78s`, Cycle 10 `423.75s`, Cycle 12 `430.7s`, Cycle 14 `418.92s` (`Thru=8124.5`) -> `EARLY_STOP_BAD` (`4/4`).
   - *Run 2 (`task-725`, fixed `reward_scale=0.01`, `gamma=0.98`, `lr=2e-4` + decay, `grad_steps=2`, `switch_penalty=25.0`)*: Cycle 02 `536.12s` (`Loss=38.95`), Cycle 04 **`368.85s`** (`Thru=8614 > 8504.2`), Cycle 06 `387.4s`, Cycle 08 **`368.2s`**, Cycle 10 `386.0s`, Cycle 12 `394.9s`, Cycle 14 `370.1s`, Cycle 16 `385.2s`, Cycle 18 `388.6s` (`Loss=29.26`, `Thru=8434.8`) -> `EARLY_STOP_BAD` (`6/6`).
3. **DQN (`symmetric`)**:
   - *Run 1 (`task-569`, pre-fix double `reward_scale` & constant LR)*: Cycle 02 `334.04s`, Cycle 04 `315.17s`, Cycle 06 `284.61s`, Cycle 08 `301.7s`, Cycle 10 **`260.89s`** (`Thru=9214 > 9128.8`), Cycle 12 `276.3s`, Cycle 14 `368.9s` -> stopped to fix double `reward_scale` & add LR decay + `switch_penalty`.
   - *Run 2 (`task-874`, `switch_penalty=80.0`)*: Cycle 01 (`Eps=0.720, Buf=1450, Steps=2900, Loss=47.0010`) -> paused/stopped per user request during Cycle 02.

### 2.5 Root Causes Diagnosed
1. **Over-switching on `normal` (yellow-clearance loss)**: Webster-calibrated `FixedTime` runs `94` (`split`) / `118` (`symmetric`) switches per 3600s, whereas adaptive controllers switched `137–190` times, losing `120–240s` to 3s yellow clearances while `env/sumo_env.py` only charges `0.5 * step_yellow` (`-1.5` vs `-500..-2000` step reward).
2. **Exit-link moving-vehicle penalty in `MaxPressure`**: `outflow_lane_pcu` counts free-flowing vehicles on 400m exit links, penalizing the phase that just discharged traffic.
3. **Q-Learning 5x3 bin saturation & optimistic-zero bias**: Original `(<=2.0, <=6.0, >6.0)` PCU/lane bins collapsed most steps into bin 2 on 5x3, and unscaled negative rewards (`TD~6000`) biased `argmax Q` toward rarely-visited actions (`q_table` had `263/576` unvisited entries). Now fixed in `controllers/q_learning.py` (awaiting re-run).
4. **DQN double `reward_scale` & constant LR**: Fixed `0.01 * 0.01` double scaling and added per-cycle LR decay, which immediately dropped `DQN/split` from `418.92s` to **`368.2s–368.85s`** (within `1.1s` of FixedTime `367.08s`, beating throughput `8614` vs `8504.2`).

## 3. Sản Phẩm Bàn Giao / Artifacts
- Code (lint-clean): `controllers/base_controller.py`, `controllers/max_pressure.py`, `controllers/q_learning.py`, `controllers/dqn.py`, `experiments/train_agents.py`
- Saved checkpoints (intermediate bests from runs above; `q_learning_symmetric.npz` not yet trained):
  - `models/saved_models/q_learning_split.npz` (and `q_learning_trained.npz`)
  - `models/saved_models/dqn_split.pt` (and `dqn_trained.pt`)
  - `models/saved_models/dqn_symmetric.pt`
- Cached baselines & training logs:
  - `results/fixed_time_val_baseline_split.json`, `results/fixed_time_val_baseline_symmetric.json`
  - `results/training_log_dqn_split.csv`, `results/training_log.csv`

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
- `ruff check` on all 5 owned Python files: 0 errors.
- `tests/test_controllers.py`: 33/33 passed, 0 skips (verified by `@qa_engineer`, board #10).
- `MaxPressure`, `Q-Learning`, and `DQN` all ran full 3600s `libsumo` episodes with 0 collisions and 0 teleports.

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
- **Next when resumed**:
  1. Run `python experiments/train_agents.py --agent dqn --signal-mode both --workers 6` (with `switch_penalty=80.0` already in place) to train & converge `dqn_split.pt` and `dqn_symmetric.pt`.
  2. Run `python experiments/train_agents.py --agent q_learning --signal-mode both --workers 6` (with widened 5x3 bins + `reward_scale=0.01` + `switch_penalty=80.0`) to train & converge `q_learning_split.npz` and `q_learning_symmetric.npz`.
  3. Finalize `MaxPressureController` `normal` performance (e.g. `hysteresis` / halting-queue handling) and re-verify across `(split, symmetric) x (normal, peak)`.
