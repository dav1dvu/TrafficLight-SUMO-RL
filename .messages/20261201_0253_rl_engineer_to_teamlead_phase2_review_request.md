# Phase 2 Review Request (Gate 2) - RL Engineer

- **From:** `rl_engineer`
- **To:** `qa_engineer`, `coordinator`
- **Date:** 2026-12-01 02:53
- **Status:** Ready for Gate 2 Verification

---

## 1. Summary of Phase 2 Fixes

### `controllers/fixed_time.py`
- Aligned default Phase 0 duration from `38.0s` to `40.0s` (multiples of `delta_time=5s`, splits `40 / 15 / 20 / 20`, cycle `95.0s`) to eliminate timer mismatch.
- Fixed timer accumulation and reset behavior across steps.

### `controllers/max_pressure.py`
- Excluded free-flowing RTOR right-turn lanes (`N2J0_0`, `S2J0_0`) and their downstream links (`J02W_0`, `J02E_0`) from `PHASE_INCOMING_LANES[0]` / `PHASE_OUTGOING_LANES[0]` (reducing Phase 0 to 6 controlled lanes).
- Added lane-count normalization to eliminate 8-lane vs 2-lane phase bias.
- Added `hysteresis=1.0` threshold to prevent excessive phase switching, and initialized `last_step_time=0.0`.

### `controllers/dqn.py`
- Fixed training divergence (`loss` rising `126 -> 298` and action collapse) via:
  - Reward scaling (`reward_scale=0.01`).
  - Semi-MDP effective discounting (`gamma_eff = gamma ** (dt / 5.0)` stored per transition in `ReplayBuffer`, with `dt_stay=5.0`, `dt_switch=18.0`, and `_infer_prev_phase`).
  - Double-DQN target computation with soft target updates (`use_soft_update=True`), `lr=3e-4`, `gamma=0.95`, `epsilon_decay=0.9997`.
- Updated `save()` / `load()` to persist new hyperparameters.

### `controllers/q_learning.py`
- Added `max_red_time=120.0` starvation guard with `time_since_served` tracking and `_update_starvation_timers` to prevent Phase 3 (`WEST_ALL`) starvation.
- Optimized `act()` to true `O(1)` using `_discretize_with_context` and inline demand sums without heavy Python/NumPy allocation overhead.
- Persisted `max_red_time` in `save()` / `load()` `.npz` checkpoints.

### `experiments/train_agents.py`
- Added `_evaluate_training_window` for convergence early-stop (K=5 consecutive 4-scenario cycles with <2% spread and all 4 phases active) and bad-plateau detection.
- Updated DQN and Q-Learning training loops to log 4-scenario cycle metrics and save best checkpoints.

### `tests/test_controllers.py`
- Updated `test_fixed_time_webster_default_durations` (expecting `40.0s` Phase 0, `95.0s` cycle) and `test_max_pressure_topology_links` (expecting 6-lane RTOR-excluded Phase 0).

---

## 2. Retraining Results (60 Episodes Each, `sim_time=3600s`, `seed=42`, `use_libsumo=True`)

- **DQN (`models/saved_models/dqn_trained.pt`):**
  - Best 4-scenario mean reward: `-143087.1` (Ep 45)
  - Final Ep 60 (`dynamic_wave`): Reward `-145872.1`, Loss `1.1552` (stable, no divergence), Epsilon `0.050`, Buffer `12777`, Throughput `7322`
- **Q-Learning (`models/saved_models/q_learning_trained.npz`):**
  - Best 4-scenario mean reward: `-128273.9` (Ep 45)
  - Final Ep 60 (`dynamic_wave`): Reward `-153926.4`, TD Err `760.275`, Epsilon `0.050`, Coverage `94/144 (65.3%)`, Throughput `7142`, Inference `0.025ms`
- **Training Logs:** Merged into `results/training_log.csv` (120 records: 60 `Q-Learning`, 60 `DQN`). Individual logs also retained at `results/training_log_q.csv` and `results/training_log_dqn.csv`.

---

## 3. Gate 2 Self-Verification Results

### `pytest -v tests/test_controllers.py`
- **Result:** `15 passed in 178.32s` (all unit tests and 4 SUMO 100-step integration tests passed).

### 1200s `peak` Scenario Verification (`use_libsumo=True`)
| Controller | Active Phases | Switches | Eff. Green | Throughput | System Wait (s) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `FixedTimeController` | `[0, 1, 2, 3]` | 44 | 0.8902 | 2751 | 194.72 |
| `MaxPressureController` | `[0, 1, 2, 3]` | 59 | 0.8546 | 2225 | 246.90 |
| `DQNController` | `[0, 1, 2, 3]` | 67 | 0.8333 | 2645 | 185.99 |
| `QLearningController` | `[0, 1, 2, 3]` | 65 | 0.8395 | 2566 | 207.75 |

All 4 controllers exercise all 4 green phases `{0, 1, 2, 3}` with zero phase starvation, zero DQN divergence, and zero Q-Learning phase collapse.
