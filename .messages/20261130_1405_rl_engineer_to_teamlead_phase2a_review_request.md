---
date: 2026-11-30 14:05:00
sender: rl_engineer
receiver: teamlead
priority: HIGH
status: REVIEW_REQUEST
related_phase: Phase 2A
---

# Gate 2 Review Request: Phase 2A Controllers and RL Training

## 1. Summary of Changes
1. [controllers/base_controller.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/base_controller.py): Updated default `obs_dim=36`, preserved `act(obs, info) -> int`, `update(...)`, `save()`, and `load()` contracts.
2. [controllers/fixed_time.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/fixed_time.py): Updated `obs_dim=36`, Webster splits for 5x2 RTOR normal flow (P0=38.0s, P1=15.0s, P2=20.0s, P3=20.0s, cycle=105.0s), and strictly enforced `time_in_phase >= 15.0` before phase switching.
3. [controllers/max_pressure.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/max_pressure.py): Updated `min_green=15.0`, `obs_dim=36`, `bus_pcu=2.0`, 14 `ORDERED_INCOMING_LANES`, Split-Phasing `PHASE_INCOMING_LANES` / `PHASE_OUTGOING_LANES`, and direct `info["lane_queues_pcu"]` / `info["outflow_lane_pcu"]` usage with `obs[32:35]` 3-class fallback.
4. [controllers/q_learning.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/q_learning.py): Updated `obs_dim=36`, `bus_pcu=2.0`, `obs[28:32]` one-hot phase and `obs[32:35]` 3-class ratios, 4-phase demands, calibrated discretization bins (`<=4.0, <=12.0, >12.0` PCU and `<=2.0, <=6.0, >6.0` PCU), 144-state Semi-MDP (`dt_stay=5.0`, `dt_switch=18.0`), and `visit_counts` masking.
5. [controllers/dqn.py](file:///C:/DATA/01_Projects/da2/turn-1/controllers/dqn.py): Updated `obs_dim=36` (`36->128->64->4`), `torch.inference_mode()` during evaluation `act()`, and strict `obs_dim` / `action_dim` validation on checkpoint `load()`.
6. [experiments/train_agents.py](file:///C:/DATA/01_Projects/da2/turn-1/experiments/train_agents.py): Unified fair 20-episode (5 cycles x 4 scenarios `["normal", "peak", "asym", "dynamic_wave"]`, `sim_max_time=3600`, `min_green_time=15`, `yellow_time=3`, `delta_time=5`, `seed=42+ep`, `use_libsumo=False`) training schedule with 4-scenario rolling mean checkpoint selection and full `results/training_log.csv` logging.

## 2. Verification Evidence
- `ruff check controllers/ experiments/train_agents.py` -> `All checks passed!`
- `pytest tests/test_controllers.py -v` -> `15 passed in 196.33s`
- Parallel 20-episode (3,600s) training completed (exit code 0):
  - Q-Learning: Best 4-scenario mean reward `-156784.0` (Ep 20), state coverage `79/144` (54.9%), final `epsilon=0.056`, checkpoint saved at `models/saved_models/q_learning_trained.npz`.
  - DQN: Best 4-scenario mean reward `-192878.3` (Ep 6), `replay_start_size=500`, `batch_size=64`, `target_update_freq=500`, final `epsilon=0.050`, checkpoint saved at `models/saved_models/dqn_trained.pt`.
  - Merged `results/training_log.csv`: 40 rows (20 Q-Learning + 20 DQN), 10 columns (`agent, episode, scenario, cumulative_reward, avg_waiting_time, avg_loss, epsilon, throughput, duration_sec, mean_inference_ms`).
  - Checkpoint reload check: both `q_learning_trained.npz` (`obs_dim=36`, `visited_states=79`) and `dqn_trained.pt` (`obs_dim=36`, `total_steps=1048`) load cleanly and return valid actions.
