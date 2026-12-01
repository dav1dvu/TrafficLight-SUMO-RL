# ADR-001: Semi-MDP Reward Integration & Telemetry Contract for 5x2 RTOR Mixed Traffic

**Date**: 2026-12-01
**Status**: Accepted
**Deciders**: `teamlead` (Team Lead & System Architect)

## Context

`SumoIntersectionEnv` currently executes variable-duration control steps: `5s` (`delta_time=5`) when maintaining the active green phase (`stay`), and `18s` (`yellow_time=3` + `min_green_time=15`) when switching phases (`switch`). However, `_compute_reward()` only evaluates a single terminal snapshot at the end of `step()`, and `QLearningController`/`DQNController` infer step duration from `dt_stay`/`dt_switch` without receiving exact per-step duration or micro-step-integrated discounted rewards from `info`.

This creates two structural biases:
1. An `18s` switch step incurs only one terminal penalty snapshot while advancing `18s` of simulation, giving `switch` an artificial penalty-count and discounting advantage over `5s` `stay` steps (where `3.6` stay steps over `18s` would incur `3.6x` penalty evaluations).
2. Downstream controllers (`QLearningController`, `DQNController`, `MaxPressureController`) and benchmark/QA scripts also need moving/approaching vehicle PCU telemetry (`lane_effective_pcu`, `lane_total_pcu`, `lane_incoming_counts`) without breaking any existing `info` keys or `_due_not_departed` out-of-network backlog metrics.

## Decision

### 1. Semi-MDP Micro-Step Reward Integration Contract
`SumoIntersectionEnv.step(action)` MUST integrate the instantaneous reward $r_k$ over every 1-second micro-step $k \in \{0, 1, \dots, \Delta t - 1\}$ inside `_execute_micro_step()`, where $\Delta t = 5$ for `stay` and $\Delta t = 18$ for `switch` (with `yellow_time=3`, `min_green_time=15`, `delta_time=5`):

- **Micro-step reward**:
  $$r_k = -\left(\sum_{l \in \text{INCOMING\_LANES}} q_k(l) + 0.1 \cdot \frac{\sum_{l \in \text{INCOMING\_LANES}} w_k(l)}{|\text{INCOMING\_LANES}|}\right)$$
- **Environment return & `info` keys**:
  - `reward` (returned by `env.step()`): `step_reward_mean` $= \frac{1}{\Delta t} \sum_{k=0}^{\Delta t - 1} r_k$ (time-normalized per-second rate).
  - `info["step_dt_s"]`: `int` — exact number of 1s micro-steps executed (`5` for stay, `18` for switch).
  - `info["step_reward_sum"]`: `float` — undiscounted integral $\sum_{k=0}^{\Delta t - 1} r_k$.
  - `info["step_reward_mean"]`: `float` — $\frac{1}{\Delta t} \sum_{k=0}^{\Delta t - 1} r_k$.
  - `info["step_discounted_reward"]`: `float` — exact Semi-MDP discounted integral $\sum_{k=0}^{\Delta t - 1} \gamma_{1\text{s}}^k \, r_k$, using $\gamma_{1\text{s}} = \gamma_{\text{ref}}^{1 / \Delta t_{\text{stay}}}$ (configurable via `semi_mdp_gamma`, default `0.98` with `delta_time=5`, so $\gamma_{1\text{s}} = 0.98^{1/5}$).
- **Controller contract (`QLearningController` & `DQNController`)**:
  - `update(...)` MUST read `dt = float(info["step_dt_s"])` when `"step_dt_s"` is present in `info`, falling back to `self.dt_stay` / `self.dt_switch` only when `info` is omitted.
  - `gamma_eff = float(self.gamma ** (dt / self.dt_stay))`.
  - When `"step_discounted_reward"` is present in `info`, `update(...)` MUST use `float(info["step_discounted_reward"])` as the transition reward (falling back to the scalar `reward` argument for backward-compatible unit tests).

### 2. Telemetry Contract in `info`
- **100% Backward Compatibility**: All existing keys in `SumoIntersectionEnv._compute_info()` MUST be preserved with identical names and types.
- **New Incoming Moving/Approaching Lane Metrics** (14 `INCOMING_LANES`):
  - `info["lane_effective_pcu"]`: `Dict[str, float]` — PCU-weighted demand on each incoming lane including both halting and moving/approaching vehicles.
  - `info["lane_total_pcu"]`: `Dict[str, float]` — total PCU of all vehicles currently on each incoming lane (halting + moving).
  - `info["lane_incoming_counts"]`: `Dict[str, int]` — total vehicle count on each incoming lane.
  - `info["lane_queues_pcu"]` remains halting-only (`speed < 0.1`) PCU to preserve existing semantics.
- **Out-of-Network Pending Vehicle Metrics (`_due_not_departed`)**:
  - Vehicles with `scheduled_depart <= sim_time_now` not yet entered into SUMO remain tracked in `self._due_not_departed` and exposed via `pending_vehicles`, `pending_vehicles_end` (`len(self._due_not_departed)`), `mean_depart_delay_s`, and `system_avg_wait_s`.

### 3. Locked Core Physical & Scenario Specifications
- **Geometry**: 5x2 asymmetric 400m intersection (`N/S` 5 lanes, `E/W` 2 lanes, `3.2m` lane width, SL2015 `--lateral-resolution 0.8`).
- **RTOR**: `'s'` state on right-turn links `[0, 5, 9, 14]` during red phases.
- **Fleet**: 80% motorcycle (`0.25 PCU`), 15% car (`1.0 PCU`), 5% bus (`2.0 PCU`).
- **Turns**: 70% straight, 15% right, 15% left.
- **Control & Spaces**: `min_green_time=15s`, `yellow_time=3s`, `delta_time=5s`, `obs_dim=36`, `action_dim=4`, `sim_max_time=3600s`.
- **Scenarios**: 4 scenarios (`normal`, `peak`, `asym`, `dynamic_wave`).

## Alternatives Considered

### Alternative 1: Return raw `step_reward_sum` as `env.step()` scalar reward without `step_discounted_reward`
- **Pros**: Simpler `env.step()` return value.
- **Cons**: `18s` switch steps produce `~3.6x` larger negative magnitudes, causing `DQNController`'s `np.clip(reward * 0.01, -10.0, 10.0)` to clip `switch` rewards more frequently and distorting undiscounted vs discounted Bellman targets.
- **Why not**: Violates Semi-MDP invariance across variable $\Delta t \in \{5, 18\}$.

### Alternative 2: Terminal-only reward snapshot scaled by `dt`
- **Pros**: Zero change inside `_execute_micro_step()`.
- **Cons**: Ignores queue dissipation dynamics during the `3s` yellow + `15s` green window, rewarding/penalizing only the final second of an `18s` step.
- **Why not**: Inaccurate credit assignment for long `switch` transitions.

## Consequences

### Positive
- Eliminates artificial discounting and penalty-count bias between `5s` (`stay`) and `18s` (`switch`) Semi-MDP transitions.
- Gives `MaxPressureController`, `QLearningController`, and `DQNController` exact moving/approaching PCU telemetry (`lane_effective_pcu`, `lane_total_pcu`, `lane_incoming_counts`).
- Preserves 100% compatibility with existing `info` consumers and unit tests.

### Negative / Risks
- `QLearningController` and `DQNController` checkpoints trained under the old terminal-snapshot reward are not directly comparable to Semi-MDP-integrated checkpoints and must be retrained/re-evaluated together in Gate 2/3.
