"""Rotation-Invariant Binary Semi-MDP Tabular Q-Learning Controller (Pure 32D, 3x3 & 5x3).

Eliminates the three root causes of divergence found in the prior 864x4 formulation:
  1. Binary Semi-MDP action space `{0: KEEP_CURRENT, 1: SWITCH_TO_TARGET}`:
     - `q_table` shape is `(720, 2)` instead of `(864, 4)`.
     - Every Bellman backup `max_{a'} Q(s', a')` evaluates ONLY reachable actions
       `{KEEP, SWITCH}`, eliminating Bellman overestimation from unreachable overrides.
  2. Fully rotation- and topology-invariant state encoding (720 states):
     - `curr_bin`  (4 levels): current green phase 85m effective PCU/lane
     - `other_bin` (4 levels): highest red phase 150m halting PCU/lane
     - `gap_bin`   (5 levels): `max_other_per_lane - curr_eff_per_lane`
     - `dur_bin`   (3 levels): current green elapsed time `obs[31]` (`<=20s, <=40s, >40s`)
     - `load_bin`  (3 levels): average controlled PCU/lane across all 4 phases
     => 4 * 4 * 5 * 3 * 3 = 720 states (consistent per-lane metric everywhere!).
  3. Pure 32D observation contract: zero peeking into TraCI `info` lane dicts inside `act()`.
     Anti-starvation overrides (`max_red_time`) are flagged so forced off-policy jumps do
     not corrupt Bellman Q-estimates.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class QLearningController(BaseTrafficController):
    """Pure-32D Rotation-Invariant Binary Semi-MDP Tabular Q-Learning Controller."""

    Q_ACTION_KEEP: int = 0
    Q_ACTION_SWITCH: int = 1
    NUM_Q_ACTIONS: int = 2

    NUM_CURR_BINS: int = 4
    NUM_OTHER_BINS: int = 4
    NUM_GAP_BINS: int = 5
    NUM_DUR_BINS: int = 3
    NUM_LOAD_BINS: int = 3
    NUM_STATES: int = (
        NUM_CURR_BINS * NUM_OTHER_BINS * NUM_GAP_BINS * NUM_DUR_BINS * NUM_LOAD_BINS
    )  # 720 states

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        learning_rate: float = 0.15,
        min_learning_rate: float = 0.02,
        lr_decay_rate: float = 0.002,
        discount_factor: float = 0.96,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        dt_stay: float = 5.0,
        dt_switch: float = 18.0,
        max_red_time: float = 120.0,
        switch_penalty: float = 120.0,
        training: bool = True,
        seed: int | None = None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        signal_mode: str = "split",
        reward_scale: float = 0.01,
        topology: str = "5x3",
    ) -> None:
        """Initialize Binary Semi-MDP Tabular Q-Learning Controller."""
        super().__init__(action_dim=action_dim, obs_dim=obs_dim, topology=topology)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)
        self.phase_lane_counts: tuple[int, int, int, int] = (
            self.TOPOLOGY_CONFIGS[self.topology]["phase_lane_counts"][self.signal_mode]
        )

        self.alpha = float(learning_rate)
        self.min_alpha = float(min_learning_rate)
        self.lr_decay_rate = float(lr_decay_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.dt_stay = float(dt_stay)
        self.dt_switch = float(dt_switch)
        self.max_red_time = float(max_red_time)
        self.switch_penalty = float(switch_penalty)
        self.training = bool(training)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)
        self.bus_pcu = float(bus_pcu)
        self.reward_scale = float(reward_scale)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.NUM_Q_ACTIONS), dtype=np.float32)
        self.visit_counts = np.zeros((self.NUM_STATES, self.NUM_Q_ACTIONS), dtype=np.int32)

        # Transient episode state
        self.last_state: int | None = None
        self.last_phase: int | None = None
        self.last_action: int | None = None
        self.last_binary_action: int | None = None
        self.last_was_override: bool = False
        self.time_since_served: list[float] = [0.0] * self.action_dim
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_phase = None
        self.last_action = None
        self.last_binary_action = None
        self.last_was_override = False
        self.time_since_served = [0.0] * self.action_dim
        self.last_step_time = 0.0

    def _get_current_phase(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Infer active green phase strictly from 32D obs[24:28] (with fallback)."""
        del info
        fallback = self.last_action if self.last_action is not None else 0
        return self.infer_active_phase_from_obs(obs, self.action_dim, fallback=fallback)

    def _get_phase_per_lane_demands(self, obs: np.ndarray, curr_ph: int) -> list[float]:
        """Extract consistent per-lane PCU demand strictly from 32D obs."""
        return self.extract_phase_demands_32d(
            obs=obs,
            signal_mode=self.signal_mode,
            topology=self.topology,
            curr_phase=curr_ph,
            per_lane=True,
        )

    def _get_phase_demands(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        curr_ph: int | None = None,
    ) -> list[float]:
        """Extract total phase PCU demands strictly from 32D obs (no info dict leakage)."""
        del info
        active_ph = self._get_current_phase(obs) if curr_ph is None else curr_ph
        return self.extract_phase_demands_32d(
            obs=obs,
            signal_mode=self.signal_mode,
            topology=self.topology,
            curr_phase=active_ph,
            per_lane=False,
        )

    @staticmethod
    def _bin_curr_demand(demand_per_lane: float) -> int:
        """Discretize current green phase 85m effective PCU/lane into 4 levels."""
        if demand_per_lane <= 1.0:
            return 0
        if demand_per_lane <= 4.0:
            return 1
        if demand_per_lane <= 10.0:
            return 2
        return 3

    @staticmethod
    def _bin_other_demand(max_other_per_lane: float) -> int:
        """Discretize highest red phase 150m halting PCU/lane into 4 levels."""
        if max_other_per_lane <= 1.0:
            return 0
        if max_other_per_lane <= 4.0:
            return 1
        if max_other_per_lane <= 10.0:
            return 2
        return 3

    @staticmethod
    def _bin_gap(gap: float) -> int:
        """Discretize demand gap (max_other_per_lane - curr_eff_per_lane) into 5 levels."""
        if gap <= -2.0:
            return 0
        if gap <= 0.5:
            return 1
        if gap <= 3.0:
            return 2
        if gap <= 8.0:
            return 3
        return 4

    @staticmethod
    def _bin_dur(dur_norm: float) -> int:
        """Discretize normalized current green duration obs[31] (t/120s) into 3 levels."""
        if dur_norm <= (20.0 / 120.0) + 1e-6:
            return 0
        if dur_norm <= (40.0 / 120.0) + 1e-6:
            return 1
        return 2

    @staticmethod
    def _bin_load(total_demand: float, n_controlled_lanes: int = 12) -> int:
        """Discretize network-wide controlled PCU load per lane into 3 levels."""
        per_lane_load = float(total_demand) / float(max(int(n_controlled_lanes), 1))
        if per_lane_load <= 3.0:
            return 0
        if per_lane_load <= 8.0:
            return 1
        return 2

    def _discretize_with_context(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> tuple[int, int, list[float], int]:
        """Compute rotation-invariant `(state_idx, curr_ph, per_lane_demands, target_ph)` strictly from 32D obs."""
        del info
        curr_ph = self._get_current_phase(obs)
        per_lane = self._get_phase_per_lane_demands(obs, curr_ph=curr_ph)
        total_demands = [
            per_lane[p] * float(self.phase_lane_counts[p]) for p in range(4)
        ]

        # Single consistent per-lane metric chooses target_ph AND drives curr_bin/other_bin/gap_bin
        target_ph = (curr_ph + 1) % self.action_dim
        max_other = per_lane[target_ph]
        for offset in (2, 3):
            p = (curr_ph + offset) % self.action_dim
            if per_lane[p] > max_other + 1e-6:
                max_other = per_lane[p]
                target_ph = p

        curr_d = per_lane[curr_ph]
        curr_bin = self._bin_curr_demand(curr_d)
        other_bin = self._bin_other_demand(max_other)
        gap_bin = self._bin_gap(max_other - curr_d)
        dur_norm = float(np.clip(obs[31], 0.0, 1.0)) if len(obs) >= 32 else 0.0
        dur_bin = self._bin_dur(dur_norm)
        load_bin = self._bin_load(sum(total_demands), n_controlled_lanes=sum(self.phase_lane_counts))

        state_idx = (
            (((curr_bin * self.NUM_OTHER_BINS + other_bin) * self.NUM_GAP_BINS + gap_bin)
             * self.NUM_DUR_BINS + dur_bin)
            * self.NUM_LOAD_BINS + load_bin
        )
        state_idx = max(0, min(self.NUM_STATES - 1, state_idx))
        return state_idx, curr_ph, per_lane, target_ph

    def discretize_state(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Discretize 32D observation into rotation-invariant state index in [0, 719]."""
        state_idx, _, _, _ = self._discretize_with_context(obs, info)
        return state_idx

    def _update_starvation_timers(
        self, current_phase: int, info: dict[str, Any] | None
    ) -> None:
        """Update per-phase red-time starvation counters from timing scalars only."""
        if info is not None and info.get("step_time") is not None:
            now = float(info["step_time"])
            dt = max(0.0, now - self.last_step_time)
            self.last_step_time = now
        else:
            dt = self.dt_stay
            self.last_step_time += dt

        for p in range(self.action_dim):
            if p == current_phase:
                self.time_since_served[p] = 0.0
            else:
                self.time_since_served[p] += dt

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select green phase via binary {KEEP, SWITCH} Semi-MDP Q-policy + starvation guard."""
        state_idx, current_phase, per_lane_demands, target_phase = self._discretize_with_context(obs)
        self._update_starvation_timers(current_phase, info)

        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != current_phase and per_lane_demands[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        max_other = max(per_lane_demands[p] for p in range(self.action_dim) if p != current_phase)
        has_other_demand = max_other > 1e-4

        if starved_phase >= 0:
            action = starved_phase
            binary_action = self.Q_ACTION_SWITCH
            was_override = True
        elif not has_other_demand:
            action = current_phase
            binary_action = self.Q_ACTION_KEEP
            was_override = False
        elif self.training and self.rng.random() < self.epsilon:
            binary_action = int(self.rng.integers(0, self.NUM_Q_ACTIONS))
            action = current_phase if binary_action == self.Q_ACTION_KEEP else target_phase
            was_override = False
        elif self.training:
            v_row = self.visit_counts[state_idx]
            unvisited = [a for a in (0, 1) if v_row[a] == 0]
            if unvisited:
                binary_action = int(unvisited[int(self.rng.integers(0, len(unvisited)))])
            else:
                q_keep = float(self.q_table[state_idx, self.Q_ACTION_KEEP])
                q_switch = float(self.q_table[state_idx, self.Q_ACTION_SWITCH])
                binary_action = self.Q_ACTION_KEEP if q_keep >= q_switch - 1e-6 else self.Q_ACTION_SWITCH
            action = current_phase if binary_action == self.Q_ACTION_KEEP else target_phase
            was_override = False
        else:
            v_row = self.visit_counts[state_idx]
            visited = [a for a in (0, 1) if v_row[a] > 0]
            if not visited:
                # Safe unvisited fallback: follow per-lane Advanced-MP rule
                curr_d = per_lane_demands[current_phase]
                binary_action = self.Q_ACTION_SWITCH if max_other > curr_d + 2.0 else self.Q_ACTION_KEEP
            elif len(visited) == 1:
                binary_action = int(visited[0])
            else:
                q_keep = float(self.q_table[state_idx, self.Q_ACTION_KEEP])
                q_switch = float(self.q_table[state_idx, self.Q_ACTION_SWITCH])
                binary_action = self.Q_ACTION_KEEP if q_keep >= q_switch - 1e-6 else self.Q_ACTION_SWITCH
            action = current_phase if binary_action == self.Q_ACTION_KEEP else target_phase
            was_override = False

        self.last_state = state_idx
        self.last_phase = current_phase
        self.last_action = action
        self.last_binary_action = binary_action
        self.last_was_override = was_override
        return action

    def _resolve_transition_states(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        info: dict[str, Any] | None = None,
        next_info: dict[str, Any] | None = None,
    ) -> tuple[int, int, int]:
        """Resolve pre-step state/phase and post-step state strictly from 32D observations."""
        del info, next_info
        prev_phase = self._get_current_phase(obs)
        s = self.discretize_state(obs)
        s_next = self.discretize_state(next_obs)
        return s, prev_phase, s_next

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any] | None = None,
        next_info: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Perform Binary Semi-MDP Bellman backup using unified step_discounted_reward."""
        env_action = int(action) % self.action_dim
        s, prev_phase, s_next = self._resolve_transition_states(obs, next_obs, info, next_info)
        if self.last_was_override:
            self.last_was_override = False
            self.last_state = None
            self.last_phase = None
            self.last_binary_action = None
            return None

        bin_act = self.Q_ACTION_KEEP if env_action == prev_phase else self.Q_ACTION_SWITCH

        prev_visits = int(self.visit_counts[s, bin_act])
        state_visits = int(np.sum(self.visit_counts[s]))
        alpha_eff = max(self.min_alpha, self.alpha / (1.0 + self.lr_decay_rate * state_visits))
        self.visit_counts[s, bin_act] = prev_visits + 1

        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            dt = self.dt_stay if bin_act == self.Q_ACTION_KEEP else self.dt_switch
        gamma_eff = float(self.gamma ** (max(dt, 1.0) / self.dt_stay))

        if step_info is not None and "step_discounted_reward" in step_info:
            raw_rew = float(step_info["step_discounted_reward"])
        else:
            raw_rew = float(reward)
        if bin_act == self.Q_ACTION_SWITCH:
            raw_rew -= self.switch_penalty
        effective_reward = raw_rew * self.reward_scale

        current_q = float(self.q_table[s, bin_act])
        if done:
            target = effective_reward
        else:
            next_visited = self.visit_counts[s_next] > 0
            next_max_q = (
                float(np.max(self.q_table[s_next, next_visited]))
                if np.any(next_visited)
                else 0.0
            )
            target = effective_reward + gamma_eff * next_max_q

        td_error = target - current_q
        self.q_table[s, bin_act] = current_q + alpha_eff * td_error

        self.last_state = None
        self.last_phase = None
        self.last_binary_action = None

        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "state": s,
            "next_state": s_next,
            "action": bin_act,
            "env_action": env_action,
            "td_error": float(td_error),
            "new_q": float(self.q_table[s, bin_act]),
            "alpha_eff": float(alpha_eff),
            "gamma_eff": float(gamma_eff),
            "visit_count": int(self.visit_counts[s, bin_act]),
            "epsilon": float(self.epsilon),
        }

    def save(self, filepath: str) -> None:
        """Save binary Semi-MDP Q-table, visit counts, metadata, and hyperparameters to .npz."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        base_path = filepath if not filepath.endswith(".npz") else filepath[:-4]
        np.savez_compressed(
            base_path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
            topology=np.array([self.topology]),
            signal_mode=np.array([self.signal_mode]),
            alpha=np.array([self.alpha], dtype=np.float32),
            min_alpha=np.array([self.min_alpha], dtype=np.float32),
            lr_decay_rate=np.array([self.lr_decay_rate], dtype=np.float32),
            gamma=np.array([self.gamma], dtype=np.float32),
            epsilon=np.array([self.epsilon], dtype=np.float32),
            epsilon_min=np.array([self.epsilon_min], dtype=np.float32),
            epsilon_decay=np.array([self.epsilon_decay], dtype=np.float32),
            dt_stay=np.array([self.dt_stay], dtype=np.float32),
            dt_switch=np.array([self.dt_switch], dtype=np.float32),
            max_red_time=np.array([self.max_red_time], dtype=np.float32),
            switch_penalty=np.array([self.switch_penalty], dtype=np.float32),
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
            bus_pcu=np.array([self.bus_pcu], dtype=np.float32),
            reward_scale=np.array([self.reward_scale], dtype=np.float32),
            schema=np.array(["binary_rel_720x2"]),
        )

    def load(
        self,
        filepath: str,
        *,
        reset_epsilon: float | None = None,
        preserve_topology: bool = True,
    ) -> None:
        """Load Q-table, visit counts, signal_mode, and hyperparameters from .npz archive."""
        target_file = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        if not os.path.exists(target_file):
            raise FileNotFoundError(f"Checkpoint not found at: {target_file}")

        with np.load(target_file, allow_pickle=False) as data:
            self.q_table = np.array(data["q_table"], dtype=np.float32)
            if "visit_counts" in data:
                self.visit_counts = np.array(data["visit_counts"], dtype=np.int32)
            else:
                self.visit_counts = (self.q_table != 0).astype(np.int32)

            if not preserve_topology and "topology" in data:
                self.topology = self.normalize_topology(str(data["topology"][0]))

            if "signal_mode" in data:
                self.signal_mode = self.normalize_signal_mode(str(data["signal_mode"][0]))
            self.phase_lane_counts = (
                self.TOPOLOGY_CONFIGS[self.topology]["phase_lane_counts"][self.signal_mode]
            )
            if "alpha" in data:
                self.alpha = float(data["alpha"][0])
            if "min_alpha" in data:
                self.min_alpha = float(data["min_alpha"][0])
            if "lr_decay_rate" in data:
                self.lr_decay_rate = float(data["lr_decay_rate"][0])
            if "gamma" in data:
                self.gamma = float(data["gamma"][0])
            if "epsilon" in data:
                self.epsilon = float(data["epsilon"][0])
            if "epsilon_min" in data:
                self.epsilon_min = float(data["epsilon_min"][0])
            if "epsilon_decay" in data:
                self.epsilon_decay = float(data["epsilon_decay"][0])
            if "dt_stay" in data:
                self.dt_stay = float(data["dt_stay"][0])
            if "dt_switch" in data:
                self.dt_switch = float(data["dt_switch"][0])
            if "max_red_time" in data:
                self.max_red_time = float(data["max_red_time"][0])
            if "switch_penalty" in data:
                self.switch_penalty = float(data["switch_penalty"][0])
            if "reward_scale" in data:
                self.reward_scale = float(data["reward_scale"][0])
            if "motorcycle_pcu" in data:
                self.motorcycle_pcu = float(data["motorcycle_pcu"][0])
            if "car_pcu" in data:
                self.car_pcu = float(data["car_pcu"][0])
            if "bus_pcu" in data:
                self.bus_pcu = float(data["bus_pcu"][0])

        if reset_epsilon is not None:
            self.epsilon = float(reset_epsilon)
        self.reset()

    def load_pretrained(
        self,
        filepath: str,
        *,
        training: bool = True,
        epsilon: float | None = 0.25,
        reset_epsilon: float | None = None,
        reset_visits: bool = False,
    ) -> None:
        """Load pretrained 3x3 binary Q-table into 5x3 topology for Zero-Shot or Fine-Tuning."""
        resolved_eps = reset_epsilon if reset_epsilon is not None else epsilon
        self.load(filepath, reset_epsilon=resolved_eps, preserve_topology=True)
        if reset_visits:
            self.visit_counts = np.zeros_like(self.visit_counts)
        self.training = bool(training)
