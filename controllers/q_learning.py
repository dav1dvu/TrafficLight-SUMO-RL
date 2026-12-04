"""Tabular Q-Learning Traffic Signal Controller for Mixed Traffic (5x3, 40D).

Implements Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning:
  - Supports dual signal modes ('split' / 'split_4phase' and 'symmetric' / 'symmetric_4phase')
  - 4 current active green phases (curr_ph in 0..3)
  - 4 highest-demand green phases (max_ph in 0..3)
  - 3 demand levels per-lane for current active phase (<= 4.0, <= 12.0, > 12.0 PCU)
  - 3 demand gap levels max_other - curr_demand (<= 3.0, <= 10.0, > 10.0 PCU)
  - 3 current green duration levels from obs[39] (short <= 20s, medium <= 40s, long > 40s)
  => 4 * 4 * 3 * 3 * 3 = 432 compact Markov-aligned discrete states.
  - Q-table & visit_counts size: (432, 4).
  - Semi-MDP Bellman update with variable transition duration (dt=5s stay, dt=18s switch):
      gamma_eff = gamma ** (dt / dt_stay)
      Q(s, a) <- Q(s, a) + alpha_eff * [r + gamma_eff * max_{a' visited} Q(s', a') - Q(s, a)]
  - Visit-count masking during evaluation & Bellman backup prevents unvisited 0.0 entries
    from dominating negative-reward visited actions.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class QLearningController(BaseTrafficController):
    """Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning Controller."""

    NUM_STATES = 432
    NUM_PHASES = 4
    NUM_CURR_BINS = 3
    NUM_GAP_BINS = 3
    NUM_DUR_BINS = 3

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 40,
        learning_rate: float = 0.15,
        min_learning_rate: float = 0.02,
        lr_decay_rate: float = 0.002,
        discount_factor: float = 0.98,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9998,
        dt_stay: float = 5.0,
        dt_switch: float = 18.0,
        max_red_time: float = 120.0,
        training: bool = True,
        seed: int | None = None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        signal_mode: str = "split",
        reward_scale: float = 1.0,
    ) -> None:
        """Initialize Compact Semi-MDP Tabular Q-Learning Controller.

        Args:
            action_dim: Number of actions (4 green phases).
            obs_dim: Observation vector dimension (40).
            learning_rate: Initial learning rate alpha in Bellman update.
            min_learning_rate: Minimum decaying learning rate floor.
            lr_decay_rate: Decay factor per visit count on (s, a).
            discount_factor: Base future reward discount factor gamma per dt_stay.
            epsilon: Initial exploration probability.
            epsilon_min: Minimum exploration floor.
            epsilon_decay: Multiplicative decay factor per update step.
            dt_stay: Simulation duration (seconds) when maintaining active phase.
            dt_switch: Simulation duration (seconds) when switching phase (yellow + min_green).
            max_red_time: Maximum red duration (seconds) before forcing a starved phase.
            training: Whether controller is in training (exploratory) mode.
            seed: Optional random seed for reproducible exploration.
            motorcycle_pcu: Passenger Car Unit weight for motorcycles (default 0.25).
            car_pcu: Passenger Car Unit weight for passenger cars (default 1.0).
            bus_pcu: Passenger Car Unit weight for buses (default 2.0).
            signal_mode: 'split' / 'split_4phase' or 'symmetric' / 'symmetric_4phase'.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)
        self.phase_lane_counts: tuple[int, int, int, int] = self.PHASE_LANE_COUNTS_BY_MODE[self.signal_mode]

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
        self.training = bool(training)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)
        self.bus_pcu = float(bus_pcu)
        self.reward_scale = float(reward_scale)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.float32)
        self.visit_counts = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.int32)

        # Transient step state for pre/post transition consistency and starvation guard
        self.last_state: int | None = None
        self.last_phase: int | None = None
        self.last_action: int | None = None
        self.time_since_served: list[float] = [0.0] * self.action_dim
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_phase = None
        self.last_action = None
        self.time_since_served = [0.0] * self.action_dim
        self.last_step_time = 0.0

    def _compute_pcu_weight(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> float:
        """Compute average PCU factor based on 3-class fleet (moto=0.25, car=1.0, bus=2.0)."""
        return self._compute_pcu_from_obs_or_info(
            obs, info, self.motorcycle_pcu, self.car_pcu, self.bus_pcu
        )

    def _get_current_phase(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Extract current active green phase index in [0, 3]."""
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        if len(obs) >= 36:
            phase_vec = obs[32:36]
            if float(np.sum(phase_vec)) > 0.0:
                return int(np.argmax(phase_vec)) % self.action_dim
        if self.last_action is not None:
            return int(self.last_action) % self.action_dim
        return 0

    def _get_phase_demands(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> list[float]:
        """Extract PCU-weighted queues for each of the 4 green phases (excluding RTOR _0 lanes)."""
        return self.extract_phase_demands(
            obs,
            info,
            self.signal_mode,
            use_pcu=True,
            motorcycle_pcu=self.motorcycle_pcu,
            car_pcu=self.car_pcu,
            bus_pcu=self.bus_pcu,
        )

    @staticmethod
    def _bin_curr_demand(demand_per_lane: float) -> int:
        """Discretize per-lane current phase PCU demand into 3 levels (<=4.0, <=12.0, >12.0)."""
        if demand_per_lane <= 4.0:
            return 0
        if demand_per_lane <= 12.0:
            return 1
        return 2

    @staticmethod
    def _bin_gap(gap: float) -> int:
        """Discretize demand gap (max_other - curr_demand) into 3 levels (<=3.0, <=10.0, >10.0)."""
        if gap <= 3.0:
            return 0
        if gap <= 10.0:
            return 1
        return 2

    @staticmethod
    def _bin_dur(dur_norm: float) -> int:
        """Discretize normalized current green duration obs[39] (t/60s) into 3 levels (short/medium/long)."""
        if dur_norm <= (1.0 / 3.0):
            return 0
        if dur_norm <= (2.0 / 3.0):
            return 1
        return 2

    @staticmethod
    def _is_onehot_phase(obs: np.ndarray) -> bool:
        """Return True if obs[32:36] represents an exact one-hot phase vector."""
        if len(obs) < 36:
            return False
        phase_vec = obs[32:36]
        return bool(
            np.isclose(float(np.sum(phase_vec)), 1.0, atol=1e-4)
            and np.isclose(float(np.max(phase_vec)), 1.0, atol=1e-4)
        )

    def _discretize_with_context(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> tuple[int, int, list[float]]:
        """Fast O(1) discretization returning (state_idx, curr_ph, demands)."""
        curr_ph = self._get_current_phase(obs, info)
        demands = self._get_phase_demands(obs, info)
        per_lane = [demands[i] / float(self.phase_lane_counts[i]) for i in range(4)]

        max_demand = per_lane[0]
        max_ph = 0
        for idx in range(1, 4):
            if per_lane[idx] > max_demand:
                max_demand = per_lane[idx]
                max_ph = idx
        if max_demand <= 1e-6:
            max_ph = curr_ph

        curr_demand_per_lane = per_lane[curr_ph]
        max_other_per_lane = -1.0
        for idx in range(4):
            if idx != curr_ph and per_lane[idx] > max_other_per_lane:
                max_other_per_lane = per_lane[idx]

        curr_bin = self._bin_curr_demand(curr_demand_per_lane)
        gap_bin = self._bin_gap(max_other_per_lane - curr_demand_per_lane)
        dur_norm = float(np.clip(obs[39], 0.0, 1.0)) if len(obs) >= 40 else 0.0
        dur_bin = self._bin_dur(dur_norm)

        state_idx = (((curr_ph * 4 + max_ph) * 3 + curr_bin) * 3 + gap_bin) * 3 + dur_bin
        state_idx = max(0, min(self.NUM_STATES - 1, state_idx))
        return state_idx, curr_ph, demands

    def discretize_state(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Discretize observation into compact phase-aligned state index in [0, 431]."""
        state_idx, _, _ = self._discretize_with_context(obs, info)
        return state_idx

    def _update_starvation_timers(
        self, current_phase: int, info: dict[str, Any] | None
    ) -> None:
        """Update per-phase red-time starvation counters."""
        if info is not None and "step_time" in info:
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
        """O(1) action selection with max-red starvation guard and visit-masked greedy policy."""
        state_idx, current_phase, phase_demands = self._discretize_with_context(obs, info)
        self._update_starvation_timers(current_phase, info)

        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != current_phase and phase_demands[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        if starved_phase >= 0:
            action = starved_phase
        elif self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        elif self.training:
            v_row = self.visit_counts[state_idx]
            unvisited = [a for a in range(self.action_dim) if v_row[a] == 0]
            if unvisited:
                action = int(unvisited[int(self.rng.integers(0, len(unvisited)))])
            else:
                q_row = self.q_table[state_idx]
                max_q = max(float(q_row[a]) for a in range(self.action_dim))
                best = [a for a in range(self.action_dim) if abs(float(q_row[a]) - max_q) <= 1e-5]
                action = current_phase if current_phase in best else int(best[int(self.rng.integers(0, len(best)))])
        else:
            v_row = self.visit_counts[state_idx]
            visited = [a for a in range(self.action_dim) if v_row[a] > 0]
            if not visited:
                max_d = max(phase_demands)
                curr_d = phase_demands[current_phase]
                if max_d <= 1e-4 or (max_d - min(phase_demands)) <= 1.0 or curr_d >= max_d - 1.0:
                    action = current_phase
                else:
                    action = max(range(self.action_dim), key=lambda a: phase_demands[a])
            else:
                q_row = self.q_table[state_idx]
                max_q = max(float(q_row[a]) for a in visited)
                best = [a for a in visited if abs(float(q_row[a]) - max_q) <= 1e-5]
                action = current_phase if current_phase in best else int(best[int(self.rng.integers(0, len(best)))])

        self.last_state = state_idx
        self.last_phase = current_phase
        self.last_action = action
        return action

    def _resolve_transition_states(
        self,
        obs: np.ndarray,
        next_obs: np.ndarray,
        info: dict[str, Any] | None,
        next_info: dict[str, Any] | None,
    ) -> tuple[int, int, int]:
        """Resolve pre-step state/phase and post-step state with 5/6/7-arg compatibility."""
        if next_info is not None:
            prev_phase = self._get_current_phase(obs, info)
            s = self.discretize_state(obs, info)
            s_next = self.discretize_state(next_obs, next_info)
            return s, prev_phase, s_next

        if self.last_state is not None and self.last_phase is not None:
            s = self.last_state
            prev_phase = self.last_phase
            if info is not None and self._is_onehot_phase(next_obs):
                info_matches_next = (
                    "current_action" in info
                    and int(info["current_action"]) % self.action_dim == int(np.argmax(next_obs[32:36]))
                )
                s_next = self.discretize_state(next_obs, info if info_matches_next else None)
            else:
                s_next = self.discretize_state(next_obs, None)
            return s, prev_phase, s_next

        prev_phase = self._get_current_phase(obs, info)
        s = self.discretize_state(obs, info)
        if info is not None and self._is_onehot_phase(obs) and self._is_onehot_phase(next_obs):
            info_matches_next = (
                "current_action" in info
                and int(info["current_action"]) % self.action_dim == int(np.argmax(next_obs[32:36]))
            )
            s_next = self.discretize_state(next_obs, info if info_matches_next else None)
        else:
            s_next = self.discretize_state(next_obs, info)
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
        """Perform Semi-MDP Bellman update with visit-count masking and decaying alpha."""
        action_idx = int(action) % self.action_dim
        s, prev_phase, s_next = self._resolve_transition_states(obs, next_obs, info, next_info)

        prev_visits = int(self.visit_counts[s, action_idx])
        state_visits = int(np.sum(self.visit_counts[s]))
        alpha_eff = max(self.min_alpha, self.alpha / (1.0 + self.lr_decay_rate * state_visits))
        self.visit_counts[s, action_idx] = prev_visits + 1

        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            dt = self.dt_stay if action_idx == prev_phase else self.dt_switch
        gamma_eff = float(self.gamma ** (dt / self.dt_stay))

        if step_info is not None and "step_discounted_reward" in step_info:
            effective_reward = float(step_info["step_discounted_reward"]) * self.reward_scale
        else:
            effective_reward = float(reward) * self.reward_scale

        current_q = float(self.q_table[s, action_idx])
        if done:
            target = effective_reward
        else:
            next_visited = self.visit_counts[s_next] > 0
            if np.any(next_visited):
                next_max_q = float(np.max(self.q_table[s_next, next_visited]))
            else:
                next_max_q = 0.0
            target = effective_reward + gamma_eff * next_max_q

        td_error = target - current_q
        self.q_table[s, action_idx] = current_q + alpha_eff * td_error

        self.last_state = None
        self.last_phase = None

        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "state": s,
            "next_state": s_next,
            "action": action_idx,
            "td_error": float(td_error),
            "new_q": float(self.q_table[s, action_idx]),
            "alpha_eff": float(alpha_eff),
            "gamma_eff": float(gamma_eff),
            "visit_count": int(self.visit_counts[s, action_idx]),
            "epsilon": float(self.epsilon),
        }

    def save(self, filepath: str) -> None:
        """Save Q-table, visit counts, signal_mode, and hyperparameters to compressed .npz."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        base_path = filepath if not filepath.endswith(".npz") else filepath[:-4]
        np.savez_compressed(
            base_path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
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
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
            bus_pcu=np.array([self.bus_pcu], dtype=np.float32),
            reward_scale=np.array([self.reward_scale], dtype=np.float32),
        )

    def load(self, filepath: str) -> None:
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

            if "signal_mode" in data:
                self.signal_mode = self.normalize_signal_mode(str(data["signal_mode"][0]))
                self.phase_lane_counts = self.PHASE_LANE_COUNTS_BY_MODE[self.signal_mode]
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
            if "action_dim" in data:
                self.action_dim = int(data["action_dim"][0])
            if "obs_dim" in data:
                self.obs_dim = int(data["obs_dim"][0])
            if "motorcycle_pcu" in data:
                self.motorcycle_pcu = float(data["motorcycle_pcu"][0])
            if "car_pcu" in data:
                self.car_pcu = float(data["car_pcu"][0])
            if "bus_pcu" in data:
                self.bus_pcu = float(data["bus_pcu"][0])
            if "reward_scale" in data:
                self.reward_scale = float(data["reward_scale"][0])

        self.reset()
