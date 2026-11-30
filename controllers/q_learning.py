"""Tabular Q-Learning Traffic Signal Controller for Mixed Traffic.

Implements Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning for 5x2 RTOR:
  - 4 current active green phases (curr_ph in 0..3: NS_STRAIGHT, NS_LEFT, EAST_ALL, WEST_ALL)
  - 4 highest-demand green phases (max_ph in 0..3)
  - 3 demand levels for current active phase (<= 4.0, <= 12.0, > 12.0 PCU)
  - 3 demand gap levels max_other - curr_demand (<= 2.0, <= 6.0, > 6.0 PCU)
  => 4 * 4 * 3 * 3 = 144 compact Markov-aligned discrete states.
  - Q-table & visit_counts size: (144, 4).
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

    NUM_STATES = 144
    NUM_PHASES = 4
    NUM_CURR_BINS = 3
    NUM_GAP_BINS = 3

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 36,
        learning_rate: float = 0.2,
        min_learning_rate: float = 0.02,
        lr_decay_rate: float = 0.005,
        discount_factor: float = 0.98,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9994,
        dt_stay: float = 5.0,
        dt_switch: float = 18.0,
        training: bool = True,
        seed: int | None = None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
    ) -> None:
        """Initialize Compact Semi-MDP Tabular Q-Learning Controller.

        Args:
            action_dim: Number of actions (4 green phases).
            obs_dim: Observation vector dimension (36).
            learning_rate: Initial learning rate alpha in Bellman update.
            min_learning_rate: Minimum decaying learning rate floor.
            lr_decay_rate: Decay factor per visit count on (s, a).
            discount_factor: Base future reward discount factor gamma per dt_stay.
            epsilon: Initial exploration probability.
            epsilon_min: Minimum exploration floor.
            epsilon_decay: Multiplicative decay factor per update step.
            dt_stay: Simulation duration (seconds) when maintaining active phase.
            dt_switch: Simulation duration (seconds) when switching phase (yellow + min_green).
            training: Whether controller is in training (exploratory) mode.
            seed: Optional random seed for reproducible exploration.
            motorcycle_pcu: Passenger Car Unit weight for motorcycles (default 0.25).
            car_pcu: Passenger Car Unit weight for passenger cars (default 1.0).
            bus_pcu: Passenger Car Unit weight for buses (default 2.0).
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.alpha = float(learning_rate)
        self.min_alpha = float(min_learning_rate)
        self.lr_decay_rate = float(lr_decay_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.dt_stay = float(dt_stay)
        self.dt_switch = float(dt_switch)
        self.training = bool(training)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)
        self.bus_pcu = float(bus_pcu)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.float32)
        self.visit_counts = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.int32)

        # Transient step state for pre/post transition consistency
        self.last_state: int | None = None
        self.last_phase: int | None = None
        self.last_action: int | None = None

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_phase = None
        self.last_action = None

    def _compute_pcu_weight(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> float:
        """Compute average PCU factor based on 3-class fleet (moto=0.25, car=1.0, bus=2.0)."""
        if info is not None:
            q_tot = info.get("total_queue", 0)
            q_pcu = info.get("total_queue_pcu", 0.0)
            if q_tot > 0 and q_pcu > 0:
                return float(q_pcu) / float(q_tot)

            active_moto = info.get("active_motorcycles", 0)
            active_cars = info.get("active_cars", 0)
            active_buses = info.get("active_buses", 0)
            total = active_moto + active_cars + active_buses
            if total > 0:
                p_moto = float(active_moto) / float(total)
                p_car = float(active_cars) / float(total)
                p_bus = float(active_buses) / float(total)
                return p_moto * self.motorcycle_pcu + p_car * self.car_pcu + p_bus * self.bus_pcu

        if len(obs) >= 35:
            p_moto = float(np.clip(obs[32], 0.0, 1.0))
            p_car = float(np.clip(obs[33], 0.0, 1.0))
            p_bus = float(np.clip(obs[34], 0.0, 1.0))
            ratio_sum = p_moto + p_car + p_bus
            if ratio_sum > 1e-6:
                p_moto /= ratio_sum
                p_car /= ratio_sum
                p_bus /= ratio_sum
                return p_moto * self.motorcycle_pcu + p_car * self.car_pcu + p_bus * self.bus_pcu

        return 0.80 * self.motorcycle_pcu + 0.15 * self.car_pcu + 0.05 * self.bus_pcu

    def _get_current_phase(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Extract current active green phase index in [0, 3].

        Prioritizes explicit telemetry `info["current_action"]` or one-hot `obs[28:32]`
        before `self.last_action` so post-act() calls do not leak the chosen action as
        the pre-step active phase.
        """
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        if len(obs) >= 32 and float(np.sum(obs[28:32])) > 0.0:
            return int(np.argmax(obs[28:32])) % self.action_dim
        if self.last_action is not None:
            return int(self.last_action) % self.action_dim
        return 0

    def _get_phase_demands(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> list[float]:
        """Extract PCU-weighted queues for each of the 4 green phases.

        Phase 0 (NS_STRAIGHT): N2J0_0..3, S2J0_0..3
        Phase 1 (NS_LEFT):     N2J0_4, S2J0_4
        Phase 2 (EAST_ALL):    E2J0_0, E2J0_1
        Phase 3 (WEST_ALL):    W2J0_0, W2J0_1
        """
        if info is not None and "lane_queues_pcu" in info and info["lane_queues_pcu"]:
            lqp = info["lane_queues_pcu"]
            q0 = float(
                sum(lqp.get(f"N2J0_{i}", 0.0) for i in range(4))
                + sum(lqp.get(f"S2J0_{i}", 0.0) for i in range(4))
            )
            q1 = float(lqp.get("N2J0_4", 0.0) + lqp.get("S2J0_4", 0.0))
            q2 = float(lqp.get("E2J0_0", 0.0) + lqp.get("E2J0_1", 0.0))
            q3 = float(lqp.get("W2J0_0", 0.0) + lqp.get("W2J0_1", 0.0))
            return [q0, q1, q2, q3]

        pcu_weight = self._compute_pcu_weight(obs, info)

        if info is not None and "lane_queues" in info and info["lane_queues"]:
            lq = info["lane_queues"]
            q0 = float(
                sum(lq.get(f"N2J0_{i}", 0) for i in range(4))
                + sum(lq.get(f"S2J0_{i}", 0) for i in range(4))
            ) * pcu_weight
            q1 = float(lq.get("N2J0_4", 0) + lq.get("S2J0_4", 0)) * pcu_weight
            q2 = float(lq.get("E2J0_0", 0) + lq.get("E2J0_1", 0)) * pcu_weight
            q3 = float(lq.get("W2J0_0", 0) + lq.get("W2J0_1", 0)) * pcu_weight
        else:
            q0 = float(np.sum(obs[0:4]) + np.sum(obs[5:9])) * 60.0 * pcu_weight
            q1 = float(obs[4] + obs[9]) * 60.0 * pcu_weight
            q2 = float(obs[10] + obs[11]) * 60.0 * pcu_weight
            q3 = float(obs[12] + obs[13]) * 60.0 * pcu_weight

        return [q0, q1, q2, q3]

    @staticmethod
    def _bin_curr_demand(demand: float) -> int:
        """Discretize current phase PCU demand into 3 levels (<=4.0, <=12.0, >12.0)."""
        if demand <= 4.0:
            return 0
        if demand <= 12.0:
            return 1
        return 2

    @staticmethod
    def _bin_gap(gap: float) -> int:
        """Discretize demand gap (max_other - curr_demand) into 3 levels (<=2.0, <=6.0, >6.0)."""
        if gap <= 2.0:
            return 0
        if gap <= 6.0:
            return 1
        return 2

    @staticmethod
    def _is_onehot_phase(obs: np.ndarray) -> bool:
        """Return True if obs[28:32] represents an exact one-hot phase vector."""
        if len(obs) < 32:
            return False
        phase_vec = obs[28:32]
        return bool(
            np.isclose(float(np.sum(phase_vec)), 1.0, atol=1e-4)
            and np.isclose(float(np.max(phase_vec)), 1.0, atol=1e-4)
        )

    def discretize_state(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Discretize observation into compact phase-aligned state index in [0, 143].

        State tuple: (curr_ph, max_ph, curr_bin, gap_bin)
        Total states: 4 * 4 * 3 * 3 = 144.
        """
        curr_ph = self._get_current_phase(obs, info)
        demands = self._get_phase_demands(obs, info)

        max_demand = max(demands)
        max_ph = curr_ph if max_demand <= 1e-6 else int(np.argmax(demands))
        curr_demand = demands[curr_ph]
        max_other = max(d for idx, d in enumerate(demands) if idx != curr_ph)

        curr_bin = self._bin_curr_demand(curr_demand)
        gap_bin = self._bin_gap(max_other - curr_demand)

        state_idx = ((curr_ph * 4 + max_ph) * 3 + curr_bin) * 3 + gap_bin
        return int(np.clip(state_idx, 0, self.NUM_STATES - 1))

    def _heuristic_fallback(
        self, obs: np.ndarray, info: dict[str, Any] | None, current_phase: int
    ) -> int:
        """Select highest-demand phase when all actions in state are unvisited."""
        phase_demands = self._get_phase_demands(obs, info)
        max_demand = max(phase_demands)
        curr_demand = phase_demands[current_phase]

        if max_demand <= 1e-4 or (max_demand - min(phase_demands)) <= 1.0 or curr_demand >= max_demand - 1.0:
            return current_phase
        return int(np.argmax(phase_demands))

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Choose action via epsilon-greedy (train) or visit-masked greedy policy (eval)."""
        state_idx = self.discretize_state(obs, info)
        current_phase = self._get_current_phase(obs, info)

        if self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        elif not self.training:
            visited_mask = self.visit_counts[state_idx] > 0
            if not np.any(visited_mask):
                action = self._heuristic_fallback(obs, info, current_phase)
            else:
                visited_actions = np.flatnonzero(visited_mask)
                visited_q = self.q_table[state_idx, visited_actions]
                max_q = np.max(visited_q)
                best_actions = visited_actions[np.isclose(visited_q, max_q, atol=1e-5)]
                if current_phase in best_actions:
                    action = current_phase
                else:
                    action = int(self.rng.choice(best_actions))
        else:
            q_values = self.q_table[state_idx]
            max_q = np.max(q_values)
            best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-5))
            if current_phase in best_actions:
                action = current_phase
            else:
                action = int(self.rng.choice(best_actions))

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

        # Legacy 5-arg or 6-arg call: prefer cached pre-step state/phase from act()
        if self.last_state is not None and self.last_phase is not None:
            s = self.last_state
            prev_phase = self.last_phase
            if info is not None and self._is_onehot_phase(next_obs):
                info_matches_next = (
                    "current_action" in info
                    and int(info["current_action"]) % self.action_dim == int(np.argmax(next_obs[28:32]))
                )
                s_next = self.discretize_state(next_obs, info if info_matches_next else None)
            else:
                s_next = self.discretize_state(next_obs, None)
            return s, prev_phase, s_next

        # Direct update() call without prior act()
        prev_phase = self._get_current_phase(obs, info)
        s = self.discretize_state(obs, info)
        if info is not None and self._is_onehot_phase(obs) and self._is_onehot_phase(next_obs):
            info_matches_next = (
                "current_action" in info
                and int(info["current_action"]) % self.action_dim == int(np.argmax(next_obs[28:32]))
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

        dt = self.dt_stay if action_idx == prev_phase else self.dt_switch
        gamma_eff = float(self.gamma ** (dt / self.dt_stay))

        current_q = float(self.q_table[s, action_idx])
        if done:
            target = float(reward)
        else:
            next_visited = self.visit_counts[s_next] > 0
            if np.any(next_visited):
                next_max_q = float(np.max(self.q_table[s_next, next_visited]))
            else:
                next_max_q = 0.0
            target = float(reward) + gamma_eff * next_max_q

        td_error = target - current_q
        self.q_table[s, action_idx] = current_q + alpha_eff * td_error

        # Clear transient pre-step cache after consuming transition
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
        """Save Q-table, visit counts, and hyperparameter state to compressed .npz archive."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        base_path = filepath if not filepath.endswith(".npz") else filepath[:-4]
        np.savez_compressed(
            base_path,
            q_table=self.q_table,
            visit_counts=self.visit_counts,
            alpha=np.array([self.alpha], dtype=np.float32),
            min_alpha=np.array([self.min_alpha], dtype=np.float32),
            lr_decay_rate=np.array([self.lr_decay_rate], dtype=np.float32),
            gamma=np.array([self.gamma], dtype=np.float32),
            epsilon=np.array([self.epsilon], dtype=np.float32),
            epsilon_min=np.array([self.epsilon_min], dtype=np.float32),
            epsilon_decay=np.array([self.epsilon_decay], dtype=np.float32),
            dt_stay=np.array([self.dt_stay], dtype=np.float32),
            dt_switch=np.array([self.dt_switch], dtype=np.float32),
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
            bus_pcu=np.array([self.bus_pcu], dtype=np.float32),
        )

    def load(self, filepath: str) -> None:
        """Load Q-table, visit counts, and hyperparameters from .npz archive."""
        target_file = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        if not os.path.exists(target_file):
            raise FileNotFoundError(f"Checkpoint not found at: {target_file}")

        with np.load(target_file) as data:
            self.q_table = np.array(data["q_table"], dtype=np.float32)
            if "visit_counts" in data:
                self.visit_counts = np.array(data["visit_counts"], dtype=np.int32)
            else:
                self.visit_counts = (self.q_table != 0).astype(np.int32)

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

        self.reset()
