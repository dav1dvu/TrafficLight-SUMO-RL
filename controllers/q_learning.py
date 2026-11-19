"""Tabular Q-Learning Traffic Signal Controller for Mixed Traffic.

Implements Tabular Q-Learning with domain-specific state discretization:
  - 4 intersection approaches (North, South, East, West).
  - 3 queue occupancy levels per approach:
      * Low: 0-5 vehicles
      * Medium: 6-15 vehicles
      * High: > 15 vehicles
    => 3^4 = 81 discrete queue states.
  - Combined with 4 active green phases => 324 discrete states.
  - Q-table size: (324, 4).
  - Bellman update: Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
  - Epsilon-greedy exploration with exponential decay from 1.0 to 0.05.

Complies with python-pro and ml-engineer design standards.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple
import numpy as np

from controllers.base_controller import BaseTrafficController


class QLearningController(BaseTrafficController):
    """Tabular Q-Learning Controller for Mixed Traffic Intersections."""

    NUM_STATES = 324
    NUM_QUEUE_STATES = 81

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 30,
        learning_rate: float = 0.1,
        discount_factor: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        training: bool = True,
        seed: Optional[int] = None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
    ) -> None:
        """Initialize Tabular Q-Learning Controller.

        Args:
            action_dim: Number of actions (4 green phases).
            obs_dim: Observation vector dimension (30).
            learning_rate: Learning rate alpha in Bellman update.
            discount_factor: Future reward discount factor gamma.
            epsilon: Initial exploration probability.
            epsilon_min: Minimum exploration floor.
            epsilon_decay: Multiplicative decay factor per update step.
            training: Whether controller is in training (exploratory) mode.
            seed: Optional random seed for reproducible exploration.
            motorcycle_pcu: Passenger Car Unit weight for motorcycles (default 0.25).
            car_pcu: Passenger Car Unit weight for passenger cars (default 1.0).
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.alpha = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.training = bool(training)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.float32)

        # Internal state
        self.last_state: Optional[int] = None
        self.last_action: Optional[int] = None

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_action = None

    def _compute_pcu_weight(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None
    ) -> float:
        """Compute average PCU factor based on fleet composition (motorcycle=0.25, car=1.0)."""
        if info is not None:
            q_tot = info.get("total_queue", 0)
            q_pcu = info.get("total_queue_pcu", 0.0)
            if q_tot > 0 and q_pcu > 0:
                return float(q_pcu) / float(q_tot)

            active_moto = info.get("active_motorcycles", 0)
            active_cars = info.get("active_cars", 0)
            total = active_moto + active_cars
            if total > 0:
                p_moto = float(active_moto) / float(total)
                return p_moto * self.motorcycle_pcu + (1.0 - p_moto) * self.car_pcu

        if len(obs) > 28:
            p_moto = float(np.clip(obs[28], 0.0, 1.0))
        else:
            p_moto = 0.70

        return p_moto * self.motorcycle_pcu + (1.0 - p_moto) * self.car_pcu

    def _get_current_phase(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None
    ) -> int:
        """Extract current active green phase index in [0, 3]."""
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        if self.last_action is not None:
            return int(self.last_action) % self.action_dim
        if len(obs) >= 28:
            return int(np.argmax(obs[24:28])) % self.action_dim
        return 0

    def _get_phase_demands(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None
    ) -> List[float]:
        """Extract PCU-weighted queues for each of the 4 green phases.

        Phase 0 (NS-Straight): N2J0_0..2, S2J0_0..2
        Phase 1 (NS-Left):     N2J0_3, S2J0_3
        Phase 2 (EW-Straight): E2J0_0, W2J0_0
        Phase 3 (EW-Left):     E2J0_1, W2J0_1
        """
        pcu_weight = self._compute_pcu_weight(obs, info)

        if info is not None and "lane_queues" in info and info["lane_queues"]:
            lq = info["lane_queues"]
            q0 = float(
                lq.get("N2J0_0", 0) + lq.get("N2J0_1", 0) + lq.get("N2J0_2", 0) +
                lq.get("S2J0_0", 0) + lq.get("S2J0_1", 0) + lq.get("S2J0_2", 0)
            ) * pcu_weight
            q1 = float(lq.get("N2J0_3", 0) + lq.get("S2J0_3", 0)) * pcu_weight
            q2 = float(lq.get("E2J0_0", 0) + lq.get("W2J0_0", 0)) * pcu_weight
            q3 = float(lq.get("E2J0_1", 0) + lq.get("W2J0_1", 0)) * pcu_weight
        else:
            q0 = float(np.sum(obs[0:3]) + np.sum(obs[4:7])) * 25.0 * pcu_weight
            q1 = float(obs[3] + obs[7]) * 25.0 * pcu_weight
            q2 = float(obs[8] + obs[10]) * 25.0 * pcu_weight
            q3 = float(obs[9] + obs[11]) * 25.0 * pcu_weight

        return [q0, q1, q2, q3]

    @staticmethod
    def _bin_queue(queue_count: float) -> int:
        """Discretize PCU-weighted queue count into 3 categories:

        - 0 (Low): 0 to 5.0 PCU
        - 1 (Medium): > 5.0 to 15.0 PCU
        - 2 (High): > 15.0 PCU
        """
        if queue_count <= 5.0:
            return 0
        elif queue_count <= 15.0:
            return 1
        return 2

    def discretize_state(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None
    ) -> int:
        """Discretize 30-dim continuous observation into an index in [0, 323] with PCU weighting.

        Args:
            obs: Continuous observation vector of shape (30,).
            info: Optional environment info dictionary.

        Returns:
            int: Discrete state index in [0, 323].
        """
        pcu_weight = self._compute_pcu_weight(obs, info)

        if info is not None and "lane_queues" in info and info["lane_queues"]:
            lq = info["lane_queues"]
            q_north = float(lq.get("N2J0_0", 0) + lq.get("N2J0_1", 0) + lq.get("N2J0_2", 0) + lq.get("N2J0_3", 0)) * pcu_weight
            q_south = float(lq.get("S2J0_0", 0) + lq.get("S2J0_1", 0) + lq.get("S2J0_2", 0) + lq.get("S2J0_3", 0)) * pcu_weight
            q_east = float(lq.get("E2J0_0", 0) + lq.get("E2J0_1", 0)) * pcu_weight
            q_west = float(lq.get("W2J0_0", 0) + lq.get("W2J0_1", 0)) * pcu_weight
        else:
            # Observation indices 0..11 are queues normalized by 25.0
            # N: 4 lanes (0:4), S: 4 lanes (4:8), E: 2 lanes (8:10), W: 2 lanes (10:12)
            q_north = float(np.sum(obs[0:4])) * 25.0 * pcu_weight
            q_south = float(np.sum(obs[4:8])) * 25.0 * pcu_weight
            q_east = float(np.sum(obs[8:10])) * 25.0 * pcu_weight
            q_west = float(np.sum(obs[10:12])) * 25.0 * pcu_weight

        # Bin each approach
        b_n = self._bin_queue(q_north)
        b_s = self._bin_queue(q_south)
        b_e = self._bin_queue(q_east)
        b_w = self._bin_queue(q_west)

        # 3^4 = 81 discrete queue combinations
        queue_idx = b_n * 27 + b_s * 9 + b_e * 3 + b_w

        # Extract active phase index (0..3)
        phase = self._get_current_phase(obs, info)

        # Total 324 states
        state_idx = phase * self.NUM_QUEUE_STATES + queue_idx
        return int(np.clip(state_idx, 0, self.NUM_STATES - 1))

    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        """Choose action using epsilon-greedy policy with heuristic fallback for unvisited states.

        When evaluating and all Q-values are 0 (unvisited state), falls back to servicing the
        approach with the largest queue or holding current phase if queues are balanced.

        Args:
            obs: Observation vector.
            info: Optional environment telemetry.

        Returns:
            int: Discrete action index in [0, action_dim - 1].
        """
        state_idx = self.discretize_state(obs, info)
        current_phase = self._get_current_phase(obs, info)

        if self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        else:
            q_values = self.q_table[state_idx]
            # When evaluating and all Q-values are 0 (unvisited state)
            if not self.training and np.all(np.isclose(q_values, 0.0, atol=1e-5)):
                phase_demands = self._get_phase_demands(obs, info)
                max_demand = max(phase_demands)
                curr_demand = phase_demands[current_phase]

                # Hold current phase if queues are empty, balanced, or current phase is already servicing highest queue
                if max_demand <= 1e-4 or (max_demand - min(phase_demands)) <= 1.0 or curr_demand >= max_demand - 1.0:
                    action = current_phase
                else:
                    action = int(np.argmax(phase_demands))
            else:
                max_q = np.max(q_values)
                best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-5))
                if current_phase in best_actions:
                    action = current_phase
                else:
                    action = int(self.rng.choice(best_actions))

        self.last_state = state_idx
        self.last_action = action
        return action

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Perform Bellman equation update on Q-table.

        Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]
        """
        s = self.discretize_state(obs, info)
        s_next = self.discretize_state(next_obs, info)

        current_q = self.q_table[s, action]
        if done:
            target = float(reward)
        else:
            next_max_q = float(np.max(self.q_table[s_next]))
            target = float(reward) + self.gamma * next_max_q

        td_error = target - current_q
        self.q_table[s, action] = current_q + self.alpha * td_error

        # Decay exploration rate
        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "state": s,
            "action": action,
            "td_error": float(td_error),
            "new_q": float(self.q_table[s, action]),
            "epsilon": float(self.epsilon),
        }

    def save(self, filepath: str) -> None:
        """Save Q-table and hyperparameter state to compressed .npz archive."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        # Ensure proper extension
        base_path = filepath if not filepath.endswith(".npz") else filepath[:-4]
        np.savez_compressed(
            base_path,
            q_table=self.q_table,
            alpha=np.array([self.alpha], dtype=np.float32),
            gamma=np.array([self.gamma], dtype=np.float32),
            epsilon=np.array([self.epsilon], dtype=np.float32),
            epsilon_min=np.array([self.epsilon_min], dtype=np.float32),
            epsilon_decay=np.array([self.epsilon_decay], dtype=np.float32),
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
        )

    def load(self, filepath: str) -> None:
        """Load Q-table and hyperparameters from .npz archive."""
        target_file = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        if not os.path.exists(target_file):
            raise FileNotFoundError(f"Checkpoint not found at: {target_file}")

        with np.load(target_file) as data:
            self.q_table = np.array(data["q_table"], dtype=np.float32)
            if "alpha" in data:
                self.alpha = float(data["alpha"][0])
            if "gamma" in data:
                self.gamma = float(data["gamma"][0])
            if "epsilon" in data:
                self.epsilon = float(data["epsilon"][0])
            if "epsilon_min" in data:
                self.epsilon_min = float(data["epsilon_min"][0])
            if "epsilon_decay" in data:
                self.epsilon_decay = float(data["epsilon_decay"][0])
            if "action_dim" in data:
                self.action_dim = int(data["action_dim"][0])
            if "obs_dim" in data:
                self.obs_dim = int(data["obs_dim"][0])
            if "motorcycle_pcu" in data:
                self.motorcycle_pcu = float(data["motorcycle_pcu"][0])
            if "car_pcu" in data:
                self.car_pcu = float(data["car_pcu"][0])

        self.reset()
