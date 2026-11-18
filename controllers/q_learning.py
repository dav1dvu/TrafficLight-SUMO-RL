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
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.alpha = float(learning_rate)
        self.gamma = float(discount_factor)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.training = bool(training)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.float32)

        # Internal state
        self.last_state: Optional[int] = None
        self.last_action: Optional[int] = None

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_action = None

    @staticmethod
    def _bin_queue(queue_count: float) -> int:
        """Discretize queue count into 3 categories:

        - 0 (Low): 0 to 5 vehicles
        - 1 (Medium): 6 to 15 vehicles
        - 2 (High): > 15 vehicles
        """
        if queue_count <= 5.0:
            return 0
        elif queue_count <= 15.0:
            return 1
        return 2

    def discretize_state(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None
    ) -> int:
        """Discretize 30-dim continuous observation into an index in [0, 323].

        Args:
            obs: Continuous observation vector of shape (30,).
            info: Optional environment info dictionary.

        Returns:
            int: Discrete state index in [0, 323].
        """
        if info is not None and "lane_queues" in info and info["lane_queues"]:
            lq = info["lane_queues"]
            q_north = float(lq.get("N2J0_0", 0) + lq.get("N2J0_1", 0) + lq.get("N2J0_2", 0) + lq.get("N2J0_3", 0))
            q_south = float(lq.get("S2J0_0", 0) + lq.get("S2J0_1", 0) + lq.get("S2J0_2", 0) + lq.get("S2J0_3", 0))
            q_east = float(lq.get("E2J0_0", 0) + lq.get("E2J0_1", 0))
            q_west = float(lq.get("W2J0_0", 0) + lq.get("W2J0_1", 0))
        else:
            # Observation indices 0..11 are queues normalized by 25.0
            # N: 4 lanes (0:4), S: 4 lanes (4:8), E: 2 lanes (8:10), W: 2 lanes (10:12)
            q_north = float(np.sum(obs[0:4])) * 25.0
            q_south = float(np.sum(obs[4:8])) * 25.0
            q_east = float(np.sum(obs[8:10])) * 25.0
            q_west = float(np.sum(obs[10:12])) * 25.0

        # Bin each approach
        b_n = self._bin_queue(q_north)
        b_s = self._bin_queue(q_south)
        b_e = self._bin_queue(q_east)
        b_w = self._bin_queue(q_west)

        # 3^4 = 81 discrete queue combinations
        queue_idx = b_n * 27 + b_s * 9 + b_e * 3 + b_w

        # Extract active phase index (0..3)
        if info is not None and "current_action" in info:
            phase = int(info["current_action"]) % self.action_dim
        elif len(obs) >= 28:
            phase = int(np.argmax(obs[24:28]))
        else:
            phase = 0

        # Total 324 states
        state_idx = phase * self.NUM_QUEUE_STATES + queue_idx
        return int(np.clip(state_idx, 0, self.NUM_STATES - 1))

    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        """Choose action using epsilon-greedy policy.

        Args:
            obs: Observation vector.
            info: Optional environment telemetry.

        Returns:
            int: Discrete action index in [0, action_dim - 1].
        """
        state_idx = self.discretize_state(obs, info)

        if self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        else:
            q_values = self.q_table[state_idx]
            max_q = np.max(q_values)
            best_actions = np.flatnonzero(np.isclose(q_values, max_q, atol=1e-5))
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

        self.reset()
