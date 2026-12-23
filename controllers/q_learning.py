"""Standard 4-Action Tabular Q-Learning Controller (Watkins & Dayan 1992 / sumo-rl).

State space (648 states, 100% invariant between 3x3 and 5x3):
  - b_p in {0, 1, 2} for p in {0, 1, 2, 3}: mean halting PCU/lane of phase p from obs[0:12]
      * 0: <= 3.0 PCU/lane
      * 1: (3.0, 10.0] PCU/lane
      * 2: > 10.0 PCU/lane
      => 3^4 = 81 combinations
  - p_curr in {0, 1, 2, 3}: active green phase from obs[24:28]
  - b_dur in {0, 1}: elapsed green time from obs[31] (<= 30s vs > 30s)
  => 81 * 4 * 2 = 648 states.

Action space:
  - 4 discrete green phase actions a in {0, 1, 2, 3}.
  - q_table.shape == (648, 4), visit_counts.shape == (648, 4).
  - Enforces min_green = 15.0s; otherwise epsilon-greedy uniformly over {0, 1, 2, 3}.
  - Standard Bellman update using environment's discounted step reward (no switch_penalty).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class QLearningController(BaseTrafficController):
    """Standard 4-action Tabular Q-Learning Controller (648 x 4 Q-table)."""

    NUM_QUEUE_BINS: int = 3
    NUM_PHASES: int = 4
    NUM_DUR_BINS: int = 2
    NUM_STATES: int = (NUM_QUEUE_BINS ** NUM_PHASES) * NUM_PHASES * NUM_DUR_BINS  # 648 states
    MIN_GREEN_TIME: float = 15.0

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
        min_green: float = 15.0,
        training: bool = True,
        seed: int | None = None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        signal_mode: str = "split",
        reward_scale: float = 0.1,
        topology: str = "5x3",
    ) -> None:
        """Initialize standard 4-action Tabular Q-Learning Controller."""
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
        self.min_green = max(float(min_green), self.MIN_GREEN_TIME)
        self.training = bool(training)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)
        self.bus_pcu = float(bus_pcu)
        self.reward_scale = float(reward_scale)

        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.float32)
        self.visit_counts = np.zeros((self.NUM_STATES, self.action_dim), dtype=np.int32)

        self.last_state: int | None = None
        self.last_phase: int | None = None
        self.last_action: int | None = None
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_state = None
        self.last_phase = None
        self.last_action = None
        self.time_in_phase = 0.0
        self.last_step_time = 0.0

    def _get_current_phase(self, obs: np.ndarray) -> int:
        """Infer active green phase strictly from 32D obs[24:28]."""
        fallback = self.last_action if self.last_action is not None else 0
        return self.infer_active_phase_from_obs(obs, self.action_dim, fallback=fallback)

    @staticmethod
    def _bin_queue_per_lane(pcu_per_lane: float) -> int:
        """Discretize mean halting PCU/lane of one phase into 3 bins."""
        if pcu_per_lane <= 3.0:
            return 0
        if pcu_per_lane <= 10.0:
            return 1
        return 2

    @staticmethod
    def _bin_dur(dur_norm: float) -> int:
        """Discretize normalized current green duration obs[31] (t/120s) into 2 bins."""
        return 0 if dur_norm <= (30.0 / 120.0) + 1e-6 else 1

    def discretize_state(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Discretize 32D observation into state index in [0, 647]."""
        del info
        curr_ph = self._get_current_phase(obs)
        per_lane = self.extract_phase_demands_32d(
            obs=obs,
            signal_mode=self.signal_mode,
            topology=self.topology,
            per_lane=True,
        )
        queue_code = 0
        for p in range(self.NUM_PHASES):
            queue_code = queue_code * self.NUM_QUEUE_BINS + self._bin_queue_per_lane(per_lane[p])

        dur_norm = float(np.clip(obs[31], 0.0, 1.0)) if len(obs) >= 32 else 0.0
        dur_bin = self._bin_dur(dur_norm)

        state_idx = (queue_code * self.NUM_PHASES + curr_ph) * self.NUM_DUR_BINS + dur_bin
        return max(0, min(self.NUM_STATES - 1, state_idx))

    def _update_phase_timer(
        self,
        curr_phase: int,
        obs: np.ndarray,
        info: dict[str, Any] | None,
    ) -> float:
        """Update and return effective elapsed green time in current phase."""
        if self.last_phase is not None and curr_phase != self.last_phase:
            self.time_in_phase = self.infer_time_in_phase_from_obs(obs)

        if info is not None and info.get("step_time") is not None:
            now = float(info["step_time"])
            dt = max(0.0, now - self.last_step_time)
            self.last_step_time = now
            yellow_s = max(0.0, float(info.get("step_yellow_time_s", 0.0) or 0.0))
            self.time_in_phase += max(0.0, dt - yellow_s)
        elif info is not None:
            self.time_in_phase = max(self.time_in_phase, self.infer_time_in_phase_from_obs(obs))
        else:
            self.time_in_phase = self.infer_time_in_phase_from_obs(obs)

        if len(obs) >= 32:
            return max(self.time_in_phase, self.infer_time_in_phase_from_obs(obs))
        return self.time_in_phase

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select green phase a in {0, 1, 2, 3} with min_green=15s enforcement."""
        state_idx = self.discretize_state(obs, info)
        current_phase = self._get_current_phase(obs)
        elapsed_green = self._update_phase_timer(current_phase, obs, info)

        if elapsed_green < self.min_green:
            action = current_phase
        elif self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        else:
            q_row = self.q_table[state_idx]
            max_q = float(np.max(q_row))
            if float(q_row[current_phase]) >= max_q - 1e-6:
                action = current_phase
            else:
                action = int(np.argmax(q_row))

        if action != current_phase:
            self.time_in_phase = 0.0
        self.last_state = state_idx
        self.last_phase = current_phase
        self.last_action = action
        return action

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
        """Perform standard Tabular Q-Learning Bellman update."""
        act_idx = int(action) % self.action_dim
        prev_phase = self._get_current_phase(obs)
        s = self.discretize_state(obs)
        s_next = self.discretize_state(next_obs)

        prev_visits = int(self.visit_counts[s, act_idx])
        state_visits = int(np.sum(self.visit_counts[s]))
        alpha_eff = max(self.min_alpha, self.alpha / (1.0 + self.lr_decay_rate * state_visits))
        self.visit_counts[s, act_idx] = prev_visits + 1

        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            dt = self.dt_stay if act_idx == prev_phase else self.dt_switch
        gamma_eff = float(self.gamma ** (max(dt, 1.0) / 5.0))

        if step_info is not None and "step_discounted_reward" in step_info:
            raw_rew = float(step_info["step_discounted_reward"])
        else:
            raw_rew = float(reward)
        effective_reward = raw_rew * self.reward_scale

        current_q = float(self.q_table[s, act_idx])
        td_target = (
            effective_reward
            if done
            else effective_reward + gamma_eff * float(np.max(self.q_table[s_next]))
        )
        td_error = td_target - current_q
        self.q_table[s, act_idx] = current_q + alpha_eff * td_error

        self.last_state = None
        self.last_phase = None

        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "state": s,
            "next_state": s_next,
            "action": act_idx,
            "env_action": act_idx,
            "td_error": float(td_error),
            "new_q": float(self.q_table[s, act_idx]),
            "alpha_eff": float(alpha_eff),
            "gamma_eff": float(gamma_eff),
            "visit_count": int(self.visit_counts[s, act_idx]),
            "epsilon": float(self.epsilon),
        }

    def save(self, filepath: str) -> None:
        """Save 648x4 Q-table, visit counts, metadata, and hyperparameters to .npz."""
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
            min_green=np.array([self.min_green], dtype=np.float32),
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
            bus_pcu=np.array([self.bus_pcu], dtype=np.float32),
            reward_scale=np.array([self.reward_scale], dtype=np.float32),
            schema=np.array(["tabular_648x4"]),
        )

    def load(
        self,
        filepath: str,
        *,
        reset_epsilon: float | None = None,
        preserve_topology: bool = True,
    ) -> None:
        """Load 648x4 Q-table, visit counts, signal_mode, and hyperparameters from .npz."""
        target_file = filepath if filepath.endswith(".npz") else f"{filepath}.npz"
        if not os.path.exists(target_file):
            raise FileNotFoundError(f"Checkpoint not found at: {target_file}")

        with np.load(target_file, allow_pickle=False) as data:
            self.q_table = np.array(data["q_table"], dtype=np.float32)
            if self.q_table.shape != (self.NUM_STATES, self.action_dim):
                raise ValueError(
                    f"Expected q_table shape ({self.NUM_STATES}, {self.action_dim}), "
                    f"got {self.q_table.shape}."
                )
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
            if "min_green" in data:
                self.min_green = max(float(data["min_green"][0]), self.MIN_GREEN_TIME)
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
        """Load pretrained 3x3 648x4 Q-table into 5x3 topology for Zero-Shot or Fine-Tuning."""
        resolved_eps = reset_epsilon if reset_epsilon is not None else epsilon
        self.load(filepath, reset_epsilon=resolved_eps, preserve_topology=True)
        if reset_visits:
            self.visit_counts = np.zeros_like(self.visit_counts)
        self.training = bool(training)
