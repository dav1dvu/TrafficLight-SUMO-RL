"""Tabular Q-Learning Traffic Signal Controller for Mixed Traffic (3x3 & 5x3, 36D).

Implements Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning:
  - Supports both 3x3 (8 controlled lanes) and 5x3 (12 controlled lanes) topologies.
  - Supports dual signal modes ('split' and 'symmetric').
  - 4 current active green phases (curr_ph in 0..3)
  - 4 highest-demand green phases (max_ph in 0..3)
  - 3 demand levels per-lane for current active phase (<= 5.0, <= 15.0, > 15.0 PCU)
  - 3 demand gap levels max_other - curr_demand (<= 2.0, <= 10.0, > 10.0 PCU)
  - 3 current green duration levels from obs[31] (t/120s: short <= 20s, medium <= 40s, long > 40s)
  - 2 network congestion load levels normalized per controlled lane (<= 12.0 vs > 12.0 PCU/lane)
  => 4 * 4 * 3 * 3 * 3 * 2 = 864 topology-invariant Markov-aligned discrete states.
  - Direct Zero-Shot & Fine-Tuned Transfer from 3x3 Q-table to 5x3.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class QLearningController(BaseTrafficController):
    """Compact Relative Phase-Aligned Semi-MDP Tabular Q-Learning Controller."""

    NUM_STATES = 864
    NUM_PHASES = 4
    NUM_CURR_BINS = 3
    NUM_GAP_BINS = 3
    NUM_DUR_BINS = 3
    NUM_LOAD_BINS = 2
    LOAD_PCU_PER_LANE_THRESHOLD = 12.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 36,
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
        topology: str = "5x3",
    ) -> None:
        """Initialize Compact Semi-MDP Tabular Q-Learning Controller."""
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

    @staticmethod
    def _extract_phase_slice(obs: np.ndarray) -> np.ndarray | None:
        """Return 4-dim one-hot phase slice for 36D/32D (obs[24:28]) or legacy 40D (obs[32:36])."""
        if len(obs) in (32, 36):
            return obs[24:28]
        if len(obs) >= 40:
            return obs[32:36]
        if len(obs) >= 28:
            return obs[24:28]
        return None

    def _get_current_phase(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Extract current active green phase index in [0, 3]."""
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        phase_vec = self._extract_phase_slice(obs)
        if phase_vec is not None and float(np.sum(phase_vec)) > 0.0:
            return int(np.argmax(phase_vec)) % self.action_dim
        if self.last_action is not None:
            return int(self.last_action) % self.action_dim
        return 0

    def _get_phase_demands(
        self,
        obs: np.ndarray,
        info: dict[str, Any] | None = None,
        curr_ph: int | None = None,
    ) -> list[float]:
        """Extract PCU-weighted queues per green phase (platoon-protected for green, halting for red)."""
        if (
            curr_ph is not None
            and info is not None
            and info.get("lane_effective_pcu")
            and info.get("lane_queues_pcu")
        ):
            in_lanes_by_phase = (
                self.TOPOLOGY_CONFIGS[self.topology]["phase_topologies"][self.signal_mode]["incoming"]
            )
            green_dict = info["lane_effective_pcu"]
            red_dict = info["lane_queues_pcu"]
            return [
                float(
                    sum(
                        (green_dict if p == curr_ph else red_dict).get(lane, 0.0)
                        for lane in in_lanes_by_phase[p]
                    )
                )
                for p in range(4)
            ]

        return self.extract_phase_demands(
            obs,
            info,
            self.signal_mode,
            use_pcu=True,
            motorcycle_pcu=self.motorcycle_pcu,
            car_pcu=self.car_pcu,
            bus_pcu=self.bus_pcu,
            topology=self.topology,
        )

    @staticmethod
    def _bin_curr_demand(demand_per_lane: float) -> int:
        """Discretize per-lane current phase PCU demand into 3 levels (<=5.0, <=15.0, >15.0)."""
        if demand_per_lane <= 5.0:
            return 0
        if demand_per_lane <= 15.0:
            return 1
        return 2

    @staticmethod
    def _bin_gap(gap: float) -> int:
        """Discretize demand gap (max_other - curr_demand) into 3 levels (<=2.0, <=10.0, >10.0)."""
        if gap <= 2.0:
            return 0
        if gap <= 10.0:
            return 1
        return 2

    @staticmethod
    def _bin_dur(dur_norm: float) -> int:
        """Discretize normalized current green duration obs[31] (t/120s) into 3 levels (<=20s, <=40s, >40s)."""
        if dur_norm <= (20.0 / 120.0) + 1e-6:
            return 0
        if dur_norm <= (40.0 / 120.0) + 1e-6:
            return 1
        return 2

    @classmethod
    def _bin_load(cls, total_demand: float, n_controlled_lanes: int = 12) -> int:
        """Discretize controlled network PCU load per lane into 2 levels (<=12.0 vs >12.0 PCU/lane)."""
        per_lane_load = float(total_demand) / max(int(n_controlled_lanes), 1)
        return 0 if per_lane_load <= cls.LOAD_PCU_PER_LANE_THRESHOLD else 1

    @staticmethod
    def _resolve_target_phase(curr_ph: int, max_ph: int, per_lane: list[float]) -> int:
        """Return highest-demand alternative phase to switch to (cycling tie-break)."""
        if max_ph != curr_ph:
            return max_ph
        best_p = (curr_ph + 1) % 4
        best_val = per_lane[best_p]
        for offset in (2, 3):
            p = (curr_ph + offset) % 4
            if per_lane[p] > best_val + 1e-6:
                best_val = per_lane[p]
                best_p = p
        return best_p

    @classmethod
    def _is_onehot_phase(cls, obs: np.ndarray) -> bool:
        """Return True if phase slice represents an exact one-hot phase vector."""
        phase_vec = cls._extract_phase_slice(obs)
        if phase_vec is None:
            return False
        return bool(
            np.isclose(float(np.sum(phase_vec)), 1.0, atol=1e-4)
            and np.isclose(float(np.max(phase_vec)), 1.0, atol=1e-4)
        )

    def _discretize_with_context(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> tuple[int, int, list[float], int]:
        """Fast O(1) discretization returning (state_idx, curr_ph, demands, target_ph)."""
        curr_ph = self._get_current_phase(obs, info)
        demands = self._get_phase_demands(obs, info, curr_ph=curr_ph)
        per_lane = [demands[i] / float(self.phase_lane_counts[i]) for i in range(4)]
        # Sqrt-lane scaling balances total phase discharge pressure vs single-lane saturation
        balanced_scores = [demands[i] / float(self.phase_lane_counts[i] ** 0.5) for i in range(4)]

        max_score = balanced_scores[0]
        max_ph = 0
        for idx in range(1, 4):
            if balanced_scores[idx] > max_score:
                max_score = balanced_scores[idx]
                max_ph = idx
        if max_score <= 1e-6:
            max_ph = curr_ph

        curr_demand_per_lane = per_lane[curr_ph]
        max_other_per_lane = -1.0
        for idx in range(4):
            if idx != curr_ph and per_lane[idx] > max_other_per_lane:
                max_other_per_lane = per_lane[idx]

        curr_bin = self._bin_curr_demand(curr_demand_per_lane)
        gap_bin = self._bin_gap(max_other_per_lane - curr_demand_per_lane)
        if len(obs) in (32, 36):
            dur_norm = float(np.clip(obs[31], 0.0, 1.0))
        elif len(obs) >= 40:
            dur_norm = float(np.clip(obs[39], 0.0, 1.0)) * 0.5
        else:
            dur_norm = float(np.clip(obs[31], 0.0, 1.0)) if len(obs) >= 32 else 0.0
        dur_bin = self._bin_dur(dur_norm)
        n_ctrl_lanes = sum(self.phase_lane_counts)
        load_bin = self._bin_load(sum(demands), n_controlled_lanes=n_ctrl_lanes)
        target_ph = self._resolve_target_phase(curr_ph, max_ph, balanced_scores)

        state_idx = (
            ((((curr_ph * 4 + max_ph) * 3 + curr_bin) * 3 + gap_bin) * 3 + dur_bin) * 2
            + load_bin
        )
        state_idx = max(0, min(self.NUM_STATES - 1, state_idx))
        return state_idx, curr_ph, demands, target_ph

    def discretize_state(
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> int:
        """Discretize observation into compact phase-aligned state index in [0, 863]."""
        state_idx, _, _, _ = self._discretize_with_context(obs, info)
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
        """O(1) action selection over {stay, target_switch} with max-red starvation guard."""
        state_idx, current_phase, phase_demands, target_phase = self._discretize_with_context(obs, info)
        self._update_starvation_timers(current_phase, info)

        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != current_phase and phase_demands[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        candidates = [current_phase] if target_phase == current_phase else [current_phase, target_phase]

        if starved_phase >= 0:
            action = starved_phase
        elif self.training and self.rng.random() < self.epsilon:
            action = int(candidates[int(self.rng.integers(0, len(candidates)))])
        elif self.training:
            v_row = self.visit_counts[state_idx]
            unvisited = [a for a in candidates if v_row[a] == 0]
            if unvisited:
                action = int(unvisited[int(self.rng.integers(0, len(unvisited)))])
            else:
                q_row = self.q_table[state_idx]
                max_q = max(float(q_row[a]) for a in candidates)
                best = [a for a in candidates if abs(float(q_row[a]) - max_q) <= 1e-5]
                action = current_phase if current_phase in best else int(best[int(self.rng.integers(0, len(best)))])
        else:
            v_row = self.visit_counts[state_idx]
            visited = [a for a in candidates if v_row[a] > 0]
            if not visited:
                max_d = max(phase_demands)
                curr_d = phase_demands[current_phase]
                if max_d <= 1e-4 or (max_d - min(phase_demands)) <= 1.0 or curr_d >= max_d - 1.0:
                    action = current_phase
                else:
                    action = target_phase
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

        next_phase_vec = self._extract_phase_slice(next_obs)
        if self.last_state is not None and self.last_phase is not None:
            s = self.last_state
            prev_phase = self.last_phase
            if info is not None and self._is_onehot_phase(next_obs) and next_phase_vec is not None:
                info_matches_next = (
                    "current_action" in info
                    and int(info["current_action"]) % self.action_dim == int(np.argmax(next_phase_vec))
                )
                s_next = self.discretize_state(next_obs, info if info_matches_next else None)
            else:
                s_next = self.discretize_state(next_obs, None)
            return s, prev_phase, s_next

        prev_phase = self._get_current_phase(obs, info)
        s = self.discretize_state(obs, info)
        if info is not None and self._is_onehot_phase(obs) and self._is_onehot_phase(next_obs) and next_phase_vec is not None:
            info_matches_next = (
                "current_action" in info
                and int(info["current_action"]) % self.action_dim == int(np.argmax(next_phase_vec))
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
        """Save Q-table, visit counts, topology, signal_mode, and hyperparameters to compressed .npz."""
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
            action_dim=np.array([self.action_dim], dtype=np.int32),
            obs_dim=np.array([self.obs_dim], dtype=np.int32),
            motorcycle_pcu=np.array([self.motorcycle_pcu], dtype=np.float32),
            car_pcu=np.array([self.car_pcu], dtype=np.float32),
            bus_pcu=np.array([self.bus_pcu], dtype=np.float32),
            reward_scale=np.array([self.reward_scale], dtype=np.float32),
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

        if reset_epsilon is not None:
            self.epsilon = float(reset_epsilon)
        self.reset()

    def load_pretrained(
        self,
        filepath: str,
        *,
        training: bool = False,
        epsilon: float | None = None,
        reset_visits: bool = False,
    ) -> None:
        """Load pretrained Q-table for zero-shot transfer or fine-tuning on target topology."""
        self.load(filepath, reset_epsilon=epsilon, preserve_topology=True)
        self.training = bool(training)
        if reset_visits:
            self.visit_counts = (self.q_table != 0).astype(np.int32)
