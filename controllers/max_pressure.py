"""Max-Pressure Traffic Signal Controller for Mixed Traffic.

Implements adaptive queue-pressure based control inspired by Varaiya (2013)
and RESCO benchmark (Pi-Star-Lab/RESCO: resco_benchmark/agents/max_pressure.py).
Incorporates Passenger Car Unit (PCU) weighting for mixed traffic:
  - Motorcycle = 0.25 PCU
  - Passenger Car = 1.0 PCU
Enforces a minimum green time constraint (min_green = 10s) to prevent signal oscillation.
Complies with python-pro and ml-engineer design standards.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
import numpy as np

from controllers.base_controller import BaseTrafficController


class MaxPressureController(BaseTrafficController):
    """Adaptive Max-Pressure Traffic Signal Controller with PCU-weighted queues."""

    # Incoming & Outgoing lane topology for each green phase in asymmetric 4x4 (NS) and 2x2 (EW)
    PHASE_INCOMING_LANES: Dict[int, List[str]] = {
        0: ["N2J0_0", "N2J0_1", "N2J0_2", "S2J0_0", "S2J0_1", "S2J0_2"],  # NS-Straight + Right
        1: ["N2J0_3", "S2J0_3"],                                          # NS-Left
        2: ["E2J0_0", "W2J0_0"],                                          # EW-Straight + Right
        3: ["E2J0_1", "W2J0_1"],                                          # EW-Left
    }

    PHASE_OUTGOING_LANES: Dict[int, List[str]] = {
        0: ["J02S_0", "J02S_1", "J02S_2", "J02N_0", "J02N_1", "J02N_2", "J02W_0", "J02E_0"],
        1: ["J02E_1", "J02W_1"],
        2: ["J02W_0", "J02E_0", "J02N_0", "J02S_0"],
        3: ["J02S_2", "J02N_2"],
    }

    # Ordering of 12 incoming lanes in observation vector (indices 0..11)
    ORDERED_INCOMING_LANES: List[str] = [
        "N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3",
        "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3",
        "E2J0_0", "E2J0_1",
        "W2J0_0", "W2J0_1",
    ]

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 30,
        min_green: float = 10.0,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        default_delta_time: float = 5.0,
    ) -> None:
        """Initialize Max-Pressure Controller.

        Args:
            action_dim: Number of discrete phase actions (default 4).
            obs_dim: Dimension of continuous observation vector (default 30).
            min_green: Minimum duration (seconds) before switching phases.
            motorcycle_pcu: PCU factor for motorcycles.
            car_pcu: PCU factor for passenger cars.
            default_delta_time: Fallback time step duration if info['step_time'] is missing.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.min_green = min_green
        self.motorcycle_pcu = motorcycle_pcu
        self.car_pcu = car_pcu
        self.default_delta_time = default_delta_time

        # Runtime state
        self.current_action: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: Optional[float] = None

    def reset(self) -> None:
        """Reset internal phase tracking and timers."""
        self.current_action = 0
        self.time_in_phase = 0.0
        self.last_step_time = None

    def _compute_pcu_weight(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]]
    ) -> float:
        """Compute average PCU factor based on fleet composition."""
        if info is not None:
            active_moto = info.get("active_motorcycles", 0)
            active_cars = info.get("active_cars", 0)
            total = active_moto + active_cars
            if total > 0:
                p_moto = float(active_moto) / float(total)
                return p_moto * self.motorcycle_pcu + (1.0 - p_moto) * self.car_pcu

            # Alternatively use aggregate PCU queue ratio if available
            q_tot = info.get("total_queue", 0)
            q_pcu = info.get("total_queue_pcu", 0.0)
            if q_tot > 0 and q_pcu > 0:
                return float(q_pcu) / float(q_tot)

        # Fallback to observation fleet ratio (obs[28] is moto_ratio)
        if len(obs) > 28:
            p_moto = float(np.clip(obs[28], 0.0, 1.0))
        else:
            p_moto = 0.70  # Default nominal mixed traffic motorcycle ratio

        return p_moto * self.motorcycle_pcu + (1.0 - p_moto) * self.car_pcu

    def _extract_lane_queues(
        self, obs: np.ndarray, info: Optional[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Extract incoming lane queues in vehicle units."""
        if info is not None and "lane_queues" in info and info["lane_queues"]:
            return {k: float(v) for k, v in info["lane_queues"].items()}

        # Reconstruct unnormalized queues from observation vector (first 12 dims)
        queues: Dict[str, float] = {}
        for idx, lane in enumerate(self.ORDERED_INCOMING_LANES):
            if idx < len(obs):
                queues[lane] = float(obs[idx]) * 25.0
            else:
                queues[lane] = 0.0
        return queues

    def _extract_outflow_counts(
        self, info: Optional[Dict[str, Any]]
    ) -> Dict[str, float]:
        """Extract outflow lane vehicle counts."""
        if info is not None and "outflow_lane_counts" in info and info["outflow_lane_counts"]:
            return {k: float(v) for k, v in info["outflow_lane_counts"].items()}
        return {}

    def compute_phase_pressure(
        self,
        phase: int,
        incoming_queues: Dict[str, float],
        outflow_counts: Dict[str, float],
        pcu_weight: float,
    ) -> float:
        """Calculate PCU-weighted pressure for a specific phase:

        Pressure(m) = sum_{l in In(m)} w(l) * q(l) - sum_{l' in Out(m)} w(l') * q(l')
        """
        in_lanes = self.PHASE_INCOMING_LANES.get(phase, [])
        out_lanes = self.PHASE_OUTGOING_LANES.get(phase, [])

        in_pressure = sum(incoming_queues.get(l, 0.0) * pcu_weight for l in in_lanes)
        out_pressure = sum(outflow_counts.get(l_prime, 0.0) * pcu_weight for l_prime in out_lanes)

        return float(in_pressure - out_pressure)

    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        """Select action maximizing pressure, enforcing min_green constraint.

        Args:
            obs: Continuous observation vector of shape (obs_dim,).
            info: Optional environment telemetry dictionary.

        Returns:
            int: Selected phase action index in [0, action_dim - 1].
        """
        current_step_time: Optional[float] = None
        if info is not None and "step_time" in info:
            current_step_time = float(info["step_time"])

        if self.last_step_time is not None and current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.time_in_phase += dt
            self.last_step_time = current_step_time
        elif current_step_time is not None:
            self.last_step_time = current_step_time
        else:
            self.time_in_phase += self.default_delta_time

        # If minimum green time has not elapsed, maintain current action
        if self.time_in_phase < self.min_green:
            return self.current_action

        # Calculate pressure for all available phases
        pcu_weight = self._compute_pcu_weight(obs, info)
        incoming_queues = self._extract_lane_queues(obs, info)
        outflow_counts = self._extract_outflow_counts(info)

        pressures: List[float] = [
            self.compute_phase_pressure(m, incoming_queues, outflow_counts, pcu_weight)
            for m in range(self.action_dim)
        ]

        # Argmax with preference for current phase in case of ties
        max_pressure = max(pressures)
        best_phases = [i for i, p in enumerate(pressures) if abs(p - max_pressure) < 1e-5]

        if self.current_action in best_phases:
            selected_action = self.current_action
        else:
            selected_action = best_phases[0]

        # If switching action, reset timer for the new green phase
        if selected_action != self.current_action:
            self.current_action = selected_action
            self.time_in_phase = 0.0

        return self.current_action

    def save(self, filepath: str) -> None:
        """Serialize configuration to disk as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        payload = {
            "controller_type": "MaxPressureController",
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "min_green": self.min_green,
            "motorcycle_pcu": self.motorcycle_pcu,
            "car_pcu": self.car_pcu,
            "default_delta_time": self.default_delta_time,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load configuration from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.action_dim = payload.get("action_dim", self.action_dim)
        self.obs_dim = payload.get("obs_dim", self.obs_dim)
        self.min_green = payload.get("min_green", self.min_green)
        self.motorcycle_pcu = payload.get("motorcycle_pcu", self.motorcycle_pcu)
        self.car_pcu = payload.get("car_pcu", self.car_pcu)
        self.default_delta_time = payload.get("default_delta_time", self.default_delta_time)
        self.reset()
