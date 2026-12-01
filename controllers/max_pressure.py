"""Max-Pressure Traffic Signal Controller for Mixed Traffic.

Implements adaptive queue-pressure based control inspired by Varaiya (2013)
and RESCO benchmark (Pi-Star-Lab/RESCO: resco_benchmark/agents/max_pressure.py).
Incorporates Passenger Car Unit (PCU) weighting for 3-class mixed traffic:
  - Motorcycle = 0.25 PCU
  - Passenger Car = 1.0 PCU
  - Bus = 2.0 PCU
Enforces a minimum green time constraint (min_green = 15s) to prevent signal oscillation.
"""

from __future__ import annotations

import json
import os
from typing import Any, ClassVar

import numpy as np

from controllers.base_controller import BaseTrafficController


class MaxPressureController(BaseTrafficController):
    """Adaptive Max-Pressure Traffic Signal Controller with PCU-weighted queues."""

    # Incoming & Outgoing lane topology for each green phase in asymmetric 5x5 (NS) and 2x2 (EW)
    # Exclude RTOR right-turn lanes (N2J0_0, S2J0_0) from Phase 0 so free-flowing RTOR does not inflate NS pressure
    PHASE_INCOMING_LANES: ClassVar[dict[int, list[str]]] = {
        0: ["N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"],  # NS_STRAIGHT (6 controlled lanes)
        1: ["N2J0_4", "S2J0_4"],                                          # NS_LEFT (2 lanes)
        2: ["E2J0_0", "E2J0_1"],                                          # EAST_ALL (2 lanes)
        3: ["W2J0_0", "W2J0_1"],                                          # WEST_ALL (2 lanes)
    }

    PHASE_OUTGOING_LANES: ClassVar[dict[int, list[str]]] = {
        0: ["J02S_1", "J02S_2", "J02S_3", "J02N_1", "J02N_2", "J02N_3"],
        1: ["J02E_1", "J02W_1"],
        2: ["J02N_0", "J02W_0", "J02W_1", "J02S_4"],
        3: ["J02S_0", "J02E_0", "J02E_1", "J02N_4"],
    }

    # Branching weights for outgoing lanes: 2 incoming E/W lanes split 70% straight, 15% right, 15% left
    # across 4 outgoing lanes (2 * turn_ratio keeps incoming vs outgoing pressure on the same 2-lane scale).
    PHASE_OUTGOING_WEIGHTS: ClassVar[dict[int, dict[str, float]]] = {
        0: {"J02S_1": 1.0, "J02S_2": 1.0, "J02S_3": 1.0, "J02N_1": 1.0, "J02N_2": 1.0, "J02N_3": 1.0},
        1: {"J02E_1": 1.0, "J02W_1": 1.0},
        2: {"J02N_0": 0.30, "J02W_0": 0.70, "J02W_1": 0.70, "J02S_4": 0.30},
        3: {"J02S_0": 0.30, "J02E_0": 0.70, "J02E_1": 0.70, "J02N_4": 0.30},
    }

    # Ordering of 14 incoming lanes in observation vector (indices 0..13)
    ORDERED_INCOMING_LANES: ClassVar[list[str]] = [
        "N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3", "N2J0_4",
        "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3", "S2J0_4",
        "E2J0_0", "E2J0_1",
        "W2J0_0", "W2J0_1",
    ]

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 36,
        min_green: float = 15.0,
        hysteresis: float = 4.0,
        max_red_time: float = 120.0,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        default_delta_time: float = 5.0,
    ) -> None:
        """Initialize Max-Pressure Controller.

        Args:
            action_dim: Number of discrete phase actions (default 4).
            obs_dim: Dimension of continuous observation vector (default 36).
            min_green: Minimum duration (seconds) before switching phases (default 15.0).
            hysteresis: Minimum total PCU pressure advantage required to switch phases.
            max_red_time: Maximum red duration (seconds) before forcing a starved phase.
            motorcycle_pcu: PCU factor for motorcycles.
            car_pcu: PCU factor for passenger cars.
            bus_pcu: PCU factor for buses.
            default_delta_time: Fallback time step duration if info['step_time'] is missing.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.min_green = float(min_green)
        self.hysteresis = float(hysteresis)
        self.max_red_time = float(max_red_time)
        self.motorcycle_pcu = float(motorcycle_pcu)
        self.car_pcu = float(car_pcu)
        self.bus_pcu = float(bus_pcu)
        self.default_delta_time = float(default_delta_time)

        # Runtime state
        self.current_action: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0
        self.time_since_served: list[float] = [0.0] * self.action_dim

    def reset(self) -> None:
        """Reset internal phase tracking and timers."""
        self.current_action = 0
        self.time_in_phase = 0.0
        self.last_step_time = 0.0
        self.time_since_served = [0.0] * self.action_dim

    def _compute_pcu_weight(
        self, obs: np.ndarray, info: dict[str, Any] | None
    ) -> float:
        """Compute average PCU factor based on 3-class fleet composition."""
        if info is not None:
            active_moto = info.get("active_motorcycles", 0)
            active_cars = info.get("active_cars", 0)
            active_buses = info.get("active_buses", 0)
            total = active_moto + active_cars + active_buses
            if total > 0:
                p_moto = float(active_moto) / float(total)
                p_car = float(active_cars) / float(total)
                p_bus = float(active_buses) / float(total)
                return p_moto * self.motorcycle_pcu + p_car * self.car_pcu + p_bus * self.bus_pcu

            # Alternatively use aggregate PCU queue ratio if available
            q_tot = info.get("total_queue", 0)
            q_pcu = info.get("total_queue_pcu", 0.0)
            if q_tot > 0 and q_pcu > 0:
                return float(q_pcu) / float(q_tot)

        # Fallback to 3-class observation fleet ratios (obs[32:35])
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

        # Default nominal 80/15/5 mixed traffic ratio (0.45 PCU/veh)
        return 0.80 * self.motorcycle_pcu + 0.15 * self.car_pcu + 0.05 * self.bus_pcu

    def _extract_lane_queues(
        self, obs: np.ndarray, info: dict[str, Any] | None
    ) -> dict[str, float]:
        """Extract incoming lane demand in vehicle units (halting + approaching/moving)."""
        if info is not None and "lane_queues" in info and info["lane_queues"]:
            queues = {k: float(v) for k, v in info["lane_queues"].items()}
            if len(obs) >= 28:
                for idx, lane in enumerate(self.ORDERED_INCOMING_LANES):
                    approaching_est = float(obs[14 + idx]) * 45.0
                    if approaching_est > queues.get(lane, 0.0):
                        queues[lane] = approaching_est
            return queues

        # Reconstruct demand from observation vector: halting (0..13) + occupancy (14..27)
        queues = {}
        for idx, lane in enumerate(self.ORDERED_INCOMING_LANES):
            halting = float(obs[idx]) * 60.0 if idx < len(obs) else 0.0
            approaching_est = float(obs[14 + idx]) * 45.0 if (14 + idx) < len(obs) else 0.0
            queues[lane] = max(halting, approaching_est)
        return queues

    def _extract_outflow_counts(
        self, info: dict[str, Any] | None
    ) -> dict[str, float]:
        """Extract outflow lane vehicle counts."""
        if info is not None and "outflow_lane_counts" in info and info["outflow_lane_counts"]:
            return {k: float(v) for k, v in info["outflow_lane_counts"].items()}
        return {}

    def compute_phase_pressure(
        self,
        phase: int,
        incoming_queues: dict[str, float],
        outflow_counts: dict[str, float],
        pcu_weight: float,
    ) -> float:
        """Calculate total PCU-weighted pressure for a specific movement:

        Pressure(m) = sum_{l in In(m)} w(l) * q(l)
                    - sum_{l' in Out(m)} r(m, l') * w(l') * q(l')
        """
        in_lanes = self.PHASE_INCOMING_LANES.get(phase, [])
        out_lanes = self.PHASE_OUTGOING_LANES.get(phase, [])
        out_weights = self.PHASE_OUTGOING_WEIGHTS.get(phase, {})

        in_pressure = sum(incoming_queues.get(lane, 0.0) * pcu_weight for lane in in_lanes)
        out_pressure = sum(
            outflow_counts.get(l_prime, 0.0) * pcu_weight * out_weights.get(l_prime, 1.0)
            for l_prime in out_lanes
        )

        return float(in_pressure - out_pressure)

    def _update_timers(self, current_step_time: float | None) -> None:
        """Update phase duration and per-phase red-time starvation counters."""
        if current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.time_in_phase += dt
            self.last_step_time = current_step_time
        else:
            dt = self.default_delta_time
            self.time_in_phase += dt

        for p in range(self.action_dim):
            if p == self.current_action:
                self.time_since_served[p] = 0.0
            else:
                self.time_since_served[p] += dt

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action maximizing total PCU pressure, enforcing min_green and max_red_time."""
        current_step_time: float | None = None
        if info is not None and "step_time" in info:
            current_step_time = float(info["step_time"])

        self._update_timers(current_step_time)

        # If minimum green time has not elapsed, maintain current action
        if self.time_in_phase < self.min_green:
            return self.current_action

        # Prefer lane_effective_pcu (halted + moving) -> lane_queues_pcu -> obs fallback
        has_eff_pcu = bool(info is not None and info.get("lane_effective_pcu"))
        has_exact_in_pcu = bool(info is not None and info.get("lane_queues_pcu"))
        has_exact_out_pcu = bool(info is not None and info.get("outflow_lane_pcu"))

        if has_eff_pcu:
            incoming_demand = {k: float(v) for k, v in info["lane_effective_pcu"].items()}
            outflow_pcu = (
                {k: float(v) for k, v in info["outflow_lane_pcu"].items()}
                if has_exact_out_pcu
                else {}
            )
            pcu_scale = 1.0
        elif has_exact_in_pcu and (has_exact_out_pcu or not (info and info.get("outflow_lane_counts"))):
            incoming_demand = {k: float(v) for k, v in info["lane_queues_pcu"].items()}
            outflow_pcu = (
                {k: float(v) for k, v in info["outflow_lane_pcu"].items()}
                if has_exact_out_pcu
                else {}
            )
            pcu_scale = 1.0
        else:
            pcu_scale = self._compute_pcu_weight(obs, info)
            incoming_demand = self._extract_lane_queues(obs, info)
            outflow_pcu = self._extract_outflow_counts(info)

        # Anti-starvation guard: serve any waiting phase exceeding max_red_time
        phase_in_demands = [
            sum(incoming_demand.get(lane, 0.0) * pcu_scale for lane in self.PHASE_INCOMING_LANES.get(p, []))
            for p in range(self.action_dim)
        ]
        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != self.current_action and phase_in_demands[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        if starved_phase >= 0:
            selected_action = starved_phase
        else:
            pressures = [
                self.compute_phase_pressure(m, incoming_demand, outflow_pcu, pcu_scale)
                for m in range(self.action_dim)
            ]
            max_pressure = max(pressures)
            current_pressure = pressures[self.current_action]

            if max_pressure <= current_pressure + self.hysteresis:
                selected_action = self.current_action
            else:
                best_phases = [i for i, p in enumerate(pressures) if abs(p - max_pressure) < 1e-5]
                selected_action = self.current_action if self.current_action in best_phases else best_phases[0]

        # If switching action, reset timer for the new green phase
        if selected_action != self.current_action:
            self.current_action = selected_action
            self.time_in_phase = 0.0
            self.time_since_served[selected_action] = 0.0

        return self.current_action

    def save(self, filepath: str) -> None:
        """Serialize configuration to disk as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        payload = {
            "controller_type": "MaxPressureController",
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "min_green": self.min_green,
            "hysteresis": self.hysteresis,
            "max_red_time": self.max_red_time,
            "motorcycle_pcu": self.motorcycle_pcu,
            "car_pcu": self.car_pcu,
            "bus_pcu": self.bus_pcu,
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
        self.hysteresis = payload.get("hysteresis", self.hysteresis)
        self.max_red_time = payload.get("max_red_time", self.max_red_time)
        self.motorcycle_pcu = payload.get("motorcycle_pcu", self.motorcycle_pcu)
        self.car_pcu = payload.get("car_pcu", self.car_pcu)
        self.bus_pcu = payload.get("bus_pcu", self.bus_pcu)
        self.default_delta_time = payload.get("default_delta_time", self.default_delta_time)
        self.reset()
