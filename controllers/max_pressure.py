"""Max-Pressure Traffic Signal Controller for Mixed Traffic (3x3 & 5x3, 32D).

Implements PressLight + Advanced-MP adaptive queue-pressure control inspired by
Varaiya (2013), PressLight (Wei et al., 2019), and Advanced-MP (Zhang et al., ICML 2022):
  - Supports both `3x3` (12-lane) and `5x3` (16-lane) RTOR topologies.
  - Single-intersection border-sink outflow handling: free-flowing exit lanes do not
    subtract outflow pressure (outflow = 0 for border sinks).
  - Advanced-MP phase-asymmetric demand:
      * Currently GREEN phase uses `lane_effective_pcu` (halting + 0.75 * running).
      * RED phases use `lane_queues_pcu` (halting only, speed < 0.1 m/s).
  - Passenger Car Unit (PCU) weighting: Motorcycle=0.25, Car=1.0, Bus=2.0.
  - Dual signal modes ('split', 'symmetric') with all 4 RTOR (_0) lanes excluded.
  - Minimum green time constraint (min_green >= 15.0s) excluding yellow clearance.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class MaxPressureController(BaseTrafficController):
    """Adaptive Max-Pressure Traffic Signal Controller with PCU-weighted queues."""

    MIN_GREEN_TIME: float = 15.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        min_green: float = 15.0,
        hysteresis: float = 4.0,
        max_red_time: float = 120.0,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        default_delta_time: float = 5.0,
        signal_mode: str = "split",
        border_sink_exit: bool = True,
        waiting_time_weight: float = 0.0,
        topology: str = "5x3",
    ) -> None:
        """Initialize Max-Pressure Controller."""
        super().__init__(action_dim=action_dim, obs_dim=obs_dim, topology=topology)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)
        self.min_green: float = max(float(min_green), self.MIN_GREEN_TIME)
        self.hysteresis: float = float(hysteresis)
        self.max_red_time: float = float(max_red_time)
        self.motorcycle_pcu: float = float(motorcycle_pcu)
        self.car_pcu: float = float(car_pcu)
        self.bus_pcu: float = float(bus_pcu)
        self.default_delta_time: float = float(default_delta_time)
        self.border_sink_exit: bool = bool(border_sink_exit)
        self.waiting_time_weight: float = float(waiting_time_weight)

        self._sync_topology()

        # Runtime state
        self.current_action: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0
        self.time_since_served: list[float] = [0.0] * self.action_dim

    def _sync_topology(self) -> None:
        """Bind incoming and outgoing lane mappings for the active topology and signal_mode."""
        topo_cfg = self.TOPOLOGY_CONFIGS[self.topology]
        self.movement_lane_groups: dict[str, tuple[str, ...]] = dict(
            topo_cfg["movement_lane_groups"]
        )
        phase_topo = topo_cfg["phase_topologies"][self.signal_mode]
        self.phase_incoming_lanes: dict[int, tuple[str, ...]] = phase_topo["incoming"]
        self.phase_outgoing_lanes: dict[int, tuple[str, ...]] = phase_topo["outgoing"]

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
        return self._compute_pcu_from_obs_or_info(
            obs, info, self.motorcycle_pcu, self.car_pcu, self.bus_pcu
        )

    def _extract_lane_queues(
        self, obs: np.ndarray, info: dict[str, Any] | None
    ) -> dict[str, float]:
        """Extract incoming lane demand in vehicle units from info or 32D movement obs."""
        if info is not None and info.get("lane_queues"):
            queues = {k: float(v) for k, v in info["lane_queues"].items()}
            if len(obs) >= 24:
                for mov_idx, mov in enumerate(self.ORDERED_MOVEMENTS):
                    approaching_est = float(obs[12 + mov_idx]) * 45.0
                    for lane in self.movement_lane_groups[mov]:
                        if approaching_est > queues.get(lane, 0.0):
                            queues[lane] = approaching_est
            return queues

        queues: dict[str, float] = {}
        for mov_idx, mov in enumerate(self.ORDERED_MOVEMENTS):
            halting = float(obs[mov_idx]) * 60.0 if mov_idx < len(obs) else 0.0
            approaching_est = float(obs[12 + mov_idx]) * 45.0 if (12 + mov_idx) < len(obs) else 0.0
            est = max(halting, approaching_est)
            for lane in self.movement_lane_groups[mov]:
                queues[lane] = est
        return queues

    def _extract_outflow_counts(
        self, info: dict[str, Any] | None
    ) -> dict[str, float]:
        """Extract outflow lane vehicle counts."""
        if info is not None and info.get("outflow_lane_counts"):
            return {k: float(v) for k, v in info["outflow_lane_counts"].items()}
        return {}

    def compute_phase_pressure(
        self,
        phase: int,
        incoming_queues: dict[str, float],
        outflow_counts: dict[str, float],
        pcu_weight: float,
    ) -> float:
        """Calculate total PCU-weighted pressure for a phase (1-to-1 outgoing weight=1.0)."""
        in_lanes = self.phase_incoming_lanes.get(phase, ())
        out_lanes = self.phase_outgoing_lanes.get(phase, ())

        in_pressure = sum(incoming_queues.get(lane, 0.0) * pcu_weight for lane in in_lanes)
        out_pressure = sum(outflow_counts.get(lane, 0.0) * pcu_weight for lane in out_lanes)

        return float(in_pressure - out_pressure)

    def _update_timers(
        self,
        current_step_time: float | None,
        step_yellow_time: float = 0.0,
    ) -> None:
        """Update effective green phase duration and per-phase red-time starvation counters."""
        if current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.last_step_time = current_step_time
        else:
            dt = self.default_delta_time

        green_dt = max(0.0, dt - max(0.0, step_yellow_time))
        self.time_in_phase += green_dt

        for p in range(self.action_dim):
            if p == self.current_action:
                self.time_since_served[p] = 0.0
            else:
                self.time_since_served[p] += dt

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action maximizing Advanced-MP PCU pressure, enforcing min_green and max_red_time."""
        current_step_time: float | None = None
        step_yellow_time = 0.0
        if info is not None:
            if info.get("step_time") is not None:
                current_step_time = float(info["step_time"])
            raw_yellow = info.get("step_yellow_time_s", 0.0)
            if raw_yellow is not None:
                step_yellow_time = max(0.0, float(raw_yellow))

        self._update_timers(current_step_time, step_yellow_time=step_yellow_time)

        if self.time_in_phase < self.min_green:
            return self.current_action

        has_eff_pcu = bool(info is not None and info.get("lane_effective_pcu"))
        has_exact_in_pcu = bool(info is not None and info.get("lane_queues_pcu"))
        has_exact_out_pcu = bool(info is not None and info.get("outflow_lane_pcu"))

        if has_exact_in_pcu:
            red_demand = {k: float(v) for k, v in info["lane_queues_pcu"].items()}
            green_demand = (
                {k: float(v) for k, v in info["lane_effective_pcu"].items()}
                if has_eff_pcu
                else red_demand
            )
            pcu_scale = 1.0
        elif has_eff_pcu:
            green_demand = {k: float(v) for k, v in info["lane_effective_pcu"].items()}
            red_demand = green_demand
            pcu_scale = 1.0
        else:
            pcu_scale = self._compute_pcu_weight(obs, info)
            fallback_demand = self._extract_lane_queues(obs, info)
            green_demand = fallback_demand
            red_demand = fallback_demand

        if self.border_sink_exit:
            outflow_pcu: dict[str, float] = {}
        elif has_exact_out_pcu:
            outflow_pcu = {k: float(v) for k, v in info["outflow_lane_pcu"].items()}
        else:
            outflow_pcu = self._extract_outflow_counts(info)

        phase_in_demands = [
            sum(
                (green_demand if p == self.current_action else red_demand).get(lane, 0.0) * pcu_scale
                for lane in self.phase_incoming_lanes.get(p, ())
            )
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
                self.compute_phase_pressure(
                    m,
                    green_demand if m == self.current_action else red_demand,
                    outflow_pcu,
                    pcu_scale,
                )
                for m in range(self.action_dim)
            ]
            if self.waiting_time_weight > 0.0 and info is not None and info.get("lane_waiting_times"):
                lane_waits = info["lane_waiting_times"]
                for m in range(self.action_dim):
                    in_lanes = self.phase_incoming_lanes.get(m, ())
                    pressures[m] += self.waiting_time_weight * sum(
                        float(lane_waits.get(lane, 0.0)) for lane in in_lanes
                    )

            max_pressure = max(pressures)
            current_pressure = pressures[self.current_action]

            if max_pressure <= current_pressure + self.hysteresis:
                selected_action = self.current_action
            else:
                best_phases = [i for i, p in enumerate(pressures) if abs(p - max_pressure) < 1e-5]
                selected_action = self.current_action if self.current_action in best_phases else best_phases[0]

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
            "topology": self.topology,
            "signal_mode": self.signal_mode,
            "min_green": self.min_green,
            "hysteresis": self.hysteresis,
            "max_red_time": self.max_red_time,
            "motorcycle_pcu": self.motorcycle_pcu,
            "car_pcu": self.car_pcu,
            "bus_pcu": self.bus_pcu,
            "default_delta_time": self.default_delta_time,
            "border_sink_exit": self.border_sink_exit,
            "waiting_time_weight": self.waiting_time_weight,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load configuration from disk."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.action_dim = int(payload.get("action_dim", self.action_dim))
        self.obs_dim = int(payload.get("obs_dim", self.obs_dim))
        self.topology = self.normalize_topology(payload.get("topology", self.topology))
        self.signal_mode = self.normalize_signal_mode(payload.get("signal_mode", self.signal_mode))
        self.min_green = max(float(payload.get("min_green", self.min_green)), self.MIN_GREEN_TIME)
        self.hysteresis = float(payload.get("hysteresis", self.hysteresis))
        self.max_red_time = float(payload.get("max_red_time", self.max_red_time))
        self.motorcycle_pcu = float(payload.get("motorcycle_pcu", self.motorcycle_pcu))
        self.car_pcu = float(payload.get("car_pcu", self.car_pcu))
        self.bus_pcu = float(payload.get("bus_pcu", self.bus_pcu))
        self.default_delta_time = float(payload.get("default_delta_time", self.default_delta_time))
        self.border_sink_exit = bool(payload.get("border_sink_exit", self.border_sink_exit))
        self.waiting_time_weight = float(payload.get("waiting_time_weight", self.waiting_time_weight))
        self._sync_topology()
        self.reset()
