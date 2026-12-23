"""Standard Max-Pressure Traffic Signal Controller (Varaiya 2013 / Pi-Star-Lab RESCO).

Pure 32D observation contract (`obs[0:12]` halting PCU/lane on full 400m incoming branch):
  - Isolated intersection with free-flow boundary exits (`border_sink_exit=True` -> out_pressure = 0.0).
  - Phase pressure: P_p = sum_{m in M_p} n_m * (obs[m] * 40.0) (excludes 4 unsignalized RTOR _0 lanes).
  - Mandatory operational constraint: min_green = 15.0s.
  - No artificial hysteresis, lane_norm_exp, max_red_time override, or dual-zone 85m/150m cutoff.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class MaxPressureController(BaseTrafficController):
    """Standard Varaiya (2013) Max-Pressure Traffic Signal Controller."""

    MIN_GREEN_TIME: float = 15.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        min_green: float = 15.0,
        hysteresis: float = 0.0,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        default_delta_time: float = 5.0,
        signal_mode: str = "split",
        border_sink_exit: bool = True,
        topology: str = "5x3",
    ) -> None:
        """Initialize standard Max-Pressure Controller."""
        super().__init__(action_dim=action_dim, obs_dim=obs_dim, topology=topology)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)
        self.min_green: float = max(float(min_green), self.MIN_GREEN_TIME)
        self.hysteresis: float = float(hysteresis)
        self.motorcycle_pcu: float = float(motorcycle_pcu)
        self.car_pcu: float = float(car_pcu)
        self.bus_pcu: float = float(bus_pcu)
        self.default_delta_time: float = float(default_delta_time)
        self.border_sink_exit: bool = bool(border_sink_exit)

        self._sync_topology()

        self.current_action: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0

    def _sync_topology(self) -> None:
        """Bind incoming/outgoing lane mappings for the active topology and signal mode."""
        topo_cfg = self.TOPOLOGY_CONFIGS[self.topology]
        self.movement_lane_groups: dict[str, tuple[str, ...]] = dict(
            topo_cfg["movement_lane_groups"]
        )
        phase_topo = topo_cfg["phase_topologies"][self.signal_mode]
        self.phase_incoming_lanes: dict[int, tuple[str, ...]] = phase_topo["incoming"]
        self.phase_outgoing_lanes: dict[int, tuple[str, ...]] = phase_topo["outgoing"]
        self.phase_lane_counts: tuple[int, int, int, int] = topo_cfg["phase_lane_counts"][
            self.signal_mode
        ]

    def reset(self) -> None:
        """Reset internal phase tracking and timers."""
        self.current_action = 0
        self.time_in_phase = 0.0
        self.last_step_time = 0.0

    def compute_phase_pressure(
        self,
        phase: int,
        incoming_queues: dict[str, float],
        outflow_counts: dict[str, float],
        pcu_weight: float,
    ) -> float:
        """Calculate standard Varaiya (2013) PCU pressure for a phase."""
        in_lanes = self.phase_incoming_lanes.get(phase, ())
        out_lanes = self.phase_outgoing_lanes.get(phase, ())
        in_pressure = sum(incoming_queues.get(lane, 0.0) * pcu_weight for lane in in_lanes)
        out_pressure = (
            0.0
            if self.border_sink_exit
            else sum(outflow_counts.get(lane, 0.0) * pcu_weight for lane in out_lanes)
        )
        return float(in_pressure - out_pressure)

    def _compute_pressures_32d(self, obs: np.ndarray) -> list[float]:
        """Compute total halting PCU pressure per phase strictly from 32D obs[0:12]."""
        return self.extract_phase_demands_32d(
            obs=obs,
            signal_mode=self.signal_mode,
            topology=self.topology,
            per_lane=False,
        )

    def _update_timers(
        self,
        current_step_time: float | None,
        step_yellow_time: float = 0.0,
    ) -> None:
        """Update elapsed green duration in the active phase."""
        if current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.last_step_time = current_step_time
        else:
            dt = self.default_delta_time

        green_dt = max(0.0, dt - max(0.0, step_yellow_time))
        self.time_in_phase += green_dt

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select phase maximizing total halting PCU pressure, respecting min_green."""
        current_step_time: float | None = None
        step_yellow_time = 0.0
        if info is not None:
            if info.get("step_time") is not None:
                current_step_time = float(info["step_time"])
            raw_yellow = info.get("step_yellow_time_s", 0.0)
            if raw_yellow is not None:
                step_yellow_time = max(0.0, float(raw_yellow))

        if len(obs) >= 28 and float(np.sum(obs[24:28])) > 0.5:
            obs_phase = self.infer_active_phase_from_obs(obs, self.action_dim, self.current_action)
            if obs_phase != self.current_action:
                self.current_action = obs_phase
                self.time_in_phase = self.infer_time_in_phase_from_obs(obs)

        self._update_timers(current_step_time, step_yellow_time=step_yellow_time)

        if len(obs) >= 32 and self.time_in_phase < self.min_green:
            obs_elapsed = self.infer_time_in_phase_from_obs(obs)
            effective_time = max(self.time_in_phase, obs_elapsed)
            if effective_time < self.min_green:
                return self.current_action
        elif self.time_in_phase < self.min_green:
            return self.current_action

        pressures = self._compute_pressures_32d(obs)
        max_pressure = max(pressures)
        current_pressure = pressures[self.current_action]

        if current_pressure >= max_pressure - self.hysteresis - 1e-6:
            selected_action = self.current_action
        else:
            best_phases = [i for i, p in enumerate(pressures) if abs(p - max_pressure) < 1e-6]
            selected_action = (
                self.current_action if self.current_action in best_phases else best_phases[0]
            )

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
            "topology": self.topology,
            "signal_mode": self.signal_mode,
            "min_green": self.min_green,
            "hysteresis": self.hysteresis,
            "motorcycle_pcu": self.motorcycle_pcu,
            "car_pcu": self.car_pcu,
            "bus_pcu": self.bus_pcu,
            "default_delta_time": self.default_delta_time,
            "border_sink_exit": self.border_sink_exit,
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
        self.motorcycle_pcu = float(payload.get("motorcycle_pcu", self.motorcycle_pcu))
        self.car_pcu = float(payload.get("car_pcu", self.car_pcu))
        self.bus_pcu = float(payload.get("bus_pcu", self.bus_pcu))
        self.default_delta_time = float(payload.get("default_delta_time", self.default_delta_time))
        self.border_sink_exit = bool(payload.get("border_sink_exit", self.border_sink_exit))
        self._sync_topology()
        self.reset()
