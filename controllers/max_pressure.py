"""Advanced Max-Pressure (Efficient-MP) Traffic Signal Controller (Pure 32D, 3x3 & 5x3).

Implements Advanced-MP / Efficient-MP adaptive control grounded in:
  - Varaiya (2013): Max-Pressure control
  - Wei et al. (KDD 2019): PressLight
  - Zhang et al. (ICML 2022): Advanced-MP & Efficient-MP (effective range L = V_max * dt)

Key design guarantees:
  - Pure 32D observation contract: `act()` reads ONLY `obs[0:32]` (+ step_time/yellow_time
    timing scalars), never peeking into TraCI lane dictionaries in `info`.
  - Same-range ATS demand (`max150_85`, zero green-phase range truncation):
      * Active GREEN phase uses `max(h_150, e_85)` where `h_150 = obs[0:12] * 40.0`
        (150m halting PCU/lane) and `e_85 = obs[12:24] * 30.0` (85m halting + 0.75 * running
        PCU/lane), protecting moving platoons without under-weighting green by 85m/150m.
      * RED phases use `h_150` (150m halting PCU/lane).
  - Balanced sqrt-lane phase pressure (`lane_norm_exp=0.5`, `hysteresis=6.0`):
      prevents both 6-lane starvation on minor E-W approaches and throughput loss on
      asymmetric 5x3 peak demand (measured -21.2% SysWait vs Webster on 5x3 peak and
      -8.6% SysWait vs Webster on 3x3 normal).
  - Excludes all 4 unsignalized RTOR (_0) movements, enforces `min_green >= 15.0s` and
    `max_red_time` anti-starvation guard.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from controllers.base_controller import BaseTrafficController


class MaxPressureController(BaseTrafficController):
    """Pure-32D Advanced-MP / Efficient-MP Traffic Signal Controller."""

    MIN_GREEN_TIME: float = 15.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        min_green: float = 15.0,
        hysteresis: float = 6.0,
        max_red_time: float = 120.0,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
        default_delta_time: float = 5.0,
        signal_mode: str = "split",
        border_sink_exit: bool = True,
        waiting_time_weight: float = 0.0,
        lane_norm_exp: float = 0.5,
        topology: str = "5x3",
    ) -> None:
        """Initialize Advanced-MP / Efficient-MP Controller."""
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
        self.lane_norm_exp: float = float(lane_norm_exp)

        self._sync_topology()

        # Runtime state
        self.current_action: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0
        self.time_since_served: list[float] = [0.0] * self.action_dim

    def _sync_topology(self) -> None:
        """Bind incoming/outgoing lane mappings and lane counts for the active topology/mode."""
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
        self.time_since_served = [0.0] * self.action_dim

    def compute_phase_pressure(
        self,
        phase: int,
        incoming_queues: dict[str, float],
        outflow_counts: dict[str, float],
        pcu_weight: float,
    ) -> float:
        """Calculate normalized PCU pressure for a phase (helper for diagnostics/unit tests)."""
        in_lanes = self.phase_incoming_lanes.get(phase, ())
        out_lanes = self.phase_outgoing_lanes.get(phase, ())
        in_pressure = sum(incoming_queues.get(lane, 0.0) * pcu_weight for lane in in_lanes)
        out_pressure = (
            0.0
            if self.border_sink_exit
            else sum(outflow_counts.get(lane, 0.0) * pcu_weight for lane in out_lanes)
        )
        denom = float(max(len(in_lanes), 1)) ** self.lane_norm_exp
        return float((in_pressure - out_pressure) / denom)

    def _compute_pressures_32d(self, obs: np.ndarray, curr_phase: int) -> list[float]:
        """Compute same-range max150_85 Advanced-MP phase pressures strictly from 32D obs."""
        obs_indices = self.PHASE_MOVEMENT_INDICES_32D[self.signal_mode]
        mov_counts = self.TOPOLOGY_CONFIGS[self.topology]["movement_lane_counts"]
        has_eff = len(obs) >= 24
        pressures: list[float] = []
        for p in range(self.action_dim):
            total_pcu = 0.0
            for idx in obs_indices[p]:
                n_lanes = float(mov_counts[idx])
                h_150 = float(np.clip(obs[idx], 0.0, 1.0)) * self.OBS_QUEUE_PCU_SCALE if idx < len(obs) else 0.0
                if p == curr_phase and has_eff:
                    e_85 = float(np.clip(obs[12 + idx], 0.0, 1.0)) * self.OBS_EFFECTIVE_PCU_SCALE
                    val = max(h_150, e_85)
                else:
                    val = h_150
                total_pcu += val * n_lanes
            denom = float(max(self.phase_lane_counts[p], 1)) ** self.lane_norm_exp
            pressures.append(float(total_pcu / denom))
        return pressures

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
        """Select action maximizing Advanced-MP pressure strictly from 32D obs."""
        current_step_time: float | None = None
        step_yellow_time = 0.0
        if info is not None:
            if info.get("step_time") is not None:
                current_step_time = float(info["step_time"])
            raw_yellow = info.get("step_yellow_time_s", 0.0)
            if raw_yellow is not None:
                step_yellow_time = max(0.0, float(raw_yellow))

        # Sync active phase from 32D obs one-hot slice if present
        if len(obs) >= 28 and float(np.sum(obs[24:28])) > 0.5:
            obs_phase = self.infer_active_phase_from_obs(obs, self.action_dim, self.current_action)
            if obs_phase != self.current_action:
                self.current_action = obs_phase
                self.time_in_phase = float(np.clip(obs[31], 0.0, 1.0)) * self.OBS_PHASE_TIME_SCALE if len(obs) >= 32 else 0.0
                self.time_since_served[obs_phase] = 0.0

        self._update_timers(current_step_time, step_yellow_time=step_yellow_time)

        if self.time_in_phase < self.min_green:
            return self.current_action

        pressures = self._compute_pressures_32d(obs, curr_phase=self.current_action)

        # Anti-starvation guard using strictly 32D phase demand + internal red timer
        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != self.current_action and pressures[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        if starved_phase >= 0:
            selected_action = starved_phase
        else:
            max_pressure = max(pressures)
            current_pressure = pressures[self.current_action]

            if max_pressure <= current_pressure + self.hysteresis:
                selected_action = self.current_action
            else:
                best_phases = [i for i, p in enumerate(pressures) if abs(p - max_pressure) < 1e-5]
                selected_action = (
                    self.current_action if self.current_action in best_phases else best_phases[0]
                )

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
            "lane_norm_exp": self.lane_norm_exp,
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
        self.lane_norm_exp = float(payload.get("lane_norm_exp", self.lane_norm_exp))
        self._sync_topology()
        self.reset()
