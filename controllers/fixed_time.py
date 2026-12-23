"""Fixed-Time Traffic Signal Controller with Transparent Webster (1958) Calibration.

Implements Time-of-Day (TOD) cyclic fixed-time control switching sequentially
through 4 green phases for both 3x3 and 5x3 RTOR intersections.

All default presets are derived deterministically from F. V. Webster (1958):
    y_p = max_{m in p} (q_m / S_m),   Y = sum_p y_p
    C_0 = (1.5 * L + 5) / (1 - Y)    (capped at C_max = 150s when Y >= 0.90)
    G   = C_0 - 4 * t_yellow
    g_p = max(min_green=15s, (y_p / Y) * G)  (water-filled redistribution)

Empirical saturation flow rates S_m (PCU/h-green/lane) were measured directly in
SUMO SL2015 (70% motorcycle / 25% car / 5% bus, mean PCU = 0.525) via sustained
queue discharges (>= 4 queued vehicles/lane, skipping initial 4s startup lost time):
  - 3x3: straight = 1464.6 PCU/h-g/ln, left = 1057.7 PCU/h-g/ln
  - 5x3: straight = 1446.0 PCU/h-g/ln, left = 1444.8 PCU/h-g/ln

Yellow safety clearance (3s) is handled by SumoIntersectionEnv.
Minimum green hold (>= 15.0s) is strictly enforced before any phase switch.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from controllers.base_controller import BaseTrafficController

# Empirical SL2015 saturation flow rates measured from SUMO (PCU/h-green/lane)
EMPIRICAL_SATURATION_FLOW_PCU_H: dict[str, dict[str, float]] = {
    "3x3": {"straight": 1464.6, "left": 1057.7},
    "5x3": {"straight": 1446.0, "left": 1444.8},
}

DEFAULT_APPROACH_RATES_VEH_H: dict[str, dict[str, dict[str, float]]] = {
    "3x3": {
        "normal": {"N": 1500.0, "S": 1500.0, "E": 1500.0, "W": 1500.0},
        "peak": {"N": 2775.0, "S": 2775.0, "E": 2775.0, "W": 2775.0},
    },
    "5x3": {
        "normal": {"N": 2400.0, "S": 2400.0, "E": 1600.0, "W": 1600.0},
        "peak": {"N": 4440.0, "S": 4440.0, "E": 2960.0, "W": 2960.0},
    },
}

DEFAULT_TURN_SHARES: dict[str, dict[str, dict[str, float]]] = {
    "3x3": {
        "N": {"straight": 0.60, "left": 0.20},
        "S": {"straight": 0.60, "left": 0.20},
        "E": {"straight": 0.60, "left": 0.20},
        "W": {"straight": 0.60, "left": 0.20},
    },
    "5x3": {
        "N": {"straight": 0.70, "left": 0.15},
        "S": {"straight": 0.70, "left": 0.15},
        "E": {"straight": 0.15, "left": 0.65},
        "W": {"straight": 0.15, "left": 0.65},
    },
}

DEFAULT_MOVEMENT_LANES: dict[str, dict[str, dict[str, int]]] = {
    "3x3": {d: {"straight": 1, "left": 1} for d in ("N", "S", "E", "W")},
    "5x3": {
        "N": {"straight": 3, "left": 1},
        "S": {"straight": 3, "left": 1},
        "E": {"straight": 1, "left": 1},
        "W": {"straight": 1, "left": 1},
    },
}


def compute_webster_plan(
    topology: str,
    signal_mode: str,
    traffic_regime: str,
    *,
    approach_rates_veh_h: dict[str, float] | None = None,
    turn_shares: dict[str, dict[str, float]] | None = None,
    lane_counts: dict[str, dict[str, int]] | None = None,
    saturation_flows_pcu_h: dict[str, float] | None = None,
    mean_pcu: float = 0.525,
    lost_time_per_phase_s: float = 4.0,
    yellow_time_s: float = 3.0,
    min_green_s: float = 15.0,
    c_min_s: float = 68.0,
    c_max_s: float = 150.0,
) -> dict[str, Any]:
    """Compute transparent Webster (1958) signal timing plan and audit metadata."""
    topo = BaseTrafficController.normalize_topology(topology)
    mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    regime = traffic_regime.strip().lower()
    if regime not in ("normal", "peak"):
        raise ValueError(f"Invalid traffic_regime {traffic_regime!r}. Expected 'normal' or 'peak'.")

    rates = approach_rates_veh_h or DEFAULT_APPROACH_RATES_VEH_H[topo][regime]
    turns = turn_shares or DEFAULT_TURN_SHARES[topo]
    lanes = lane_counts or DEFAULT_MOVEMENT_LANES[topo]
    sat_flows = saturation_flows_pcu_h or EMPIRICAL_SATURATION_FLOW_PCU_H[topo]

    if mode == "symmetric":
        phase_movs: list[list[tuple[str, str]]] = [
            [("N", "straight"), ("S", "straight")],
            [("N", "left"), ("S", "left")],
            [("E", "straight"), ("W", "straight")],
            [("E", "left"), ("W", "left")],
        ]
    else:
        phase_movs = [
            [("N", "straight"), ("N", "left")],
            [("E", "straight"), ("E", "left")],
            [("S", "straight"), ("S", "left")],
            [("W", "straight"), ("W", "left")],
        ]

    q_by_phase: dict[int, list[float]] = {}
    s_by_phase: dict[int, list[float]] = {}
    y_phase: list[float] = []
    for p_idx, movs in enumerate(phase_movs):
        q_list: list[float] = []
        s_list: list[float] = []
        y_list: list[float] = []
        for approach, mtype in movs:
            q_lane = float(rates[approach]) * float(turns[approach][mtype]) * float(mean_pcu) / float(
                max(lanes[approach][mtype], 1)
            )
            s_lane = float(sat_flows[mtype])
            q_list.append(round(q_lane, 2))
            s_list.append(round(s_lane, 2))
            y_list.append(q_lane / max(s_lane, 1e-6))
        q_by_phase[p_idx] = q_list
        s_by_phase[p_idx] = s_list
        y_phase.append(max(y_list))

    y_total = sum(y_phase)
    total_lost_s = 4.0 * float(lost_time_per_phase_s)
    saturated = y_total >= 0.90
    c_raw = float(c_max_s) if saturated else (1.5 * total_lost_s + 5.0) / (1.0 - y_total)
    c_applied = float(min(c_max_s, max(c_min_s, c_raw)))
    avail_green = max(4.0 * float(min_green_s), c_applied - 4.0 * float(yellow_time_s))

    # Water-filling green allocation enforcing min_green_s
    alloc: list[float] = [0.0] * 4
    free = [0, 1, 2, 3]
    rem_green = avail_green
    while free:
        rem_y = sum(y_phase[i] for i in free)
        clamped = False
        for i in list(free):
            cand = (y_phase[i] / rem_y) * rem_green if rem_y > 1e-9 else rem_green / len(free)
            if cand < min_green_s:
                alloc[i] = float(min_green_s)
                rem_green -= float(min_green_s)
                free.remove(i)
                clamped = True
        if not clamped:
            for i in free:
                alloc[i] = (y_phase[i] / rem_y) * rem_green if rem_y > 1e-9 else rem_green / len(free)
            break

    # Round to integer seconds and absorb rounding residual into highest-y phase
    int_greens = [max(int(round(min_green_s)), int(round(g))) for g in alloc]
    target_sum = int(round(avail_green))
    residual = target_sum - sum(int_greens)
    if residual != 0:
        idx_max_y = int(np.argmax(y_phase))
        int_greens[idx_max_y] = max(int(round(min_green_s)), int_greens[idx_max_y] + residual)

    phase_durations = {p_idx: float(int_greens[p_idx]) for p_idx in range(4)}
    return {
        "topology": topo,
        "signal_mode": mode,
        "traffic_regime": regime,
        "mean_pcu": float(mean_pcu),
        "saturation_flows_pcu_h": dict(sat_flows),
        "q_pcu_h_per_lane": q_by_phase,
        "s_pcu_h_per_lane": s_by_phase,
        "y_phase": [round(y, 4) for y in y_phase],
        "Y_total": round(y_total, 4),
        "L_s": round(total_lost_s, 2),
        "C_opt_raw_s": round(c_raw, 2),
        "C_applied_s": round(float(sum(int_greens)) + 4.0 * float(yellow_time_s), 2),
        "available_green_s": round(float(sum(int_greens)), 2),
        "saturated": saturated,
        "phase_durations": phase_durations,
    }


def build_webster_preset_table() -> dict[str, dict[str, dict[str, dict[int, float]]]]:
    """Generate all 8 canonical TOD Webster presets for (topology x signal_mode x regime)."""
    table: dict[str, dict[str, dict[str, dict[int, float]]]] = {}
    for topo in ("3x3", "5x3"):
        table[topo] = {}
        for mode in ("split", "symmetric"):
            table[topo][mode] = {}
            for regime in ("normal", "peak"):
                plan = compute_webster_plan(topo, mode, regime)
                table[topo][mode][regime] = plan["phase_durations"]
    return table


class FixedTimeController(BaseTrafficController):
    """Cyclic Fixed-Time TOD Traffic Signal Controller calibrated by Webster (1958)."""

    SIGNAL_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "split": "split",
        "split_4phase": "split",
        "symmetric": "symmetric",
        "symmetric_4phase": "symmetric",
    }

    PRESET_PHASE_DURATIONS_BY_TOPO: ClassVar[dict[str, dict[str, dict[str, dict[int, float]]]]] = (
        build_webster_preset_table()
    )
    PRESET_PHASE_DURATIONS: ClassVar[dict[str, dict[str, dict[int, float]]]] = (
        PRESET_PHASE_DURATIONS_BY_TOPO["5x3"]
    )
    DEFAULT_PHASE_DURATIONS: ClassVar[dict[int, float]] = PRESET_PHASE_DURATIONS["split"]["normal"]

    MIN_GREEN_TIME: float = 15.0

    @classmethod
    def normalize_signal_mode(cls, signal_mode: str) -> str:
        """Normalize signal_mode alias to 'split' or 'symmetric'."""
        key = signal_mode.strip().lower()
        if key not in cls.SIGNAL_MODE_ALIASES:
            raise ValueError(
                f"Invalid signal_mode {signal_mode!r}. Expected one of {list(cls.SIGNAL_MODE_ALIASES)}"
            )
        return cls.SIGNAL_MODE_ALIASES[key]

    @classmethod
    def normalize_traffic_regime(cls, traffic_regime: str) -> str:
        """Normalize traffic_regime to 'normal' or 'peak'."""
        key = traffic_regime.strip().lower()
        if key not in ("normal", "peak"):
            raise ValueError(
                f"Invalid traffic_regime {traffic_regime!r}. Expected 'normal' or 'peak'"
            )
        return key

    @classmethod
    def get_preset_durations(
        cls,
        signal_mode: str = "split",
        traffic_regime: str = "normal",
        topology: str = "5x3",
    ) -> dict[int, float]:
        """Return a fresh copy of the Webster-calibrated green-duration preset."""
        norm_topo = cls.normalize_topology(topology)
        norm_mode = cls.normalize_signal_mode(signal_mode)
        norm_regime = cls.normalize_traffic_regime(traffic_regime)
        return dict(cls.PRESET_PHASE_DURATIONS_BY_TOPO[norm_topo][norm_mode][norm_regime])

    @staticmethod
    def _coerce_durations(
        durations: dict[int, float] | Sequence[float],
        min_green: float,
    ) -> dict[int, float]:
        """Convert dict or sequence of green durations into {phase_idx: float} enforcing min_green."""
        if isinstance(durations, dict):
            return {int(k): max(min_green, float(v)) for k, v in durations.items()}
        return {idx: max(min_green, float(val)) for idx, val in enumerate(durations)}

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        phase_durations: dict[int, float] | Sequence[float] | None = None,
        default_delta_time: float = 5.0,
        *,
        signal_mode: str = "split",
        traffic_regime: str = "normal",
        topology: str = "5x3",
        green_times: dict[int, float] | Sequence[float] | None = None,
        min_green: float | None = None,
    ) -> None:
        """Initialize Webster Fixed-Time Controller."""
        super().__init__(action_dim=action_dim, obs_dim=obs_dim, topology=topology)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)
        self.traffic_regime: str = self.normalize_traffic_regime(traffic_regime)

        resolved_min_green = self.MIN_GREEN_TIME if min_green is None else float(min_green)
        self.min_green: float = max(resolved_min_green, self.MIN_GREEN_TIME)

        custom_durations = phase_durations if phase_durations is not None else green_times
        if custom_durations is not None:
            self.phase_durations: dict[int, float] = self._coerce_durations(
                custom_durations, self.min_green
            )
            self.webster_plan: dict[str, Any] | None = None
        else:
            self.webster_plan = compute_webster_plan(
                self.topology,
                self.signal_mode,
                self.traffic_regime,
                min_green_s=self.min_green,
            )
            self.phase_durations = dict(self.webster_plan["phase_durations"])

        self.default_delta_time: float = float(default_delta_time)

        # Internal execution state
        self.current_phase: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset internal phase counter and timers."""
        self.current_phase = 0
        self.time_in_phase = 0.0
        self.last_step_time = 0.0

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action based on fixed Webster cycle progression (no TraCI queue peeking)."""
        del obs
        current_step_time: float | None = None
        if info is not None and info.get("step_time") is not None:
            current_step_time = float(info["step_time"])

        raw_yellow_time = info.get("step_yellow_time_s", 0.0) if info is not None else 0.0
        step_yellow_time = max(0.0, float(raw_yellow_time)) if raw_yellow_time is not None else 0.0

        if current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.time_in_phase += max(0.0, dt - step_yellow_time)
            self.last_step_time = current_step_time
        else:
            self.time_in_phase += max(0.0, self.default_delta_time - step_yellow_time)

        target_duration = max(
            self.min_green,
            self.phase_durations.get(self.current_phase, 30.0),
        )
        if self.time_in_phase >= self.min_green and self.time_in_phase >= target_duration:
            self.current_phase = (self.current_phase + 1) % self.action_dim
            self.time_in_phase = 0.0

        return self.current_phase

    def save(self, filepath: str) -> None:
        """Serialize controller configuration and Webster audit metadata to JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        payload = {
            "controller_type": "FixedTimeController",
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "topology": self.topology,
            "signal_mode": self.signal_mode,
            "traffic_regime": self.traffic_regime,
            "min_green": self.min_green,
            "phase_durations": {str(k): v for k, v in self.phase_durations.items()},
            "default_delta_time": self.default_delta_time,
            "webster_plan": self.webster_plan,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load controller configuration from JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Configuration file not found: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            payload = json.load(f)
        self.action_dim = int(payload.get("action_dim", self.action_dim))
        self.obs_dim = int(payload.get("obs_dim", self.obs_dim))
        self.topology = self.normalize_topology(payload.get("topology", self.topology))
        self.signal_mode = self.normalize_signal_mode(payload.get("signal_mode", self.signal_mode))
        self.traffic_regime = self.normalize_traffic_regime(
            payload.get("traffic_regime", self.traffic_regime)
        )
        loaded_min_green = float(payload.get("min_green", self.min_green))
        self.min_green = max(self.MIN_GREEN_TIME, loaded_min_green)
        raw_durations = payload.get(
            "phase_durations",
            self.get_preset_durations(self.signal_mode, self.traffic_regime, topology=self.topology),
        )
        self.phase_durations = {
            int(k): max(self.min_green, float(v)) for k, v in raw_durations.items()
        }
        self.default_delta_time = float(payload.get("default_delta_time", self.default_delta_time))
        self.webster_plan = payload.get("webster_plan")
        self.reset()
