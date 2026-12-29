"""Fixed-Time Traffic Signal Controller.

Implements baseline cyclic fixed-time control switching sequentially through
4 green phases with Webster-calibrated durations for both 3x3 and 5x3 RTOR
intersections:
  - 3x3 (50/50 N-S/E-W axis split, 60/20/20 turns, RTOR 's'):
      * split:     normal={0:25,1:25,2:25,3:25}, peak={0:35,1:35,2:35,3:35}
      * symmetric: normal={0:35,1:15,2:35,3:15}, peak={0:45,1:20,2:45,3:20}
  - 5x3 (60/40 N-S/E-W axis split, N/S 60/20/20, E/W 20/20/60, RTOR 's'):
      * split:     normal={0:25,1:45,2:25,3:45}, peak={0:30,1:50,2:30,3:50}
      * symmetric: normal={0:25,1:25,2:15,3:45}, peak={0:30,1:30,2:20,3:60}

Yellow safety clearance (3s) is automatically handled by SumoIntersectionEnv.
Minimum green hold (>= 15.0s) is strictly enforced before any phase switch.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from controllers.base_controller import BaseTrafficController


class FixedTimeController(BaseTrafficController):
    """Cyclic Fixed-Time Traffic Signal Controller."""

    SIGNAL_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "split": "split",
        "split_4phase": "split",
        "symmetric": "symmetric",
        "symmetric_4phase": "symmetric",
    }

    PRESET_PHASE_DURATIONS_BY_TOPO: ClassVar[dict[str, dict[str, dict[str, dict[int, float]]]]] = {
        "3x3": {
            "split": {
                "normal": {0: 25.0, 1: 25.0, 2: 25.0, 3: 25.0},
                "peak": {0: 35.0, 1: 35.0, 2: 35.0, 3: 35.0},
            },
            "symmetric": {
                "normal": {0: 35.0, 1: 15.0, 2: 35.0, 3: 15.0},
                "peak": {0: 45.0, 1: 20.0, 2: 45.0, 3: 20.0},
            },
        },
        "5x3": {
            "split": {
                "normal": {
                    0: 25.0,  # NORTH_ALL (5 lanes: 3 straight @ 480 veh/h/ln, 1 left @ 480)
                    1: 45.0,  # EAST_ALL (3 lanes: 1 straight @ 320, 1 left @ 960 veh/h/ln)
                    2: 25.0,  # SOUTH_ALL (5 lanes: 3 straight @ 480 veh/h/ln, 1 left @ 480)
                    3: 45.0,  # WEST_ALL (3 lanes: 1 straight @ 320, 1 left @ 960 veh/h/ln)
                },
                "peak": {
                    0: 30.0,  # NORTH_ALL (critical lane 690 veh/h/ln @ 11,500)
                    1: 50.0,  # EAST_ALL  (critical lane 1,380 veh/h/ln @ 11,500)
                    2: 30.0,  # SOUTH_ALL (critical lane 690 veh/h/ln @ 11,500)
                    3: 50.0,  # WEST_ALL  (critical lane 1,380 veh/h/ln @ 11,500)
                },
            },
            "symmetric": {
                "normal": {
                    0: 25.0,  # NS_STRAIGHT (480 veh/h/ln, 3/14 share)
                    1: 25.0,  # NS_LEFT     (480 veh/h/ln, 3/14 share)
                    2: 15.0,  # EW_STRAIGHT (320 veh/h/ln, 2/14 share)
                    3: 45.0,  # EW_LEFT     (960 veh/h/ln, 6/14 share)
                },
                "peak": {
                    0: 30.0,  # NS_STRAIGHT (690 veh/h/ln, exact 3:3:2:6 on 140s green)
                    1: 30.0,  # NS_LEFT     (690 veh/h/ln)
                    2: 20.0,  # EW_STRAIGHT (460 veh/h/ln)
                    3: 60.0,  # EW_LEFT     (1,380 veh/h/ln)
                },
            },
        },
    }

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
        """Return a fresh copy of the green-duration preset for the given topology, mode, and regime."""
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
        obs_dim: int = 36,
        phase_durations: dict[int, float] | Sequence[float] | None = None,
        default_delta_time: float = 5.0,
        *,
        signal_mode: str = "split",
        traffic_regime: str = "normal",
        topology: str = "5x3",
        green_times: dict[int, float] | Sequence[float] | None = None,
        min_green: float | None = None,
    ) -> None:
        """Initialize Fixed-Time Controller.

        Args:
            action_dim: Number of discrete green phase actions.
            obs_dim: Dimension of observation vector (default 32 unified movement-level).
            phase_durations: Mapping or sequence of green durations in seconds.
            default_delta_time: Fallback step duration if info['step_time'] is missing.
            signal_mode: 'split' / 'split_4phase' or 'symmetric' / 'symmetric_4phase'.
            traffic_regime: 'normal' or 'peak'.
            topology: Intersection topology ('3x3' or '5x3').
            green_times: Backward-compatible alias for phase_durations.
            min_green: Minimum green hold in seconds (enforced >= 15.0s).
        """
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
        else:
            self.phase_durations = self.get_preset_durations(
                self.signal_mode, self.traffic_regime, topology=self.topology
            )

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
        """Select action based on fixed cycle progression."""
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
        """Serialize controller configuration to disk as JSON."""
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
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def load(self, filepath: str) -> None:
        """Load controller configuration from disk."""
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
        self.reset()
