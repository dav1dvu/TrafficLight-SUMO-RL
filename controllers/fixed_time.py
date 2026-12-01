"""Fixed-Time Traffic Signal Controller.

Implements baseline cyclic fixed-time control switching sequentially through
4 green phases with Webster-calibrated durations for the 5x3 dedicated-lane J0
intersection (60/40 N-S/E-W axis split, N/S 70/15/15 turns, E/W 15/20/65 turns,
RTOR 's' on right-turn links):
  - split / split_4phase:
      0=NORTH_ALL, 1=EAST_ALL, 2=SOUTH_ALL, 3=WEST_ALL
      normal: {0: 30.0, 1: 40.0, 2: 30.0, 3: 40.0}
      peak:   {0: 45.0, 1: 35.0, 2: 45.0, 3: 35.0}
  - symmetric / symmetric_4phase:
      0=NS_STRAIGHT, 1=NS_LEFT, 2=EW_STRAIGHT, 3=EW_LEFT
      normal: {0: 25.0, 1: 20.0, 2: 15.0, 3: 50.0}
      peak:   {0: 45.0, 1: 20.0, 2: 15.0, 3: 55.0}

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

    PRESET_PHASE_DURATIONS: ClassVar[dict[str, dict[str, dict[int, float]]]] = {
        "split": {
            "normal": {
                0: 30.0,  # NORTH_ALL (5 lanes: 3 straight @ 560 veh/h/ln, 1 left @ 360, 2-abreast MC)
                1: 40.0,  # EAST_ALL (3 lanes: 1 left @ 1,040 veh/h/ln — 65% E/W left)
                2: 30.0,  # SOUTH_ALL (5 lanes: 3 straight @ 560 veh/h/ln, 1 left @ 360, 2-abreast MC)
                3: 40.0,  # WEST_ALL (3 lanes: 1 left @ 1,040 veh/h/ln — 65% E/W left)
            },
            "peak": {
                0: 45.0,  # NORTH_ALL (peak 1,036 veh/h/ln straight, 666 left)
                1: 35.0,  # EAST_ALL (peak 1,924 veh/h/ln left — balanced cycle for 60/40 N-S/E-W)
                2: 45.0,  # SOUTH_ALL (peak 1,036 veh/h/ln straight, 666 left)
                3: 35.0,  # WEST_ALL (peak 1,924 veh/h/ln left — balanced cycle for 60/40 N-S/E-W)
            },
        },
        "symmetric": {
            "normal": {
                0: 25.0,  # NS_STRAIGHT (3 lanes/approach @ 560 veh/h/ln, 2-abreast MC)
                1: 20.0,  # NS_LEFT (1 lane/approach @ 360 veh/h/ln: N2J0_4 / S2J0_4)
                2: 15.0,  # EW_STRAIGHT (1 lane/approach @ 240 veh/h/ln)
                3: 50.0,  # EW_LEFT (1 lane/approach @ 1,040 veh/h/ln — 65% E/W left)
            },
            "peak": {
                0: 45.0,  # NS_STRAIGHT (peak 1,036 veh/h/ln, 2-abreast MC)
                1: 20.0,  # NS_LEFT (peak 666 veh/h/ln: N2J0_4 / S2J0_4)
                2: 15.0,  # EW_STRAIGHT (peak 444 veh/h/ln)
                3: 55.0,  # EW_LEFT (peak 1,924 veh/h/ln — 65% E/W left)
            },
        },
    }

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
    def get_preset_durations(cls, signal_mode: str = "split", traffic_regime: str = "normal") -> dict[int, float]:
        """Return a fresh copy of the green-duration preset for the given mode and regime."""
        norm_mode = cls.normalize_signal_mode(signal_mode)
        norm_regime = cls.normalize_traffic_regime(traffic_regime)
        return dict(cls.PRESET_PHASE_DURATIONS[norm_mode][norm_regime])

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
        obs_dim: int = 40,
        phase_durations: dict[int, float] | Sequence[float] | None = None,
        default_delta_time: float = 5.0,
        *,
        signal_mode: str = "split",
        traffic_regime: str = "normal",
        green_times: dict[int, float] | Sequence[float] | None = None,
        min_green: float | None = None,
    ) -> None:
        """Initialize Fixed-Time Controller.

        Args:
            action_dim: Number of discrete green phase actions.
            obs_dim: Dimension of observation vector (default 40 for 5x3 SumoIntersectionEnv).
            phase_durations: Mapping or sequence of green durations in seconds.
            default_delta_time: Fallback step duration if info['step_time'] is missing.
            signal_mode: 'split' / 'split_4phase' or 'symmetric' / 'symmetric_4phase'.
            traffic_regime: 'normal' or 'peak'.
            green_times: Backward-compatible alias for phase_durations.
            min_green: Minimum green hold in seconds (enforced >= 15.0s).
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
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
                self.signal_mode, self.traffic_regime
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
        """Select action based on fixed cycle progression.

        Args:
            obs: Continuous observation vector.
            info: Optional environment telemetry containing step_time.

        Returns:
            int: Active green phase index in [0, action_dim - 1].
        """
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
        self.signal_mode = self.normalize_signal_mode(payload.get("signal_mode", self.signal_mode))
        self.traffic_regime = self.normalize_traffic_regime(
            payload.get("traffic_regime", self.traffic_regime)
        )
        loaded_min_green = float(payload.get("min_green", self.min_green))
        self.min_green = max(self.MIN_GREEN_TIME, loaded_min_green)
        raw_durations = payload.get(
            "phase_durations",
            self.get_preset_durations(self.signal_mode, self.traffic_regime),
        )
        self.phase_durations = {
            int(k): max(self.min_green, float(v)) for k, v in raw_durations.items()
        }
        self.default_delta_time = float(payload.get("default_delta_time", self.default_delta_time))
        self.reset()
