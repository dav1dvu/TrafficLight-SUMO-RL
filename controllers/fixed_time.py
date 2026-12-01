"""Fixed-Time Traffic Signal Controller.

Implements deterministic cyclic fixed-time control for the 5x3 dedicated-lane
intersection (`obs_dim=40`, `min_green=15s`, `yellow=3s`) across both signal modes
and both traffic regimes (`normal`: 8,000 veh/h, `peak`: 14,800 veh/h):
  - split / split_4phase:
      0: NORTH_ALL, 1: WEST_ALL, 2: SOUTH_ALL, 3: EAST_ALL
  - symmetric / symmetric_4phase:
      0: NS_STRAIGHT, 1: NS_LEFT, 2: EW_STRAIGHT, 3: EW_LEFT

Splits account for the 65% left-turn ratio on E/W approaches (`E2J0_2`, `W2J0_2`)
without starving the major N/S axis (60% of total flow, 70% straight).
Yellow safety clearance (3s) is automatically handled by SumoIntersectionEnv.
Minimum green hold (>= 15.0s) is strictly enforced before any phase switch.
"""

from __future__ import annotations

import json
import os
from typing import Any, ClassVar

import numpy as np

from controllers.base_controller import BaseTrafficController

_SIGNAL_MODE_ALIASES: dict[str, str] = {
    "split": "split",
    "split_4phase": "split",
    "symmetric": "symmetric",
    "symmetric_4phase": "symmetric",
}

_VALID_REGIMES: frozenset[str] = frozenset({"normal", "peak"})


def _normalize_signal_mode(signal_mode: str) -> str:
    """Normalize signal_mode or SUMO programID to 'split' or 'symmetric'."""
    key = signal_mode.strip().lower()
    if key not in _SIGNAL_MODE_ALIASES:
        raise ValueError(
            f"Unsupported signal_mode {signal_mode!r}. Expected one of {sorted(_SIGNAL_MODE_ALIASES)}."
        )
    return _SIGNAL_MODE_ALIASES[key]


def _normalize_regime(traffic_regime: str) -> str:
    """Normalize traffic_regime to 'normal' or 'peak'."""
    key = traffic_regime.strip().lower()
    if key not in _VALID_REGIMES:
        raise ValueError(
            f"Unsupported traffic_regime {traffic_regime!r}. Expected one of {sorted(_VALID_REGIMES)}."
        )
    return key


class FixedTimeController(BaseTrafficController):
    """Cyclic Fixed-Time Traffic Signal Controller."""

    PHASE_DURATION_PRESETS: ClassVar[dict[str, dict[str, dict[int, float]]]] = {
        "split": {
            "normal": {
                0: 25.0,  # NORTH_ALL
                1: 30.0,  # WEST_ALL (65% left-turn on single lane W2J0_2)
                2: 25.0,  # SOUTH_ALL
                3: 30.0,  # EAST_ALL (65% left-turn on single lane E2J0_2)
            },
            "peak": {
                0: 30.0,  # NORTH_ALL
                1: 35.0,  # WEST_ALL
                2: 30.0,  # SOUTH_ALL
                3: 35.0,  # EAST_ALL
            },
        },
        "symmetric": {
            "normal": {
                0: 25.0,  # NS_STRAIGHT (3 lanes per approach, 70% straight)
                1: 15.0,  # NS_LEFT (15% left-turn)
                2: 15.0,  # EW_STRAIGHT (15% straight)
                3: 35.0,  # EW_LEFT (65% left-turn on single lane per approach)
            },
            "peak": {
                0: 30.0,  # NS_STRAIGHT
                1: 20.0,  # NS_LEFT
                2: 15.0,  # EW_STRAIGHT
                3: 40.0,  # EW_LEFT
            },
        },
    }

    DEFAULT_PHASE_DURATIONS: ClassVar[dict[int, float]] = PHASE_DURATION_PRESETS["split"]["normal"]

    MIN_GREEN_TIME: float = 15.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 40,
        phase_durations: dict[int, float] | None = None,
        default_delta_time: float = 5.0,
        signal_mode: str = "split",
        traffic_regime: str = "normal",
    ) -> None:
        """Initialize Fixed-Time Controller.

        Args:
            action_dim: Number of discrete green phase actions.
            obs_dim: Dimension of observation vector (default 40 for 5x3 network).
            phase_durations: Optional explicit mapping from phase index to green duration (s).
            default_delta_time: Fallback step duration if info['step_time'] is missing.
            signal_mode: Signal mode ('split'/'split_4phase' or 'symmetric'/'symmetric_4phase').
            traffic_regime: Traffic demand regime ('normal' or 'peak') when using presets.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.signal_mode: str = _normalize_signal_mode(signal_mode)
        self.traffic_regime: str = _normalize_regime(traffic_regime)
        preset = self.PHASE_DURATION_PRESETS[self.signal_mode][self.traffic_regime]
        self.phase_durations: dict[int, float] = (
            dict(phase_durations) if phase_durations is not None else dict(preset)
        )
        self.default_delta_time = float(default_delta_time)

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
        if info is not None and "step_time" in info:
            current_step_time = float(info["step_time"])

        if current_step_time is not None:
            dt = max(0.0, current_step_time - self.last_step_time)
            self.time_in_phase += dt
            self.last_step_time = current_step_time
        else:
            # Fallback when info is missing
            self.time_in_phase += self.default_delta_time

        # Enforce minimum green hold (>= 15.0s) and check phase duration
        target_duration = max(
            self.MIN_GREEN_TIME,
            self.phase_durations.get(self.current_phase, 30.0),
        )
        if self.time_in_phase >= self.MIN_GREEN_TIME and self.time_in_phase >= target_duration:
            self.current_phase = (self.current_phase + 1) % self.action_dim
            self.time_in_phase = 0.0

        return self.current_phase

    def select_action(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Alias for act() to support callers expecting select_action()."""
        return self.act(obs, info)

    def save(self, filepath: str) -> None:
        """Serialize controller configuration to disk as JSON."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        payload = {
            "controller_type": "FixedTimeController",
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "signal_mode": self.signal_mode,
            "traffic_regime": self.traffic_regime,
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
        self.signal_mode = _normalize_signal_mode(payload.get("signal_mode", self.signal_mode))
        self.traffic_regime = _normalize_regime(payload.get("traffic_regime", self.traffic_regime))
        fallback = self.PHASE_DURATION_PRESETS[self.signal_mode][self.traffic_regime]
        self.phase_durations = {
            int(k): float(v) for k, v in payload.get("phase_durations", fallback).items()
        }
        self.default_delta_time = float(payload.get("default_delta_time", self.default_delta_time))
        self.reset()
