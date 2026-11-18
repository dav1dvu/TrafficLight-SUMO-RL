"""Fixed-Time Traffic Signal Controller.

Implements baseline cyclic fixed-time control switching sequentially
through 4 green phases with Webster-optimized durations for asymmetric J0:
  - Phase 0 (NS-Straight - Links 0..3 & 8..11): 40.0s
  - Phase 1 (NS-Left - Links 4 & 12): 15.0s
  - Phase 2 (EW-Straight - Links 5, 6 & 13, 14): 25.0s
  - Phase 3 (EW-Left - Links 7 & 15): 15.0s
Total green cycle: 95.0s (+ 12.0s yellow safety clearance = 107.0s cycle).

Yellow safety clearance (3s) is automatically handled by SumoIntersectionEnv.
Complies with python-pro and ml-engineer design standards.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional
import numpy as np

from controllers.base_controller import BaseTrafficController


class FixedTimeController(BaseTrafficController):
    """Cyclic Fixed-Time Traffic Signal Controller."""

    DEFAULT_PHASE_DURATIONS: Dict[int, float] = {
        0: 40.0,  # NS-Straight Green (Links 0..3 & 8..11) - Major axis (4x4 lanes)
        1: 15.0,  # NS-Left Turn Green (Links 4 & 12) - Major axis protected left
        2: 25.0,  # EW-Straight Green (Links 5, 6 & 13, 14) - Minor axis (2x2 lanes)
        3: 15.0,  # EW-Left Turn Green (Links 7 & 15) - Minor axis protected left
    }

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 30,
        phase_durations: Optional[Dict[int, float]] = None,
        default_delta_time: float = 5.0,
    ) -> None:
        """Initialize Fixed-Time Controller.

        Args:
            action_dim: Number of discrete green phase actions.
            obs_dim: Dimension of observation vector.
            phase_durations: Mapping from phase index to green duration in seconds.
            default_delta_time: Fallback step duration if info['step_time'] is missing.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)
        self.phase_durations: Dict[int, float] = (
            dict(phase_durations) if phase_durations is not None else dict(self.DEFAULT_PHASE_DURATIONS)
        )
        self.default_delta_time = default_delta_time

        # Internal execution state
        self.current_phase: int = 0
        self.time_in_phase: float = 0.0
        self.last_step_time: Optional[float] = None

    def reset(self) -> None:
        """Reset internal phase counter and timers."""
        self.current_phase = 0
        self.time_in_phase = 0.0
        self.last_step_time = None

    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        """Select action based on fixed cycle progression.

        Args:
            obs: Continuous observation vector.
            info: Optional environment telemetry containing step_time.

        Returns:
            int: Active green phase index in [0, 3].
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
            # Fallback when info is missing
            self.time_in_phase += self.default_delta_time

        # Check if current phase duration has been reached
        target_duration = self.phase_durations.get(self.current_phase, 30.0)
        if self.time_in_phase >= target_duration:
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
        self.action_dim = payload.get("action_dim", self.action_dim)
        self.obs_dim = payload.get("obs_dim", self.obs_dim)
        self.phase_durations = {
            int(k): float(v) for k, v in payload.get("phase_durations", self.DEFAULT_PHASE_DURATIONS).items()
        }
        self.default_delta_time = payload.get("default_delta_time", self.default_delta_time)
        self.reset()
