"""Base Traffic Signal Controller Interface.

Defines the abstract interface and common contract for all traffic signal control
algorithms (classical rule-based and reinforcement learning).
Follows python-pro and ml-engineer design standards.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np


class BaseTrafficController(ABC):
    """Abstract Base Class for Traffic Signal Controllers.

    All controllers (Fixed-Time, Max-Pressure, Tabular Q-Learning, DQN)
    inherit from this interface to ensure uniform execution and benchmarking.
    """

    def __init__(self, action_dim: int = 4, obs_dim: int = 30) -> None:
        """Initialize controller base parameters.

        Args:
            action_dim: Number of discrete green phase actions (default 4).
            obs_dim: Dimension of continuous observation vector (default 30).
        """
        self.action_dim = action_dim
        self.obs_dim = obs_dim

    @abstractmethod
    def act(self, obs: np.ndarray, info: Optional[Dict[str, Any]] = None) -> int:
        """Select a traffic signal green phase action.

        Args:
            obs: Continuous observation vector of shape (obs_dim,).
            info: Optional environment telemetry dictionary.

        Returns:
            int: Discrete action index in [0, action_dim - 1].
        """
        pass

    @abstractmethod
    def reset(self) -> None:
        """Reset internal controller state when starting a new simulation episode."""
        pass

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update controller parameters, Q-table, or neural network weights.

        Default implementation is a no-op for non-learning / rule-based controllers.

        Args:
            obs: Observation vector at time step t.
            action: Action executed at time step t.
            reward: Scalar reward received from environment.
            next_obs: Observation vector at time step t + 1.
            done: Termination/truncation flag.
            info: Optional environment telemetry dictionary.

        Returns:
            Optional dictionary containing training metrics (e.g., loss, td_error).
        """
        return None

    def save(self, filepath: str) -> None:
        """Save model checkpoint or state to disk.

        Args:
            filepath: Target file path on disk.
        """
        pass

    def load(self, filepath: str) -> None:
        """Load model checkpoint or state from disk.

        Args:
            filepath: Source file path on disk.
        """
        pass
