"""Base Traffic Signal Controller Interface.

Defines the abstract interface, shared 5x3 topology constants, and common
contract for all traffic signal control algorithms (classical rule-based and
reinforcement learning).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np


class BaseTrafficController(ABC):
    """Abstract Base Class for Traffic Signal Controllers.

    All controllers (Fixed-Time, Max-Pressure, Tabular Q-Learning, DQN)
    inherit from this interface to ensure uniform execution and benchmarking.
    """

    SIGNAL_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "split": "split",
        "split_4phase": "split",
        "symmetric": "symmetric",
        "symmetric_4phase": "symmetric",
    }

    # Ordering of 16 incoming lanes in 40D observation vector:
    # obs[0:16] = halting queue / 60.0, obs[16:32] = occupancy / 100.0
    ORDERED_INCOMING_LANES: ClassVar[list[str]] = [
        "N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3", "N2J0_4",
        "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3", "S2J0_4",
        "E2J0_0", "E2J0_1", "E2J0_2",
        "W2J0_0", "W2J0_1", "W2J0_2",
    ]

    # Controlled incoming/outgoing lanes per mode & phase (all 4 RTOR _0 lanes excluded).
    # All controlled lanes have 1-to-1 outgoing lane mapping (weight = 1.0).
    PHASE_TOPOLOGIES: ClassVar[dict[str, dict[str, dict[int, tuple[str, ...]]]]] = {
        "split": {
            "incoming": {
                0: ("N2J0_1", "N2J0_2", "N2J0_3", "N2J0_4"),
                1: ("E2J0_1", "E2J0_2"),
                2: ("S2J0_1", "S2J0_2", "S2J0_3", "S2J0_4"),
                3: ("W2J0_1", "W2J0_2"),
            },
            "outgoing": {
                0: ("J02S_1", "J02S_2", "J02S_3", "J02E_2"),
                1: ("J02W_1", "J02S_4"),
                2: ("J02N_1", "J02N_2", "J02N_3", "J02W_2"),
                3: ("J02E_1", "J02N_4"),
            },
        },
        "symmetric": {
            "incoming": {
                0: ("N2J0_1", "N2J0_2", "N2J0_3", "S2J0_1", "S2J0_2", "S2J0_3"),
                1: ("N2J0_4", "S2J0_4"),
                2: ("E2J0_1", "W2J0_1"),
                3: ("E2J0_2", "W2J0_2"),
            },
            "outgoing": {
                0: ("J02S_1", "J02S_2", "J02S_3", "J02N_1", "J02N_2", "J02N_3"),
                1: ("J02E_2", "J02W_2"),
                2: ("J02W_1", "J02E_1"),
                3: ("J02S_4", "J02N_4"),
            },
        },
    }

    PHASE_OBS_INDICES: ClassVar[dict[str, tuple[tuple[int, ...], ...]]] = {
        "split": (
            (1, 2, 3, 4),
            (11, 12),
            (6, 7, 8, 9),
            (14, 15),
        ),
        "symmetric": (
            (1, 2, 3, 6, 7, 8),
            (4, 9),
            (11, 14),
            (12, 15),
        ),
    }

    PHASE_LANE_COUNTS_BY_MODE: ClassVar[dict[str, tuple[int, int, int, int]]] = {
        "split": (4, 2, 4, 2),
        "symmetric": (6, 2, 2, 2),
    }

    def __init__(self, action_dim: int = 4, obs_dim: int = 40) -> None:
        """Initialize controller base parameters.

        Args:
            action_dim: Number of discrete green phase actions (default 4).
            obs_dim: Dimension of continuous observation vector (default 40).
        """
        self.action_dim = action_dim
        self.obs_dim = obs_dim

    @classmethod
    def normalize_signal_mode(cls, signal_mode: str) -> str:
        """Normalize signal_mode alias to canonical 'split' or 'symmetric'."""
        key = signal_mode.strip().lower()
        if key not in cls.SIGNAL_MODE_ALIASES:
            raise ValueError(
                f"Invalid signal_mode {signal_mode!r}. Expected one of {list(cls.SIGNAL_MODE_ALIASES)}"
            )
        return cls.SIGNAL_MODE_ALIASES[key]

    @staticmethod
    def _compute_pcu_from_obs_or_info(
        obs: np.ndarray,
        info: dict[str, Any] | None,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
    ) -> float:
        """Compute average PCU factor from info telemetry or obs[36:39] fleet mix."""
        if info is not None:
            q_tot = info.get("total_queue", 0)
            q_pcu = info.get("total_queue_pcu", 0.0)
            if q_tot > 0 and q_pcu > 0:
                return float(q_pcu) / float(q_tot)

            active_moto = info.get("active_motorcycles", 0)
            active_cars = info.get("active_cars", 0)
            active_buses = info.get("active_buses", 0)
            total = active_moto + active_cars + active_buses
            if total > 0:
                return (
                    float(active_moto) * motorcycle_pcu
                    + float(active_cars) * car_pcu
                    + float(active_buses) * bus_pcu
                ) / float(total)

        if len(obs) >= 39:
            p_moto = float(np.clip(obs[36], 0.0, 1.0))
            p_car = float(np.clip(obs[37], 0.0, 1.0))
            p_bus = float(np.clip(obs[38], 0.0, 1.0))
            ratio_sum = p_moto + p_car + p_bus
            if ratio_sum > 1e-6:
                return (
                    p_moto * motorcycle_pcu + p_car * car_pcu + p_bus * bus_pcu
                ) / ratio_sum

        # Default fallback: 70% motorcycle, 25% car, 5% bus
        return 0.70 * motorcycle_pcu + 0.25 * car_pcu + 0.05 * bus_pcu

    @classmethod
    def extract_phase_demands(
        cls,
        obs: np.ndarray,
        info: dict[str, Any] | None,
        signal_mode: str,
        use_pcu: bool = True,
        motorcycle_pcu: float = 0.25,
        car_pcu: float = 1.0,
        bus_pcu: float = 2.0,
    ) -> list[float]:
        """Extract per-phase demand for 4 green phases excluding all 4 RTOR _0 lanes."""
        mode = cls.normalize_signal_mode(signal_mode)
        in_lanes_by_phase = cls.PHASE_TOPOLOGIES[mode]["incoming"]

        if info is not None:
            pcu_dict = info.get("lane_effective_pcu") or info.get("lane_queues_pcu")
            if pcu_dict:
                return [
                    float(sum(pcu_dict.get(lane, 0.0) for lane in in_lanes_by_phase[p]))
                    for p in range(4)
                ]

            lane_queues = info.get("lane_queues")
            if lane_queues:
                scale = (
                    cls._compute_pcu_from_obs_or_info(obs, info, motorcycle_pcu, car_pcu, bus_pcu)
                    if use_pcu
                    else 1.0
                )
                return [
                    float(sum(lane_queues.get(lane, 0.0) for lane in in_lanes_by_phase[p])) * scale
                    for p in range(4)
                ]

        if len(obs) >= 16:
            scale = (
                60.0 * cls._compute_pcu_from_obs_or_info(obs, info, motorcycle_pcu, car_pcu, bus_pcu)
                if use_pcu
                else 1.0
            )
            obs_indices = cls.PHASE_OBS_INDICES[mode]
            return [
                float(sum(obs[idx] for idx in obs_indices[p])) * scale
                for p in range(4)
            ]

        return [0.0, 0.0, 0.0, 0.0]

    @abstractmethod
    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select a traffic signal green phase action.

        Args:
            obs: Continuous observation vector of shape (obs_dim,).
            info: Optional environment telemetry dictionary.

        Returns:
            int: Discrete action index in [0, action_dim - 1].
        """

    @abstractmethod
    def reset(self) -> None:
        """Reset internal controller state when starting a new simulation episode."""

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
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

    def load(self, filepath: str) -> None:
        """Load model checkpoint or state from disk.

        Args:
            filepath: Source file path on disk.
        """
