"""Base Traffic Signal Controller Interface.

Defines the abstract interface, unified 32D movement-level observation contract,
and topology registry for both 3x3 (12-lane) and 5x3 (16-lane) RTOR intersections.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np


class BaseTrafficController(ABC):
    """Abstract Base Class for Traffic Signal Controllers.

    All controllers (Fixed-Time, Max-Pressure, Tabular Q-Learning, DQN)
    inherit from this interface to ensure uniform 32D execution, transfer
    learning (3x3 -> 5x3), and benchmarking.
    """

    SIGNAL_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "split": "split",
        "split_4phase": "split",
        "symmetric": "symmetric",
        "symmetric_4phase": "symmetric",
    }

    # Unified 12-movement ordering for 32D observation vector (ATS 85m / RESCO 150m):
    # obs[0:12]  = mean halting PCU per lane within 150m detector zone / 40.0
    # obs[12:24] = mean effective PCU per lane (halting + 0.75 * running) within 85m ATS zone / 30.0
    # obs[24:28] = one-hot active green action (4)
    # obs[28:31] = fleet ratios [moto, car, bus]
    # obs[31]    = normalized time in current green phase (t / 120.0)
    DETECTOR_RANGE_M: ClassVar[float] = 150.0
    EFFECTIVE_RANGE_M: ClassVar[float] = 85.0
    OBS_QUEUE_PCU_SCALE: ClassVar[float] = 40.0
    OBS_EFFECTIVE_PCU_SCALE: ClassVar[float] = 30.0
    OBS_PHASE_TIME_SCALE: ClassVar[float] = 120.0

    ORDERED_MOVEMENTS: ClassVar[tuple[str, ...]] = (
        "N_R", "N_S", "N_L",
        "S_R", "S_S", "S_L",
        "E_R", "E_S", "E_L",
        "W_R", "W_S", "W_L",
    )

    PHASE_MOVEMENT_INDICES_32D: ClassVar[dict[str, tuple[tuple[int, ...], ...]]] = {
        "split": (
            (1, 2),    # N_S, N_L
            (7, 8),    # E_S, E_L
            (4, 5),    # S_S, S_L
            (10, 11),  # W_S, W_L
        ),
        "symmetric": (
            (1, 4),    # N_S, S_S
            (2, 5),    # N_L, S_L
            (7, 10),   # E_S, W_S
            (8, 11),   # E_L, W_L
        ),
    }

    TOPOLOGY_CONFIGS: ClassVar[dict[str, dict[str, Any]]] = {
        "3x3": {
            "net_file": "net/3x3/intersection_3x3.net.xml",
            "default_route_file": "scenarios/3x3/scenario_normal.rou.xml",
            "incoming_lanes": [
                "N2J0_0", "N2J0_1", "N2J0_2",
                "S2J0_0", "S2J0_1", "S2J0_2",
                "E2J0_0", "E2J0_1", "E2J0_2",
                "W2J0_0", "W2J0_1", "W2J0_2",
            ],
            "outgoing_lanes": [
                "J02N_0", "J02N_1", "J02N_2",
                "J02S_0", "J02S_1", "J02S_2",
                "J02E_0", "J02E_1", "J02E_2",
                "J02W_0", "J02W_1", "J02W_2",
            ],
            "movement_lane_groups": {
                "N_R": ("N2J0_0",), "N_S": ("N2J0_1",), "N_L": ("N2J0_2",),
                "S_R": ("S2J0_0",), "S_S": ("S2J0_1",), "S_L": ("S2J0_2",),
                "E_R": ("E2J0_0",), "E_S": ("E2J0_1",), "E_L": ("E2J0_2",),
                "W_R": ("W2J0_0",), "W_S": ("W2J0_1",), "W_L": ("W2J0_2",),
            },
            "movement_lane_counts": (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
            "phase_topologies": {
                "split": {
                    "incoming": {
                        0: ("N2J0_1", "N2J0_2"),
                        1: ("E2J0_1", "E2J0_2"),
                        2: ("S2J0_1", "S2J0_2"),
                        3: ("W2J0_1", "W2J0_2"),
                    },
                    "outgoing": {
                        0: ("J02S_1", "J02E_2"),
                        1: ("J02W_1", "J02S_2"),
                        2: ("J02N_1", "J02W_2"),
                        3: ("J02E_1", "J02N_2"),
                    },
                },
                "symmetric": {
                    "incoming": {
                        0: ("N2J0_1", "S2J0_1"),
                        1: ("N2J0_2", "S2J0_2"),
                        2: ("E2J0_1", "W2J0_1"),
                        3: ("E2J0_2", "W2J0_2"),
                    },
                    "outgoing": {
                        0: ("J02S_1", "J02N_1"),
                        1: ("J02E_2", "J02W_2"),
                        2: ("J02W_1", "J02E_1"),
                        3: ("J02S_2", "J02N_2"),
                    },
                },
            },
            "phase_lane_counts": {
                "split": (2, 2, 2, 2),
                "symmetric": (2, 2, 2, 2),
            },
        },
        "5x3": {
            "net_file": "net/5x3/intersection_5x3.net.xml",
            "default_route_file": "scenarios/5x3/scenario_normal.rou.xml",
            "incoming_lanes": [
                "N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3", "N2J0_4",
                "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3", "S2J0_4",
                "E2J0_0", "E2J0_1", "E2J0_2",
                "W2J0_0", "W2J0_1", "W2J0_2",
            ],
            "outgoing_lanes": [
                "J02N_0", "J02N_1", "J02N_2", "J02N_3", "J02N_4",
                "J02S_0", "J02S_1", "J02S_2", "J02S_3", "J02S_4",
                "J02E_0", "J02E_1", "J02E_2",
                "J02W_0", "J02W_1", "J02W_2",
            ],
            "movement_lane_groups": {
                "N_R": ("N2J0_0",), "N_S": ("N2J0_1", "N2J0_2", "N2J0_3"), "N_L": ("N2J0_4",),
                "S_R": ("S2J0_0",), "S_S": ("S2J0_1", "S2J0_2", "S2J0_3"), "S_L": ("S2J0_4",),
                "E_R": ("E2J0_0",), "E_S": ("E2J0_1",), "E_L": ("E2J0_2",),
                "W_R": ("W2J0_0",), "W_S": ("W2J0_1",), "W_L": ("W2J0_2",),
            },
            "movement_lane_counts": (1, 3, 1, 1, 3, 1, 1, 1, 1, 1, 1, 1),
            "phase_topologies": {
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
            },
            "phase_lane_counts": {
                "split": (4, 2, 4, 2),
                "symmetric": (6, 2, 2, 2),
            },
        },
    }

    # Default 5x3 aliases preserved for backward compatibility
    ORDERED_INCOMING_LANES: ClassVar[list[str]] = TOPOLOGY_CONFIGS["5x3"]["incoming_lanes"]
    PHASE_TOPOLOGIES: ClassVar[dict[str, dict[str, dict[int, tuple[str, ...]]]]] = (
        TOPOLOGY_CONFIGS["5x3"]["phase_topologies"]
    )
    PHASE_OBS_INDICES: ClassVar[dict[str, tuple[tuple[int, ...], ...]]] = PHASE_MOVEMENT_INDICES_32D
    PHASE_LANE_COUNTS_BY_MODE: ClassVar[dict[str, tuple[int, int, int, int]]] = (
        TOPOLOGY_CONFIGS["5x3"]["phase_lane_counts"]
    )

    def __init__(self, action_dim: int = 4, obs_dim: int = 32, topology: str = "5x3") -> None:
        """Initialize controller base parameters.

        Args:
            action_dim: Number of discrete green phase actions (default 4).
            obs_dim: Dimension of continuous observation vector (default 32).
            topology: Intersection topology ('3x3' or '5x3', default '5x3').
        """
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.topology = self.normalize_topology(topology)

    @classmethod
    def normalize_topology(cls, topology: str) -> str:
        """Normalize intersection topology string to '3x3' or '5x3'."""
        key = topology.strip().lower()
        if key not in cls.TOPOLOGY_CONFIGS:
            raise ValueError(
                f"Invalid topology {topology!r}. Expected one of {list(cls.TOPOLOGY_CONFIGS)}"
            )
        return key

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
        """Compute average PCU factor from info telemetry or obs fleet mix (32D obs[28:31])."""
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

        fleet_slice: np.ndarray | None = None
        if len(obs) == 32:
            fleet_slice = obs[28:31]
        elif len(obs) >= 39:
            fleet_slice = obs[36:39]
        elif len(obs) >= 31:
            fleet_slice = obs[28:31]

        if fleet_slice is not None:
            p_moto = float(np.clip(fleet_slice[0], 0.0, 1.0))
            p_car = float(np.clip(fleet_slice[1], 0.0, 1.0))
            p_bus = float(np.clip(fleet_slice[2], 0.0, 1.0))
            ratio_sum = p_moto + p_car + p_bus
            if ratio_sum > 1e-6:
                return (
                    p_moto * motorcycle_pcu + p_car * car_pcu + p_bus * bus_pcu
                ) / ratio_sum

        # Default fallback: 70% motorcycle, 25% car, 5% bus
        return 0.70 * motorcycle_pcu + 0.25 * car_pcu + 0.05 * bus_pcu

    @classmethod
    def infer_active_phase_from_obs(
        cls,
        obs: np.ndarray,
        action_dim: int = 4,
        fallback: int = 0,
    ) -> int:
        """Infer active green phase index strictly from 32D obs[24:28] one-hot slice."""
        if len(obs) == 32 and float(np.sum(obs[24:28])) > 0.5:
            return int(np.argmax(obs[24:28])) % action_dim
        if len(obs) >= 36 and float(np.sum(obs[32:36])) > 0.5:
            return int(np.argmax(obs[32:36])) % action_dim
        if len(obs) >= 28 and float(np.sum(obs[24:28])) > 0.5:
            return int(np.argmax(obs[24:28])) % action_dim
        return int(fallback) % action_dim

    @classmethod
    def extract_phase_demands_32d(
        cls,
        obs: np.ndarray,
        signal_mode: str,
        topology: str = "5x3",
        curr_phase: int | None = None,
        per_lane: bool = False,
    ) -> list[float]:
        """Extract phase PCU demand strictly from unified 32D obs + static topology metadata.

        For `curr_phase` (when provided), uses obs[12:24] (effective PCU within 85m ATS zone)
        to protect active moving platoons; for red phases, uses obs[0:12] (stopped PCU within
        150m detector zone). All 4 RTOR (_0) movements are excluded.
        """
        mode = cls.normalize_signal_mode(signal_mode)
        topo = cls.normalize_topology(topology)
        topo_cfg = cls.TOPOLOGY_CONFIGS[topo]
        obs_indices = cls.PHASE_MOVEMENT_INDICES_32D[mode]
        mov_counts = topo_cfg["movement_lane_counts"]

        if len(obs) < 12:
            return [0.0, 0.0, 0.0, 0.0]

        has_eff = len(obs) >= 24
        demands: list[float] = []
        for p in range(4):
            total_pcu = 0.0
            total_lanes = 0
            use_eff = has_eff and (curr_phase is not None) and (p == int(curr_phase))
            for idx in obs_indices[p]:
                n_lanes = int(mov_counts[idx])
                if use_eff:
                    val_per_lane = float(np.clip(obs[12 + idx], 0.0, 1.0)) * cls.OBS_EFFECTIVE_PCU_SCALE
                else:
                    val_per_lane = float(np.clip(obs[idx], 0.0, 1.0)) * cls.OBS_QUEUE_PCU_SCALE
                total_pcu += val_per_lane * float(n_lanes)
                total_lanes += n_lanes
            if per_lane:
                demands.append(total_pcu / float(max(total_lanes, 1)))
            else:
                demands.append(total_pcu)
        return demands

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
        topology: str = "5x3",
        curr_phase: int | None = None,
        per_lane: bool = False,
    ) -> list[float]:
        """Extract per-phase demand strictly from 32D obs (no TraCI info dict leakage)."""
        del info, use_pcu, motorcycle_pcu, car_pcu, bus_pcu
        return cls.extract_phase_demands_32d(
            obs=obs,
            signal_mode=signal_mode,
            topology=topology,
            curr_phase=curr_phase,
            per_lane=per_lane,
        )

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
