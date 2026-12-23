"""Gymnasium Environment Wrapper for 4-Way Mixed Traffic SUMO Intersection.
5x3 dedicated-lane geometry with Right Turn On Red (RTOR) and 3-class mixed fleet
(70% motorcycle, 25% car, 5% bus).
Inherits design principles from LucasAlegre/sumo-rl and AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
import xml.etree.ElementTree as ET
from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Ensure SUMO_HOME tools are in sys.path
if "SUMO_HOME" in os.environ:
    tools_path = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools_path not in sys.path:
        sys.path.append(tools_path)

import sumolib
import traci
import traci.constants as tc

from controllers.base_controller import BaseTrafficController

logger = logging.getLogger(__name__)

_VEHICLE_SUB_VARS: list[int] = [
    tc.VAR_CO2EMISSION,
    tc.VAR_FUELCONSUMPTION,
    tc.VAR_ACCUMULATED_WAITING_TIME,
    tc.VAR_TIMELOSS,
    tc.VAR_SPEED,
    tc.VAR_TYPE,
    tc.VAR_LANE_ID,
    tc.VAR_LANEPOSITION,
]

_FAST_TRAIN_VEHICLE_SUB_VARS: list[int] = [
    tc.VAR_ACCUMULATED_WAITING_TIME,
    tc.VAR_SPEED,
    tc.VAR_TYPE,
    tc.VAR_LANE_ID,
    tc.VAR_LANEPOSITION,
]

_LANE_SUB_VARS: list[int] = [
    tc.LAST_STEP_VEHICLE_HALTING_NUMBER,
    tc.LAST_STEP_OCCUPANCY,
    tc.VAR_WAITING_TIME,
    tc.LAST_STEP_VEHICLE_NUMBER,
]

_PCU_WEIGHTS: dict[str, float] = {
    "motorcycle": 0.25,
    "car": 1.0,
    "bus": 2.0,
}

# Standard fuel densities (mg/ml): gasoline ~0.745 g/ml, diesel ~0.832 g/ml
_FUEL_DENSITY_MG_PER_ML: dict[str, float] = {
    "motorcycle": 745.0,
    "car": 745.0,
    "bus": 832.0,
}

_DEFAULT_VTYPE_DIMENSIONS: dict[str, tuple[float, float]] = {
    "vType_motorcycle": (1.9, 0.5),
    "vType_car": (4.5, 1.5),
    "vType_bus": (10.5, 2.0),
}


def _classify_vtype(vtype: str) -> str:
    """Classify SUMO vType ID into motorcycle, bus, or car."""
    if "motorcycle" in vtype:
        return "motorcycle"
    if "bus" in vtype:
        return "bus"
    return "car"


class SumoIntersectionEnv(gym.Env):
    """Gymnasium environment wrapping an isolated 4-way 5x3 Mixed Traffic SUMO intersection.

    Features:
      - 4-approach 90-degree intersection (N/S 5 lanes, E/W 3 lanes, 400m branches).
      - Mixed traffic fleet (70% motorcycle, 25% car, 5% bus) with SL2015 sublane model.
      - Two 4-action signal modes: 'split' (split_4phase) and 'symmetric' (symmetric_4phase).
      - RTOR ('s' state) on right-turn links [0, 5, 8, 13] during red phases.
      - Standard 3-second yellow transition and 15-second minimum green time.
      - 40-dimensional continuous observation vector (16 queues, 16 occupancies, 4 phase, 3 fleet ratios, 1 phase time).
      - Rich telemetry metrics: waiting times, time_loss, queue_m, PCU queues/outflows, 3-class CO2/fuel.
    """

    metadata: ClassVar[dict[str, Any]] = {
        "render_modes": ["human", "rgb_array"],
        "render_fps": 10,
    }

    SIGNAL_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "split": "split",
        "split_4phase": "split",
        "symmetric": "symmetric",
        "symmetric_4phase": "symmetric",
    }

    SIGNAL_MODE_PROGRAMS: ClassVar[dict[str, str]] = {
        "split": "split_4phase",
        "symmetric": "symmetric_4phase",
    }

    SIGNAL_MODE_PHASE_NAMES: ClassVar[dict[str, dict[int, str]]] = {
        "split": {
            0: "NORTH_ALL",
            1: "EAST_ALL",
            2: "SOUTH_ALL",
            3: "WEST_ALL",
        },
        "symmetric": {
            0: "NS_STRAIGHT",
            1: "NS_LEFT",
            2: "EW_STRAIGHT",
            3: "EW_LEFT",
        },
    }

    # Signal mapping in intersection.tll.xml (8 phases total per program)
    ACTION_TO_GREEN_PHASE: ClassVar[dict[int, int]] = {
        0: 0,
        1: 2,
        2: 4,
        3: 6,
    }

    ACTION_TO_YELLOW_PHASE: ClassVar[dict[int, int]] = {
        0: 1,
        1: 3,
        2: 5,
        3: 7,
    }

    GREEN_PHASE_TO_ACTION: ClassVar[dict[int, int]] = {
        v: k for k, v in ACTION_TO_GREEN_PHASE.items()
    }

    YELLOW_PHASE_TO_ACTION: ClassVar[dict[int, int]] = {
        v: k for k, v in ACTION_TO_YELLOW_PHASE.items()
    }

    PHASE_NAMES: ClassVar[dict[int, str]] = SIGNAL_MODE_PHASE_NAMES["split"]

    INCOMING_LANES: ClassVar[list[str]] = BaseTrafficController.TOPOLOGY_CONFIGS["5x3"]["incoming_lanes"]
    OUTGOING_LANES: ClassVar[list[str]] = BaseTrafficController.TOPOLOGY_CONFIGS["5x3"]["outgoing_lanes"]

    INCOMING_LANE_SET: ClassVar[frozenset[str]] = frozenset(INCOMING_LANES)
    OUTGOING_LANE_SET: ClassVar[frozenset[str]] = frozenset(OUTGOING_LANES)
    RTOR_LANES: ClassVar[tuple[str, ...]] = tuple(
        lane for lane in INCOMING_LANES if lane.endswith("_0")
    )
    RTOR_LANE_SET: ClassVar[frozenset[str]] = frozenset(RTOR_LANES)
    CONTROLLED_INCOMING_LANES: ClassVar[list[str]] = [
        lane for lane in INCOMING_LANES if not lane.endswith("_0")
    ]
    CONTROLLED_INCOMING_LANE_SET: ClassVar[frozenset[str]] = frozenset(
        CONTROLLED_INCOMING_LANES
    )

    def __init__(
        self,
        net_file: str | None = None,
        route_file: str | None = None,
        add_file: str = "net/mixed_vehicles.add.xml",
        tls_id: str = "J0",
        use_gui: bool = False,
        use_libsumo: bool = False,
        sim_max_time: int = 3600,
        delta_time: int = 5,
        yellow_time: int = 3,
        min_green_time: int = 15,
        lateral_resolution: float = 0.8,
        seed: int | None = 42,
        gui_delay: float | None = None,
        semi_mdp_gamma: float = 0.98,
        signal_mode: str = "split",
        fast_train_mode: bool = False,
        topology: str = "5x3",
        collect_fd_series: bool = False,
        fd_window_s: int = 60,
        fd_warmup_s: int = 300,
    ):
        super().__init__()
        if not 0.0 < semi_mdp_gamma <= 1.0:
            raise ValueError(f"semi_mdp_gamma must be in (0, 1], got {semi_mdp_gamma}")

        self.topology: str = BaseTrafficController.normalize_topology(topology)
        topo_cfg = BaseTrafficController.TOPOLOGY_CONFIGS[self.topology]
        self.INCOMING_LANES = list(topo_cfg["incoming_lanes"])
        self.OUTGOING_LANES = list(topo_cfg["outgoing_lanes"])
        self.INCOMING_LANE_SET = frozenset(self.INCOMING_LANES)
        self.OUTGOING_LANE_SET = frozenset(self.OUTGOING_LANES)
        self.RTOR_LANES = tuple(lane for lane in self.INCOMING_LANES if lane.endswith("_0"))
        self.RTOR_LANE_SET = frozenset(self.RTOR_LANES)
        self.CONTROLLED_INCOMING_LANES = [
            lane for lane in self.INCOMING_LANES if not lane.endswith("_0")
        ]
        self.CONTROLLED_INCOMING_LANE_SET = frozenset(self.CONTROLLED_INCOMING_LANES)
        self.MOVEMENT_LANE_GROUPS: dict[str, tuple[str, ...]] = dict(
            topo_cfg["movement_lane_groups"]
        )
        self.DETECTOR_RANGE_M: float = BaseTrafficController.DETECTOR_RANGE_M
        self.EFFECTIVE_RANGE_M: float = BaseTrafficController.EFFECTIVE_RANGE_M
        self.OBS_QUEUE_PCU_SCALE: float = BaseTrafficController.OBS_QUEUE_PCU_SCALE
        self.OBS_EFFECTIVE_PCU_SCALE: float = BaseTrafficController.OBS_EFFECTIVE_PCU_SCALE
        self._lane_lengths: dict[str, float] = {lane: 400.0 for lane in self.INCOMING_LANES}

        mode_key = signal_mode.strip().lower()
        if mode_key not in self.SIGNAL_MODE_ALIASES:
            raise ValueError(
                f"Invalid signal_mode '{signal_mode}'. Expected one of {list(self.SIGNAL_MODE_ALIASES)}"
            )
        self.signal_mode: str = self.SIGNAL_MODE_ALIASES[mode_key]
        self.program_id: str = self.SIGNAL_MODE_PROGRAMS[self.signal_mode]
        self.phase_names: dict[int, str] = self.SIGNAL_MODE_PHASE_NAMES[self.signal_mode]
        self._lane_to_phase: dict[str, int] = {}
        phase_in_map = topo_cfg["phase_topologies"][self.signal_mode]["incoming"]
        for p_idx, lanes_tuple in phase_in_map.items():
            for lane in lanes_tuple:
                self._lane_to_phase[lane] = int(p_idx)
        self._phase_red_wait_s: list[float] = [0.0] * 4

        resolved_net = net_file if net_file is not None else str(topo_cfg["net_file"])
        resolved_route = route_file if route_file is not None else str(topo_cfg["default_route_file"])

        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.net_file = os.path.normpath(os.path.join(self.project_dir, resolved_net))
        self.route_file = os.path.normpath(os.path.join(self.project_dir, resolved_route))
        self.add_file = os.path.normpath(os.path.join(self.project_dir, add_file))
        self.tls_id = tls_id
        self.use_gui = use_gui
        self.use_libsumo = use_libsumo
        self.sim_max_time = sim_max_time
        self.delta_time = delta_time
        self.yellow_time = yellow_time
        self.min_green_time = min_green_time
        self.lateral_resolution = lateral_resolution
        self.random_seed = seed
        self.gui_delay = gui_delay
        self.semi_mdp_gamma = float(semi_mdp_gamma)
        self._gamma_1s: float = self.semi_mdp_gamma ** (1.0 / max(self.delta_time, 1))
        self.fast_train_mode: bool = bool(fast_train_mode)
        self._active_veh_sub_vars: list[int] = (
            _FAST_TRAIN_VEHICLE_SUB_VARS if self.fast_train_mode else _VEHICLE_SUB_VARS
        )

        # Fundamental Diagram (k-v-q) telemetry settings (controlled lanes, Edie-consistent per-lane units)
        self.collect_fd_series: bool = bool(collect_fd_series)
        self.fd_window_s: int = max(1, int(fd_window_s))
        self.fd_warmup_s: int = max(0, int(fd_warmup_s))
        self._fd_ctrl_lanes_count: int = max(1, len(self.CONTROLLED_INCOMING_LANES))
        self._fd_total_lane_km: float = float(self._fd_ctrl_lanes_count) * 0.4
        self._fd_records: list[dict[str, Any]] = []
        self._fd_prev_in_vehs: dict[str, float] = {}
        self._fd_acc: dict[str, float] = {
            "steps": 0.0,
            "sum_in_veh": 0.0,
            "sum_in_pcu": 0.0,
            "sum_speed_ms": 0.0,
            "sum_speed_pcu_ms": 0.0,
            "discharge_veh": 0.0,
            "discharge_pcu": 0.0,
            "sum_wait_s": 0.0,
        }

        self._backend: Any = traci
        self._using_libsumo: bool = False
        if self.use_libsumo and not self.use_gui:
            try:
                import libsumo  # type: ignore[import-not-found]
                self._backend = libsumo
                self._using_libsumo = True
            except ImportError:
                warnings.warn(
                    "libsumo requested but not available; falling back to traci.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # 4 Discrete Actions (mode-dependent: split_4phase or symmetric_4phase)
        self.action_space = spaces.Discrete(4)

        # Unified 32D Movement-Level Observation Space (Box of shape 32, bounded in [0, 1]):
        # - 12 normalized mean halting PCU/lane within 150m detector zone (pcu / 40.0)
        # - 12 normalized mean effective PCU/lane (halting + 0.75 * running) within 85m ATS zone (pcu / 30.0)
        # - 4 one-hot encoded vector of current active green phase
        # - 3 fleet ratios [moto_ratio, car_ratio, bus_ratio]
        # - 1 normalized time in current green phase (time / 120.0)
        obs_dim = len(BaseTrafficController.ORDERED_MOVEMENTS) * 2 + 4 + 3 + 1  # 32 features
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # Internal State Tracking
        self.current_action: int = 0
        self.current_phase_time: int = 0
        self.sim_step: int = 0
        self.traci_conn: Any = None
        self.label: str = f"sumo_env_{os.getpid()}_{id(self)}"
        self.is_running: bool = False

        # Cumulative Metrics
        self.total_completed_trips: int = 0
        self.total_accumulated_delay: float = 0.0
        self.phase_switch_count: int = 0
        self.total_yellow_time_s: float = 0.0
        self._last_sumo_phase: int | None = None
        self._vehicle_type_cache: dict[str, str] = {}
        self._vtype_dim_cache: dict[str, tuple[float, float]] = dict(_DEFAULT_VTYPE_DIMENSIONS)
        self._latest_veh_telemetry: dict[str, tuple[str, float, float, float]] = {}
        self._micro_vehicle_records: dict[str, dict[str, Any]] = {}
        self._scheduled_depart_times: dict[str, float] = {}
        self._sorted_depart_list: list[tuple[float, str]] = []
        self._next_scheduled_idx: int = 0
        self._due_not_departed: dict[str, float] = {}
        self._last_lane_subs: dict[str, dict[int, Any]] = {}
        self._last_veh_subs: dict[str, dict[int, Any]] = {}

    def _resolve_scenario_path(self, scenario: str) -> str:
        """Resolve a scenario name or file path to an absolute path."""
        if os.path.exists(scenario):
            return os.path.abspath(scenario)
        candidates = [
            os.path.join(self.project_dir, "scenarios", self.topology, f"scenario_{scenario}.rou.xml"),
            os.path.join(self.project_dir, "scenarios", self.topology, scenario),
            os.path.join(self.project_dir, "scenarios", f"scenario_{scenario}.rou.xml"),
            os.path.join(self.project_dir, "scenarios", scenario),
        ]
        for cand in candidates:
            if os.path.exists(cand):
                return cand
        raise FileNotFoundError(f"Route file not found for scenario: '{scenario}'")

    def _build_sumo_cmd(self, seed: int | None = None) -> list[str]:
        """Construct SUMO command line invocation with sublane activation."""
        sumo_binary = sumolib.checkBinary("sumo-gui" if self.use_gui else "sumo")
        used_seed = seed if seed is not None else (self.random_seed or 42)

        cmd = [
            sumo_binary,
            "-n", self.net_file,
            "-r", self.route_file,
            "-a", self.add_file,
            "--lateral-resolution", str(self.lateral_resolution),
            "--step-length", "1.0",
            "--seed", str(used_seed),
            "--time-to-teleport", "-1",
            "--collision.action", "warn",
            "--collision.check-junctions", "true",
            "--waiting-time-memory", str(max(4000, self.sim_max_time + 400)),
            "--no-step-log", "true",
            "--no-warnings", "true",
        ]

        if self.use_gui:
            gui_cfg = os.path.join(self.project_dir, "net", "gui-settings.xml")
            if os.path.exists(gui_cfg):
                cmd.extend(["--gui-settings-file", gui_cfg])
            if self.gui_delay is not None and self.gui_delay > 0:
                cmd.extend(["--delay", str(self.gui_delay)])
            cmd.extend(["--start", "true", "--quit-on-end", "true"])

        return cmd

    def _load_scheduled_depart_times(self) -> None:
        """Parse scheduled depart times from the current route_file."""
        self._scheduled_depart_times.clear()
        self._sorted_depart_list.clear()
        self._next_scheduled_idx = 0
        self._due_not_departed.clear()
        if not os.path.exists(self.route_file):
            return
        tree = ET.parse(self.route_file)
        for elem in tree.getroot().findall("vehicle"):
            vid = elem.get("id")
            depart_str = elem.get("depart")
            if vid is not None and depart_str is not None:
                try:
                    depart_val = float(depart_str)
                except ValueError:
                    continue
                self._scheduled_depart_times[vid] = depart_val
                self._sorted_depart_list.append((depart_val, vid))
        self._sorted_depart_list.sort(key=lambda item: item[0])

    def _advance_scheduled_backlog(self, sim_time_now: float) -> None:
        """Track vehicles whose scheduled depart time has passed but have not departed."""
        total = len(self._sorted_depart_list)
        while self._next_scheduled_idx < total:
            depart_val, vid = self._sorted_depart_list[self._next_scheduled_idx]
            if depart_val > sim_time_now:
                break
            if vid not in self._micro_vehicle_records:
                self._due_not_departed[vid] = depart_val
            self._next_scheduled_idx += 1

    def _sync_phase_from_sumo(self) -> int:
        """Read and cross-check SUMO's actual traffic light phase against current_action."""
        real_phase = int(self.traci_conn.trafficlight.getPhase(self.tls_id))
        if real_phase not in self.GREEN_PHASE_TO_ACTION:
            raise RuntimeError(
                f"SUMO phase desync at step {self.sim_step}: "
                f"expected green phase, got phase {real_phase}."
            )
        self.current_action = self.GREEN_PHASE_TO_ACTION[real_phase]
        return real_phase

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the simulation environment."""
        super().reset(seed=seed)

        if seed is not None:
            self.random_seed = seed

        if options and "scenario" in options:
            self.route_file = self._resolve_scenario_path(options["scenario"])

        self.close()

        sumo_cmd = self._build_sumo_cmd(seed=self.random_seed)
        if self._using_libsumo:
            self._backend.start(sumo_cmd)
            self.traci_conn = self._backend
        else:
            self._backend.start(sumo_cmd, label=self.label)
            self.traci_conn = self._backend.getConnection(self.label)
        self.is_running = True

        self.sim_step = 0
        self.current_action = 0
        self.current_phase_time = 0
        self.total_completed_trips = 0
        self.total_accumulated_delay = 0.0
        self.phase_switch_count = 0
        self.total_yellow_time_s = 0.0
        self._last_sumo_phase = None
        self._phase_red_wait_s = [0.0] * 4
        self._vehicle_type_cache.clear()
        self._latest_veh_telemetry.clear()
        self._micro_vehicle_records.clear()
        self._last_lane_subs.clear()
        self._last_veh_subs.clear()
        self._reset_fd_state()
        self._load_scheduled_depart_times()
        self._advance_scheduled_backlog(0.0)

        for lane in self.INCOMING_LANES:
            self.traci_conn.lane.subscribe(lane, _LANE_SUB_VARS)
            try:
                self._lane_lengths[lane] = float(self.traci_conn.lane.getLength(lane))
            except traci.exceptions.TraCIException as exc:
                logger.debug("Using default 400m lane length for %s: %s", lane, exc)
                self._lane_lengths[lane] = 400.0
        self._fd_total_lane_km = sum(
            self._lane_lengths.get(lane, 400.0) for lane in self.CONTROLLED_INCOMING_LANES
        ) / 1000.0

        self.traci_conn.trafficlight.setProgram(self.tls_id, self.program_id)
        self.traci_conn.trafficlight.setPhase(
            self.tls_id, self.ACTION_TO_GREEN_PHASE[self.current_action]
        )
        self.traci_conn.trafficlight.setPhaseDuration(self.tls_id, 100000.0)
        self._last_sumo_phase = self._sync_phase_from_sumo()

        obs = self._compute_observation()
        info = self._compute_info()
        return obs, info

    def _get_vehicle_vtype(self, vid: str) -> str:
        """Return cached SUMO vType ID for a vehicle."""
        vtype = self._vehicle_type_cache.get(vid)
        if vtype is None:
            try:
                vtype = self.traci_conn.vehicle.getTypeID(vid)
                self._vehicle_type_cache[vid] = vtype
            except traci.exceptions.TraCIException as exc:
                logger.debug("Falling back to default vType for %s: %s", vid, exc)
                vtype = "vType_car"
        return vtype

    def _get_vtype_dimensions(self, vid: str, vtype: str) -> tuple[float, float]:
        """Return (length, minGap) for a vehicle type, cached per vtype."""
        dims = self._vtype_dim_cache.get(vtype)
        if dims is None:
            try:
                length = float(self.traci_conn.vehicle.getLength(vid))
                min_gap = float(self.traci_conn.vehicle.getMinGap(vid))
                dims = (length, min_gap)
                self._vtype_dim_cache[vtype] = dims
            except traci.exceptions.TraCIException as exc:
                logger.debug("Falling back to default dimensions for %s: %s", vid, exc)
                dims = (4.5, 1.5)
        return dims

    def _resolve_vehicle_direction(self, vid: str) -> str:
        """Infer approach origin direction (N, S, E, W) from vehicle ID or current edge."""
        parts = vid.split("_")
        if len(parts) >= 2 and parts[1] in ("N", "S", "E", "W"):
            return parts[1]
        try:
            road = self.traci_conn.vehicle.getRoadID(vid)
            for d, edge in [("N", "N2J0"), ("S", "S2J0"), ("E", "E2J0"), ("W", "W2J0")]:
                if edge in road:
                    return d
        except traci.exceptions.TraCIException as exc:
            logger.debug("Failed to resolve road direction for %s: %s", vid, exc)
        return "UNKNOWN"

    def _reset_fd_state(self) -> None:
        """Reset Fundamental Diagram (k-v-q) window accumulators."""
        self._fd_records = []
        self._fd_prev_in_vehs = {}
        self._fd_acc = {
            "steps": 0.0,
            "sum_in_veh": 0.0,
            "sum_in_pcu": 0.0,
            "sum_speed_ms": 0.0,
            "sum_speed_pcu_ms": 0.0,
            "discharge_veh": 0.0,
            "discharge_pcu": 0.0,
            "sum_wait_s": 0.0,
        }

    def get_fd_records(self) -> list[dict[str, Any]]:
        """Return collected 60s-window Fundamental Diagram (k, v, q) records."""
        return list(self._fd_records)

    def _record_fd_micro_step(self, sub_results: dict[str, dict[int, Any]]) -> None:
        """Update 1s Fundamental Diagram accumulators and emit 60s window records after warmup."""
        curr_in_vehs: dict[str, float] = {}
        step_in_veh = 0
        step_in_pcu = 0.0
        step_speed_ms = 0.0
        step_speed_pcu_ms = 0.0
        step_wait_s = 0.0

        for vid, vals in sub_results.items():
            if not vals:
                continue
            lane_id = str(vals.get(tc.VAR_LANE_ID, ""))
            if lane_id not in self.CONTROLLED_INCOMING_LANE_SET:
                continue
            vtype = vals.get(tc.VAR_TYPE) or self._get_vehicle_vtype(vid)
            cls = _classify_vtype(vtype)
            pcu = _PCU_WEIGHTS[cls]
            speed = max(0.0, float(vals.get(tc.VAR_SPEED, 0.0)))
            accum_wait = float(vals.get(tc.VAR_ACCUMULATED_WAITING_TIME, 0.0))

            curr_in_vehs[vid] = pcu
            step_in_veh += 1
            step_in_pcu += pcu
            step_speed_ms += speed
            step_speed_pcu_ms += speed * pcu
            step_wait_s += accum_wait

        discharged_veh = 0
        discharged_pcu = 0.0
        for prev_vid, prev_pcu in self._fd_prev_in_vehs.items():
            if prev_vid not in curr_in_vehs:
                discharged_veh += 1
                discharged_pcu += prev_pcu
        self._fd_prev_in_vehs = curr_in_vehs

        if self.sim_step <= self.fd_warmup_s:
            return

        acc = self._fd_acc
        acc["steps"] += 1.0
        acc["sum_in_veh"] += float(step_in_veh)
        acc["sum_in_pcu"] += step_in_pcu
        acc["sum_speed_ms"] += step_speed_ms
        acc["sum_speed_pcu_ms"] += step_speed_pcu_ms
        acc["discharge_veh"] += float(discharged_veh)
        acc["discharge_pcu"] += discharged_pcu
        acc["sum_wait_s"] += step_wait_s

        if acc["steps"] >= float(self.fd_window_s):
            dt = acc["steps"]
            n_ctrl = float(max(self._fd_ctrl_lanes_count, 1))
            k_veh_km = (acc["sum_in_veh"] / dt) / max(self._fd_total_lane_km, 1e-6)
            k_pcu_km = (acc["sum_in_pcu"] / dt) / max(self._fd_total_lane_km, 1e-6)
            v_kmh = (
                3.6 * (acc["sum_speed_ms"] / acc["sum_in_veh"])
                if acc["sum_in_veh"] > 0.0
                else 0.0
            )
            v_pcu_kmh = (
                3.6 * (acc["sum_speed_pcu_ms"] / acc["sum_in_pcu"])
                if acc["sum_in_pcu"] > 0.0
                else 0.0
            )
            q_total_veh_h = (acc["discharge_veh"] / dt) * 3600.0
            q_total_pcu_h = (acc["discharge_pcu"] / dt) * 3600.0
            # Edie-consistent per-lane discharge flow (matches k_veh_km / k_pcu_km unit: per controlled lane)
            q_veh_h = q_total_veh_h / n_ctrl
            q_pcu_h = q_total_pcu_h / n_ctrl
            q_edie_veh_h = k_veh_km * v_kmh
            q_edie_pcu_h = k_pcu_km * v_pcu_kmh
            avg_wait_s = (
                acc["sum_wait_s"] / acc["sum_in_veh"]
                if acc["sum_in_veh"] > 0.0
                else 0.0
            )
            self._fd_records.append({
                "topology": self.topology,
                "window_t": int(self.sim_step),
                "k_veh_km": round(k_veh_km, 4),
                "k_pcu_km": round(k_pcu_km, 4),
                "v_kmh": round(v_kmh, 4),
                "v_pcu_kmh": round(v_pcu_kmh, 4),
                "q_veh_h": round(q_veh_h, 2),
                "q_pcu_h": round(q_pcu_h, 2),
                "q_total_veh_h": round(q_total_veh_h, 2),
                "q_total_pcu_h": round(q_total_pcu_h, 2),
                "q_edie_veh_h": round(q_edie_veh_h, 2),
                "q_edie_pcu_h": round(q_edie_pcu_h, 2),
                "avg_wait_s": round(avg_wait_s, 2),
            })
            for k in acc:
                acc[k] = 0.0

    def get_vehicle_records(self) -> dict[str, dict[str, Any]]:
        """Return per-vehicle telemetry accumulated at 1-second micro-steps."""
        return dict(self._micro_vehicle_records)

    def _execute_micro_step(
        self,
    ) -> tuple[
        int,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        int,
        float,
        float,
    ]:
        """Execute a single 1-second SUMO simulation step and collect micro-step telemetry."""
        self.traci_conn.simulationStep()
        self.sim_step += 1
        sim_time_now = float(self.sim_step)
        self._advance_scheduled_backlog(sim_time_now)

        sumo_phase = int(self.traci_conn.trafficlight.getPhase(self.tls_id))
        is_yellow = sumo_phase in self.YELLOW_PHASE_TO_ACTION
        step_yellow = 1.0 if is_yellow else 0.0
        if is_yellow:
            self.total_yellow_time_s += 1.0
            for p_idx in range(4):
                self._phase_red_wait_s[p_idx] += 1.0
        elif sumo_phase in self.GREEN_PHASE_TO_ACTION:
            active_green_act = self.GREEN_PHASE_TO_ACTION[sumo_phase]
            for p_idx in range(4):
                if p_idx == active_green_act:
                    self._phase_red_wait_s[p_idx] = 0.0
                else:
                    self._phase_red_wait_s[p_idx] += 1.0
        if (
            self._last_sumo_phase is not None
            and sumo_phase != self._last_sumo_phase
            and (
                is_yellow
                or (
                    sumo_phase in self.GREEN_PHASE_TO_ACTION
                    and self._last_sumo_phase in self.GREEN_PHASE_TO_ACTION
                )
            )
        ):
            self.phase_switch_count += 1
        self._last_sumo_phase = sumo_phase

        fast_mode = self.fast_train_mode
        for vid in self.traci_conn.simulation.getDepartedIDList():
            self.traci_conn.vehicle.subscribe(vid, self._active_veh_sub_vars)
            self._due_not_departed.pop(vid, None)
            if vid not in self._micro_vehicle_records:
                scheduled_depart = self._scheduled_depart_times.get(vid, sim_time_now)
                if fast_mode:
                    self._micro_vehicle_records[vid] = {
                        "depart_delay": max(0.0, sim_time_now - scheduled_depart),
                        "accum_wait": 0.0,
                    }
                else:
                    self._micro_vehicle_records[vid] = {
                        "scheduled_depart": scheduled_depart,
                        "depart": sim_time_now,
                        "depart_delay": max(0.0, sim_time_now - scheduled_depart),
                        "accum_wait": 0.0,
                        "time_loss": 0.0,
                        "last_seen": sim_time_now,
                        "direction": self._resolve_vehicle_direction(vid),
                        "arrived": False,
                    }

        arrived_ids = self.traci_conn.simulation.getArrivedIDList()
        arrived = len(arrived_ids)
        if not fast_mode:
            for vid in arrived_ids:
                self._latest_veh_telemetry.pop(vid, None)
                if vid in self._micro_vehicle_records:
                    self._micro_vehicle_records[vid]["arrived"] = True

        lane_subs = self.traci_conn.lane.getAllSubscriptionResults()
        self._last_lane_subs = lane_subs

        incoming_wait_s = 0.0
        incoming_veh_count = 0
        for lane in self.INCOMING_LANES:
            lsub = lane_subs.get(lane)
            if lsub is not None:
                incoming_wait_s += float(lsub.get(tc.VAR_WAITING_TIME, 0.0))
                incoming_veh_count += int(lsub.get(tc.LAST_STEP_VEHICLE_NUMBER, 0))
            else:
                incoming_wait_s += float(self.traci_conn.lane.getWaitingTime(lane))
                incoming_veh_count += int(self.traci_conn.lane.getLastStepVehicleNumber(lane))

        co2_total = 0.0
        co2_moto = 0.0
        co2_car = 0.0
        co2_bus = 0.0
        fuel_total_mg = 0.0
        fuel_moto_mg = 0.0
        fuel_car_mg = 0.0
        fuel_bus_mg = 0.0
        fuel_total_ml = 0.0
        fuel_moto_ml = 0.0
        fuel_car_ml = 0.0
        fuel_bus_ml = 0.0
        halting_pcu = 0.0
        halting_veh = 0
        phase_halting_pcu = [0.0, 0.0, 0.0, 0.0]

        sub_results = self.traci_conn.vehicle.getAllSubscriptionResults()
        self._last_veh_subs = sub_results
        if self.collect_fd_series:
            self._record_fd_micro_step(sub_results)
        for vid, vals in sub_results.items():
            if not vals:
                continue
            vtype = vals.get(tc.VAR_TYPE) or self._get_vehicle_vtype(vid)
            self._vehicle_type_cache[vid] = vtype

            accum_wait = float(vals.get(tc.VAR_ACCUMULATED_WAITING_TIME, 0.0))
            speed = float(vals.get(tc.VAR_SPEED, 0.0))
            lane_id = str(vals.get(tc.VAR_LANE_ID, ""))
            self._due_not_departed.pop(vid, None)

            cls = _classify_vtype(vtype)
            # Exclude unsignalized RTOR (_0) lanes so reward only penalizes signal-controlled demand
            if speed < 0.1 and lane_id in self.CONTROLLED_INCOMING_LANE_SET:
                pcu_w = _PCU_WEIGHTS[cls]
                halting_pcu += pcu_w
                halting_veh += 1
                p_owner = self._lane_to_phase.get(lane_id)
                if p_owner is not None:
                    phase_halting_pcu[p_owner] += pcu_w

            rec = self._micro_vehicle_records.get(vid)
            if rec is None:
                scheduled_depart = self._scheduled_depart_times.get(vid, sim_time_now)
                rec = (
                    {
                        "depart_delay": max(0.0, sim_time_now - scheduled_depart),
                        "accum_wait": 0.0,
                    }
                    if fast_mode
                    else {
                        "scheduled_depart": scheduled_depart,
                        "depart": sim_time_now,
                        "depart_delay": max(0.0, sim_time_now - scheduled_depart),
                        "accum_wait": 0.0,
                        "time_loss": 0.0,
                        "last_seen": sim_time_now,
                        "direction": self._resolve_vehicle_direction(vid),
                        "arrived": False,
                    }
                )
                self._micro_vehicle_records[vid] = rec

            rec["accum_wait"] = accum_wait
            if fast_mode:
                continue

            co2_val = float(vals.get(tc.VAR_CO2EMISSION, 0.0))
            fuel_val_mg = float(vals.get(tc.VAR_FUELCONSUMPTION, 0.0))
            time_loss = float(vals.get(tc.VAR_TIMELOSS, 0.0))
            self._latest_veh_telemetry[vid] = (vtype, co2_val, fuel_val_mg, speed)
            rec["time_loss"] = time_loss
            rec["last_seen"] = sim_time_now

            fuel_val_ml = fuel_val_mg / _FUEL_DENSITY_MG_PER_ML[cls]

            co2_total += co2_val
            fuel_total_mg += fuel_val_mg
            fuel_total_ml += fuel_val_ml

            if cls == "motorcycle":
                co2_moto += co2_val
                fuel_moto_mg += fuel_val_mg
                fuel_moto_ml += fuel_val_ml
            elif cls == "bus":
                co2_bus += co2_val
                fuel_bus_mg += fuel_val_mg
                fuel_bus_ml += fuel_val_ml
            else:
                co2_car += co2_val
                fuel_car_mg += fuel_val_mg
                fuel_car_ml += fuel_val_ml

        # Unified PressLight / LIT 1s instantaneous waiting rate on controlled lanes:
        # eliminates boundary reward-hacking (no asymmetric unobservable pending penalty)
        # while smoothly penalizing minor-approach starvation past 60s red wait.
        starvation_pen = 0.0
        for p_idx in range(4):
            if phase_halting_pcu[p_idx] > 0.0 and self._phase_red_wait_s[p_idx] > 60.0:
                starvation_pen += 0.15 * (self._phase_red_wait_s[p_idx] - 60.0)
        micro_reward = -(halting_pcu + 0.5 * step_yellow + starvation_pen)

        return (
            arrived,
            co2_total,
            co2_moto,
            co2_car,
            co2_bus,
            fuel_total_mg,
            fuel_moto_mg,
            fuel_car_mg,
            fuel_bus_mg,
            fuel_total_ml,
            fuel_moto_ml,
            fuel_car_ml,
            fuel_bus_ml,
            incoming_wait_s,
            incoming_veh_count,
            step_yellow,
            micro_reward,
        )

    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance the simulation by delta_time (stay) or yellow + min_green (switch)."""
        if not self.is_running or self.traci_conn is None:
            raise RuntimeError("Environment not running. Call reset() before step().")

        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}. Must be in {self.action_space}.")

        step_arrived = 0
        step_co2_mg = 0.0
        step_co2_moto_mg = 0.0
        step_co2_car_mg = 0.0
        step_co2_bus_mg = 0.0
        step_fuel_mg = 0.0
        step_fuel_moto_mg = 0.0
        step_fuel_car_mg = 0.0
        step_fuel_bus_mg = 0.0
        step_fuel_ml = 0.0
        step_fuel_moto_ml = 0.0
        step_fuel_car_ml = 0.0
        step_fuel_bus_ml = 0.0
        step_cum_waiting_time = 0.0
        step_incoming_vehicle_steps = 0
        step_yellow_time_s = 0.0
        micro_rewards: list[float] = []

        def _accumulate(
            res: tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                float,
                int,
                float,
                float,
            ],
        ) -> None:
            nonlocal step_arrived, step_co2_mg, step_co2_moto_mg, step_co2_car_mg, step_co2_bus_mg
            nonlocal step_fuel_mg, step_fuel_moto_mg, step_fuel_car_mg, step_fuel_bus_mg
            nonlocal step_fuel_ml, step_fuel_moto_ml, step_fuel_car_ml, step_fuel_bus_ml
            nonlocal step_cum_waiting_time, step_incoming_vehicle_steps, step_yellow_time_s
            (
                arr,
                c,
                cm,
                cc,
                cb,
                f_mg,
                fm_mg,
                fc_mg,
                fb_mg,
                f_ml,
                fm_ml,
                fc_ml,
                fb_ml,
                iw,
                iv,
                sy,
                mr,
            ) = res
            step_arrived += arr
            step_co2_mg += c
            step_co2_moto_mg += cm
            step_co2_car_mg += cc
            step_co2_bus_mg += cb
            step_fuel_mg += f_mg
            step_fuel_moto_mg += fm_mg
            step_fuel_car_mg += fc_mg
            step_fuel_bus_mg += fb_mg
            step_fuel_ml += f_ml
            step_fuel_moto_ml += fm_ml
            step_fuel_car_ml += fc_ml
            step_fuel_bus_ml += fb_ml
            step_cum_waiting_time += iw
            step_incoming_vehicle_steps += iv
            step_yellow_time_s += sy
            micro_rewards.append(mr)

        if action != self.current_action:
            yellow_phase_idx = self.ACTION_TO_YELLOW_PHASE[self.current_action]
            self.traci_conn.trafficlight.setPhase(self.tls_id, yellow_phase_idx)
            self.traci_conn.trafficlight.setPhaseDuration(self.tls_id, 100000.0)

            for _ in range(self.yellow_time):
                _accumulate(self._execute_micro_step())

            self.current_action = action
            green_phase_idx = self.ACTION_TO_GREEN_PHASE[self.current_action]
            self.traci_conn.trafficlight.setPhase(self.tls_id, green_phase_idx)
            self.traci_conn.trafficlight.setPhaseDuration(self.tls_id, 100000.0)
            self.current_phase_time = 0

            run_green_seconds = max(self.min_green_time, self.delta_time - self.yellow_time)
            for _ in range(run_green_seconds):
                _accumulate(self._execute_micro_step())
                self.current_phase_time += 1
        else:
            self.traci_conn.trafficlight.setPhaseDuration(self.tls_id, 100000.0)
            for _ in range(self.delta_time):
                _accumulate(self._execute_micro_step())
                self.current_phase_time += 1

        self.total_completed_trips += step_arrived
        self._sync_phase_from_sumo()

        step_dt_s = float(len(micro_rewards))
        step_reward_sum = float(sum(micro_rewards))
        step_reward_mean = step_reward_sum / max(step_dt_s, 1.0)
        step_discounted_reward = float(
            sum((self._gamma_1s ** k) * r_k for k, r_k in enumerate(micro_rewards))
        )

        step_metrics = {
            "step_arrived": step_arrived,
            "step_co2_mg": step_co2_mg,
            "step_co2_motorcycle_mg": step_co2_moto_mg,
            "step_co2_car_mg": step_co2_car_mg,
            "step_co2_bus_mg": step_co2_bus_mg,
            "step_fuel_mg": step_fuel_mg,
            "step_fuel_motorcycle_mg": step_fuel_moto_mg,
            "step_fuel_car_mg": step_fuel_car_mg,
            "step_fuel_bus_mg": step_fuel_bus_mg,
            "step_fuel_ml": step_fuel_ml,
            "step_fuel_motorcycle_ml": step_fuel_moto_ml,
            "step_fuel_car_ml": step_fuel_car_ml,
            "step_fuel_bus_ml": step_fuel_bus_ml,
            "step_cum_waiting_time": step_cum_waiting_time,
            "step_incoming_vehicle_steps": step_incoming_vehicle_steps,
            "step_yellow_time_s": step_yellow_time_s,
            "step_dt_s": step_dt_s,
            "step_reward_sum": step_reward_sum,
            "step_reward_mean": step_reward_mean,
            "step_discounted_reward": step_discounted_reward,
        }

        obs = self._compute_observation()
        reward = step_reward_mean
        terminated = False
        truncated = self.sim_step >= self.sim_max_time
        info = self._compute_info(step_metrics=step_metrics, is_terminal=terminated or truncated)

        return obs, reward, terminated, truncated, info

    def _compute_observation(self) -> np.ndarray:
        """Construct unified 32-dim movement-level observation vector (ATS 85m & RESCO 150m).

        Layout (invariant across 3x3 & 5x3):
          - obs[0:12]:  mean halting PCU per lane within 150m detector zone / 40.0
          - obs[12:24]: mean effective PCU per lane (halting + 0.75 * running) within 85m ATS zone / 30.0
          - obs[24:28]: one-hot active green action (4)
          - obs[28:31]: fleet ratios [moto_ratio, car_ratio, bus_ratio]
          - obs[31]:    normalized time in current green phase (t / 120.0)
        """
        lane_halting_pcu_det: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}
        lane_eff_pcu_ats: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}

        moto_count = 0
        car_count = 0
        bus_count = 0
        total_veh = 0

        if self._last_veh_subs:
            for vid, vals in self._last_veh_subs.items():
                if not vals:
                    continue
                lane_id = str(vals.get(tc.VAR_LANE_ID, ""))
                if lane_id not in self.INCOMING_LANE_SET:
                    continue
                total_veh += 1
                vtype = vals.get(tc.VAR_TYPE) or self._get_vehicle_vtype(vid)
                cls = _classify_vtype(vtype)
                pcu = _PCU_WEIGHTS[cls]
                if cls == "motorcycle":
                    moto_count += 1
                elif cls == "bus":
                    bus_count += 1
                else:
                    car_count += 1

                speed = float(vals.get(tc.VAR_SPEED, 0.0))
                lane_pos = float(vals.get(tc.VAR_LANEPOSITION, 0.0))
                lane_len = self._lane_lengths.get(lane_id, 400.0)
                dist_to_stop = max(0.0, lane_len - lane_pos)

                if dist_to_stop <= self.DETECTOR_RANGE_M and speed < 0.1:
                    lane_halting_pcu_det[lane_id] += pcu
                if dist_to_stop <= self.EFFECTIVE_RANGE_M:
                    lane_eff_pcu_ats[lane_id] += pcu if speed < 0.1 else 0.75 * pcu
        elif self.sim_step > 0:
            for lane_id in self.INCOMING_LANES:
                lane_len = self._lane_lengths.get(lane_id, 400.0)
                for vid in self.traci_conn.lane.getLastStepVehicleIDs(lane_id):
                    total_veh += 1
                    cls = _classify_vtype(self._get_vehicle_vtype(vid))
                    pcu = _PCU_WEIGHTS[cls]
                    if cls == "motorcycle":
                        moto_count += 1
                    elif cls == "bus":
                        bus_count += 1
                    else:
                        car_count += 1
                    speed = float(self.traci_conn.vehicle.getSpeed(vid))
                    lane_pos = float(self.traci_conn.vehicle.getLanePosition(vid))
                    dist_to_stop = max(0.0, lane_len - lane_pos)
                    if dist_to_stop <= self.DETECTOR_RANGE_M and speed < 0.1:
                        lane_halting_pcu_det[lane_id] += pcu
                    if dist_to_stop <= self.EFFECTIVE_RANGE_M:
                        lane_eff_pcu_ats[lane_id] += pcu if speed < 0.1 else 0.75 * pcu

        queues: list[float] = []
        eff_demands: list[float] = []
        for movement in BaseTrafficController.ORDERED_MOVEMENTS:
            group = self.MOVEMENT_LANE_GROUPS[movement]
            n_lanes = float(max(len(group), 1))
            mean_q_pcu = sum(lane_halting_pcu_det.get(lane, 0.0) for lane in group) / n_lanes
            mean_eff_pcu = sum(lane_eff_pcu_ats.get(lane, 0.0) for lane in group) / n_lanes
            queues.append(mean_q_pcu / self.OBS_QUEUE_PCU_SCALE)
            eff_demands.append(mean_eff_pcu / self.OBS_EFFECTIVE_PCU_SCALE)

        # 24..27: One-hot vector of current active green action (size 4)
        one_hot_phase = [0.0] * 4
        one_hot_phase[self.current_action] = 1.0

        # 28..30: Fleet ratios [moto_ratio, car_ratio, bus_ratio]
        if total_veh > 0:
            moto_ratio = float(moto_count / total_veh)
            car_ratio = float(car_count / total_veh)
            bus_ratio = float(bus_count / total_veh)
        else:
            moto_ratio, car_ratio, bus_ratio = 0.70, 0.25, 0.05

        # 31: Normalized time in current green phase (capped at 120s)
        phase_time_norm = min(float(self.current_phase_time) / 120.0, 1.0)

        features = (
            queues
            + eff_demands
            + one_hot_phase
            + [moto_ratio, car_ratio, bus_ratio, phase_time_norm]
        )
        return np.clip(np.array(features, dtype=np.float32), 0.0, 1.0)

    def _compute_reward(self) -> float:
        """Fallback instantaneous reward snapshot (used only outside micro-step integration)."""
        total_queue = 0.0
        total_wait = 0.0
        for lane in self.CONTROLLED_INCOMING_LANES:
            total_queue += float(self.traci_conn.lane.getLastStepHaltingNumber(lane))
            total_wait += float(self.traci_conn.lane.getWaitingTime(lane))
        pending_backlog = float(len(self._due_not_departed))
        reward = -(
            total_queue
            + 0.1 * (total_wait / max(len(self.INCOMING_LANES), 1))
            + 0.25 * pending_backlog
        )
        return float(reward)

    def _compute_info(
        self, step_metrics: dict[str, Any] | None = None, is_terminal: bool = False
    ) -> dict[str, Any]:
        """Extract comprehensive telemetry metrics for benchmarking and control."""
        fast_mode = self.fast_train_mode
        lane_queues: dict[str, int] = {}
        lane_queues_pcu: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}
        lane_effective_pcu: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}
        lane_total_pcu: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}
        lane_incoming_counts: dict[str, int] = {lane: 0 for lane in self.INCOMING_LANES}
        lane_queue_lengths_m: dict[str, float] = {lane: 0.0 for lane in self.INCOMING_LANES}
        lane_occupancies: dict[str, float] = {}
        lane_waiting_times: dict[str, float] = {}
        lane_vehicle_counts: dict[str, int] = {}

        outflow_lane_counts: dict[str, int] = {lane: 0 for lane in self.OUTGOING_LANES}
        outflow_lane_pcu: dict[str, float] = {lane: 0.0 for lane in self.OUTGOING_LANES}

        total_queue_veh = 0
        total_waiting_time = 0.0
        active_motorcycles = 0
        active_cars = 0
        active_buses = 0
        inst_co2_total = 0.0
        inst_fuel_total_mg = 0.0
        inst_fuel_total_ml = 0.0

        lane_subs = self._last_lane_subs
        for lane in self.INCOMING_LANES:
            lsub = lane_subs.get(lane)
            if lsub is not None:
                q_cnt = int(lsub.get(tc.LAST_STEP_VEHICLE_HALTING_NUMBER, 0))
                occ = float(lsub.get(tc.LAST_STEP_OCCUPANCY, 0.0))
                wait = float(lsub.get(tc.VAR_WAITING_TIME, 0.0))
                v_cnt = int(lsub.get(tc.LAST_STEP_VEHICLE_NUMBER, 0))
            else:
                q_cnt = int(self.traci_conn.lane.getLastStepHaltingNumber(lane))
                occ = float(self.traci_conn.lane.getLastStepOccupancy(lane))
                wait = float(self.traci_conn.lane.getWaitingTime(lane))
                v_cnt = int(self.traci_conn.lane.getLastStepVehicleNumber(lane))

            lane_queues[lane] = q_cnt
            lane_occupancies[lane] = occ
            lane_waiting_times[lane] = wait
            lane_vehicle_counts[lane] = v_cnt
            total_queue_veh += q_cnt
            total_waiting_time += wait

        for vid, vals in self._last_veh_subs.items():
            if not vals:
                continue
            lane_id = str(vals.get(tc.VAR_LANE_ID, ""))
            vtype = vals.get(tc.VAR_TYPE) or self._get_vehicle_vtype(vid)
            cls = _classify_vtype(vtype)
            pcu = _PCU_WEIGHTS[cls]

            if lane_id in self.INCOMING_LANE_SET:
                speed = float(vals.get(tc.VAR_SPEED, 0.0))

                if not fast_mode:
                    co2_val = float(vals.get(tc.VAR_CO2EMISSION, 0.0))
                    fuel_val_mg = float(vals.get(tc.VAR_FUELCONSUMPTION, 0.0))
                    inst_co2_total += co2_val
                    inst_fuel_total_mg += fuel_val_mg
                    inst_fuel_total_ml += fuel_val_mg / _FUEL_DENSITY_MG_PER_ML[cls]

                if cls == "motorcycle":
                    active_motorcycles += 1
                elif cls == "bus":
                    active_buses += 1
                else:
                    active_cars += 1

                lane_incoming_counts[lane_id] += 1
                lane_total_pcu[lane_id] += pcu
                lane_pos = float(vals.get(tc.VAR_LANEPOSITION, 0.0))
                dist_to_stop = max(0.0, self._lane_lengths.get(lane_id, 400.0) - lane_pos)
                if speed < 0.1:
                    lane_queues_pcu[lane_id] += pcu
                    if dist_to_stop <= self.EFFECTIVE_RANGE_M:
                        lane_effective_pcu[lane_id] += pcu
                    if not fast_mode:
                        length, min_gap = self._get_vtype_dimensions(vid, vtype)
                        lane_queue_lengths_m[lane_id] += length + min_gap
                elif dist_to_stop <= self.EFFECTIVE_RANGE_M:
                    lane_effective_pcu[lane_id] += 0.75 * pcu
            elif not fast_mode and lane_id in self.OUTGOING_LANE_SET:
                outflow_lane_counts[lane_id] += 1
                outflow_lane_pcu[lane_id] += pcu

        total_queue_pcu = 0.0
        total_queue_m = 0.0
        for lane in self.INCOMING_LANES:
            lane_queues_pcu[lane] = round(lane_queues_pcu[lane], 2)
            lane_effective_pcu[lane] = round(lane_effective_pcu[lane], 2)
            lane_total_pcu[lane] = round(lane_total_pcu[lane], 2)
            total_queue_pcu += lane_queues_pcu[lane]
            if not fast_mode:
                lane_queue_lengths_m[lane] = round(lane_queue_lengths_m[lane], 2)
                total_queue_m += lane_queue_lengths_m[lane]

        if not fast_mode:
            for lane in self.OUTGOING_LANES:
                outflow_lane_pcu[lane] = round(outflow_lane_pcu[lane], 2)

        if not fast_mode or is_terminal:
            collisions = self.traci_conn.simulation.getCollidingVehiclesNumber()
            teleports = self.traci_conn.simulation.getStartingTeleportNumber()
            pending_vehicles = max(
                0,
                int(self.traci_conn.simulation.getMinExpectedNumber())
                - len(self.traci_conn.vehicle.getIDList()),
            )
        else:
            collisions = 0
            teleports = 0
            pending_vehicles = 0

        sumo_phase = int(self.traci_conn.trafficlight.getPhase(self.tls_id))
        pending_vehicles_end = len(self._due_not_departed)
        sim_time_now = float(self.sim_step)
        departed_count = len(self._micro_vehicle_records)
        total_due_count = departed_count + pending_vehicles_end
        if total_due_count > 0 and (not fast_mode or is_terminal):
            departed_depart_delay = sum(
                float(rec.get("depart_delay", 0.0))
                for rec in self._micro_vehicle_records.values()
            )
            departed_accum_wait = sum(
                float(rec.get("accum_wait", 0.0))
                for rec in self._micro_vehicle_records.values()
            )
            departed_time_loss = sum(
                float(rec.get("time_loss", 0.0))
                for rec in self._micro_vehicle_records.values()
            )
            backlog_delay = sum(
                max(0.0, sim_time_now - d) for d in self._due_not_departed.values()
            )
            mean_depart_delay_s = (departed_depart_delay + backlog_delay) / float(total_due_count)
            system_avg_wait_s = (
                departed_accum_wait + departed_depart_delay + backlog_delay
            ) / float(total_due_count)
            system_total_delay_s = (
                departed_time_loss + departed_depart_delay + backlog_delay
            ) / float(total_due_count)
        else:
            mean_depart_delay_s = 0.0
            system_avg_wait_s = 0.0
            system_total_delay_s = 0.0

        effective_green_ratio = (
            max(0.0, 1.0 - (self.total_yellow_time_s / float(self.sim_step)))
            if self.sim_step > 0
            else 1.0
        )

        if step_metrics is not None:
            step_arrived = int(step_metrics.get("step_arrived", 0))
            step_co2 = float(step_metrics.get("step_co2_mg", 0.0))
            step_co2_moto = float(step_metrics.get("step_co2_motorcycle_mg", 0.0))
            step_co2_car = float(step_metrics.get("step_co2_car_mg", 0.0))
            step_co2_bus = float(step_metrics.get("step_co2_bus_mg", 0.0))
            step_fuel_mg = float(step_metrics.get("step_fuel_mg", 0.0))
            step_fuel_moto_mg = float(step_metrics.get("step_fuel_motorcycle_mg", 0.0))
            step_fuel_car_mg = float(step_metrics.get("step_fuel_car_mg", 0.0))
            step_fuel_bus_mg = float(step_metrics.get("step_fuel_bus_mg", 0.0))
            step_fuel = float(step_metrics.get("step_fuel_ml", 0.0))
            step_fuel_moto = float(step_metrics.get("step_fuel_motorcycle_ml", 0.0))
            step_fuel_car = float(step_metrics.get("step_fuel_car_ml", 0.0))
            step_fuel_bus = float(step_metrics.get("step_fuel_bus_ml", 0.0))
            step_cum_waiting_time = float(step_metrics.get("step_cum_waiting_time", 0.0))
            step_incoming_vehicle_steps = int(step_metrics.get("step_incoming_vehicle_steps", 0))
            step_yellow_time_s = float(step_metrics.get("step_yellow_time_s", 0.0))
            step_dt_s = float(step_metrics.get("step_dt_s", 0.0))
            step_reward_sum = float(step_metrics.get("step_reward_sum", 0.0))
            step_reward_mean = float(step_metrics.get("step_reward_mean", 0.0))
            step_discounted_reward = float(step_metrics.get("step_discounted_reward", 0.0))
        else:
            step_arrived = 0
            step_co2 = 0.0
            step_co2_moto = 0.0
            step_co2_car = 0.0
            step_co2_bus = 0.0
            step_fuel_mg = 0.0
            step_fuel_moto_mg = 0.0
            step_fuel_car_mg = 0.0
            step_fuel_bus_mg = 0.0
            step_fuel = 0.0
            step_fuel_moto = 0.0
            step_fuel_car = 0.0
            step_fuel_bus = 0.0
            step_cum_waiting_time = 0.0
            step_incoming_vehicle_steps = 0
            step_yellow_time_s = 0.0
            step_dt_s = 0.0
            step_reward_sum = 0.0
            step_reward_mean = 0.0
            step_discounted_reward = 0.0

        return {
            "step_time": self.sim_step,
            "step_dt_s": step_dt_s,
            "step_reward_sum": round(step_reward_sum, 6),
            "step_reward_mean": round(step_reward_mean, 6),
            "step_discounted_reward": round(step_discounted_reward, 6),
            "current_action": self.current_action,
            "sumo_phase": sumo_phase,
            "current_phase_name": self.phase_names[self.current_action],
            "signal_mode": self.signal_mode,
            "program_id": self.program_id,
            "phase_switch_count": self.phase_switch_count,
            "total_yellow_time_s": round(self.total_yellow_time_s, 2),
            "step_yellow_time_s": round(step_yellow_time_s, 2),
            "effective_green_ratio": round(effective_green_ratio, 4),
            "total_queue": total_queue_veh,
            "total_queue_pcu": round(total_queue_pcu, 2),
            "total_queue_m": round(total_queue_m, 2),
            "total_waiting_time": round(total_waiting_time, 2),
            "step_cum_waiting_time": round(step_cum_waiting_time, 2),
            "step_incoming_vehicle_steps": step_incoming_vehicle_steps,
            "pending_vehicles": pending_vehicles,
            "pending_vehicles_end": pending_vehicles_end,
            "mean_depart_delay_s": round(mean_depart_delay_s, 2),
            "system_avg_wait_s": round(system_avg_wait_s, 2),
            "system_total_delay_s": round(system_total_delay_s, 2),
            "phase_red_wait_s": [round(x, 1) for x in self._phase_red_wait_s],
            "step_arrived": step_arrived,
            "throughput": self.total_completed_trips,
            "arrived_vehicles": self.total_completed_trips,
            "completed_trips": self.total_completed_trips,
            "active_motorcycles": active_motorcycles,
            "active_cars": active_cars,
            "active_buses": active_buses,
            "step_co2_mg": round(step_co2, 2),
            "step_co2_motorcycle_mg": round(step_co2_moto, 2),
            "step_co2_car_mg": round(step_co2_car, 2),
            "step_co2_bus_mg": round(step_co2_bus, 2),
            "step_fuel_mg": round(step_fuel_mg, 2),
            "step_fuel_motorcycle_mg": round(step_fuel_moto_mg, 2),
            "step_fuel_car_mg": round(step_fuel_car_mg, 2),
            "step_fuel_bus_mg": round(step_fuel_bus_mg, 2),
            "step_fuel_ml": round(step_fuel, 2),
            "step_fuel_motorcycle_ml": round(step_fuel_moto, 2),
            "step_fuel_car_ml": round(step_fuel_car, 2),
            "step_fuel_bus_ml": round(step_fuel_bus, 2),
            "co2_emission_mg": round(step_co2, 2),
            "co2_motorcycle_mg": round(step_co2_moto, 2),
            "co2_car_mg": round(step_co2_car, 2),
            "co2_bus_mg": round(step_co2_bus, 2),
            "fuel_consumption_mg": round(step_fuel_mg, 2),
            "fuel_motorcycle_mg": round(step_fuel_moto_mg, 2),
            "fuel_car_mg": round(step_fuel_car_mg, 2),
            "fuel_bus_mg": round(step_fuel_bus_mg, 2),
            "fuel_consumption_ml": round(step_fuel, 2),
            "fuel_motorcycle_ml": round(step_fuel_moto, 2),
            "fuel_car_ml": round(step_fuel_car, 2),
            "fuel_bus_ml": round(step_fuel_bus, 2),
            "inst_co2_emission_mg": round(inst_co2_total, 2),
            "inst_fuel_consumption_mg": round(inst_fuel_total_mg, 2),
            "inst_fuel_consumption_ml": round(inst_fuel_total_ml, 2),
            "collisions": collisions,
            "teleports": teleports,
            "lane_queues": lane_queues,
            "lane_queues_pcu": lane_queues_pcu,
            "lane_effective_pcu": lane_effective_pcu,
            "lane_total_pcu": lane_total_pcu,
            "lane_incoming_counts": lane_incoming_counts,
            "lane_queue_lengths_m": lane_queue_lengths_m,
            "lane_occupancies": lane_occupancies,
            "lane_waiting_times": lane_waiting_times,
            "lane_vehicle_counts": lane_vehicle_counts,
            "outflow_lane_counts": outflow_lane_counts,
            "outflow_lane_pcu": outflow_lane_pcu,
        }

    def close(self) -> None:
        """Cleanly terminate TraCI connection and prevent orphaned SUMO processes."""
        if getattr(self, "is_running", False) and getattr(self, "traci_conn", None) is not None:
            try:
                self.traci_conn.close()
            except traci.exceptions.TraCIException as exc:
                logger.debug("TraCI close raised %s", exc)
            self.traci_conn = None
            self.is_running = False

    def __del__(self):
        self.close()
