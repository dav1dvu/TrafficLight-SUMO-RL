"""Gymnasium Environment Wrapper for 4-Way Mixed Traffic SUMO Intersection.
Asymmetric 5x2 geometry with Right Turn On Red (RTOR) and 3-class mixed fleet
(80% motorcycle, 15% car, 5% bus).
Inherits design principles from LucasAlegre/sumo-rl and AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control.
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Ensure SUMO_HOME tools are in sys.path
if "SUMO_HOME" in os.environ:
    tools_path = os.path.join(os.environ["SUMO_HOME"], "tools")
    if tools_path not in sys.path:
        sys.path.append(tools_path)

import sumolib
import traci
import traci.constants as tc


_VEHICLE_SUB_VARS: List[int] = [
    tc.VAR_CO2EMISSION,
    tc.VAR_FUELCONSUMPTION,
    tc.VAR_ACCUMULATED_WAITING_TIME,
    tc.VAR_TIMELOSS,
    tc.VAR_SPEED,
    tc.VAR_TYPE,
]


_PCU_WEIGHTS: Dict[str, float] = {
    "motorcycle": 0.25,
    "car": 1.0,
    "bus": 2.0,
}

_DEFAULT_VTYPE_DIMENSIONS: Dict[str, Tuple[float, float]] = {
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
    """Gymnasium environment wrapping an isolated 4-way 5x2 Mixed Traffic SUMO intersection.

    Features:
      - 4-approach 90-degree intersection (N/S 5 lanes, E/W 2 lanes, 400m branches).
      - Mixed traffic fleet (80% motorcycle, 15% car, 5% bus) with SL2015 sublane model.
      - 4 Discrete Actions (0: NS_STRAIGHT, 1: NS_LEFT, 2: EAST_ALL, 3: WEST_ALL).
      - RTOR ('s' state) on right-turn links [0, 5, 9, 14] during red phases.
      - Standard 3-second yellow transition and 15-second minimum green time.
      - 36-dimensional continuous observation vector (14 queues, 14 occupancies, 4 phase, 3 fleet ratios, 1 phase time).
      - Rich telemetry metrics: waiting times, time_loss, queue_m, PCU queues/outflows, 3-class CO2/fuel.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    # Signal mapping in intersection.tll.xml (8 phases total)
    ACTION_TO_GREEN_PHASE: Dict[int, int] = {
        0: 0,  # NS_STRAIGHT Green
        1: 2,  # NS_LEFT Green
        2: 4,  # EAST_ALL Green (Split-Phasing)
        3: 6,  # WEST_ALL Green (Split-Phasing)
    }

    ACTION_TO_YELLOW_PHASE: Dict[int, int] = {
        0: 1,  # NS_STRAIGHT Yellow (3s)
        1: 3,  # NS_LEFT Yellow (3s)
        2: 5,  # EAST_ALL Yellow (3s)
        3: 7,  # WEST_ALL Yellow (3s)
    }

    PHASE_NAMES: Dict[int, str] = {
        0: "NS_STRAIGHT",
        1: "NS_LEFT",
        2: "EAST_ALL",
        3: "WEST_ALL",
    }

    INCOMING_LANES: List[str] = [
        "N2J0_0", "N2J0_1", "N2J0_2", "N2J0_3", "N2J0_4",
        "S2J0_0", "S2J0_1", "S2J0_2", "S2J0_3", "S2J0_4",
        "E2J0_0", "E2J0_1",
        "W2J0_0", "W2J0_1",
    ]

    OUTGOING_LANES: List[str] = [
        "J02N_0", "J02N_1", "J02N_2", "J02N_3", "J02N_4",
        "J02S_0", "J02S_1", "J02S_2", "J02S_3", "J02S_4",
        "J02E_0", "J02E_1",
        "J02W_0", "J02W_1",
    ]

    def __init__(
        self,
        net_file: str = "net/intersection.net.xml",
        route_file: str = "scenarios/scenario_normal.rou.xml",
        add_file: str = "net/mixed_vehicles.add.xml",
        tls_id: str = "J0",
        use_gui: bool = False,
        use_libsumo: bool = False,
        sim_max_time: int = 3600,
        delta_time: int = 5,
        yellow_time: int = 3,
        min_green_time: int = 15,
        lateral_resolution: float = 0.8,
        seed: Optional[int] = 42,
        gui_delay: Optional[float] = None,
    ):
        super().__init__()

        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.net_file = os.path.normpath(os.path.join(self.project_dir, net_file))
        self.route_file = os.path.normpath(os.path.join(self.project_dir, route_file))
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

        # 4 Discrete Actions: 0: NS_STRAIGHT, 1: NS_LEFT, 2: EAST_ALL, 3: WEST_ALL
        self.action_space = spaces.Discrete(4)

        # Observation Space (Box of shape 36, bounded in [0, 1]):
        # - 14 normalized queue counts on incoming lanes (queue / 60.0)
        # - 14 lane occupancy / densities on incoming lanes (occupancy / 100.0)
        # - 4 one-hot encoded vector of current active green phase
        # - 3 fleet ratios [moto_ratio, car_ratio, bus_ratio]
        # - 1 normalized time in current green phase (time / 60.0)
        obs_dim = len(self.INCOMING_LANES) * 2 + 4 + 3 + 1  # 36 features
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # Internal State Tracking
        self.current_action: int = 0
        self.current_phase_time: int = 0
        self.sim_step: int = 0
        self.traci_conn: Any = None
        self.label: str = f"sumo_env_{os.getpid()}"
        self.is_running: bool = False

        # Cumulative Metrics
        self.total_completed_trips: int = 0
        self.total_accumulated_delay: float = 0.0
        self._vehicle_type_cache: Dict[str, str] = {}
        self._vtype_dim_cache: Dict[str, Tuple[float, float]] = dict(_DEFAULT_VTYPE_DIMENSIONS)
        self._latest_veh_telemetry: Dict[str, Tuple[str, float, float, float]] = {}
        self._micro_vehicle_records: Dict[str, Dict[str, Any]] = {}

    def _resolve_scenario_path(self, scenario: str) -> str:
        """Resolve a scenario name or file path to an absolute path."""
        if os.path.exists(scenario):
            return os.path.abspath(scenario)
        candidate = os.path.join(self.project_dir, "scenarios", f"scenario_{scenario}.rou.xml")
        if os.path.exists(candidate):
            return candidate
        candidate_direct = os.path.join(self.project_dir, "scenarios", scenario)
        if os.path.exists(candidate_direct):
            return candidate_direct
        raise FileNotFoundError(f"Route file not found for scenario: '{scenario}'")

    def _build_sumo_cmd(self, seed: Optional[int] = None) -> List[str]:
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
            "--waiting-time-memory", "1000",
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

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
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
        self._vehicle_type_cache.clear()
        self._latest_veh_telemetry.clear()
        self._micro_vehicle_records.clear()

        self.traci_conn.trafficlight.setPhase(
            self.tls_id, self.ACTION_TO_GREEN_PHASE[self.current_action]
        )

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
            except Exception:
                vtype = "vType_car"
        return vtype

    def _get_vtype_dimensions(self, vid: str, vtype: str) -> Tuple[float, float]:
        """Return (length, minGap) for a vehicle type, cached per vtype."""
        dims = self._vtype_dim_cache.get(vtype)
        if dims is None:
            try:
                length = float(self.traci_conn.vehicle.getLength(vid))
                min_gap = float(self.traci_conn.vehicle.getMinGap(vid))
                dims = (length, min_gap)
                self._vtype_dim_cache[vtype] = dims
            except Exception:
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
        except Exception:
            pass
        return "UNKNOWN"

    def get_vehicle_records(self) -> Dict[str, Dict[str, Any]]:
        """Return per-vehicle telemetry accumulated at 1-second micro-steps."""
        return dict(self._micro_vehicle_records)

    def _execute_micro_step(
        self,
    ) -> Tuple[int, float, float, float, float, float, float, float, float, float, int]:
        """Execute a single 1-second SUMO simulation step and collect micro-step telemetry."""
        self.traci_conn.simulationStep()
        self.sim_step += 1

        for vid in self.traci_conn.simulation.getDepartedIDList():
            self.traci_conn.vehicle.subscribe(vid, _VEHICLE_SUB_VARS)

        arrived_ids = self.traci_conn.simulation.getArrivedIDList()
        arrived = len(arrived_ids)
        for vid in arrived_ids:
            self._latest_veh_telemetry.pop(vid, None)
            if vid in self._micro_vehicle_records:
                self._micro_vehicle_records[vid]["arrived"] = True

        incoming_wait_s = 0.0
        incoming_veh_count = 0
        for lane in self.INCOMING_LANES:
            incoming_wait_s += float(self.traci_conn.lane.getWaitingTime(lane))
            incoming_veh_count += int(self.traci_conn.lane.getLastStepVehicleNumber(lane))

        co2_total = 0.0
        co2_moto = 0.0
        co2_car = 0.0
        co2_bus = 0.0
        fuel_total = 0.0
        fuel_moto = 0.0
        fuel_car = 0.0
        fuel_bus = 0.0

        sub_results = self.traci_conn.vehicle.getAllSubscriptionResults()
        sim_time_now = float(self.sim_step)
        for vid, vals in sub_results.items():
            if not vals:
                continue
            vtype = vals.get(tc.VAR_TYPE) or self._get_vehicle_vtype(vid)
            self._vehicle_type_cache[vid] = vtype

            co2_val = float(vals.get(tc.VAR_CO2EMISSION, 0.0))
            fuel_val = float(vals.get(tc.VAR_FUELCONSUMPTION, 0.0))
            accum_wait = float(vals.get(tc.VAR_ACCUMULATED_WAITING_TIME, 0.0))
            time_loss = float(vals.get(tc.VAR_TIMELOSS, 0.0))
            speed = float(vals.get(tc.VAR_SPEED, 0.0))

            self._latest_veh_telemetry[vid] = (vtype, co2_val, fuel_val, speed)

            rec = self._micro_vehicle_records.get(vid)
            if rec is None:
                rec = {
                    "depart": sim_time_now,
                    "accum_wait": 0.0,
                    "time_loss": 0.0,
                    "last_seen": sim_time_now,
                    "direction": self._resolve_vehicle_direction(vid),
                    "arrived": False,
                }
                self._micro_vehicle_records[vid] = rec

            rec["accum_wait"] = accum_wait
            rec["time_loss"] = time_loss
            rec["last_seen"] = sim_time_now

            co2_total += co2_val
            fuel_total += fuel_val

            cls = _classify_vtype(vtype)
            if cls == "motorcycle":
                co2_moto += co2_val
                fuel_moto += fuel_val
            elif cls == "bus":
                co2_bus += co2_val
                fuel_bus += fuel_val
            else:
                co2_car += co2_val
                fuel_car += fuel_val

        return (
            arrived,
            co2_total,
            co2_moto,
            co2_car,
            co2_bus,
            fuel_total,
            fuel_moto,
            fuel_car,
            fuel_bus,
            incoming_wait_s,
            incoming_veh_count,
        )

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Advance the simulation by delta_time seconds with yellow transition if phase changes."""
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
        step_fuel_ml = 0.0
        step_fuel_moto_ml = 0.0
        step_fuel_car_ml = 0.0
        step_fuel_bus_ml = 0.0
        step_cum_waiting_time = 0.0
        step_incoming_vehicle_steps = 0

        def _accumulate(res: Tuple[int, float, float, float, float, float, float, float, float, float, int]) -> None:
            nonlocal step_arrived, step_co2_mg, step_co2_moto_mg, step_co2_car_mg, step_co2_bus_mg
            nonlocal step_fuel_ml, step_fuel_moto_ml, step_fuel_car_ml, step_fuel_bus_ml
            nonlocal step_cum_waiting_time, step_incoming_vehicle_steps
            arr, c, cm, cc, cb, f, fm, fc, fb, iw, iv = res
            step_arrived += arr
            step_co2_mg += c
            step_co2_moto_mg += cm
            step_co2_car_mg += cc
            step_co2_bus_mg += cb
            step_fuel_ml += f
            step_fuel_moto_ml += fm
            step_fuel_car_ml += fc
            step_fuel_bus_ml += fb
            step_cum_waiting_time += iw
            step_incoming_vehicle_steps += iv

        if action != self.current_action:
            yellow_phase_idx = self.ACTION_TO_YELLOW_PHASE[self.current_action]
            self.traci_conn.trafficlight.setPhase(self.tls_id, yellow_phase_idx)

            for _ in range(self.yellow_time):
                _accumulate(self._execute_micro_step())

            self.current_action = action
            green_phase_idx = self.ACTION_TO_GREEN_PHASE[self.current_action]
            self.traci_conn.trafficlight.setPhase(self.tls_id, green_phase_idx)
            self.current_phase_time = 0

            run_green_seconds = max(self.min_green_time, self.delta_time - self.yellow_time)
            for _ in range(run_green_seconds):
                _accumulate(self._execute_micro_step())
                self.current_phase_time += 1
        else:
            for _ in range(self.delta_time):
                _accumulate(self._execute_micro_step())
                self.current_phase_time += 1

        self.total_completed_trips += step_arrived

        step_metrics = {
            "step_arrived": step_arrived,
            "step_co2_mg": step_co2_mg,
            "step_co2_motorcycle_mg": step_co2_moto_mg,
            "step_co2_car_mg": step_co2_car_mg,
            "step_co2_bus_mg": step_co2_bus_mg,
            "step_fuel_ml": step_fuel_ml,
            "step_fuel_motorcycle_ml": step_fuel_moto_ml,
            "step_fuel_car_ml": step_fuel_car_ml,
            "step_fuel_bus_ml": step_fuel_bus_ml,
            "step_cum_waiting_time": step_cum_waiting_time,
            "step_incoming_vehicle_steps": step_incoming_vehicle_steps,
        }

        obs = self._compute_observation()
        reward = self._compute_reward()
        info = self._compute_info(step_metrics=step_metrics)

        terminated = self.sim_step >= self.sim_max_time
        truncated = False

        return obs, reward, terminated, truncated, info

    def _compute_observation(self) -> np.ndarray:
        """Construct normalized 36-dim observation vector."""
        # 0..13: Normalized Queues on 14 incoming lanes (capacity ~60 veh on 400m branch)
        queues = [
            float(self.traci_conn.lane.getLastStepHaltingNumber(lane)) / 60.0
            for lane in self.INCOMING_LANES
        ]

        # 14..27: Densities (Occupancy in [0, 1]) on 14 incoming lanes
        densities = [
            float(self.traci_conn.lane.getLastStepOccupancy(lane)) / 100.0
            for lane in self.INCOMING_LANES
        ]

        # 28..31: One-hot vector of current active green action (size 4)
        one_hot_phase = [0.0] * 4
        one_hot_phase[self.current_action] = 1.0

        # 32..34: Fleet ratios [moto_ratio, car_ratio, bus_ratio]
        moto_count = 0
        car_count = 0
        bus_count = 0
        total_veh = 0
        for lane in self.INCOMING_LANES:
            veh_ids = self.traci_conn.lane.getLastStepVehicleIDs(lane)
            for vid in veh_ids:
                total_veh += 1
                cls = _classify_vtype(self._get_vehicle_vtype(vid))
                if cls == "motorcycle":
                    moto_count += 1
                elif cls == "bus":
                    bus_count += 1
                else:
                    car_count += 1

        if total_veh > 0:
            moto_ratio = float(moto_count / total_veh)
            car_ratio = float(car_count / total_veh)
            bus_ratio = float(bus_count / total_veh)
        else:
            moto_ratio, car_ratio, bus_ratio = 0.80, 0.15, 0.05

        # 35: Normalized time in current green phase (capped at 60s)
        phase_time_norm = min(float(self.current_phase_time) / 60.0, 1.0)

        features = (
            queues
            + densities
            + one_hot_phase
            + [moto_ratio, car_ratio, bus_ratio, phase_time_norm]
        )
        return np.clip(np.array(features, dtype=np.float32), 0.0, 1.0)

    def _compute_reward(self) -> float:
        """Compute standard negative queue and delay penalty reward."""
        total_queue = 0.0
        total_wait = 0.0
        for lane in self.INCOMING_LANES:
            total_queue += float(self.traci_conn.lane.getLastStepHaltingNumber(lane))
            total_wait += float(self.traci_conn.lane.getWaitingTime(lane))

        reward = -(total_queue + 0.1 * (total_wait / max(len(self.INCOMING_LANES), 1)))
        return float(reward)

    def _compute_info(
        self, step_metrics: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """Extract comprehensive telemetry metrics for benchmarking and control."""
        lane_queues: Dict[str, int] = {}
        lane_queues_pcu: Dict[str, float] = {}
        lane_queue_lengths_m: Dict[str, float] = {}
        lane_occupancies: Dict[str, float] = {}
        lane_waiting_times: Dict[str, float] = {}
        lane_vehicle_counts: Dict[str, int] = {}

        total_queue_veh = 0
        total_queue_pcu = 0.0
        total_queue_m = 0.0
        total_waiting_time = 0.0

        active_motorcycles = 0
        active_cars = 0
        active_buses = 0
        inst_co2_total = 0.0
        inst_fuel_total = 0.0

        for lane in self.INCOMING_LANES:
            q_cnt = self.traci_conn.lane.getLastStepHaltingNumber(lane)
            occ = self.traci_conn.lane.getLastStepOccupancy(lane)
            wait = self.traci_conn.lane.getWaitingTime(lane)
            veh_ids = self.traci_conn.lane.getLastStepVehicleIDs(lane)

            lane_queues[lane] = q_cnt
            lane_occupancies[lane] = occ
            lane_waiting_times[lane] = wait
            lane_vehicle_counts[lane] = len(veh_ids)
            total_queue_veh += q_cnt
            total_waiting_time += wait

            lane_pcu = 0.0
            lane_m = 0.0

            for vid in veh_ids:
                cached = self._latest_veh_telemetry.get(vid)
                if cached is not None:
                    vtype, co2_val, fuel_val, speed = cached
                else:
                    vtype = self._get_vehicle_vtype(vid)
                    try:
                        co2_val = float(self.traci_conn.vehicle.getCO2Emission(vid))
                        fuel_val = float(self.traci_conn.vehicle.getFuelConsumption(vid))
                        speed = float(self.traci_conn.vehicle.getSpeed(vid))
                    except Exception:
                        continue
                cls = _classify_vtype(vtype)

                inst_co2_total += co2_val
                inst_fuel_total += fuel_val

                if cls == "motorcycle":
                    active_motorcycles += 1
                elif cls == "bus":
                    active_buses += 1
                else:
                    active_cars += 1

                if speed < 0.1:
                    lane_pcu += _PCU_WEIGHTS[cls]
                    length, min_gap = self._get_vtype_dimensions(vid, vtype)
                    lane_m += length + min_gap

            lane_queues_pcu[lane] = round(lane_pcu, 2)
            lane_queue_lengths_m[lane] = round(lane_m, 2)
            total_queue_pcu += lane_pcu
            total_queue_m += lane_m

        outflow_lane_counts: Dict[str, int] = {}
        outflow_lane_pcu: Dict[str, float] = {}
        for lane in self.OUTGOING_LANES:
            veh_ids = self.traci_conn.lane.getLastStepVehicleIDs(lane)
            outflow_lane_counts[lane] = len(veh_ids)
            out_pcu = 0.0
            for vid in veh_ids:
                cls = _classify_vtype(self._get_vehicle_vtype(vid))
                out_pcu += _PCU_WEIGHTS[cls]
            outflow_lane_pcu[lane] = round(out_pcu, 2)

        collisions = self.traci_conn.simulation.getCollidingVehiclesNumber()
        teleports = self.traci_conn.simulation.getStartingTeleportNumber()

        if step_metrics is not None:
            step_arrived = int(step_metrics.get("step_arrived", 0))
            step_co2 = float(step_metrics.get("step_co2_mg", 0.0))
            step_co2_moto = float(step_metrics.get("step_co2_motorcycle_mg", 0.0))
            step_co2_car = float(step_metrics.get("step_co2_car_mg", 0.0))
            step_co2_bus = float(step_metrics.get("step_co2_bus_mg", 0.0))
            step_fuel = float(step_metrics.get("step_fuel_ml", 0.0))
            step_fuel_moto = float(step_metrics.get("step_fuel_motorcycle_ml", 0.0))
            step_fuel_car = float(step_metrics.get("step_fuel_car_ml", 0.0))
            step_fuel_bus = float(step_metrics.get("step_fuel_bus_ml", 0.0))
            step_cum_waiting_time = float(step_metrics.get("step_cum_waiting_time", 0.0))
            step_incoming_vehicle_steps = int(step_metrics.get("step_incoming_vehicle_steps", 0))
        else:
            step_arrived = 0
            step_co2 = 0.0
            step_co2_moto = 0.0
            step_co2_car = 0.0
            step_co2_bus = 0.0
            step_fuel = 0.0
            step_fuel_moto = 0.0
            step_fuel_car = 0.0
            step_fuel_bus = 0.0
            step_cum_waiting_time = 0.0
            step_incoming_vehicle_steps = 0

        return {
            "step_time": self.sim_step,
            "current_action": self.current_action,
            "current_phase_name": self.PHASE_NAMES[self.current_action],
            "total_queue": total_queue_veh,
            "total_queue_pcu": round(total_queue_pcu, 2),
            "total_queue_m": round(total_queue_m, 2),
            "total_waiting_time": round(total_waiting_time, 2),
            "step_cum_waiting_time": round(step_cum_waiting_time, 2),
            "step_incoming_vehicle_steps": step_incoming_vehicle_steps,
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
            "step_fuel_ml": round(step_fuel, 2),
            "step_fuel_motorcycle_ml": round(step_fuel_moto, 2),
            "step_fuel_car_ml": round(step_fuel_car, 2),
            "step_fuel_bus_ml": round(step_fuel_bus, 2),
            "co2_emission_mg": round(step_co2, 2),
            "co2_motorcycle_mg": round(step_co2_moto, 2),
            "co2_car_mg": round(step_co2_car, 2),
            "co2_bus_mg": round(step_co2_bus, 2),
            "fuel_consumption_ml": round(step_fuel, 2),
            "fuel_motorcycle_ml": round(step_fuel_moto, 2),
            "fuel_car_ml": round(step_fuel_car, 2),
            "fuel_bus_ml": round(step_fuel_bus, 2),
            "inst_co2_emission_mg": round(inst_co2_total, 2),
            "inst_fuel_consumption_ml": round(inst_fuel_total, 2),
            "collisions": collisions,
            "teleports": teleports,
            "lane_queues": lane_queues,
            "lane_queues_pcu": lane_queues_pcu,
            "lane_queue_lengths_m": lane_queue_lengths_m,
            "lane_occupancies": lane_occupancies,
            "lane_waiting_times": lane_waiting_times,
            "lane_vehicle_counts": lane_vehicle_counts,
            "outflow_lane_counts": outflow_lane_counts,
            "outflow_lane_pcu": outflow_lane_pcu,
        }

    def close(self):
        """Cleanly terminate TraCI connection and prevent orphaned SUMO processes."""
        if self.is_running and self.traci_conn is not None:
            try:
                self.traci_conn.close()
            except Exception:
                pass
            self.traci_conn = None
            self.is_running = False

    def __del__(self):
        self.close()
