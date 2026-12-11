"""Batch Benchmarking Runner for SUMO 5x3 (20-lane, obs_dim=40) Mixed Traffic Intersection.

Supports two execution modes:
  1. Full 4-algorithm 5x3 matrix (`run_benchmark_matrix()`):
     - 4 Algorithms: Fixed-Time, Max-Pressure, Q-Learning, DQN
     - 2 Signal Modes: split_4phase, symmetric_4phase
     - 2 Scenarios: normal (8,000 veh/h), peak (14,800 veh/h)
     - 5 Independent Random Seeds: [42, 101, 202, 303, 404]
     => 4 x 2 x 2 x 5 = 80 simulations (each 3,600 seconds, obs_dim=40).
  2. Dedicated Fixed-Time 5x3 benchmark (`--fixed-time-5x3`):
     - 2 Signal Modes x 2 Scenarios x 5 Seeds = 20 simulations (3,600s/run).

Measures 8 Core Quantitative Metric Groups:
  1. Waiting Time (avg_waiting_time_s, in_network_avg_wait_s, system_avg_wait_s, wait_n/s/e/w_s)
  2. Average Delay / SUMO Time Loss (avg_delay_s)
  3. Queue Length (mean/peak in veh, meters, and PCU)
  4. Throughput, Completion & Pending Demand (throughput_veh_h, completed_trips, demand_veh_h, completion_rate_pct, pending_vehicles_end)
  5. Tail Waiting Time (max_waiting_time_s, p95_waiting_time_s)
  6. Emissions & Fuel (total_co2_kg, avg_co2_mg_per_veh, 3-class CO2 & fuel)
  7. RL Inference Latency (inference_time_mean_ms, inference_time_p95_ms, inference_time_max_ms)
  8. Fairness, Signal Stability & Safety (fairness_index_s, phase_switch_count, effective_green_ratio, collisions, teleports)

Outputs (80-run matrix):
  - results/raw_benchmark_metrics.csv: All 80 individual runs (with signal_mode)
  - results/benchmark_summary.csv: Grouped mean and std deviations (16 rows)
  - results/peak_dynamics.csv: Step-level S2 Peak dynamics (seed=42, both signal modes)
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

# Pin BLAS/OpenMP threads before importing numpy/torch to prevent worker oversubscription
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
import torch

from controllers.dqn import DQNController
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv
from scenarios.generate_scenarios import (
    count_scenario_demand,
    ensure_scenario_route_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("BenchmarkRunner")

ALGORITHMS = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
TRANSFER_COMPARE_ALGORITHMS = [
    "Fixed-Time",
    "Max-Pressure",
    "Q-Learning (Zero-Shot)",
    "Q-Learning (Fine-Tuned)",
    "DQN (Zero-Shot)",
    "DQN (Fine-Tuned)",
]
SCENARIOS = ["normal", "peak"]
SEEDS = [42, 101, 202, 303, 404]
SIGNAL_MODES_5X3 = ["split_4phase", "symmetric_4phase"]
FIXED_TIME_5X3_SCENARIOS = ["normal", "peak"]

SIGNAL_MODE_TO_PROGRAM = {
    "split": "split_4phase",
    "split_4phase": "split_4phase",
    "symmetric": "symmetric_4phase",
    "symmetric_4phase": "symmetric_4phase",
}

RAW_FIELDNAMES = [
    "topology",
    "transfer_mode",
    "algorithm",
    "signal_mode",
    "scenario",
    "seed",
    "avg_waiting_time_s",
    "in_network_avg_wait_s",
    "avg_delay_s",
    "mean_queue_veh",
    "peak_queue_veh",
    "mean_queue_m",
    "peak_queue_m",
    "mean_queue_pcu",
    "peak_queue_pcu",
    "throughput_veh_h",
    "completed_trips",
    "demand_veh_h",
    "completion_rate_pct",
    "max_waiting_time_s",
    "p95_waiting_time_s",
    "total_co2_kg",
    "avg_co2_mg_per_veh",
    "co2_motorcycle_g",
    "co2_car_g",
    "co2_bus_g",
    "total_fuel_ml",
    "fuel_motorcycle_ml",
    "fuel_car_ml",
    "fuel_bus_ml",
    "inference_time_mean_ms",
    "inference_time_p95_ms",
    "inference_time_max_ms",
    "fairness_index_s",
    "wait_n_s",
    "wait_s_s",
    "wait_e_s",
    "wait_w_s",
    "phase_switch_count",
    "effective_green_ratio",
    "pending_vehicles_end",
    "mean_depart_delay_s",
    "system_avg_wait_s",
    "collisions",
    "teleports",
]

FIXED_TIME_5X3_RAW_FIELDNAMES = list(RAW_FIELDNAMES)


def _canonical_short_mode(signal_mode: str) -> str:
    """Normalize signal mode alias to short controller ID ('split' or 'symmetric')."""
    program = _normalize_signal_mode_program(signal_mode)
    return "symmetric" if program == "symmetric_4phase" else "split"


def _normalize_signal_mode_program(signal_mode: str) -> str:
    """Normalize signal mode alias to canonical program ID ('split_4phase' or 'symmetric_4phase')."""
    key = signal_mode.strip().lower()
    if key not in SIGNAL_MODE_TO_PROGRAM:
        raise ValueError(
            f"Invalid signal_mode {signal_mode!r}. Expected one of {list(SIGNAL_MODE_TO_PROGRAM)}"
        )
    return SIGNAL_MODE_TO_PROGRAM[key]


def _resolve_controller_transfer_and_path(
    base_algo: str,
    short_mode: str,
    topology: str,
    transfer_mode: str,
) -> tuple[str, str]:
    """Resolve effective transfer mode and model checkpoint path."""
    models_root = os.path.join(PROJECT_ROOT, "models", "saved_models")
    ext = "npz" if base_algo == "Q-Learning" else "pt"
    prefix = "q_learning" if base_algo == "Q-Learning" else "dqn"
    fname = f"{prefix}_{short_mode}.{ext}"

    if topology == "3x3":
        return "native", os.path.join(models_root, "3x3", fname)
    if transfer_mode == "zeroshot":
        return "zeroshot", os.path.join(models_root, "3x3", fname)
    if transfer_mode == "finetuned":
        return "finetuned", os.path.join(models_root, "5x3_finetuned", fname)

    mode_path = os.path.join(models_root, fname)
    fallback_path = os.path.join(models_root, f"{prefix}_trained.{ext}")
    resolved = mode_path if (os.path.exists(mode_path) or short_mode != "split") else fallback_path
    return "native", resolved


def create_controller(
    algo_name: str,
    seed: int,
    signal_mode: str = "split",
    traffic_regime: str = "normal",
    obs_dim: int | None = None,
    topology: str = "5x3",
    transfer_mode: str = "native",
) -> Any:
    """Instantiate and load the requested 32D controller with frozen evaluation weights."""
    resolved_obs_dim = 32 if obs_dim is None else obs_dim
    short_mode = _canonical_short_mode(signal_mode)

    eff_transfer = transfer_mode
    base_algo = algo_name
    if "(Zero-Shot)" in algo_name:
        eff_transfer = "zeroshot"
        base_algo = algo_name.replace(" (Zero-Shot)", "").strip()
    elif "(Fine-Tuned)" in algo_name:
        eff_transfer = "finetuned"
        base_algo = algo_name.replace(" (Fine-Tuned)", "").strip()

    if base_algo == "Fixed-Time":
        return FixedTimeController(
            obs_dim=resolved_obs_dim,
            default_delta_time=5.0,
            signal_mode=signal_mode,
            traffic_regime=traffic_regime,
            topology=topology,
        )
    if base_algo == "Max-Pressure":
        return MaxPressureController(
            obs_dim=resolved_obs_dim,
            min_green=15.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            bus_pcu=2.0,
            default_delta_time=5.0,
            signal_mode=short_mode,
            topology=topology,
        )
    if base_algo == "Q-Learning":
        _, model_path = _resolve_controller_transfer_and_path(
            "Q-Learning", short_mode, topology, eff_transfer
        )
        ctrl = QLearningController(
            obs_dim=resolved_obs_dim,
            signal_mode=short_mode,
            training=False,
            seed=seed,
            topology=topology,
        )
        if os.path.exists(model_path):
            ctrl.load(model_path, preserve_topology=True)
            ctrl.training = False
        else:
            logger.warning(f"Q-Learning model not found at {model_path}. Using uninitialized table.")
        return ctrl
    if base_algo == "DQN":
        _, model_path = _resolve_controller_transfer_and_path(
            "DQN", short_mode, topology, eff_transfer
        )
        ctrl = DQNController(
            obs_dim=resolved_obs_dim,
            signal_mode=short_mode,
            training=False,
            seed=seed,
            topology=topology,
        )
        if os.path.exists(model_path):
            ctrl.load(model_path, preserve_topology=True)
            ctrl.training = False
        else:
            logger.warning(f"DQN model not found at {model_path}. Using uninitialized weights.")
        return ctrl
    raise ValueError(f"Unknown algorithm: {algo_name}")


def run_single_simulation(
    algorithm: str,
    scenario: str,
    seed: int,
    sim_max_time: int = 3600,
    record_step_dynamics: bool = False,
    use_libsumo: bool = False,
    signal_mode: str = "split",
    topology: str = "5x3",
    transfer_mode: str = "native",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute a single simulation run and compute all 8 core metric groups."""
    torch.set_num_threads(1)

    norm_program = _normalize_signal_mode_program(signal_mode)
    traffic_regime = "peak" if scenario == "peak" else "normal"

    route_file = ensure_scenario_route_file(scenario, seed, topology=topology)
    demand_veh, demand_veh_h = count_scenario_demand(route_file, sim_max_time=sim_max_time)

    env = SumoIntersectionEnv(
        route_file=route_file,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=seed,
        use_libsumo=use_libsumo,
        signal_mode=norm_program,
        topology=topology,
    )

    obs_dim = int(env.observation_space.shape[0])
    controller = create_controller(
        algorithm,
        seed,
        signal_mode=norm_program,
        traffic_regime=traffic_regime,
        obs_dim=obs_dim,
        topology=topology,
        transfer_mode=transfer_mode,
    )
    obs, info = env.reset(seed=seed)
    controller.reset()

    # Warm-up controller (e.g. PyTorch JIT/first-call allocation) before timing inference, then reset state
    for _ in range(5):
        _ = controller.act(obs, info)
    controller.reset()

    queues_veh: list[int] = []
    queues_m: list[float] = []
    queues_pcu: list[float] = []
    inference_times_ms: list[float] = []

    total_co2_mg = 0.0
    total_co2_moto_mg = 0.0
    total_co2_car_mg = 0.0
    total_co2_bus_mg = 0.0
    total_fuel_ml = 0.0
    total_fuel_moto_ml = 0.0
    total_fuel_car_ml = 0.0
    total_fuel_bus_ml = 0.0

    cum_waiting_time = 0.0
    total_vehicle_steps = 0
    phase_switch_count = 0
    prev_action: int | None = None

    vehicle_records: dict[str, dict[str, Any]] = {}
    dynamics_records: list[dict[str, Any]] = []

    step_dt = 5.0
    done = False
    step_count = 0

    try:
        while not done:
            t_inf_start = time.perf_counter_ns()
            action = controller.act(obs, info)
            t_inf_end = time.perf_counter_ns()
            inference_times_ms.append((t_inf_end - t_inf_start) / 1_000_000.0)

            if prev_action is not None and action != prev_action:
                phase_switch_count += 1
            prev_action = action

            next_obs, _reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1

            sim_time = float(info.get("step_time", step_count * step_dt))
            q_veh = int(info.get("total_queue", 0))
            q_m = float(info.get("total_queue_m", 0.0))
            q_pcu = float(info.get("total_queue_pcu", 0.0))

            queues_veh.append(q_veh)
            queues_m.append(q_m)
            queues_pcu.append(q_pcu)

            cum_waiting_time += float(info.get("step_cum_waiting_time", info.get("total_waiting_time", 0.0)))
            total_vehicle_steps += int(
                info.get(
                    "step_incoming_vehicle_steps",
                    int(info.get("active_motorcycles", 0) + info.get("active_cars", 0) + info.get("active_buses", 0)),
                )
            )

            step_co2 = float(info.get("step_co2_mg", info.get("co2_emission_mg", 0.0)))
            step_co2_moto = float(info.get("step_co2_motorcycle_mg", info.get("co2_motorcycle_mg", 0.0)))
            step_co2_car = float(info.get("step_co2_car_mg", info.get("co2_car_mg", 0.0)))
            step_co2_bus = float(info.get("step_co2_bus_mg", info.get("co2_bus_mg", 0.0)))
            step_fuel = float(info.get("step_fuel_ml", info.get("fuel_consumption_ml", 0.0)))
            step_fuel_moto = float(info.get("step_fuel_motorcycle_ml", info.get("fuel_motorcycle_ml", 0.0)))
            step_fuel_car = float(info.get("step_fuel_car_ml", info.get("fuel_car_ml", 0.0)))
            step_fuel_bus = float(info.get("step_fuel_bus_ml", info.get("fuel_bus_ml", 0.0)))

            total_co2_mg += step_co2
            total_co2_moto_mg += step_co2_moto
            total_co2_car_mg += step_co2_car
            total_co2_bus_mg += step_co2_bus
            total_fuel_ml += step_fuel
            total_fuel_moto_ml += step_fuel_moto
            total_fuel_car_ml += step_fuel_car
            total_fuel_bus_ml += step_fuel_bus

            if record_step_dynamics:
                dynamics_records.append({
                    "step_time": sim_time,
                    "signal_mode": env.program_id,
                    "algorithm": algorithm,
                    "scenario": scenario,
                    "seed": seed,
                    "total_queue_veh": q_veh,
                    "total_queue_m": round(q_m, 2),
                    "total_queue_pcu": round(q_pcu, 2),
                    "total_waiting_time": round(float(info.get("total_waiting_time", 0.0)), 2),
                    "active_motorcycles": int(info.get("active_motorcycles", 0)),
                    "active_cars": int(info.get("active_cars", 0)),
                    "active_buses": int(info.get("active_buses", 0)),
                    "co2_motorcycle_mg": round(step_co2_moto, 2),
                    "co2_car_mg": round(step_co2_car, 2),
                    "co2_bus_mg": round(step_co2_bus, 2),
                    "fuel_motorcycle_ml": round(step_fuel_moto, 2),
                    "fuel_car_ml": round(step_fuel_car, 2),
                    "fuel_bus_ml": round(step_fuel_bus, 2),
                })

            obs = next_obs

        vehicle_records = env.get_vehicle_records()

    finally:
        env.close()

    completed_trips = int(info.get("throughput", 0))
    throughput_veh_h = (float(completed_trips) / float(sim_max_time)) * 3600.0
    completion_rate_pct = (float(completed_trips) / float(max(demand_veh, 1))) * 100.0

    all_waits = [float(rec.get("accum_wait", 0.0)) for rec in vehicle_records.values()]
    all_delays = [float(rec.get("time_loss", 0.0)) for rec in vehicle_records.values()]

    avg_waiting_time_s = float(np.mean(all_waits)) if all_waits else 0.0
    max_waiting_time_s = float(np.max(all_waits)) if all_waits else 0.0
    p95_waiting_time_s = float(np.percentile(all_waits, 95)) if all_waits else 0.0
    avg_delay_s = float(np.mean(all_delays)) if all_delays else 0.0

    mean_queue_veh = float(np.mean(queues_veh)) if queues_veh else 0.0
    peak_queue_veh = int(np.max(queues_veh)) if queues_veh else 0
    mean_queue_m = float(np.mean(queues_m)) if queues_m else 0.0
    peak_queue_m = float(np.max(queues_m)) if queues_m else 0.0
    mean_queue_pcu = float(np.mean(queues_pcu)) if queues_pcu else 0.0
    peak_queue_pcu = float(np.max(queues_pcu)) if queues_pcu else 0.0

    total_co2_kg = total_co2_mg / 1_000_000.0
    total_vehicles_seen = len(vehicle_records)
    avg_co2_mg_per_veh = (
        float(total_co2_mg / total_vehicles_seen) if total_vehicles_seen > 0 else 0.0
    )
    total_co2_moto_g = total_co2_moto_mg / 1000.0
    total_co2_car_g = total_co2_car_mg / 1000.0
    total_co2_bus_g = total_co2_bus_mg / 1000.0

    in_network_avg_wait_s = (
        float(cum_waiting_time / total_vehicle_steps)
        if total_vehicle_steps > 0
        else 0.0
    )

    inf_arr = np.array(inference_times_ms, dtype=np.float64)
    inference_time_mean_ms = float(np.mean(inf_arr)) if inf_arr.size > 0 else 0.0
    inference_time_p95_ms = float(np.percentile(inf_arr, 95)) if inf_arr.size > 0 else 0.0
    inference_time_max_ms = float(np.max(inf_arr)) if inf_arr.size > 0 else 0.0

    phase_switch_count = int(info.get("phase_switch_count", phase_switch_count))
    effective_green_ratio = float(
        info.get(
            "effective_green_ratio",
            max(0.0, 1.0 - (phase_switch_count * 3.0 / float(sim_max_time))),
        )
    )
    pending_vehicles_end = int(info.get("pending_vehicles_end", 0))
    mean_depart_delay_s = float(info.get("mean_depart_delay_s", 0.0))
    system_avg_wait_s = float(info.get("system_avg_wait_s", 0.0))

    dir_wait_map: dict[str, float] = {}
    for d in ("N", "S", "E", "W"):
        d_waits = [
            float(rec.get("accum_wait", 0.0))
            for rec in vehicle_records.values()
            if rec.get("direction") == d
        ]
        dir_wait_map[d] = float(np.mean(d_waits)) if d_waits else 0.0
    fairness_index_s = float(np.std(list(dir_wait_map.values())))

    effective_transfer = transfer_mode
    if "(Zero-Shot)" in algorithm:
        effective_transfer = "zeroshot"
    elif "(Fine-Tuned)" in algorithm:
        effective_transfer = "finetuned"

    metrics = {
        "topology": topology,
        "transfer_mode": effective_transfer,
        "algorithm": algorithm,
        "signal_mode": env.program_id,
        "scenario": scenario,
        "seed": seed,
        "avg_waiting_time_s": round(avg_waiting_time_s, 2),
        "in_network_avg_wait_s": round(in_network_avg_wait_s, 2),
        "avg_delay_s": round(avg_delay_s, 2),
        "mean_queue_veh": round(mean_queue_veh, 2),
        "peak_queue_veh": peak_queue_veh,
        "mean_queue_m": round(mean_queue_m, 2),
        "peak_queue_m": round(peak_queue_m, 2),
        "mean_queue_pcu": round(mean_queue_pcu, 2),
        "peak_queue_pcu": round(peak_queue_pcu, 2),
        "throughput_veh_h": round(throughput_veh_h, 2),
        "completed_trips": completed_trips,
        "demand_veh_h": round(demand_veh_h, 2),
        "completion_rate_pct": round(completion_rate_pct, 2),
        "max_waiting_time_s": round(max_waiting_time_s, 2),
        "p95_waiting_time_s": round(p95_waiting_time_s, 2),
        "total_co2_kg": round(total_co2_kg, 4),
        "avg_co2_mg_per_veh": round(avg_co2_mg_per_veh, 2),
        "co2_motorcycle_g": round(total_co2_moto_g, 2),
        "co2_car_g": round(total_co2_car_g, 2),
        "co2_bus_g": round(total_co2_bus_g, 2),
        "total_fuel_ml": round(total_fuel_ml, 2),
        "fuel_motorcycle_ml": round(total_fuel_moto_ml, 2),
        "fuel_car_ml": round(total_fuel_car_ml, 2),
        "fuel_bus_ml": round(total_fuel_bus_ml, 2),
        "inference_time_mean_ms": round(inference_time_mean_ms, 4),
        "inference_time_p95_ms": round(inference_time_p95_ms, 4),
        "inference_time_max_ms": round(inference_time_max_ms, 4),
        "fairness_index_s": round(fairness_index_s, 2),
        "wait_n_s": round(dir_wait_map["N"], 2),
        "wait_s_s": round(dir_wait_map["S"], 2),
        "wait_e_s": round(dir_wait_map["E"], 2),
        "wait_w_s": round(dir_wait_map["W"], 2),
        "phase_switch_count": int(phase_switch_count),
        "effective_green_ratio": round(effective_green_ratio, 4),
        "pending_vehicles_end": pending_vehicles_end,
        "mean_depart_delay_s": round(mean_depart_delay_s, 2),
        "system_avg_wait_s": round(system_avg_wait_s, 2),
        "collisions": int(info.get("collisions", 0)),
        "teleports": int(info.get("teleports", 0)),
    }

    return metrics, dynamics_records


def _worker_run(
    task: tuple[str, str, int, int, bool, bool, str, str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Top-level worker function for ProcessPoolExecutor."""
    algo, sc, seed, sim_max_time, record_dyn, use_libsumo, signal_mode, topology, transfer_mode = task
    return run_single_simulation(
        algorithm=algo,
        scenario=sc,
        seed=seed,
        sim_max_time=sim_max_time,
        record_step_dynamics=record_dyn,
        use_libsumo=use_libsumo,
        signal_mode=signal_mode,
        topology=topology,
        transfer_mode=transfer_mode,
    )


DEFAULT_WORKERS: int = 4


def _default_workers() -> int:
    """Return fixed default worker count (4) for parallel libsumo runs."""
    return DEFAULT_WORKERS


def run_benchmark_matrix(
    sim_max_time: int = 3600,
    output_raw_file: str = "results/raw_benchmark_metrics.csv",
    output_summary_file: str = "results/benchmark_summary.csv",
    output_peak_dynamics_file: str = "results/peak_dynamics.csv",
    max_workers: int | None = None,
    use_libsumo: bool = True,
    algorithms: list[str] | None = None,
    signal_modes: list[str] | None = None,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    topology: str = "5x3",
    transfer_mode: str = "native",
    shard_index: int | None = None,
    num_shards: int | None = None,
) -> None:
    """Run benchmark matrix with optional topology, transfer_mode, and sharding."""
    _execute_benchmark_matrix(
        sim_max_time=sim_max_time,
        output_raw_file=output_raw_file,
        output_summary_file=output_summary_file,
        output_peak_dynamics_file=output_peak_dynamics_file,
        max_workers=max_workers,
        use_libsumo=use_libsumo,
        algorithms=algorithms,
        signal_modes=signal_modes,
        scenarios=scenarios,
        seeds=seeds,
        topology=topology,
        transfer_mode=transfer_mode,
        shard_index=shard_index,
        num_shards=num_shards,
    )


def _execute_benchmark_matrix(
    sim_max_time: int = 3600,
    output_raw_file: str = "results/raw_benchmark_metrics.csv",
    output_summary_file: str = "results/benchmark_summary.csv",
    output_peak_dynamics_file: str = "results/peak_dynamics.csv",
    max_workers: int | None = None,
    use_libsumo: bool = True,
    algorithms: list[str] | None = None,
    signal_modes: list[str] | None = None,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    topology: str = "5x3",
    transfer_mode: str = "native",
    shard_index: int | None = None,
    num_shards: int | None = None,
) -> None:
    """Execute the configured benchmark matrix on the 32D 3x3 or 5x3 environment."""
    os.makedirs(os.path.dirname(os.path.abspath(output_raw_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_summary_file)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(output_peak_dynamics_file)), exist_ok=True)
    resolved_workers = _default_workers() if max_workers is None else max_workers
    resolved_algorithms = list(algorithms or ALGORITHMS)
    resolved_modes = [_normalize_signal_mode_program(m) for m in (signal_modes or SIGNAL_MODES_5X3)]
    resolved_scenarios = list(scenarios or SCENARIOS)
    resolved_seeds = list(seeds or SEEDS)

    # Pre-generate all canonical & multi-seed route files sequentially so workers never collide on XML writes
    for sc in resolved_scenarios:
        for s in resolved_seeds:
            ensure_scenario_route_file(sc, s, topology=topology)

    tasks: list[tuple[str, str, int, int, bool, bool, str, str, str]] = []
    for mode in resolved_modes:
        for algo in resolved_algorithms:
            for sc in resolved_scenarios:
                for s in resolved_seeds:
                    record_dyn = sc == "peak" and s == 42
                    tasks.append((algo, sc, s, sim_max_time, record_dyn, use_libsumo, mode, topology, transfer_mode))

    if num_shards is not None and num_shards > 1:
        idx = 0 if shard_index is None else int(shard_index)
        if not 0 <= idx < num_shards:
            raise ValueError(f"shard_index={idx} out of range [0, {num_shards})")
        tasks = tasks[idx::num_shards]

    total_runs = len(tasks)
    t_global_start = time.time()

    logger.info("=" * 70)
    logger.info(
        f"STARTING BATCH BENCHMARK MATRIX ({topology}/{transfer_mode}): {total_runs} SIMULATIONS "
        f"(workers={resolved_workers}, libsumo={use_libsumo})"
    )
    logger.info(f"Algorithms:   {resolved_algorithms}")
    logger.info(f"Signal Modes: {resolved_modes}")
    logger.info(f"Scenarios:    {resolved_scenarios}")
    logger.info(f"Seeds:        {resolved_seeds}")
    logger.info(f"Sim Time:     {sim_max_time}s per run")
    logger.info(f"Outputs:      raw={output_raw_file}, summary={output_summary_file}")
    logger.info("=" * 70)

    raw_results: list[dict[str, Any]] = []
    all_peak_dynamics: list[dict[str, Any]] = []

    if total_runs > 0:
        completed_count = 0
        with ProcessPoolExecutor(max_workers=resolved_workers) as executor:
            future_to_task = {executor.submit(_worker_run, t): t for t in tasks}
            for future in as_completed(future_to_task):
                algo, sc, s, _, _, _, mode, _, _ = future_to_task[future]
                metrics, dynamics = future.result()
                completed_count += 1
                raw_results.append(metrics)

                if dynamics and sc == "peak":
                    all_peak_dynamics.extend(dynamics)

                logger.info(
                    f"[{completed_count:02d}/{total_runs}] {mode:16s} | {algo:22s} | {sc:6s} | seed={s:3d} | "
                    f"Wait={metrics['avg_waiting_time_s']:5.1f}s | Delay={metrics['avg_delay_s']:5.1f}s | "
                    f"Q={metrics['mean_queue_veh']:5.1f} ({metrics['mean_queue_m']:5.1f}m) | "
                    f"Thru={metrics['throughput_veh_h']:6.1f} | Inf={metrics['inference_time_mean_ms']:.4f}ms | "
                    f"Col={metrics['collisions']} Tel={metrics['teleports']}"
                )

    # Sort raw_results deterministically by resolved modes, scenarios, algorithms, seeds
    mode_order = {m: i for i, m in enumerate(resolved_modes)}
    algo_order = {a: i for i, a in enumerate(resolved_algorithms)}
    scenario_order = {s: i for i, s in enumerate(resolved_scenarios)}
    seed_order = {s: i for i, s in enumerate(resolved_seeds)}
    raw_results.sort(
        key=lambda r: (
            mode_order[r["signal_mode"]],
            scenario_order[r["scenario"]],
            algo_order[r["algorithm"]],
            seed_order[r["seed"]],
        )
    )

    with open(output_raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_results)
    logger.info(f"Saved {len(raw_results)} raw benchmark runs to {output_raw_file}")

    total_benchmark_time = time.time() - t_global_start
    logger.info("=" * 70)
    logger.info(f"BENCHMARK COMPLETE: {len(raw_results)}/{total_runs} RUNS IN {total_benchmark_time / 60:.2f} MINUTES")
    logger.info("=" * 70)

    if all_peak_dynamics:
        dyn_peak_df = pd.DataFrame(all_peak_dynamics)
        dyn_peak_df["mode_rank"] = dyn_peak_df["signal_mode"].map(mode_order)
        dyn_peak_df["algo_rank"] = dyn_peak_df["algorithm"].map(algo_order)
        dyn_peak_df = dyn_peak_df.sort_values(["mode_rank", "algo_rank", "step_time"]).drop(
            columns=["mode_rank", "algo_rank"]
        )
        dyn_peak_df.to_csv(output_peak_dynamics_file, index=False)
        logger.info(f"Saved {len(dyn_peak_df)} peak dynamics records to {output_peak_dynamics_file}")

    if raw_results:
        raw_df = pd.DataFrame(raw_results)
        summary_df = _aggregate_summary_df(
            raw_df=raw_df,
            group_cols=["signal_mode", "scenario", "algorithm"],
            metric_cols=SUMMARY_METRIC_COLS,
            sort_orders={"signal_mode": mode_order, "scenario": scenario_order, "algorithm": algo_order},
        )
        summary_df.to_csv(output_summary_file, index=False)
        logger.info(f"Saved aggregated benchmark summary to {output_summary_file}")


SUMMARY_METRIC_COLS = [
    "avg_waiting_time_s",
    "in_network_avg_wait_s",
    "avg_delay_s",
    "mean_queue_veh",
    "peak_queue_veh",
    "mean_queue_m",
    "peak_queue_m",
    "mean_queue_pcu",
    "peak_queue_pcu",
    "throughput_veh_h",
    "completed_trips",
    "completion_rate_pct",
    "max_waiting_time_s",
    "p95_waiting_time_s",
    "total_co2_kg",
    "avg_co2_mg_per_veh",
    "co2_motorcycle_g",
    "co2_car_g",
    "co2_bus_g",
    "total_fuel_ml",
    "fuel_motorcycle_ml",
    "fuel_car_ml",
    "fuel_bus_ml",
    "inference_time_mean_ms",
    "inference_time_p95_ms",
    "inference_time_max_ms",
    "fairness_index_s",
    "wait_n_s",
    "wait_s_s",
    "wait_e_s",
    "wait_w_s",
    "phase_switch_count",
    "effective_green_ratio",
    "pending_vehicles_end",
    "mean_depart_delay_s",
    "system_avg_wait_s",
    "collisions",
    "teleports",
]


def _aggregate_summary_df(
    raw_df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
    sort_orders: dict[str, dict[str, int]],
) -> pd.DataFrame:
    """Aggregate raw run metrics into mean, std, and display columns."""
    high_prec_cols = {
        "effective_green_ratio",
        "total_co2_kg",
        "inference_time_mean_ms",
        "inference_time_p95_ms",
        "inference_time_max_ms",
    }
    summary_rows: list[dict[str, Any]] = []
    for keys, group in raw_df.groupby(group_cols):
        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row: dict[str, Any] = dict(zip(group_cols, key_tuple))
        row["runs"] = len(group)
        for m in metric_cols:
            mean_val = float(group[m].mean())
            std_val = float(group[m].std(ddof=1)) if len(group) > 1 else 0.0
            prec = 4 if m in high_prec_cols else 2
            row[f"{m}_mean"] = round(mean_val, prec)
            row[f"{m}_std"] = round(std_val, prec)
            row[f"{m}_display"] = f"{mean_val:.{prec}f} ± {std_val:.{prec}f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    rank_cols: list[str] = []
    for col, order_map in sort_orders.items():
        rank_col = f"__{col}_rank"
        summary_df[rank_col] = summary_df[col].map(order_map)
        rank_cols.append(rank_col)
    if rank_cols:
        summary_df = summary_df.sort_values(by=rank_cols).drop(columns=rank_cols)
    return summary_df


def _build_fixed_time_5x3_markdown(
    summary_df: pd.DataFrame,
    sim_max_time: int,
    seeds: list[int],
) -> str:
    """Build a markdown comparison report for Fixed-Time 5x3 across signal modes and regimes."""
    lines = [
        "# Fixed-Time 5x3 Benchmark Summary (`split_4phase` vs `symmetric_4phase`)",
        "",
        "- **Controller**: `FixedTimeController` (`obs_dim=40`, `min_green=15.0s`)",
        f"- **Simulation Horizon**: `{sim_max_time}s` per run",
        f"- **Seeds**: `{seeds}` ({len(seeds)} seeds per cell, {len(summary_df) * len(seeds)} runs total)",
        "",
        "## Performance Summary Table (Mean ± Std)",
        "",
        "| Signal Mode | Scenario | Wait Time (s) | System Wait (s) | Delay / Time Loss (s) | Mean Queue (veh) | Mean Queue (PCU) | Throughput (veh/h) | Completion Rate (%) | Pending End | Collisions | Teleports |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['signal_mode']}` | `{row['scenario']}` | "
            f"{row['avg_waiting_time_s_display']} | {row['system_avg_wait_s_display']} | "
            f"{row['avg_delay_s_display']} | {row['mean_queue_veh_display']} | "
            f"{row['mean_queue_pcu_display']} | {row['throughput_veh_h_display']} | "
            f"{row['completion_rate_pct_display']} | {row['pending_vehicles_end_display']} | "
            f"{row['collisions_display']} | {row['teleports_display']} |"
        )

    lines.extend([
        "",
        "## Per-Direction Average Wait Breakdown (Mean ± Std, s)",
        "",
        "| Signal Mode | Scenario | Wait N (s) | Wait S (s) | Wait E (s) | Wait W (s) | Fairness (std, s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for _, row in summary_df.iterrows():
        lines.append(
            f"| `{row['signal_mode']}` | `{row['scenario']}` | "
            f"{row['wait_n_s_display']} | {row['wait_s_s_display']} | "
            f"{row['wait_e_s_display']} | {row['wait_w_s_display']} | "
            f"{row['fairness_index_s_display']} |"
        )

    lines.extend(["", "## Mode Comparison (`symmetric_4phase` vs `split_4phase`)", ""])
    for sc in FIXED_TIME_5X3_SCENARIOS:
        sub = summary_df[summary_df["scenario"] == sc].set_index("signal_mode")
        if "split_4phase" in sub.index and "symmetric_4phase" in sub.index:
            sp = sub.loc["split_4phase"]
            sy = sub.loc["symmetric_4phase"]
            d_wait = float(sy["avg_waiting_time_s_mean"]) - float(sp["avg_waiting_time_s_mean"])
            d_sys_wait = float(sy["system_avg_wait_s_mean"]) - float(sp["system_avg_wait_s_mean"])
            d_delay = float(sy["avg_delay_s_mean"]) - float(sp["avg_delay_s_mean"])
            d_q = float(sy["mean_queue_veh_mean"]) - float(sp["mean_queue_veh_mean"])
            d_thru = float(sy["throughput_veh_h_mean"]) - float(sp["throughput_veh_h_mean"])
            d_comp = float(sy["completion_rate_pct_mean"]) - float(sp["completion_rate_pct_mean"])
            d_pend = float(sy["pending_vehicles_end_mean"]) - float(sp["pending_vehicles_end_mean"])
            lines.append(
                f"- **`{sc}`**: `symmetric_4phase` minus `split_4phase` -> "
                f"Wait `{d_wait:+.2f}s`, System Wait `{d_sys_wait:+.2f}s`, Delay `{d_delay:+.2f}s`, "
                f"Mean Queue `{d_q:+.2f} veh`, Throughput `{d_thru:+.2f} veh/h`, "
                f"Completion `{d_comp:+.2f}%`, Pending End `{d_pend:+.2f}`"
            )
    lines.append("")
    return "\n".join(lines)


def run_fixed_time_5x3_benchmark(
    sim_max_time: int = 3600,
    signal_modes: list[str] | None = None,
    scenarios: list[str] | None = None,
    seeds: list[int] | None = None,
    output_raw_file: str = "results/fixed_time_5x3_raw.csv",
    output_summary_file: str = "results/fixed_time_5x3_summary.csv",
    output_markdown_file: str = "results/fixed_time_5x3_summary.md",
    max_workers: int = DEFAULT_WORKERS,
    use_libsumo: bool = True,
) -> pd.DataFrame:
    """Run FixedTimeController 5x3 benchmark across signal modes and traffic regimes."""
    os.makedirs("results", exist_ok=True)

    resolved_modes = [_normalize_signal_mode_program(m) for m in (signal_modes or SIGNAL_MODES_5X3)]
    resolved_scenarios = list(scenarios or FIXED_TIME_5X3_SCENARIOS)
    resolved_seeds = list(seeds or SEEDS)

    for sc in resolved_scenarios:
        for s in resolved_seeds:
            ensure_scenario_route_file(sc, s)

    tasks: list[tuple[str, str, int, int, bool, bool, str, str, str]] = [
        ("Fixed-Time", sc, s, sim_max_time, False, use_libsumo, mode, "5x3", "native")
        for mode in resolved_modes
        for sc in resolved_scenarios
        for s in resolved_seeds
    ]

    total_runs = len(tasks)
    t_start = time.time()
    logger.info("=" * 70)
    logger.info(f"STARTING FIXED-TIME 5x3 BENCHMARK: {total_runs} SIMULATIONS (workers={max_workers}, libsumo={use_libsumo})")
    logger.info(f"Signal Modes: {resolved_modes}")
    logger.info(f"Scenarios:    {resolved_scenarios}")
    logger.info(f"Seeds:        {resolved_seeds}")
    logger.info(f"Sim Time:     {sim_max_time}s per run")
    logger.info("=" * 70)

    raw_results: list[dict[str, Any]] = []
    completed_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(_worker_run, t): t for t in tasks}
        for future in as_completed(future_to_task):
            _algo, sc, s, _, _, _, mode = future_to_task[future]
            metrics, _ = future.result()
            completed_count += 1
            raw_results.append(metrics)
            logger.info(
                f"[{completed_count:02d}/{total_runs}] {mode:16s} | {sc:6s} | seed={s:3d} | "
                f"Wait={metrics['avg_waiting_time_s']:5.1f}s | Delay={metrics['avg_delay_s']:5.1f}s | "
                f"Q={metrics['mean_queue_veh']:5.1f} ({metrics['mean_queue_pcu']:5.1f} PCU) | "
                f"Thru={metrics['throughput_veh_h']:6.1f} | Comp={metrics['completion_rate_pct']:5.1f}% | "
                f"Col={metrics['collisions']} Tel={metrics['teleports']}"
            )

    mode_order = {m: i for i, m in enumerate(resolved_modes)}
    scenario_order = {sc: i for i, sc in enumerate(resolved_scenarios)}
    seed_order = {s: i for i, s in enumerate(resolved_seeds)}
    raw_results.sort(
        key=lambda r: (
            mode_order[r["signal_mode"]],
            scenario_order[r["scenario"]],
            seed_order[r["seed"]],
        )
    )

    with open(output_raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIXED_TIME_5X3_RAW_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_results)
    logger.info(f"Saved {len(raw_results)} raw Fixed-Time 5x3 runs to {output_raw_file}")

    raw_df = pd.DataFrame(raw_results)
    summary_df = _aggregate_summary_df(
        raw_df=raw_df,
        group_cols=["signal_mode", "scenario"],
        metric_cols=SUMMARY_METRIC_COLS,
        sort_orders={"signal_mode": mode_order, "scenario": scenario_order},
    )
    summary_df.to_csv(output_summary_file, index=False)
    logger.info(f"Saved Fixed-Time 5x3 summary CSV to {output_summary_file}")

    md_report = _build_fixed_time_5x3_markdown(summary_df, sim_max_time=sim_max_time, seeds=resolved_seeds)
    with open(output_markdown_file, "w", encoding="utf-8") as f:
        f.write(md_report)
    logger.info(f"Saved Fixed-Time 5x3 summary Markdown to {output_markdown_file}")

    elapsed = time.time() - t_start
    logger.info(f"FIXED-TIME 5x3 BENCHMARK COMPLETE IN {elapsed / 60:.2f} MINUTES")
    return summary_df


def _parse_signal_modes(raw_modes: str | None) -> list[str] | None:
    """Parse comma-separated signal modes CLI string into canonical program IDs."""
    if not raw_modes:
        return None
    parts = [p.strip() for p in raw_modes.split(",") if p.strip()]
    return [_normalize_signal_mode_program(p) for p in parts]


def _parse_algorithms(raw_algorithms: str | None) -> list[str] | None:
    """Parse comma-separated algorithm names into canonical ALGORITHMS entries."""
    if not raw_algorithms:
        return None
    canonical_lookup = {
        algo.lower().replace("-", "").replace("_", "").replace(" ", ""): algo
        for algo in [*ALGORITHMS, *TRANSFER_COMPARE_ALGORITHMS]
    }
    resolved: list[str] = []
    for part in raw_algorithms.split(","):
        token = part.strip()
        if not token:
            continue
        key = token.lower().replace("-", "").replace("_", "").replace(" ", "")
        if key not in canonical_lookup:
            raise ValueError(
                f"Unsupported algorithm '{token}'. Valid options: {', '.join([*ALGORITHMS, *TRANSFER_COMPARE_ALGORITHMS])}"
            )
        algo = canonical_lookup[key]
        if algo not in resolved:
            resolved.append(algo)
    return resolved or None


def _parse_scenarios(raw_scenarios: str | None) -> list[str] | None:
    """Parse comma-separated scenario names and validate against SCENARIOS."""
    if not raw_scenarios:
        return None
    resolved: list[str] = []
    for part in raw_scenarios.split(","):
        sc = part.strip().lower()
        if not sc:
            continue
        if sc not in SCENARIOS:
            raise ValueError(
                f"Unsupported scenario '{part.strip()}'. Valid options: {', '.join(SCENARIOS)}"
            )
        if sc not in resolved:
            resolved.append(sc)
    return resolved or None


def _parse_seeds(raw_seeds: str | None) -> list[int] | None:
    """Parse comma-separated integer seeds."""
    if not raw_seeds:
        return None
    resolved: list[int] = []
    for part in raw_seeds.split(","):
        token = part.strip()
        if not token:
            continue
        seed = int(token)
        if seed not in resolved:
            resolved.append(seed)
    return resolved or None


def _resolve_matrix_output_paths(
    algorithms: list[str] | None,
    output_tag: str | None,
    topology: str = "5x3",
    stage: str | None = None,
    output_csv: str | None = None,
) -> tuple[str, str, str]:
    """Resolve output CSV paths per topology, stage, or explicit --output-csv override."""
    base_dir = "results" if topology == "5x3" and stage != "transfer_compare" else (
        os.path.join("results", "3x3") if topology == "3x3" else os.path.join("results", "5x3_transfer")
    )
    if stage == "fixed_time_select" and topology == "3x3":
        raw_default = os.path.join(base_dir, "fixed_time_mode_selection.csv")
        summary_default = os.path.join(base_dir, "fixed_time_mode_selection_summary.csv")
        peak_default = os.path.join(base_dir, "fixed_time_mode_selection_peak.csv")
    else:
        raw_default = os.path.join(base_dir, "raw_benchmark_metrics.csv")
        summary_default = os.path.join(base_dir, "benchmark_summary.csv")
        peak_default = os.path.join(base_dir, "peak_dynamics.csv")

    tag = (output_tag or "").strip()
    if not tag and algorithms is not None and set(algorithms) != set(ALGORITHMS) and stage is None:
        tag = "_".join(a.lower().replace("-", "_").replace(" ", "_").replace("(", "").replace(")", "") for a in algorithms)
    if tag:
        safe_tag = tag.replace(" ", "_").replace("-", "_")
        raw_default = os.path.join(base_dir, f"raw_benchmark_metrics_{safe_tag}.csv")
        summary_default = os.path.join(base_dir, f"benchmark_summary_{safe_tag}.csv")
        peak_default = os.path.join(base_dir, f"peak_dynamics_{safe_tag}.csv")

    if output_csv:
        stem, _ = os.path.splitext(output_csv)
        return output_csv, f"{stem}_summary.csv", f"{stem}_peak_dynamics.csv"

    return raw_default, summary_default, peak_default


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Run SUMO traffic signal benchmark (3x3 & 5x3, 32D).")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3"],
        default="5x3",
        help="Intersection topology: 3x3 or 5x3 (default: 5x3).",
    )
    parser.add_argument(
        "--transfer-mode",
        choices=["native", "zeroshot", "finetuned"],
        default="native",
        help="RL weight loading mode on 5x3: native, zeroshot (from 3x3), or finetuned.",
    )
    parser.add_argument(
        "--stage",
        choices=["fixed_time_select", "all_algos", "transfer_compare"],
        default=None,
        help="Preset experiment stage (fixed_time_select | all_algos | transfer_compare).",
    )
    parser.add_argument("--sim-max-time", type=int, default=3600, help="Simulation duration in seconds.")
    parser.add_argument(
        "--workers",
        type=int,
        default=_default_workers(),
        help=f"Number of parallel worker processes (default: {_default_workers()}).",
    )
    parser.add_argument("--use-libsumo", action="store_true", help="Use libsumo in each worker process (default).")
    parser.add_argument("--no-libsumo", action="store_true", help="Disable libsumo in worker processes.")
    parser.add_argument(
        "--fixed-time-5x3",
        action="store_true",
        help="Run dedicated 20-simulation Fixed-Time 5x3 benchmark (split_4phase vs symmetric_4phase on normal & peak).",
    )
    parser.add_argument(
        "--algorithms",
        type=str,
        default=None,
        help="Comma-separated algorithms to run (default: all).",
    )
    parser.add_argument(
        "--signal-modes",
        "--signal-mode",
        dest="signal_modes",
        type=str,
        default=None,
        help="Comma-separated signal modes (default: split_4phase,symmetric_4phase).",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default=None,
        help="Comma-separated scenarios to run (default: normal,peak).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated random seeds (default: 42,101,202,303,404).",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="0-based shard index for distributed matrix runs (used with --num-shards).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=None,
        help="Total number of shards for distributed matrix runs.",
    )
    parser.add_argument(
        "--output-csv",
        type=str,
        default=None,
        help="Explicit output raw CSV path (useful for GitHub Actions shard uploads).",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Optional suffix for output CSV filenames.",
    )
    args = parser.parse_args()

    use_libsumo = not args.no_libsumo
    parsed_algorithms = _parse_algorithms(args.algorithms)
    parsed_modes = _parse_signal_modes(args.signal_modes)
    parsed_scenarios = _parse_scenarios(args.scenarios)
    parsed_seeds = _parse_seeds(args.seeds)

    if args.stage == "fixed_time_select" and parsed_algorithms is None:
        parsed_algorithms = ["Fixed-Time"]
    elif args.stage == "transfer_compare" and parsed_algorithms is None:
        parsed_algorithms = list(TRANSFER_COMPARE_ALGORITHMS)

    if args.fixed_time_5x3:
        run_fixed_time_5x3_benchmark(
            sim_max_time=args.sim_max_time,
            signal_modes=parsed_modes,
            scenarios=parsed_scenarios,
            seeds=parsed_seeds,
            max_workers=args.workers,
            use_libsumo=use_libsumo,
        )
        return

    raw_path, summary_path, peak_dyn_path = _resolve_matrix_output_paths(
        algorithms=parsed_algorithms,
        output_tag=args.output_tag,
        topology=args.topology,
        stage=args.stage,
        output_csv=args.output_csv,
    )
    run_benchmark_matrix(
        sim_max_time=args.sim_max_time,
        output_raw_file=raw_path,
        output_summary_file=summary_path,
        output_peak_dynamics_file=peak_dyn_path,
        max_workers=args.workers,
        use_libsumo=use_libsumo,
        algorithms=parsed_algorithms,
        signal_modes=parsed_modes,
        scenarios=parsed_scenarios,
        seeds=parsed_seeds,
        topology=args.topology,
        transfer_mode=args.transfer_mode,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )


if __name__ == "__main__":
    main()
