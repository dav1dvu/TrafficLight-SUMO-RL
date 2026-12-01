"""Batch Benchmarking Runner for SUMO 5x2 RTOR Mixed Traffic Intersection.

Executes full 80-simulation experimental matrix:
  - 4 Algorithms: Fixed-Time, Max-Pressure, Q-Learning, DQN
  - 4 Scenarios: normal (8,000 veh/h), peak (14,800 veh/h),
                 asym (12,000 veh/h, 55/45), dynamic_wave (4x900s wave)
  - 5 Independent Random Seeds: [42, 101, 202, 303, 404]
  => 4 x 4 x 5 = 80 simulations (each 3,600 seconds).

Measures 8 Core Quantitative Metric Groups:
  1. Waiting Time (avg_waiting_time_s, in_network_avg_wait_s)
  2. Average Delay / SUMO Time Loss (avg_delay_s)
  3. Queue Length (mean/peak in veh, meters, and PCU)
  4. Throughput & Completion (throughput_veh_h, completed_trips, demand_veh_h, completion_rate_pct)
  5. Tail Waiting Time (max_waiting_time_s, p95_waiting_time_s)
  6. Emissions & Fuel (total_co2_kg, avg_co2_mg_per_veh, 3-class CO2 & fuel)
  7. RL Inference Latency (inference_time_mean_ms, inference_time_p95_ms, inference_time_max_ms)
  8. Fairness, Signal Stability & Safety (fairness_index_s, phase_switch_count, effective_green_ratio, collisions, teleports)

Outputs:
  - results/raw_benchmark_metrics.csv: All 80 individual runs
  - results/benchmark_summary.csv: Grouped mean and std deviations
  - results/peak_dynamics.csv: Step-by-step 3,600s dynamics for peak (seed=42)
  - results/dynamic_wave_dynamics.csv: Step-by-step 3,600s dynamics for dynamic_wave (seed=42)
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
SCENARIOS = ["normal", "peak", "asym", "dynamic_wave"]
SEEDS = [42, 101, 202, 303, 404]

RAW_FIELDNAMES = [
    "algorithm",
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
    "phase_switch_count",
    "effective_green_ratio",
    "pending_vehicles_end",
    "mean_depart_delay_s",
    "system_avg_wait_s",
    "collisions",
    "teleports",
]


def create_controller(
    algo_name: str,
    seed: int,
    signal_mode: str = "split",
    traffic_regime: str = "normal",
    obs_dim: int = 40,
) -> Any:
    """Instantiate and load the requested controller with frozen evaluation weights."""
    if algo_name == "Fixed-Time":
        return FixedTimeController(
            obs_dim=obs_dim,
            default_delta_time=5.0,
            signal_mode=signal_mode,
            traffic_regime=traffic_regime,
        )
    if algo_name == "Max-Pressure":
        return MaxPressureController(
            obs_dim=36,
            min_green=15.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            bus_pcu=2.0,
            default_delta_time=5.0,
        )
    if algo_name == "Q-Learning":
        model_path = os.path.join(PROJECT_ROOT, "models", "saved_models", "q_learning_trained.npz")
        ctrl = QLearningController(obs_dim=36, training=False, seed=seed)
        if os.path.exists(model_path):
            ctrl.load(model_path)
            ctrl.training = False
        else:
            logger.warning(f"Q-Learning model not found at {model_path}. Using uninitialized table.")
        return ctrl
    if algo_name == "DQN":
        model_path = os.path.join(PROJECT_ROOT, "models", "saved_models", "dqn_trained.pt")
        ctrl = DQNController(obs_dim=36, training=False, seed=seed)
        if os.path.exists(model_path):
            ctrl.load(model_path)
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
    traffic_regime: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute a single simulation run and compute all 8 core metric groups."""
    torch.set_num_threads(1)

    route_file = ensure_scenario_route_file(scenario, seed)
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
        signal_mode=signal_mode,
    )

    regime = traffic_regime if traffic_regime is not None else ("peak" if scenario == "peak" else "normal")
    obs_dim = int(env.observation_space.shape[0])
    controller = create_controller(
        algorithm,
        seed,
        signal_mode=env.signal_mode,
        traffic_regime=regime,
        obs_dim=obs_dim,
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

    dir_avg_waits: list[float] = []
    for d in ["N", "S", "E", "W"]:
        d_waits = [
            float(rec.get("accum_wait", 0.0))
            for rec in vehicle_records.values()
            if rec.get("direction") == d
        ]
        dir_avg_waits.append(float(np.mean(d_waits)) if d_waits else 0.0)
    fairness_index_s = float(np.std(dir_avg_waits))

    metrics = {
        "algorithm": algorithm,
        "signal_mode": env.signal_mode,
        "program_id": env.program_id,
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
        "phase_switch_count": int(phase_switch_count),
        "effective_green_ratio": round(effective_green_ratio, 4),
        "pending_vehicles_end": pending_vehicles_end,
        "mean_depart_delay_s": round(mean_depart_delay_s, 2),
        "system_avg_wait_s": round(system_avg_wait_s, 2),
        "collisions": int(info.get("collisions", 0)),
        "teleports": int(info.get("teleports", 0)),
    }

    return metrics, dynamics_records


def _worker_run(task: tuple[str, str, int, int, bool, bool]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Top-level worker function for ProcessPoolExecutor."""
    algo, sc, seed, sim_max_time, record_dyn, use_libsumo = task
    return run_single_simulation(
        algorithm=algo,
        scenario=sc,
        seed=seed,
        sim_max_time=sim_max_time,
        record_step_dynamics=record_dyn,
        use_libsumo=use_libsumo,
    )


def run_benchmark_matrix(
    sim_max_time: int = 3600,
    output_raw_file: str = "results/raw_benchmark_metrics.csv",
    output_summary_file: str = "results/benchmark_summary.csv",
    output_peak_dynamics_file: str = "results/peak_dynamics.csv",
    output_wave_dynamics_file: str = "results/dynamic_wave_dynamics.csv",
    max_workers: int = 6,
    use_libsumo: bool = False,
) -> None:
    """Run full 4 x 4 x 5 = 80 simulations matrix."""
    os.makedirs("results", exist_ok=True)

    # Pre-generate all canonical & multi-seed route files sequentially so workers never collide on XML writes
    for sc in SCENARIOS:
        for s in SEEDS:
            ensure_scenario_route_file(sc, s)

    tasks: list[tuple[str, str, int, int, bool, bool]] = []
    for algo in ALGORITHMS:
        for sc in SCENARIOS:
            for s in SEEDS:
                record_dyn = (sc in ("peak", "dynamic_wave") and s == 42)
                tasks.append((algo, sc, s, sim_max_time, record_dyn, use_libsumo))

    total_runs = len(tasks)
    t_global_start = time.time()

    logger.info("=" * 70)
    logger.info(f"STARTING BATCH BENCHMARK MATRIX: {total_runs} SIMULATIONS (workers={max_workers})")
    logger.info(f"Algorithms: {ALGORITHMS}")
    logger.info(f"Scenarios:  {SCENARIOS}")
    logger.info(f"Seeds:      {SEEDS}")
    logger.info(f"Sim Time:   {sim_max_time}s per run")
    logger.info("=" * 70)

    raw_results: list[dict[str, Any]] = []
    all_peak_dynamics: list[dict[str, Any]] = []
    all_wave_dynamics: list[dict[str, Any]] = []

    completed_count = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(_worker_run, t): t for t in tasks}
        for future in as_completed(future_to_task):
            algo, sc, s, _, _, _ = future_to_task[future]
            metrics, dynamics = future.result()
            completed_count += 1
            raw_results.append(metrics)

            if dynamics:
                if sc == "peak":
                    all_peak_dynamics.extend(dynamics)
                elif sc == "dynamic_wave":
                    all_wave_dynamics.extend(dynamics)

            logger.info(
                f"[{completed_count:02d}/{total_runs}] {algo:12s} | {sc:12s} | seed={s:3d} | "
                f"Wait={metrics['avg_waiting_time_s']:5.1f}s | Delay={metrics['avg_delay_s']:5.1f}s | "
                f"Q={metrics['mean_queue_veh']:5.1f} ({metrics['mean_queue_m']:5.1f}m) | "
                f"Thru={metrics['throughput_veh_h']:6.1f} | Inf={metrics['inference_time_mean_ms']:.4f}ms | "
                f"Col={metrics['collisions']} Tel={metrics['teleports']}"
            )

    # Sort raw_results deterministically by ALGORITHMS, SCENARIOS, SEEDS
    algo_order = {a: i for i, a in enumerate(ALGORITHMS)}
    scenario_order = {s: i for i, s in enumerate(SCENARIOS)}
    seed_order = {s: i for i, s in enumerate(SEEDS)}
    raw_results.sort(
        key=lambda r: (
            algo_order[r["algorithm"]],
            scenario_order[r["scenario"]],
            seed_order[r["seed"]],
        )
    )

    with open(output_raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_results)

    total_benchmark_time = time.time() - t_global_start
    logger.info("=" * 70)
    logger.info(f"BENCHMARK COMPLETE: {len(raw_results)}/{total_runs} RUNS IN {total_benchmark_time / 60:.2f} MINUTES")
    logger.info("=" * 70)

    if all_peak_dynamics:
        dyn_peak_df = pd.DataFrame(all_peak_dynamics)
        dyn_peak_df["algo_rank"] = dyn_peak_df["algorithm"].map(algo_order)
        dyn_peak_df = dyn_peak_df.sort_values(["algo_rank", "step_time"]).drop(columns=["algo_rank"])
        dyn_peak_df.to_csv(output_peak_dynamics_file, index=False)
        logger.info(f"Saved {len(dyn_peak_df)} peak dynamics records to {output_peak_dynamics_file}")

    if all_wave_dynamics:
        dyn_wave_df = pd.DataFrame(all_wave_dynamics)
        dyn_wave_df["algo_rank"] = dyn_wave_df["algorithm"].map(algo_order)
        dyn_wave_df = dyn_wave_df.sort_values(["algo_rank", "step_time"]).drop(columns=["algo_rank"])
        dyn_wave_df.to_csv(output_wave_dynamics_file, index=False)
        logger.info(f"Saved {len(dyn_wave_df)} dynamic_wave dynamics records to {output_wave_dynamics_file}")

    raw_df = pd.DataFrame(raw_results)
    metric_cols = [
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
        "phase_switch_count",
        "effective_green_ratio",
        "pending_vehicles_end",
        "mean_depart_delay_s",
        "system_avg_wait_s",
    ]

    summary_rows: list[dict[str, Any]] = []
    grouped = raw_df.groupby(["scenario", "algorithm"])

    for (sc, algo), group in grouped:
        row: dict[str, Any] = {"scenario": sc, "algorithm": algo, "runs": len(group)}
        for m in metric_cols:
            mean_val = float(group[m].mean())
            std_val = float(group[m].std())
            if m in ("effective_green_ratio", "total_co2_kg", "inference_time_mean_ms", "inference_time_p95_ms", "inference_time_max_ms"):
                prec = 4
            else:
                prec = 2
            row[f"{m}_mean"] = round(mean_val, prec)
            row[f"{m}_std"] = round(std_val, prec)
            row[f"{m}_display"] = f"{mean_val:.{prec}f} ± {std_val:.{prec}f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df["sc_rank"] = summary_df["scenario"].map(scenario_order)
    summary_df["algo_rank"] = summary_df["algorithm"].map(algo_order)
    summary_df = summary_df.sort_values(by=["sc_rank", "algo_rank"]).drop(columns=["sc_rank", "algo_rank"])
    summary_df.to_csv(output_summary_file, index=False)
    logger.info(f"Saved aggregated benchmark summary to {output_summary_file}")


FIXED_TIME_5X3_CONFIGS: list[tuple[str, str, str]] = [
    ("split_4phase", "split", "normal"),
    ("split_4phase", "split", "peak"),
    ("symmetric_4phase", "symmetric", "normal"),
    ("symmetric_4phase", "symmetric", "peak"),
]

FIXED_TIME_5X3_FIELDNAMES: list[str] = [
    "algorithm",
    "program_id",
    "signal_mode",
    "scenario",
    "seed",
    *[f for f in RAW_FIELDNAMES if f not in ("algorithm", "scenario", "seed")],
]


def _worker_run_5x3(task: tuple[str, str, str, int, int, bool]) -> dict[str, Any]:
    """Worker function for Fixed-Time 5x3 4-scenario matrix."""
    _program_id, signal_mode, scenario, seed, sim_max_time, use_libsumo = task
    metrics, _ = run_single_simulation(
        algorithm="Fixed-Time",
        scenario=scenario,
        seed=seed,
        sim_max_time=sim_max_time,
        record_step_dynamics=False,
        use_libsumo=use_libsumo,
        signal_mode=signal_mode,
        traffic_regime=scenario,
    )
    return metrics


def run_fixed_time_5x3_matrix(
    sim_max_time: int = 3600,
    output_raw_file: str = "results/fixed_time_5x3_raw.csv",
    output_summary_file: str = "results/fixed_time_5x3_summary.csv",
    output_md_file: str = "results/fixed_time_5x3_summary.md",
    max_workers: int = 5,
    use_libsumo: bool = True,
) -> None:
    """Run Fixed-Time 4-scenario x 5-seed = 20-simulation benchmark on 5x3 network."""
    os.makedirs(os.path.dirname(output_raw_file) or "results", exist_ok=True)

    for sc in ("normal", "peak"):
        for s in SEEDS:
            ensure_scenario_route_file(sc, s)

    tasks: list[tuple[str, str, str, int, int, bool]] = [
        (program_id, signal_mode, sc, s, sim_max_time, use_libsumo)
        for program_id, signal_mode, sc in FIXED_TIME_5X3_CONFIGS
        for s in SEEDS
    ]
    total_runs = len(tasks)
    t_start = time.time()

    logger.info("=" * 70)
    logger.info(f"FIXED-TIME 5x3 BENCHMARK MATRIX: {total_runs} SIMULATIONS (workers={max_workers}, libsumo={use_libsumo})")
    logger.info("Configs: split_4phase/normal, split_4phase/peak, symmetric_4phase/normal, symmetric_4phase/peak")
    logger.info(f"Seeds:   {SEEDS} | Sim Time: {sim_max_time}s")
    logger.info("=" * 70)

    raw_results: list[dict[str, Any]] = []
    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {executor.submit(_worker_run_5x3, t): t for t in tasks}
        for future in as_completed(future_to_task):
            metrics = future.result()
            completed += 1
            raw_results.append(metrics)
            logger.info(
                f"[{completed:02d}/{total_runs}] {metrics['program_id']:16s} | {metrics['scenario']:6s} | "
                f"seed={metrics['seed']:3d} | Wait={metrics['avg_waiting_time_s']:5.1f}s | "
                f"Delay={metrics['avg_delay_s']:5.1f}s | Q={metrics['mean_queue_veh']:5.1f} | "
                f"Thru={metrics['throughput_veh_h']:6.1f} | Comp={metrics['completion_rate_pct']:5.1f}% | "
                f"Col={metrics['collisions']} Tel={metrics['teleports']}"
            )

    config_order = {(pid, sc): i for i, (pid, _sm, sc) in enumerate(FIXED_TIME_5X3_CONFIGS)}
    seed_order = {s: i for i, s in enumerate(SEEDS)}
    raw_results.sort(
        key=lambda r: (config_order[(r["program_id"], r["scenario"])], seed_order[r["seed"]])
    )

    with open(output_raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIXED_TIME_5X3_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(raw_results)

    raw_df = pd.DataFrame(raw_results)
    summary_metrics = [
        "avg_waiting_time_s",
        "in_network_avg_wait_s",
        "avg_delay_s",
        "mean_queue_veh",
        "peak_queue_veh",
        "mean_queue_m",
        "mean_queue_pcu",
        "throughput_veh_h",
        "completed_trips",
        "completion_rate_pct",
        "collisions",
        "teleports",
    ]

    summary_rows: list[dict[str, Any]] = []
    for program_id, signal_mode, sc in FIXED_TIME_5X3_CONFIGS:
        group = raw_df[(raw_df["program_id"] == program_id) & (raw_df["scenario"] == sc)]
        row: dict[str, Any] = {
            "program_id": program_id,
            "signal_mode": signal_mode,
            "scenario": sc,
            "runs": len(group),
        }
        for m in summary_metrics:
            mean_val = float(group[m].mean())
            std_val = float(group[m].std())
            row[f"{m}_mean"] = round(mean_val, 2)
            row[f"{m}_std"] = round(std_val, 2)
            row[f"{m}_display"] = f"{mean_val:.2f} ± {std_val:.2f}"
        row["collisions_total"] = int(group["collisions"].sum())
        row["teleports_total"] = int(group["teleports"].sum())
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_summary_file, index=False)

    md_lines = [
        "# Fixed-Time 5x3 Benchmark Summary (4 Scenarios x 5 Seeds, 3,600s)",
        "",
        "| Program | Signal Mode | Scenario | Avg Wait (s) | Avg Delay (s) | Mean Queue (veh) | Mean Queue (m) | Throughput (veh/h) | Completion (%) | Collisions (total) | Teleports (total) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['program_id']} | {r['signal_mode']} | {r['scenario']} | "
            f"{r['avg_waiting_time_s_display']} | {r['avg_delay_s_display']} | "
            f"{r['mean_queue_veh_display']} | {r['mean_queue_m_display']} | "
            f"{r['throughput_veh_h_display']} | {r['completion_rate_pct_display']} | "
            f"{r['collisions_total']} | {r['teleports_total']} |"
        )
    with open(output_md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    elapsed = time.time() - t_start
    logger.info("=" * 70)
    logger.info(f"FIXED-TIME 5x3 COMPLETE: {len(raw_results)}/{total_runs} RUNS IN {elapsed / 60:.2f} MIN")
    logger.info(f"Saved: {output_raw_file}, {output_summary_file}, {output_md_file}")
    logger.info("=" * 70)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SUMO traffic signal benchmark.")
    parser.add_argument("--sim-max-time", type=int, default=3600, help="Simulation duration in seconds.")
    parser.add_argument("--workers", type=int, default=6, help="Number of parallel worker processes.")
    parser.add_argument("--use-libsumo", action="store_true", help="Use libsumo in each worker process.")
    parser.add_argument(
        "--fixed-time-5x3",
        action="store_true",
        help="Run Fixed-Time 4-scenario x 5-seed (20-run) benchmark on 5x3 network.",
    )
    args = parser.parse_args()
    if args.fixed_time_5x3:
        run_fixed_time_5x3_matrix(
            sim_max_time=args.sim_max_time,
            max_workers=args.workers,
            use_libsumo=True,
        )
        return
    run_benchmark_matrix(
        sim_max_time=args.sim_max_time,
        max_workers=args.workers,
        use_libsumo=args.use_libsumo,
    )


if __name__ == "__main__":
    main()
