"""Batch Benchmarking Runner for SUMO Mixed Traffic Intersection.

Executes full 100-simulation experimental matrix:
  - 4 Algorithms: Fixed-Time, Max-Pressure, Trained Q-Learning, Trained DQN
  - 5 Scenarios: Low (565 veh/h), Medium (1,394 veh/h), Peak (2,450 veh/h),
                 Asymmetric (80% North-South), Burst Wave (3,000 veh/h)
  - 5 Independent Random Seeds: [42, 101, 202, 303, 404]
  => 4 x 5 x 5 = 100 simulations (each 1,000 to 1,800 seconds).

Measures 6 Core Quantitative Metric Groups:
  1. Average Waiting Time (s)
  2. Average Travel Time & Delay (s)
  3. Peak & Mean Queue Length (vehicles & PCU)
  4. Intersection Throughput (veh/h)
  5. Total CO2 Emissions (g) & Fuel Consumption (ml)
  6. Directional Fairness Index (std of waiting times across N, S, E, W)

Outputs:
  - results/raw_benchmark_metrics.csv: All 100 individual runs
  - results/benchmark_summary.csv: Grouped mean and std deviations
  - results/peak_dynamics.csv: High-resolution time-series for Congested Peak scenario
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from typing import Any, Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd

from env.sumo_env import SumoIntersectionEnv
from controllers.fixed_time import FixedTimeController
from controllers.max_pressure import MaxPressureController
from controllers.q_learning import QLearningController
from controllers.dqn import DQNController

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("BenchmarkRunner")

ALGORITHMS = ["Fixed-Time", "Max-Pressure", "Q-Learning", "DQN"]
SCENARIOS = ["low", "medium", "peak", "asym", "burst"]
SEEDS = [42, 101, 202, 303, 404]

FREE_FLOW_TRAVEL_TIME_SEC = 16.0  # Approx free-flow time for 220m corridor at 13.89 m/s (50 km/h)


def create_controller(algo_name: str, seed: int):
    """Instantiate and load the requested controller with frozen evaluation weights."""
    if algo_name == "Fixed-Time":
        return FixedTimeController(
            phase_durations={0: 40.0, 1: 15.0, 2: 25.0, 3: 15.0},
            default_delta_time=5.0,
        )
    elif algo_name == "Max-Pressure":
        return MaxPressureController(
            min_green=10.0,
            motorcycle_pcu=0.25,
            car_pcu=1.0,
            default_delta_time=5.0,
        )
    elif algo_name == "Q-Learning":
        model_path = os.path.join(PROJECT_ROOT, "models", "saved_models", "q_learning_trained.npz")
        ctrl = QLearningController(training=False, seed=seed)
        if os.path.exists(model_path):
            ctrl.load(model_path)
            ctrl.training = False
        else:
            logger.warning(f"Q-Learning model not found at {model_path}. Using uninitialized table!")
        return ctrl
    elif algo_name == "DQN":
        model_path = os.path.join(PROJECT_ROOT, "models", "saved_models", "dqn_trained.pt")
        ctrl = DQNController(training=False, seed=seed)
        if os.path.exists(model_path):
            ctrl.load(model_path)
            ctrl.training = False
        else:
            logger.warning(f"DQN model not found at {model_path}. Using uninitialized weights!")
        return ctrl
    else:
        raise ValueError(f"Unknown algorithm: {algo_name}")


def run_single_simulation(
    algorithm: str,
    scenario: str,
    seed: int,
    sim_max_time: int = 1000,
    record_step_dynamics: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Execute a single simulation run and compute 6 core metric groups."""
    env = SumoIntersectionEnv(
        route_file=f"scenarios/scenario_{scenario}.rou.xml",
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        lateral_resolution=0.8,
        seed=seed,
    )

    controller = create_controller(algorithm, seed)
    obs, info = env.reset(seed=seed)
    controller.reset()

    # Telemetry trackers
    queues_veh: List[int] = []
    queues_pcu: List[float] = []
    
    # Cumulative emissions
    total_co2_mg = 0.0
    total_co2_moto_mg = 0.0
    total_co2_car_mg = 0.0
    total_fuel_ml = 0.0
    total_fuel_moto_ml = 0.0
    total_fuel_car_ml = 0.0

    # In-network telemetry trackers
    cum_waiting_time = 0.0
    total_vehicle_steps = 0
    phase_switch_count = 0
    prev_action: Optional[int] = None

    # Vehicle-level trip metrics: vid -> {depart, last_seen, accum_wait, direction}
    vehicle_records: Dict[str, Dict[str, Any]] = {}

    # Dynamics for Figure 3 and 7
    dynamics_records: List[Dict[str, Any]] = []

    step_dt = 5.0
    done = False
    step_count = 0

    try:
        while not done:
            action = controller.act(obs, info)
            if prev_action is not None and action != prev_action:
                phase_switch_count += 1
            prev_action = action

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step_count += 1

            sim_time = float(info.get("step_time", step_count * step_dt))
            q_veh = int(info.get("total_queue", 0))
            q_pcu = float(info.get("total_queue_pcu", 0.0))

            queues_veh.append(q_veh)
            queues_pcu.append(q_pcu)

            # In-network telemetry accumulation
            step_wait = float(info.get("total_waiting_time", 0.0))
            step_vehs = int(info.get("active_motorcycles", 0) + info.get("active_cars", 0))
            cum_waiting_time += step_wait
            total_vehicle_steps += step_vehs

            # Accumulate emissions over step duration directly from micro-step environment telemetry
            step_co2 = float(info.get("step_co2_mg", info.get("co2_emission_mg", 0.0)))
            step_co2_moto = float(info.get("step_co2_motorcycle_mg", info.get("co2_motorcycle_mg", 0.0)))
            step_co2_car = float(info.get("step_co2_car_mg", info.get("co2_car_mg", 0.0)))
            step_fuel = float(info.get("step_fuel_ml", info.get("fuel_consumption_ml", 0.0)))
            step_fuel_moto = float(info.get("step_fuel_motorcycle_ml", info.get("fuel_motorcycle_ml", 0.0)))
            step_fuel_car = float(info.get("step_fuel_car_ml", info.get("fuel_car_ml", 0.0)))

            total_co2_mg += step_co2
            total_co2_moto_mg += step_co2_moto
            total_co2_car_mg += step_co2_car
            total_fuel_ml += step_fuel
            total_fuel_moto_ml += step_fuel_moto
            total_fuel_car_ml += step_fuel_car

            # Active vehicle tracking for individual delays and directional fairness
            conn = env.traci_conn
            if conn is not None:
                active_vids = conn.vehicle.getIDList()
                for vid in active_vids:
                    if vid not in vehicle_records:
                        try:
                            dep = float(conn.vehicle.getDeparture(vid))
                        except Exception:
                            dep = sim_time

                        # Determine origin direction (N, S, E, W) from vehicle ID or route/road
                        direction = "UNKNOWN"
                        parts = vid.split("_")
                        if len(parts) >= 2 and parts[1] in ("N", "S", "E", "W"):
                            direction = parts[1]
                        else:
                            try:
                                road = conn.vehicle.getRoadID(vid)
                                for d, edge in [("N", "N2J0"), ("S", "S2J0"), ("E", "E2J0"), ("W", "W2J0")]:
                                    if edge in road:
                                        direction = d
                                        break
                            except Exception:
                                pass

                        vehicle_records[vid] = {
                            "depart": dep,
                            "accum_wait": 0.0,
                            "last_seen": sim_time,
                            "direction": direction,
                        }
                    try:
                        vehicle_records[vid]["accum_wait"] = float(conn.vehicle.getAccumulatedWaitingTime(vid))
                        vehicle_records[vid]["last_seen"] = sim_time
                    except Exception:
                        pass

            if record_step_dynamics:
                dynamics_records.append({
                    "step_time": sim_time,
                    "algorithm": algorithm,
                    "scenario": scenario,
                    "seed": seed,
                    "total_queue_veh": q_veh,
                    "total_queue_pcu": round(q_pcu, 2),
                    "total_waiting_time": round(info.get("total_waiting_time", 0.0), 2),
                    "active_motorcycles": info.get("active_motorcycles", 0),
                    "active_cars": info.get("active_cars", 0),
                    "co2_motorcycle_mg": round(step_co2_moto, 2),
                    "co2_car_mg": round(step_co2_car, 2),
                    "fuel_motorcycle_ml": round(step_fuel_moto, 2),
                    "fuel_car_ml": round(step_fuel_car, 2),
                })

            obs = next_obs

    finally:
        env.close()

    # Calculate final derived metrics
    completed_trips = int(info.get("throughput", 0))
    throughput_veh_h = (float(completed_trips) / float(sim_max_time)) * 3600.0

    # Vehicle-level waiting times and delays
    all_waits: List[float] = [rec["accum_wait"] for rec in vehicle_records.values()]
    all_delays: List[float] = [
        max(0.0, (rec["last_seen"] - rec["depart"]) - FREE_FLOW_TRAVEL_TIME_SEC)
        for rec in vehicle_records.values()
        if (rec["last_seen"] - rec["depart"]) >= FREE_FLOW_TRAVEL_TIME_SEC
    ]

    avg_waiting_time_s = float(np.mean(all_waits)) if all_waits else 0.0
    avg_delay_s = float(np.mean(all_delays)) if all_delays else 0.0

    mean_queue_veh = float(np.mean(queues_veh)) if queues_veh else 0.0
    peak_queue_veh = int(np.max(queues_veh)) if queues_veh else 0
    mean_queue_pcu = float(np.mean(queues_pcu)) if queues_pcu else 0.0
    peak_queue_pcu = float(np.max(queues_pcu)) if queues_pcu else 0.0

    total_co2_g = total_co2_mg / 1000.0  # Convert mg to grams
    total_co2_moto_g = total_co2_moto_mg / 1000.0
    total_co2_car_g = total_co2_car_mg / 1000.0

    # In-network average waiting time (cumulative waiting time / total vehicle steps)
    in_network_avg_wait_s = (
        float(cum_waiting_time / total_vehicle_steps)
        if total_vehicle_steps > 0
        else 0.0
    )

    # Phase-switch and lost-time metrics (Varaiya 2013)
    effective_green_ratio = float(max(0.0, 1.0 - (phase_switch_count * 3.0 / float(sim_max_time))))

    # Directional Fairness Index: standard deviation of average waiting time across N, S, E, W
    dir_avg_waits: List[float] = []
    for d in ["N", "S", "E", "W"]:
        d_waits = [
            rec["accum_wait"]
            for rec in vehicle_records.values()
            if rec.get("direction") == d
        ]
        w_d = float(np.mean(d_waits)) if d_waits else 0.0
        dir_avg_waits.append(w_d)

    fairness_index_s = float(np.std(dir_avg_waits))

    metrics = {
        "algorithm": algorithm,
        "scenario": scenario,
        "seed": seed,
        "avg_waiting_time_s": round(avg_waiting_time_s, 2),
        "in_network_avg_wait_s": round(in_network_avg_wait_s, 2),
        "avg_delay_s": round(avg_delay_s, 2),
        "mean_queue_veh": round(mean_queue_veh, 2),
        "peak_queue_veh": peak_queue_veh,
        "mean_queue_pcu": round(mean_queue_pcu, 2),
        "peak_queue_pcu": round(peak_queue_pcu, 2),
        "throughput_veh_h": round(throughput_veh_h, 2),
        "total_co2_g": round(total_co2_g, 2),
        "co2_motorcycle_g": round(total_co2_moto_g, 2),
        "co2_car_g": round(total_co2_car_g, 2),
        "total_fuel_ml": round(total_fuel_ml, 2),
        "fuel_motorcycle_ml": round(total_fuel_moto_ml, 2),
        "fuel_car_ml": round(total_fuel_car_ml, 2),
        "fairness_index_s": round(fairness_index_s, 2),
        "phase_switch_count": int(phase_switch_count),
        "effective_green_ratio": round(effective_green_ratio, 4),
        "completed_trips": completed_trips,
        "collisions": int(info.get("collisions", 0)),
        "teleports": int(info.get("teleports", 0)),
    }

    return metrics, dynamics_records


def run_benchmark_matrix(
    sim_max_time: int = 1000,
    output_raw_file: str = "results/raw_benchmark_metrics.csv",
    output_summary_file: str = "results/benchmark_summary.csv",
    output_dynamics_file: str = "results/peak_dynamics.csv",
):
    """Run full 4 x 5 x 5 = 100 simulations matrix."""
    os.makedirs("results", exist_ok=True)

    raw_results: List[Dict[str, Any]] = []
    all_peak_dynamics: List[Dict[str, Any]] = []

    total_runs = len(ALGORITHMS) * len(SCENARIOS) * len(SEEDS)
    current_run = 0
    t_global_start = time.time()

    logger.info("=" * 70)
    logger.info(f"STARTING BATCH BENCHMARK MATRIX: {total_runs} SIMULATIONS")
    logger.info(f"Algorithms: {ALGORITHMS}")
    logger.info(f"Scenarios:  {SCENARIOS}")
    logger.info(f"Seeds:      {SEEDS}")
    logger.info(f"Sim Time:   {sim_max_time}s per run")
    logger.info("=" * 70)

    # Header for raw metrics
    raw_fieldnames = [
        "algorithm",
        "scenario",
        "seed",
        "avg_waiting_time_s",
        "in_network_avg_wait_s",
        "avg_delay_s",
        "mean_queue_veh",
        "peak_queue_veh",
        "mean_queue_pcu",
        "peak_queue_pcu",
        "throughput_veh_h",
        "total_co2_g",
        "co2_motorcycle_g",
        "co2_car_g",
        "total_fuel_ml",
        "fuel_motorcycle_ml",
        "fuel_car_ml",
        "fairness_index_s",
        "phase_switch_count",
        "effective_green_ratio",
        "completed_trips",
        "collisions",
        "teleports",
    ]

    # Initialize CSV with header
    with open(output_raw_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=raw_fieldnames)
        writer.writeheader()

    for algo in ALGORITHMS:
        for sc in SCENARIOS:
            for s in SEEDS:
                current_run += 1
                t0 = time.time()
                is_peak_seed_42 = (sc == "peak" and s == 42)

                logger.info(
                    f"[{current_run:03d}/{total_runs}] Running {algo:12s} | "
                    f"Scenario: {sc:6s} | Seed: {s:3d}..."
                )

                metrics, dynamics = run_single_simulation(
                    algorithm=algo,
                    scenario=sc,
                    seed=s,
                    sim_max_time=sim_max_time,
                    record_step_dynamics=is_peak_seed_42,
                )

                raw_results.append(metrics)
                if dynamics:
                    all_peak_dynamics.extend(dynamics)

                # Append to raw CSV immediately for safety
                with open(output_raw_file, "a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=raw_fieldnames)
                    writer.writerow(metrics)

                dt = time.time() - t0
                logger.info(
                    f"       Done in {dt:4.1f}s | Wait: {metrics['avg_waiting_time_s']:5.1f}s | "
                    f"InNetWait: {metrics['in_network_avg_wait_s']:5.1f}s | "
                    f"Delay: {metrics['avg_delay_s']:5.1f}s | Mean Q: {metrics['mean_queue_veh']:4.1f} | "
                    f"Thru: {metrics['throughput_veh_h']:6.1f} veh/h | Fairness: {metrics['fairness_index_s']:4.1f}s | "
                    f"Switches: {metrics['phase_switch_count']:2d} (EffGreen: {metrics['effective_green_ratio']:.2f})"
                )

    total_benchmark_time = time.time() - t_global_start
    logger.info("=" * 70)
    logger.info(f"BENCHMARK COMPLETE: 100/100 RUNS FINISHED IN {total_benchmark_time / 60:.2f} MINUTES")
    logger.info("=" * 70)

    # Save Peak Dynamics for Figure 3
    if all_peak_dynamics:
        dyn_df = pd.DataFrame(all_peak_dynamics)
        dyn_df.to_csv(output_dynamics_file, index=False)
        logger.info(f"Saved {len(dyn_df)} peak dynamics records to {output_dynamics_file}")

    # Compute Summary Table: Group by (scenario, algorithm) -> mean & std
    raw_df = pd.DataFrame(raw_results)
    metric_cols = [
        "avg_waiting_time_s",
        "in_network_avg_wait_s",
        "avg_delay_s",
        "mean_queue_veh",
        "peak_queue_veh",
        "mean_queue_pcu",
        "peak_queue_pcu",
        "throughput_veh_h",
        "total_co2_g",
        "co2_motorcycle_g",
        "co2_car_g",
        "total_fuel_ml",
        "fuel_motorcycle_ml",
        "fuel_car_ml",
        "fairness_index_s",
        "phase_switch_count",
        "effective_green_ratio",
    ]

    summary_rows: List[Dict[str, Any]] = []
    grouped = raw_df.groupby(["scenario", "algorithm"])

    for (sc, algo), group in grouped:
        row: Dict[str, Any] = {"scenario": sc, "algorithm": algo, "runs": len(group)}
        for m in metric_cols:
            mean_val = group[m].mean()
            std_val = group[m].std()
            row[f"{m}_mean"] = round(float(mean_val), 2)
            row[f"{m}_std"] = round(float(std_val), 2)
            row[f"{m}_display"] = f"{mean_val:.2f} ± {std_val:.2f}"
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    # Order by scenario then algorithm
    scenario_order = {s: i for i, s in enumerate(SCENARIOS)}
    algo_order = {a: i for i, a in enumerate(ALGORITHMS)}
    summary_df["sc_rank"] = summary_df["scenario"].map(scenario_order)
    summary_df["algo_rank"] = summary_df["algorithm"].map(algo_order)
    summary_df = summary_df.sort_values(by=["sc_rank", "algo_rank"]).drop(columns=["sc_rank", "algo_rank"])
    summary_df.to_csv(output_summary_file, index=False)
    logger.info(f"Saved aggregated benchmark summary to {output_summary_file}")


def main():
    run_benchmark_matrix(sim_max_time=1000)


if __name__ == "__main__":
    main()
