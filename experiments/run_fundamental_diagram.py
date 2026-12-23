"""Fundamental Diagram (k - v - q) Demand-Sweep Runner for 3x3 & 5x3 RTOR Intersections.

Sweeps 10 traffic demand levels (from free-flow to oversaturation) across
selected algorithms and collects 60s-window macroscopic traffic telemetry:
  - Density: k_veh_km (veh/km), k_pcu_km (PCU/km)
  - Space-mean speed: v_kmh (km/h), v_pcu_kmh (km/h)
  - Flow: q_veh_h (veh/h), q_pcu_h (PCU/h), plus Edie identity q_edie = k * v
  - Average waiting time: avg_wait_s

Supports parallel execution via ProcessPoolExecutor and sharding via
`--algo` / `--demand-levels` for GitHub Actions Matrix.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import logging
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch

from controllers.base_controller import BaseTrafficController
from env.sumo_env import SumoIntersectionEnv
from experiments.run_benchmark import (
    ALGORITHMS,
    _normalize_signal_mode_program,
    _parse_algorithms,
    create_controller,
)
from scenarios.generate_scenarios import FD_DEMAND_LEVELS, generate_fd_route_file

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("FundamentalDiagramRunner")

FD_FIELDNAMES = [
    "topology",
    "algo",
    "signal_mode",
    "demand_veh_h",
    "seed",
    "window_t",
    "k_veh_km",
    "k_pcu_km",
    "v_kmh",
    "v_pcu_kmh",
    "q_veh_h",
    "q_pcu_h",
    "q_total_veh_h",
    "q_total_pcu_h",
    "q_edie_veh_h",
    "q_edie_pcu_h",
    "avg_wait_s",
]


def _resolve_best_signal_mode(default_mode: str = "symmetric") -> str:
    """Read best_signal_mode from results/3x3/best_signal_mode.json if available."""
    import json

    best_path = os.path.join(PROJECT_ROOT, "results", "3x3", "best_signal_mode.json")
    if os.path.exists(best_path):
        try:
            with open(best_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return str(data.get("best_signal_mode", default_mode))
        except (OSError, ValueError):
            pass
    return default_mode


def _run_fd_single(task: tuple[str, str, str, int, int, int, int, int, bool, str]) -> list[dict[str, Any]]:
    """Run one (topology, algo, demand_veh_h) simulation and return 60s FD window rows."""
    torch.set_num_threads(1)
    topology, algo, signal_mode, demand_veh_h, seed, sim_max_time, warmup_s, window_s, use_libsumo, transfer_mode = task

    norm_program = _normalize_signal_mode_program(signal_mode)
    regime_threshold = 8500 if topology == "3x3" else 11400
    traffic_regime = "peak" if demand_veh_h >= regime_threshold else "normal"
    route_file = generate_fd_route_file(
        topology=topology,
        demand_veh_h=demand_veh_h,
        seed=seed,
        duration=float(sim_max_time),
    )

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
        collect_fd_series=True,
        fd_window_s=window_s,
        fd_warmup_s=warmup_s,
    )
    ctrl = create_controller(
        algo_name=algo,
        seed=seed,
        signal_mode=norm_program,
        traffic_regime=traffic_regime,
        obs_dim=32,
        topology=topology,
        transfer_mode=transfer_mode,
    )

    try:
        obs, info = env.reset(seed=seed)
        ctrl.reset()
        done = False
        while not done:
            action = ctrl.act(obs, info)
            obs, _rew, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        records = env.get_fd_records()
    finally:
        env.close()

    rows: list[dict[str, Any]] = []
    for rec in records:
        rows.append({
            **rec,
            "algo": algo,
            "signal_mode": norm_program,
            "demand_veh_h": int(demand_veh_h),
            "seed": int(seed),
        })
    return rows


def run_fundamental_diagram_sweep(
    topology: str = "3x3",
    signal_mode: str | None = None,
    algos: list[str] | None = None,
    demand_levels: list[int] | None = None,
    seed: int = 42,
    sim_max_time: int = 3600,
    warmup_s: int = 300,
    window_s: int = 60,
    workers: int = 4,
    use_libsumo: bool = True,
    transfer_mode: str = "native",
    output_csv: str | None = None,
) -> list[dict[str, Any]]:
    """Execute Fundamental Diagram demand sweep across algorithms and demand levels."""
    norm_topo = BaseTrafficController.normalize_topology(topology)
    resolved_mode = signal_mode if signal_mode else _resolve_best_signal_mode("symmetric")
    norm_program = _normalize_signal_mode_program(resolved_mode)
    resolved_algos = list(algos or ALGORITHMS)
    resolved_demands = list(demand_levels or FD_DEMAND_LEVELS[norm_topo])
    out_path = output_csv or os.path.join("results", "fd", f"fd_raw_{norm_topo}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Pre-generate route files sequentially so workers do not race on XML writes
    for d in resolved_demands:
        generate_fd_route_file(
            topology=norm_topo,
            demand_veh_h=d,
            seed=seed,
            duration=float(sim_max_time),
        )

    tasks = [
        (norm_topo, algo, norm_program, int(d), int(seed), int(sim_max_time), int(warmup_s), int(window_s), use_libsumo, transfer_mode)
        for algo in resolved_algos
        for d in resolved_demands
    ]

    logger.info(
        f"[FD Sweep/{norm_topo}] Starting {len(tasks)} simulations "
        f"(mode={norm_program}, algos={resolved_algos}, demands={resolved_demands}, workers={workers})"
    )

    all_rows: list[dict[str, Any]] = []
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as executor:
            futures = {executor.submit(_run_fd_single, t): t for t in tasks}
            done_cnt = 0
            for fut in as_completed(futures):
                _t = futures[fut]
                rows = fut.result()
                done_cnt += 1
                all_rows.extend(rows)
                logger.info(
                    f"[{done_cnt:02d}/{len(tasks)}] {norm_topo} | {_t[1]:22s} | demand={_t[3]:5d} veh/h | windows={len(rows)}"
                )

    algo_order = {a: i for i, a in enumerate(resolved_algos)}
    all_rows.sort(key=lambda r: (algo_order.get(r["algo"], 99), r["demand_veh_h"], r["window_t"]))

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FD_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)
    logger.info(f"[FD Sweep/{norm_topo}] Saved {len(all_rows)} window rows -> {out_path}")
    return all_rows


def _parse_demand_levels(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fundamental Diagram (k-v-q) sweep.")
    parser.add_argument("--topology", choices=["3x3", "5x3"], default="3x3")
    parser.add_argument("--signal-mode", type=str, default=None, help="Defaults to results/3x3/best_signal_mode.json (symmetric).")
    parser.add_argument("--algos", "--algo", dest="algos", type=str, default=None, help="Comma-separated algorithms.")
    parser.add_argument("--demand-levels", "--demand-level", dest="demand_levels", type=str, default=None, help="Comma-separated demand levels (veh/h).")
    parser.add_argument("--demand-indices", type=str, default=None, help="Comma-separated 0-based indices into FD_DEMAND_LEVELS[topology].")
    parser.add_argument("--transfer-mode", choices=["native", "zeroshot", "finetuned"], default="native")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sim-max-time", type=int, default=3600)
    parser.add_argument("--warmup-s", type=int, default=300)
    parser.add_argument("--window-s", type=int, default=60)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-libsumo", action="store_true")
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    algos = _parse_algorithms(args.algos)
    demands = _parse_demand_levels(args.demand_levels)
    if demands is None and args.demand_indices:
        all_levels = FD_DEMAND_LEVELS[args.topology]
        idxs = [int(p.strip()) for p in args.demand_indices.split(",") if p.strip()]
        demands = [all_levels[i] for i in idxs]

    run_fundamental_diagram_sweep(
        topology=args.topology,
        signal_mode=args.signal_mode,
        algos=algos,
        demand_levels=demands,
        seed=args.seed,
        sim_max_time=args.sim_max_time,
        warmup_s=args.warmup_s,
        window_s=args.window_s,
        workers=args.workers,
        use_libsumo=not args.no_libsumo,
        transfer_mode=args.transfer_mode,
        output_csv=args.output_csv,
    )


if __name__ == "__main__":
    main()
