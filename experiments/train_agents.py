"""Parallel Reinforcement Learning Agent Training Script for SUMO 3x3 & 5x3 (36D) Mixed Traffic.

Trains Compact Semi-MDP Tabular Q-Learning and Dueling Double-DQN agents using parallel
`libsumo` rollout collectors across `normal` and `peak` scenarios and dual signal modes
(`split`, `symmetric`), with:
  - Zero test-seed leakage: test seeds [42, 101, 202, 303, 404] are strictly excluded
    from both training and validation; route files are cached in a temporary directory.
  - FixedTimeController validation baseline measured/cached on VALIDATION_SEEDS per mode.
  - Two-branch Early Stopping (`EARLY_STOP_BAD` and `EARLY_STOP_CONVERGED`), with
    `--max-episodes 0` (unlimited by default, controlled by early stopping).

Saves checkpoints:
  - models/saved_models/q_learning_split.npz (+ q_learning_trained.npz backward compat)
  - models/saved_models/q_learning_symmetric.npz
  - models/saved_models/dqn_split.pt (+ dqn_trained.pt backward compat)
  - models/saved_models/dqn_symmetric.pt

Logs training history to:
  - results/training_log_q.csv
  - results/training_log_dqn.csv
  - results/training_log.csv
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from controllers.base_controller import BaseTrafficController
from controllers.dqn import DQNController
from controllers.fixed_time import FixedTimeController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv
from scenarios.generate_scenarios import (
    FLEET_MIX_BOUNDS,
    SCENARIO_SEED_OFFSETS,
    TOPOLOGY_SCENARIOS,
    TOPOLOGY_TURN_PROBS,
    generate_scenario_vehicles,
    write_rou_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("TrainAgents")

DEFAULT_WORKERS: int = 4


def _default_worker_count() -> int:
    """Return fixed default worker count (4) for parallel rollout collectors."""
    return DEFAULT_WORKERS


TEST_SEEDS: frozenset[int] = frozenset({42, 101, 202, 303, 404})
VALIDATION_SEEDS: tuple[int, ...] = (9001, 9002)
DEFAULT_SCENARIOS: list[str] = ["normal", "peak"]
DEFAULT_SIGNAL_MODES: list[str] = ["split", "symmetric"]
DEFAULT_ROUTE_CACHE_DIR: str = os.path.join(tempfile.gettempdir(), "sumo_train_cache")


def _default_cache_dir(topology: str = "5x3") -> str:
    """Return topology-isolated temporary route cache directory."""
    norm_topo = BaseTrafficController.normalize_topology(topology)
    return os.path.join(tempfile.gettempdir(), f"sumo_{norm_topo}_train_cache")

TRAINING_LOG_FIELDNAMES: list[str] = [
    "agent",
    "signal_mode",
    "episode",
    "scenario",
    "cumulative_reward",
    "avg_waiting_time",
    "mean_step_total_waiting_s",
    "avg_loss",
    "epsilon",
    "throughput",
    "duration_sec",
    "mean_inference_ms",
    "val_system_avg_wait_s",
    "val_throughput_veh_h",
    "val_zero_starvation",
    "grad_steps",
    "q_coverage_pct",
]


def assert_no_test_seed_leakage(seed: int) -> None:
    """Ensure a training or validation seed never overlaps with held-out test seeds."""
    if int(seed) in TEST_SEEDS:
        raise ValueError(
            f"Data leakage guard: seed {seed} is in held-out TEST_SEEDS {sorted(TEST_SEEDS)}."
        )


def get_cached_route_file(
    scenario: str,
    seed: int,
    cache_dir: str | None = None,
    duration: float = 3600.0,
    topology: str = "5x3",
) -> str:
    """Generate and cache a temporary route file outside scenarios/ to avoid repo pollution."""
    assert_no_test_seed_leakage(seed)
    norm_topo = BaseTrafficController.normalize_topology(topology)
    rates_map = TOPOLOGY_SCENARIOS[norm_topo]
    if scenario not in rates_map:
        raise ValueError(f"Unknown scenario {scenario!r}. Expected one of {list(rates_map)}")

    resolved_cache_dir = cache_dir if cache_dir is not None else _default_cache_dir(norm_topo)
    os.makedirs(resolved_cache_dir, exist_ok=True)
    route_path = os.path.join(
        resolved_cache_dir, f"scenario_{norm_topo}_{scenario}_seed{int(seed)}.rou.xml"
    )
    if not os.path.exists(route_path):
        eff_seed = int(seed) + SCENARIO_SEED_OFFSETS[scenario]
        vehicles = generate_scenario_vehicles(
            rates_map[scenario],
            duration=duration,
            seed=eff_seed,
            topology=norm_topo,
        )
        write_rou_file(route_path, vehicles)
    return route_path


@dataclass
class EarlyStoppingMonitor:
    """Two-branch Early Stopping Monitor for RL Traffic Signal Training.

    Tracks both overall mean metrics and per-regime (`normal`, `peak`) metrics:
    Branch 1 (EARLY_STOP_BAD):
      - Immediate stop on NaN/Inf, collisions > 0, or teleports > 0.
      - Post-warmup/post-epsilon-decay stop if agent fails to beat FixedTime
        on overall mean OR on any tracked regime (`normal`/`peak`), or exhibits
        starvation for `patience_bad` consecutive validations.
    Branch 2 (EARLY_STOP_CONVERGED):
      - Post-warmup/post-epsilon-decay stop if agent beats FixedTime on all
        tracked regimes with zero_starvation=True, collisions=0, teleports=0 AND
        validation wait plateaus (< `min_delta` improvement across mean and regimes)
        for `patience_good` consecutive validations.
    """

    baseline_wait: float
    baseline_thru: float
    warmup_cycles: int = 4
    patience_bad: int = 4
    patience_good: int = 3
    min_delta: float = 1.5
    min_epsilon_for_stop: float = 0.15
    regime_baselines: dict[str, dict[str, float]] | None = None

    best_wait: float | None = None
    best_regime_waits: dict[str, float] | None = None
    best_any_wait: float | None = None
    best_any_regime_waits: dict[str, float] | None = None
    bad_streak: int = 0
    good_streak: int = 0

    def __post_init__(self) -> None:
        if self.best_regime_waits is None:
            self.best_regime_waits = {}
        if self.best_any_regime_waits is None:
            self.best_any_regime_waits = {}

    @staticmethod
    def _format_regime_summary(by_regime: dict[str, dict[str, Any]]) -> str:
        if not by_regime:
            return "n/a"
        parts = []
        for scen in sorted(by_regime):
            m = by_regime[scen]
            parts.append(
                f"{scen}(wait={float(m['mean_wait']):.2f}s, thru={float(m['mean_thru']):.1f}, "
                f"zero_starve={bool(m['zero_starvation'])})"
            )
        return "; ".join(parts)

    def step(
        self,
        cycle: int,
        epsilon: float,
        val_metrics: dict[str, Any],
        has_nan: bool = False,
    ) -> tuple[str, str]:
        """Evaluate current validation metrics and return (decision, reason)."""
        mean_wait = float(val_metrics["mean_wait"])
        mean_thru = float(val_metrics["mean_thru"])
        zero_starvation = bool(val_metrics["zero_starvation"])
        collisions = int(val_metrics.get("collisions", 0))
        teleports = int(val_metrics.get("teleports", 0))
        by_regime: dict[str, dict[str, Any]] = val_metrics.get("by_regime") or {}

        if has_nan or not math.isfinite(mean_wait) or not math.isfinite(mean_thru):
            return ("EARLY_STOP_BAD", "NaN/Inf detected in training or validation metrics.")

        if collisions > 0 or teleports > 0:
            return (
                "EARLY_STOP_BAD",
                f"Safety violation during validation: collisions={collisions}, teleports={teleports}.",
            )

        if cycle <= self.warmup_cycles or epsilon > self.min_epsilon_for_stop:
            if self.best_any_wait is None or mean_wait < self.best_any_wait:
                self.best_any_wait = mean_wait
            if zero_starvation and (self.best_wait is None or mean_wait < self.best_wait):
                self.best_wait = mean_wait
            if by_regime:
                for scen, rm in by_regime.items():
                    rw = float(rm["mean_wait"])
                    if scen not in self.best_any_regime_waits or rw < self.best_any_regime_waits[scen]:
                        self.best_any_regime_waits[scen] = rw
                    if zero_starvation and bool(rm.get("zero_starvation", False)) and (
                        scen not in self.best_regime_waits or rw < self.best_regime_waits[scen]
                    ):
                        self.best_regime_waits[scen] = rw
            return ("CONTINUE", "warmup_or_exploration")

        beats_overall = (
            zero_starvation
            and mean_wait < self.baseline_wait
            and mean_thru >= self.baseline_thru * 0.99
        )
        beats_regimes = True
        beats_regimes_for_bad = True
        if self.regime_baselines and by_regime:
            for scen, base in self.regime_baselines.items():
                if scen not in by_regime:
                    continue
                rm = by_regime[scen]
                r_zero = bool(rm.get("zero_starvation", False))
                r_wait = float(rm["mean_wait"])
                r_thru = float(rm["mean_thru"])
                if not (
                    r_zero
                    and r_wait < float(base["mean_wait"])
                    and r_thru >= float(base["mean_thru"]) * 0.99
                ):
                    beats_regimes = False
                # Allow 5% tolerance on normal regime for EARLY_STOP_BAD only (never lowers CONVERGED bar)
                bad_wait_tol = 1.05 if scen == "normal" else 1.0
                bad_thru_tol = 0.98 if scen == "normal" else 0.99
                if not (
                    r_zero
                    and r_wait <= float(base["mean_wait"]) * bad_wait_tol
                    and r_thru >= float(base["mean_thru"]) * bad_thru_tol
                ):
                    beats_regimes_for_bad = False

        beats_fixed_time = beats_overall and beats_regimes
        acceptable_for_bad = beats_overall and beats_regimes_for_bad
        regime_str = self._format_regime_summary(by_regime)

        if not beats_fixed_time:
            mean_still_improving = (
                self.best_any_wait is not None and (self.best_any_wait - mean_wait) >= self.min_delta
            )
            regime_still_improving = False
            if by_regime:
                for scen, rm in by_regime.items():
                    rw = float(rm["mean_wait"])
                    prev_any = self.best_any_regime_waits.get(scen)
                    if prev_any is not None and (prev_any - rw) >= self.min_delta:
                        regime_still_improving = True
                    if prev_any is None or rw < prev_any:
                        self.best_any_regime_waits[scen] = rw
            if self.best_any_wait is None or mean_wait < self.best_any_wait:
                self.best_any_wait = mean_wait

            self.good_streak = 0
            if mean_still_improving or regime_still_improving:
                self.bad_streak = 0
                reason = "improving_within_normal_tolerance" if acceptable_for_bad else "improving_below_baseline"
                return ("CONTINUE", reason)

            self.bad_streak += 1
            if self.bad_streak >= self.patience_bad:
                scope_msg = (
                    "plateau inside normal-regime tolerance band without beating strict FixedTime"
                    if acceptable_for_bad
                    else "Post-warmup failure to beat FixedTime"
                )
                return (
                    "EARLY_STOP_BAD",
                    (
                        f"{scope_msg} (and no improvement >= {self.min_delta:.2f}s) "
                        f"for {self.bad_streak} validations "
                        f"(wait={mean_wait:.2f}s vs baseline={self.baseline_wait:.2f}s, "
                        f"thru={mean_thru:.1f} vs baseline={self.baseline_thru:.1f}, "
                        f"zero_starvation={zero_starvation}, regimes=[{regime_str}])."
                    ),
                )
            streak_prefix = "within_normal_tolerance_streak" if acceptable_for_bad else "below_baseline_streak"
            return ("CONTINUE", f"{streak_prefix}_{self.bad_streak}")

        self.bad_streak = 0
        mean_improved = self.best_wait is None or (self.best_wait - mean_wait) >= self.min_delta
        regime_improved = False
        if by_regime:
            for scen, rm in by_regime.items():
                rw = float(rm["mean_wait"])
                prev_best = self.best_regime_waits.get(scen)
                if prev_best is None or (prev_best - rw) >= self.min_delta:
                    regime_improved = True
                if prev_best is None or rw < prev_best:
                    self.best_regime_waits[scen] = rw

        if mean_improved or regime_improved:
            if self.best_wait is None or mean_wait < self.best_wait:
                self.best_wait = mean_wait
            self.good_streak = 0
            return ("CONTINUE", "improving_above_baseline")

        self.good_streak += 1
        if self.good_streak >= self.patience_good:
            return (
                "EARLY_STOP_CONVERGED",
                (
                    f"[EARLY_STOP_CONVERGED] Beats FixedTime (wait={mean_wait:.2f}s < {self.baseline_wait:.2f}s, "
                    f"thru={mean_thru:.1f} >= {self.baseline_thru * 0.99:.1f}, regimes=[{regime_str}]) "
                    f"with zero_starvation=True, collisions=0, teleports=0 and "
                    f"{self.good_streak} consecutive validations < min_delta={self.min_delta:.2f}s."
                ),
            )
        return ("CONTINUE", f"converging_streak_{self.good_streak}")


def _write_agent_log(records: list[dict[str, Any]], path: str) -> None:
    """Write per-agent training history CSV."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_LOG_FIELDNAMES)
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Saved {len(records)} records to {path}")


def update_training_log(
    records: list[dict[str, Any]],
    log_file: str = "results/training_log.csv",
) -> None:
    """Save or merge agent+signal_mode training history into log_file."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    valid_modes = set(BaseTrafficController.SIGNAL_MODE_ALIASES.keys())
    valid_scenarios = {"normal", "peak"}
    replace_keys = {
        (r["agent"], BaseTrafficController.normalize_signal_mode(r["signal_mode"]))
        for r in records
        if r.get("signal_mode", "").strip().lower() in valid_modes
    }

    existing: list[dict[str, Any]] = []
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    raw_mode = (row.get("signal_mode") or "").strip().lower()
                    raw_scen = (row.get("scenario") or "").strip().lower()
                    if raw_mode not in valid_modes or raw_scen not in valid_scenarios:
                        continue
                    norm_mode = BaseTrafficController.normalize_signal_mode(raw_mode)
                    key = (row.get("agent", ""), norm_mode)
                    if key not in replace_keys:
                        cleaned = {k: row.get(k, "") for k in TRAINING_LOG_FIELDNAMES}
                        cleaned["signal_mode"] = norm_mode
                        existing.append(cleaned)
        except (OSError, csv.Error):
            existing = []

    combined = existing + records
    with open(log_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_LOG_FIELDNAMES)
        writer.writeheader()
        writer.writerows(combined)
    logger.info(f"Updated training log ({len(combined)} total records) at {log_file}")


def _log_protocol_message(
    topic: str,
    status: str,
    priority: str,
    title: str,
    context: str,
    content: str,
    artifacts: list[str],
    evidence: str,
    next_steps: str,
) -> str:
    """Write a structured message to .messages/ following PROTOCOL.md."""
    msg_dir = os.path.join(PROJECT_ROOT, ".messages")
    os.makedirs(msg_dir, exist_ok=True)
    now = datetime.now(timezone.utc)
    fname = f"{now.strftime('%Y%m%d_%H%M')}_rl_engineer_to_teamlead_{topic}.md"
    fpath = os.path.join(msg_dir, fname)
    art_lines = "\n".join(f"- `{a}`" for a in artifacts) if artifacts else "- None"
    body = f"""---
date: {now.strftime('%Y-%m-%d %H:%M:%S')}
sender: rl_engineer
receiver: teamlead
priority: {priority}
status: {status}
related_phase: Phase 4
---

# {title}

## 1. Mục Đích & Bối Cảnh (Context & Objective)
{context}

## 2. Nội Dung / Đề Xuất Kỹ Thuật (Technical Content)
{content}

## 3. Sản Phẩm Bàn Giao / Artifacts
{art_lines}

## 4. Bằng Chứng Kiểm Thử / Nghiệm Thu (Verification Evidence)
{evidence}

## 5. Khuyến Nghị & Hành Động Tiếp Theo (Next Steps & Blockers)
{next_steps}
"""
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(body)
    return fpath


def _rollout_fixed_time_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one FixedTimeController validation episode in an isolated process."""
    scenario = str(task["scenario"])
    seed = int(task["seed"])
    sim_max_time = int(task["sim_max_time"])
    use_libsumo = bool(task["use_libsumo"])
    signal_mode = str(task["signal_mode"])
    route_file = str(task["route_file"])
    topology = str(task.get("topology", "5x3"))

    env = SumoIntersectionEnv(
        route_file=route_file,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
        signal_mode=signal_mode,
        fast_train_mode=True,
        topology=topology,
    )
    ctrl = FixedTimeController(
        action_dim=4,
        obs_dim=36,
        signal_mode=signal_mode,
        traffic_regime=scenario,
        topology=topology,
    )
    active_phases: set[int] = set()
    try:
        obs, info = env.reset(seed=seed)
        ctrl.reset()
        done = False
        while not done:
            action = ctrl.act(obs, info)
            active_phases.add(int(action))
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
    finally:
        env.close()

    throughput = int(info.get("throughput", 0))
    throughput_veh_h = float(throughput) * (3600.0 / max(float(sim_max_time), 1.0))
    return {
        "scenario": scenario,
        "seed": seed,
        "system_avg_wait_s": float(info.get("system_avg_wait_s", 0.0)),
        "throughput": throughput,
        "throughput_veh_h": throughput_veh_h,
        "phase_switch_count": int(info.get("phase_switch_count", 0)),
        "active_phases": sorted(active_phases),
        "collisions": int(info.get("collisions", 0)),
        "teleports": int(info.get("teleports", 0)),
    }


def _compute_baseline_by_regime(runs: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Aggregate FixedTime baseline wait & throughput per scenario regime."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(str(run["scenario"]), []).append(run)
    return {
        scen: {
            "mean_wait": float(np.mean([r["system_avg_wait_s"] for r in s_runs])),
            "mean_thru": float(np.mean([r["throughput_veh_h"] for r in s_runs])),
        }
        for scen, s_runs in grouped.items()
    }


def _compute_baseline_config_fingerprint(
    topology: str,
    signal_mode: str,
    scenarios: list[str],
    sim_max_time: int,
) -> str:
    """Compute SHA-256 fingerprint of network geometry, fleet, scenarios, and FixedTime presets."""
    norm_topo = BaseTrafficController.normalize_topology(topology)
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    h = hashlib.sha256()
    topo_cfg = BaseTrafficController.TOPOLOGY_CONFIGS[norm_topo]
    for rel_path in (str(topo_cfg["net_file"]), "net/mixed_vehicles.add.xml"):
        full_path = os.path.join(PROJECT_ROOT, rel_path)
        if os.path.isfile(full_path):
            with open(full_path, "rb") as f:
                h.update(f.read())
    meta = {
        "topology": norm_topo,
        "signal_mode": norm_mode,
        "sim_max_time": int(sim_max_time),
        "scenarios": sorted(set(scenarios)),
        "scenario_rates": {s: TOPOLOGY_SCENARIOS[norm_topo].get(s) for s in sorted(set(scenarios))},
        "turn_probs": TOPOLOGY_TURN_PROBS[norm_topo],
        "fleet_mix_bounds": FLEET_MIX_BOUNDS,
        "fixed_time_presets": {
            s: FixedTimeController.get_preset_durations(norm_mode, s, topology=norm_topo)
            for s in sorted(set(scenarios))
            if s in ("normal", "peak")
        },
        "validation_seeds": list(VALIDATION_SEEDS),
    }
    h.update(json.dumps(meta, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def measure_fixed_time_baseline(
    signal_mode: str,
    scenarios: list[str],
    sim_max_time: int = 3600,
    use_libsumo: bool = True,
    workers: int = DEFAULT_WORKERS,
    cache_dir: str | None = None,
    baseline_cache_path: str | None = None,
    topology: str = "5x3",
) -> dict[str, Any]:
    """Measure or load cached FixedTimeController baseline on VALIDATION_SEEDS."""
    norm_topo = BaseTrafficController.normalize_topology(topology)
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    resolved_cache_dir = cache_dir if cache_dir is not None else _default_cache_dir(norm_topo)
    explicit_cache_override = baseline_cache_path is not None
    results_subdir = os.path.join(PROJECT_ROOT, "results", norm_topo) if norm_topo != "5x3" else os.path.join(PROJECT_ROOT, "results")
    default_cache_path = os.path.join(
        results_subdir, f"fixed_time_val_baseline_{norm_mode}.json"
    )
    if baseline_cache_path is None:
        if list(scenarios) == DEFAULT_SCENARIOS:
            baseline_cache_path = default_cache_path
        else:
            scen_tag = "_".join(scenarios)
            baseline_cache_path = os.path.join(
                results_subdir, f"fixed_time_val_baseline_{norm_mode}_{scen_tag}.json"
            )

    expected_fp = _compute_baseline_config_fingerprint(
        norm_topo, norm_mode, list(scenarios), int(sim_max_time)
    )
    superset_fp = _compute_baseline_config_fingerprint(
        norm_topo, norm_mode, list(DEFAULT_SCENARIOS), int(sim_max_time)
    )

    candidate_paths = [baseline_cache_path]
    if default_cache_path not in candidate_paths:
        candidate_paths.append(default_cache_path)

    for cand_path in candidate_paths:
        if not os.path.exists(cand_path):
            continue
        try:
            with open(cand_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            cached_fp = cached.get("config_fingerprint")
            fp_ok = (
                (cached_fp in (expected_fp, superset_fp))
                if cached_fp is not None
                else explicit_cache_override
            )
            if (
                fp_ok
                and cached.get("topology", "5x3") == norm_topo
                and cached.get("signal_mode") == norm_mode
                and int(cached.get("sim_max_time", 0)) == int(sim_max_time)
                and set(scenarios).issubset(set(cached.get("scenarios", [])))
                and list(cached.get("validation_seeds", [])) == list(VALIDATION_SEEDS)
                and cached.get("runs")
            ):
                filtered_runs = [
                    r for r in cached["runs"] if str(r.get("scenario")) in set(scenarios)
                ]
                if filtered_runs:
                    mean_wait = float(np.mean([r["system_avg_wait_s"] for r in filtered_runs]))
                    mean_thru = float(np.mean([r["throughput_veh_h"] for r in filtered_runs]))
                    payload = {
                        "topology": norm_topo,
                        "signal_mode": norm_mode,
                        "sim_max_time": int(sim_max_time),
                        "scenarios": list(scenarios),
                        "validation_seeds": list(VALIDATION_SEEDS),
                        "config_fingerprint": cached_fp or expected_fp,
                        "mean_system_avg_wait_s": mean_wait,
                        "mean_throughput_veh_h": mean_thru,
                        "by_regime": _compute_baseline_by_regime(filtered_runs),
                        "runs": filtered_runs,
                    }
                    logger.info(
                        f"[Baseline] Loaded cached FixedTime ({norm_topo}/{norm_mode}, {scenarios}) val baseline: "
                        f"wait={mean_wait:.2f}s, thru={mean_thru:.1f} veh/h"
                    )
                    return payload
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass

    tasks = []
    for scen in scenarios:
        for val_seed in VALIDATION_SEEDS:
            route_file = get_cached_route_file(
                scen,
                val_seed,
                cache_dir=resolved_cache_dir,
                duration=float(sim_max_time),
                topology=norm_topo,
            )
            tasks.append({
                "topology": norm_topo,
                "scenario": scen,
                "seed": val_seed,
                "sim_max_time": sim_max_time,
                "use_libsumo": use_libsumo,
                "signal_mode": norm_mode,
                "route_file": route_file,
            })

    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks)))) as executor:
        results = list(executor.map(_rollout_fixed_time_worker, tasks))

    mean_wait = float(np.mean([r["system_avg_wait_s"] for r in results]))
    mean_thru = float(np.mean([r["throughput_veh_h"] for r in results]))
    by_regime = _compute_baseline_by_regime(results)
    payload = {
        "topology": norm_topo,
        "signal_mode": norm_mode,
        "sim_max_time": int(sim_max_time),
        "scenarios": list(scenarios),
        "validation_seeds": list(VALIDATION_SEEDS),
        "config_fingerprint": expected_fp,
        "mean_system_avg_wait_s": mean_wait,
        "mean_throughput_veh_h": mean_thru,
        "by_regime": by_regime,
        "runs": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(baseline_cache_path)), exist_ok=True)
    with open(baseline_cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(
        f"[Baseline] Measured FixedTime ({norm_topo}/{norm_mode}) val baseline: "
        f"wait={mean_wait:.2f}s, thru={mean_thru:.1f} veh/h"
    )
    return payload


def _controlled_queue_penalty(info: dict[str, Any]) -> float:
    """Return halting queue penalty on signal-controlled lanes (excluding RTOR _0 lanes)."""
    lane_pcu = info.get("lane_queues_pcu")
    lane_veh = info.get("lane_queues")
    q_pcu = (
        sum(
            float(v)
            for k, v in lane_pcu.items()
            if not str(k).endswith("_0")
        )
        if isinstance(lane_pcu, dict) and lane_pcu
        else float(info.get("total_queue_pcu", 0.0))
    )
    q_veh = (
        sum(
            float(v)
            for k, v in lane_veh.items()
            if not str(k).endswith("_0")
        )
        if isinstance(lane_veh, dict) and lane_veh
        else float(info.get("total_queue", 0.0))
    )
    return max(0.0, q_pcu + 0.1 * q_veh)


def _compute_eff_reward(
    info: dict[str, Any],
    next_info: dict[str, Any],
    action: int,
    prev_phase: int,
    switch_penalty: float = 8.0,
    reward_scale: float = 0.05,
    dt: float | None = None,
    gamma: float = 0.90,
) -> float:
    """Compute telescoping queue-delta reward on signal-controlled lanes (excluding RTOR _0).

    Rewards net queue reduction (`prev_q - next_q`) minus yellow and switch clearance
    penalties. Zero-centered telescoping differences avoid large negative background
    offsets, value aliasing across regimes, and dt-duration asymmetry between stay
    (5s) and switch (18s).
    """
    del dt, gamma  # Kept for signature compatibility with callers/tests.
    prev_q = _controlled_queue_penalty(info)
    next_q = _controlled_queue_penalty(next_info)

    is_switch = int(action) != int(prev_phase)
    yellow_s = max(0.0, float(next_info.get("step_yellow_time_s", 0.0)))
    switch_pen = max(0.0, float(switch_penalty)) if is_switch else 0.0
    yellow_pen = 0.5 * yellow_s

    raw_reward = (prev_q - next_q) - yellow_pen - switch_pen
    return float(raw_reward * reward_scale)


def _controlled_total_pcu(info: dict[str, Any]) -> float:
    """Return total PCU (halting + moving) on signal-controlled lanes (excluding RTOR _0 lanes)."""
    lane_tot = info.get("lane_total_pcu")
    if isinstance(lane_tot, dict) and lane_tot:
        return max(
            0.0,
            sum(float(v) for k, v in lane_tot.items() if not str(k).endswith("_0")),
        )
    return _controlled_queue_penalty(info)


def _controlled_lyapunov_potential(
    info: dict[str, Any],
    pending_weight: float = 0.85,
    quad_weight: float = 0.08,
    use_total_in_network: bool = False,
    decouple_pending: bool = False,
    pending_quad_weight: float = 0.0,
    pending_cross_divisor: float | None = None,
    use_movement_mean: bool = False,
    bottleneck_pending_cross_weight: float = 0.0,
) -> float:
    """Compute per-lane or per-movement linear + quadratic Lyapunov backlog potential.

    When `use_movement_mean=True`, lanes on each approach are aggregated into the 2 controlled
    movements (Straight = inner lanes mean, Left = outer lane) so 6-lane NS_STRAIGHT and 2-lane
    NS_LEFT/EW_LEFT have equal discharge scale (matching 36D obs[0:12] and Webster equisaturation).
    """
    lane_tot = info.get("lane_total_pcu") if use_total_in_network else None
    lane_pcu = lane_tot if (isinstance(lane_tot, dict) and lane_tot) else info.get("lane_queues_pcu")
    lane_veh = info.get("lane_queues")
    pw = max(0.0, float(pending_weight))
    cw = max(0.0, float(quad_weight))
    cp = max(0.0, float(pending_quad_weight))
    cb = max(0.0, float(bottleneck_pending_cross_weight))
    cdiv = float(pending_cross_divisor) if (pending_cross_divisor is not None and float(pending_cross_divisor) > 0.0) else None

    if not isinstance(lane_pcu, dict) or not lane_pcu:
        base = (
            _controlled_total_pcu(info) if use_total_in_network else _controlled_queue_penalty(info)
        ) + pw * max(0.0, float(info.get("pending_vehicles_end", 0.0)))
        return float(base + 0.5 * cw * base * base)

    ctrl_lanes_by_dir: dict[str, list[str]] = {"N": [], "S": [], "E": [], "W": []}
    for lane_id in lane_pcu:
        lane_str = str(lane_id)
        if lane_str.endswith("_0"):
            continue
        d = lane_str[0] if lane_str else ""
        if d in ctrl_lanes_by_dir:
            ctrl_lanes_by_dir[d].append(lane_str)

    pend_by_dir = info.get("pending_by_direction")
    has_dir_pend = isinstance(pend_by_dir, dict) and len(pend_by_dir) > 0
    total_pend = max(0.0, float(info.get("pending_vehicles_end", 0.0)))
    total_ctrl = sum(len(v) for v in ctrl_lanes_by_dir.values())

    potential = 0.0
    for d, lanes in ctrl_lanes_by_dir.items():
        if not lanes:
            continue
        if has_dir_pend:
            dir_pend = max(0.0, float(pend_by_dir.get(d, 0.0)))
        else:
            dir_pend = total_pend * (len(lanes) / max(total_ctrl, 1))
        if use_movement_mean:
            sorted_lanes = sorted(lanes)
            groups = [sorted_lanes[:-1], [sorted_lanes[-1]]] if len(sorted_lanes) >= 2 else [sorted_lanes]
            p_d = pw * dir_pend
            eff_div = cdiv if cdiv is not None else float(len(groups))
            pend_share = p_d / eff_div
            lin_rem = p_d * (1.0 - float(len(groups)) / eff_div)
            potential += lin_rem + 0.5 * cp * p_d * p_d
            for grp in groups:
                grp_q = 0.0
                for lane_str in grp:
                    q_p = max(0.0, float(lane_pcu.get(lane_str, 0.0)))
                    q_v = (
                        0.0
                        if use_total_in_network
                        else (max(0.0, float(lane_veh.get(lane_str, 0.0))) if isinstance(lane_veh, dict) else 0.0)
                    )
                    grp_q += q_p + 0.1 * q_v
                q_bar = grp_q / float(len(grp))
                b_m = q_bar + pend_share
                potential += b_m + 0.5 * cw * b_m * b_m
        elif cdiv is not None:
            p_d = pw * dir_pend
            pend_share = p_d / cdiv
            lin_rem = p_d * (1.0 - float(len(lanes)) / cdiv)
            potential += lin_rem + 0.5 * cp * p_d * p_d
            for lane_str in lanes:
                q_p = max(0.0, float(lane_pcu.get(lane_str, 0.0)))
                q_v = (
                    0.0
                    if use_total_in_network
                    else (max(0.0, float(lane_veh.get(lane_str, 0.0))) if isinstance(lane_veh, dict) else 0.0)
                )
                b_l = q_p + 0.1 * q_v + pend_share
                potential += b_l + 0.5 * cw * b_l * b_l
        elif decouple_pending:
            p_d = pw * dir_pend
            potential += p_d + 0.5 * cp * p_d * p_d
            max_q_d = 0.0
            for lane_str in lanes:
                q_p = max(0.0, float(lane_pcu.get(lane_str, 0.0)))
                q_v = (
                    0.0
                    if use_total_in_network
                    else (max(0.0, float(lane_veh.get(lane_str, 0.0))) if isinstance(lane_veh, dict) else 0.0)
                )
                q_l = q_p + 0.1 * q_v
                if q_l > max_q_d:
                    max_q_d = q_l
                potential += q_l + 0.5 * cw * q_l * q_l
            if cb > 0.0 and p_d > 0.0:
                potential += cb * p_d * max_q_d
        else:
            pend_per_lane = (pw * dir_pend) / float(len(lanes))
            for lane_str in lanes:
                q_p = max(0.0, float(lane_pcu.get(lane_str, 0.0)))
                q_v = (
                    0.0
                    if use_total_in_network
                    else (max(0.0, float(lane_veh.get(lane_str, 0.0))) if isinstance(lane_veh, dict) else 0.0)
                )
                b_l = q_p + 0.1 * q_v + pend_per_lane
                potential += b_l + 0.5 * cw * b_l * b_l
    return float(potential)


def _compute_semi_mdp_reward(
    info: dict[str, Any],
    next_info: dict[str, Any],
    action: int,
    prev_phase: int,
    switch_penalty: float = 6.0,
    reward_scale: float = 0.05,
    dt: float = 5.0,
    gamma: float = 0.92,
    dt_stay: float = 5.0,
    pending_weight: float = 0.525,
    holding_weight: float = 0.015,
    delta_weight: float = 1.0,
    use_total_in_network_delta: bool = False,
    throughput_weight: float = 0.0,
    yellow_queue_weight: float = 0.0,
    rate_normalize: bool = False,
    quad_weight: float = 0.0,
    decouple_pending: bool = False,
    pending_quad_weight: float = 0.0,
    pending_cross_divisor: float | None = None,
    use_movement_mean: bool = False,
    bottleneck_pending_cross_weight: float = 0.0,
    exact_semimdp_integral: bool = False,
) -> float:
    """Compute backlog-aware Semi-MDP reward for RL controllers (Q-Learning & DQN)."""
    prev_ctrl_q = _controlled_queue_penalty(info)
    next_ctrl_q = _controlled_queue_penalty(next_info)
    prev_pending = max(0.0, float(info.get("pending_vehicles_end", 0.0)))
    next_pending = max(0.0, float(next_info.get("pending_vehicles_end", 0.0)))

    pw = max(0.0, float(pending_weight))
    prev_total = prev_ctrl_q + pw * prev_pending
    next_total = next_ctrl_q + pw * next_pending
    avg_total = 0.5 * (prev_total + next_total)

    cw = max(0.0, float(quad_weight))
    cp = max(0.0, float(pending_quad_weight))
    cb = max(0.0, float(bottleneck_pending_cross_weight))
    if cw > 0.0 or ((decouple_pending or pending_cross_divisor is not None) and (cp > 0.0 or cb > 0.0)):
        prev_pot = _controlled_lyapunov_potential(
            info,
            pending_weight=pw,
            quad_weight=cw,
            use_total_in_network=bool(use_total_in_network_delta),
            decouple_pending=bool(decouple_pending),
            pending_quad_weight=cp,
            pending_cross_divisor=pending_cross_divisor,
            use_movement_mean=bool(use_movement_mean),
            bottleneck_pending_cross_weight=cb,
        )
        next_pot = _controlled_lyapunov_potential(
            next_info,
            pending_weight=pw,
            quad_weight=cw,
            use_total_in_network=bool(use_total_in_network_delta),
            decouple_pending=bool(decouple_pending),
            pending_quad_weight=cp,
            pending_cross_divisor=pending_cross_divisor,
            use_movement_mean=bool(use_movement_mean),
            bottleneck_pending_cross_weight=cb,
        )
        queue_delta = prev_pot - next_pot
    elif use_total_in_network_delta:
        prev_delta_base = _controlled_total_pcu(info) + pw * prev_pending
        next_delta_base = _controlled_total_pcu(next_info) + pw * next_pending
        queue_delta = prev_delta_base - next_delta_base
    else:
        queue_delta = prev_total - next_total

    is_switch = int(action) != int(prev_phase)
    yellow_s = max(0.0, float(next_info.get("step_yellow_time_s", 0.0)))
    switch_pen = max(0.0, float(switch_penalty)) if is_switch else 0.0
    yellow_pen = 0.5 * yellow_s + max(0.0, float(yellow_queue_weight)) * yellow_s * avg_total

    dt_pos = max(1.0, float(dt))
    dt_base = max(1.0, float(dt_stay))

    thru_bonus = (
        max(0.0, float(throughput_weight)) * max(0.0, float(next_info.get("step_arrived", 0.0)))
        if throughput_weight > 0.0
        else 0.0
    )

    if exact_semimdp_integral:
        steps_eq = dt_pos / dt_base
        if 0.0 < float(gamma) < 1.0:
            gamma_eff = float(gamma) ** steps_eq
            disc_sum = (1.0 - gamma_eff) / (1.0 - float(gamma))
        else:
            disc_sum = steps_eq
        integral_scale = disc_sum / steps_eq
        holding_pen = max(0.0, float(holding_weight)) * disc_sum * dt_base * avg_total
        raw_reward = (
            (float(delta_weight) * queue_delta + thru_bonus) * integral_scale
            - holding_pen
            - yellow_pen
            - switch_pen
        )
    elif rate_normalize:
        rate_scale = dt_base / dt_pos
        holding_pen = max(0.0, float(holding_weight)) * dt_base * avg_total
        raw_reward = (
            (float(delta_weight) * queue_delta + thru_bonus - yellow_pen - switch_pen) * rate_scale
            - holding_pen
        )
    else:
        if 0.0 < float(gamma) < 1.0:
            gamma_eff = float(gamma) ** (dt_pos / dt_base)
            holding_dur = ((1.0 - gamma_eff) / (1.0 - float(gamma))) * dt_base
        else:
            holding_dur = dt_pos
        holding_pen = max(0.0, float(holding_weight)) * holding_dur * avg_total
        raw_reward = (
            float(delta_weight) * queue_delta
            + thru_bonus
            - holding_pen
            - yellow_pen
            - switch_pen
        )
    return float(raw_reward * reward_scale)


_compute_q_learning_reward = _compute_semi_mdp_reward


class BalancedReplayBuffer:
    """Regime-separated replay buffer ensuring balanced sampling across scenarios."""

    def __init__(
        self,
        scenarios: list[str],
        capacity: int = 60000,
        obs_dim: int = 36,
        seed: int | None = None,
    ) -> None:
        from controllers.dqn import ReplayBuffer

        self.scenarios = list(scenarios)
        per_regime_cap = max(1000, int(capacity) // max(1, len(self.scenarios)))
        self.buffers: dict[str, ReplayBuffer] = {
            scen: ReplayBuffer(
                capacity=per_regime_cap,
                obs_dim=obs_dim,
                seed=(seed + idx) if seed is not None else None,
            )
            for idx, scen in enumerate(self.scenarios)
        }

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gamma_eff: float = 0.95,
        scenario: str | None = None,
    ) -> None:
        """Push transition into the corresponding regime replay buffer."""
        target_scen = scenario if scenario in self.buffers else self.scenarios[0]
        self.buffers[target_scen].push(obs, action, reward, next_obs, done, gamma_eff)

    def sample(self, batch_size: int, device: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Sample balanced mini-batch equally across all populated regime buffers."""
        import torch

        active = [self.buffers[s] for s in self.scenarios if len(self.buffers[s]) > 0]
        if not active:
            raise RuntimeError("Cannot sample from empty BalancedReplayBuffer.")

        n_active = len(active)
        base_bs = batch_size // n_active
        rem = batch_size % n_active
        batches = [
            buf.sample(base_bs + (1 if i < rem else 0), device)
            for i, buf in enumerate(active)
            if (base_bs + (1 if i < rem else 0)) > 0
        ]
        return tuple(torch.cat([b[col] for b in batches], dim=0) for col in range(6))

    def __len__(self) -> int:
        if not self.buffers:
            return 0
        return min(len(b) for b in self.buffers.values()) * len(self.buffers)


def _rollout_q_batch_worker(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Execute one or more Q-Learning episodes in an isolated process, reusing SumoIntersectionEnv."""
    if not tasks:
        return []

    first = tasks[0]
    topology = str(first.get("topology", "5x3"))
    env = SumoIntersectionEnv(
        route_file=str(first["route_file"]),
        sim_max_time=int(first["sim_max_time"]),
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=bool(first["use_libsumo"]),
        seed=int(first["seed"]),
        signal_mode=str(first["signal_mode"]),
        fast_train_mode=bool(first.get("fast_train_mode", True)),
        topology=topology,
    )
    batch_results: list[dict[str, Any]] = []
    try:
        for task in tasks:
            t_start = time.time()
            scenario = str(task["scenario"])
            seed = int(task["seed"])
            sim_max_time = int(task["sim_max_time"])
            training = bool(task["training"])
            signal_mode = str(task["signal_mode"])
            route_file = str(task["route_file"])
            task_topo = str(task.get("topology", topology))

            agent = QLearningController(
                action_dim=4,
                obs_dim=36,
                discount_factor=float(task["gamma"]),
                epsilon=float(task["epsilon"]) if training else 0.0,
                dt_stay=5.0,
                dt_switch=18.0,
                max_red_time=float(task["max_red_time"]),
                training=training,
                seed=seed,
                signal_mode=signal_mode,
                topology=task_topo,
            )
            agent.q_table = np.array(task["q_table"], dtype=np.float32, copy=True)
            agent.visit_counts = np.array(task["visit_counts"], dtype=np.int32, copy=True)

            transitions: list[tuple[int, int, float, int, bool, float]] = []
            ep_reward = 0.0
            ep_waiting_times: list[float] = []
            ep_infer_ms: list[float] = []
            active_phases: set[int] = set()
            has_nan = False

            env.sim_max_time = sim_max_time
            obs, info = env.reset(seed=seed, options={"scenario": route_file})
            agent.reset()
            done = False
            while not done:
                if not np.all(np.isfinite(obs)):
                    has_nan = True
                t_act0 = time.perf_counter_ns()
                action = agent.act(obs, info)
                t_act1 = time.perf_counter_ns()
                ep_infer_ms.append((t_act1 - t_act0) / 1e6)
                active_phases.add(int(action))

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                if not math.isfinite(float(reward)):
                    has_nan = True

                if training:
                    s, prev_phase, s_next = agent._resolve_transition_states(obs, next_obs, info, next_info)
                    dt = float(next_info.get("step_dt_s", 5.0 if action == prev_phase else 18.0))
                    rate_norm = bool(task.get("rate_normalize", False))
                    uniform_g = bool(task.get("uniform_gamma", rate_norm))
                    gamma_eff = (
                        float(agent.gamma)
                        if uniform_g
                        else float(agent.gamma ** (max(dt, 1.0) / agent.dt_stay))
                    )
                    eff_reward = _compute_semi_mdp_reward(
                        info=info,
                        next_info=next_info,
                        action=int(action),
                        prev_phase=int(prev_phase),
                        switch_penalty=float(task.get("switch_penalty", 6.0)),
                        reward_scale=float(task.get("reward_scale", 0.05)),
                        dt=dt,
                        gamma=agent.gamma,
                        dt_stay=agent.dt_stay,
                        pending_weight=float(task.get("pending_weight", 0.525)),
                        holding_weight=float(task.get("holding_weight", 0.015)),
                        delta_weight=float(task.get("delta_weight", 1.0)),
                        use_total_in_network_delta=bool(task.get("use_total_in_network_delta", False)),
                        throughput_weight=float(task.get("throughput_weight", 0.0)),
                        yellow_queue_weight=float(task.get("yellow_queue_weight", 0.0)),
                        rate_normalize=rate_norm,
                        quad_weight=float(task.get("quad_weight", 0.0)),
                    )
                    transitions.append((s, int(action), eff_reward, s_next, bool(terminated), gamma_eff))

                ep_reward += float(reward)
                ep_waiting_times.append(float(next_info.get("total_waiting_time", 0.0)))
                obs = next_obs
                info = next_info

            elapsed = time.time() - t_start
            n_step = int(task.get("n_step", 1))
            if training and n_step > 1 and transitions:
                transitions = _compute_n_step_dqn_transitions(transitions, n_step=n_step)
            throughput = int(info.get("throughput", 0))
            throughput_veh_h = float(throughput) * (3600.0 / max(float(sim_max_time), 1.0))
            batch_results.append({
                "scenario": scenario,
                "seed": seed,
                "cumulative_reward": ep_reward,
                "system_avg_wait_s": float(info.get("system_avg_wait_s", 0.0)),
                "mean_step_total_waiting_s": float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0,
                "throughput": throughput,
                "throughput_veh_h": throughput_veh_h,
                "phase_switch_count": int(info.get("phase_switch_count", 0)),
                "active_phases": sorted(active_phases),
                "collisions": int(info.get("collisions", 0)),
                "teleports": int(info.get("teleports", 0)),
                "has_nan": has_nan,
                "duration_sec": elapsed,
                "mean_inference_ms": float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0,
                "transitions": transitions,
            })
    finally:
        env.close()
    return batch_results


def _rollout_q_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one Q-Learning episode in an isolated SUMO/libsumo process."""
    return _rollout_q_batch_worker([task])[0]


def _build_balanced_cycle_schedule(scenarios: list[str], workers: int) -> tuple[int, list[str]]:
    """Compute episodes_per_cycle and balanced scenario order matching worker capacities (4..16+ workers)."""
    if len(scenarios) == 2 and set(scenarios) == {"normal", "peak"} and workers >= 3:
        # Balance 1 peak (~3.5-4m) against ~3 sequential normals (~1m each) across workers.
        n_normal_workers = 1 if workers <= 4 else max(2, workers // 4)
        n_pairs = min(workers - n_normal_workers, n_normal_workers * 3)
        return n_pairs * 2, ["normal", "peak"] * n_pairs
    episodes_per_cycle = max(len(scenarios), min(workers, 16))
    return episodes_per_cycle, [scenarios[idx % len(scenarios)] for idx in range(episodes_per_cycle)]


def _pack_worker_batches(tasks: list[dict[str, Any]], workers: int) -> list[list[dict[str, Any]]]:
    """Pack fast `normal` episodes into batches alongside single `peak` episodes to prevent worker idle time."""
    if workers < 3 or len(tasks) <= 1:
        return [[t] for t in tasks]

    peak_tasks = [t for t in tasks if t["scenario"] == "peak"]
    normal_tasks = [t for t in tasks if t["scenario"] != "peak"]
    if not peak_tasks or not normal_tasks:
        return [[t] for t in tasks]

    # Submit heavy peak tasks first so they occupy dedicated cores immediately,
    # while normal episodes run sequentially (up to 3 per batch) on remaining worker(s).
    normal_slots = max(1, min(workers - len(peak_tasks), (len(normal_tasks) + 2) // 3))
    normal_batches: list[list[dict[str, Any]]] = [[] for _ in range(normal_slots)]
    for idx, t in enumerate(normal_tasks):
        normal_batches[idx % normal_slots].append(t)

    return [[t] for t in peak_tasks] + [b for b in normal_batches if b]


_pack_q_worker_batches = _pack_worker_batches


def _compute_n_step_dqn_transitions(
    transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool, float]],
    n_step: int = 1,
) -> list[tuple[np.ndarray, int, float, np.ndarray, bool, float]]:
    """Aggregate 1-step Semi-MDP transitions into n-step returns respecting variable gamma_eff."""
    n = max(1, int(n_step))
    if n <= 1 or len(transitions) <= 1:
        return transitions
    total = len(transitions)
    out: list[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = []
    for i in range(total):
        obs_i, act_i, _, _, _, _ = transitions[i]
        ret = 0.0
        cum_gamma = 1.0
        final_next_obs = transitions[i][3]
        final_done = False
        end_idx = min(total, i + n)
        for j in range(i, end_idx):
            _, _, r_j, next_obs_j, done_j, g_j = transitions[j]
            ret += cum_gamma * float(r_j)
            cum_gamma *= float(g_j)
            final_next_obs = next_obs_j
            final_done = bool(done_j)
            if final_done:
                break
        out.append((obs_i, act_i, float(ret), final_next_obs, final_done, float(cum_gamma)))
    return out


def _rollout_dqn_batch_worker(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Execute one or more DQN episodes in an isolated process, reusing SumoIntersectionEnv."""
    if not tasks:
        return []

    import torch

    torch.set_num_threads(1)

    first = tasks[0]
    topology = str(first.get("topology", "5x3"))
    env = SumoIntersectionEnv(
        route_file=str(first["route_file"]),
        sim_max_time=int(first["sim_max_time"]),
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=bool(first["use_libsumo"]),
        seed=int(first["seed"]),
        signal_mode=str(first["signal_mode"]),
        fast_train_mode=bool(first.get("fast_train_mode", True)),
        topology=topology,
    )
    batch_results: list[dict[str, Any]] = []
    try:
        for task in tasks:
            t_start = time.time()
            scenario = str(task["scenario"])
            seed = int(task["seed"])
            sim_max_time = int(task["sim_max_time"])
            training = bool(task["training"])
            reward_scale = float(task["reward_scale"])
            signal_mode = str(task["signal_mode"])
            route_file = str(task["route_file"])
            task_topo = str(task.get("topology", topology))

            agent = DQNController(
                obs_dim=36,
                action_dim=4,
                gamma=float(task["gamma"]),
                reward_scale=reward_scale,
                dt_stay=5.0,
                dt_switch=18.0,
                max_red_time=float(task["max_red_time"]),
                epsilon=float(task["epsilon"]) if training else 0.0,
                training=training,
                device="cpu",
                seed=seed,
                signal_mode=signal_mode,
                topology=task_topo,
            )
            agent.policy_net.load_state_dict(task["policy_state_dict"])
            agent.policy_net.eval()

            transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = []
            ep_reward = 0.0
            ep_waiting_times: list[float] = []
            ep_infer_ms: list[float] = []
            active_phases: set[int] = set()
            has_nan = False

            env.sim_max_time = sim_max_time
            obs, info = env.reset(seed=seed, options={"scenario": route_file})
            agent.reset()
            done = False
            while not done:
                if not np.all(np.isfinite(obs)):
                    has_nan = True
                t_act0 = time.perf_counter_ns()
                action = agent.act(obs, info)
                t_act1 = time.perf_counter_ns()
                ep_infer_ms.append((t_act1 - t_act0) / 1e6)
                active_phases.add(int(action))

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated
                if not math.isfinite(float(reward)):
                    has_nan = True

                if training:
                    prev_act = agent._infer_prev_phase(obs, info)
                    dt = float(next_info.get("step_dt_s", 5.0 if action == prev_act else 18.0))
                    rate_norm = bool(task.get("rate_normalize", False))
                    uniform_g = bool(task.get("uniform_gamma", rate_norm))
                    gamma_eff = (
                        float(agent.gamma)
                        if uniform_g
                        else float(agent.gamma ** (max(dt, 1.0) / agent.dt_stay))
                    )
                    scaled_reward = _compute_semi_mdp_reward(
                        info=info,
                        next_info=next_info,
                        action=int(action),
                        prev_phase=prev_act,
                        switch_penalty=float(task.get("switch_penalty", 6.0)),
                        reward_scale=reward_scale,
                        dt=dt,
                        gamma=agent.gamma,
                        dt_stay=agent.dt_stay,
                        pending_weight=float(task.get("pending_weight", 0.525)),
                        holding_weight=float(task.get("holding_weight", 0.015)),
                        delta_weight=float(task.get("delta_weight", 1.0)),
                        use_total_in_network_delta=bool(task.get("use_total_in_network_delta", False)),
                        throughput_weight=float(task.get("throughput_weight", 0.0)),
                        yellow_queue_weight=float(task.get("yellow_queue_weight", 0.0)),
                        rate_normalize=rate_norm,
                        quad_weight=float(task.get("quad_weight", 0.0)),
                        decouple_pending=bool(task.get("decouple_pending", False)),
                        pending_quad_weight=float(task.get("pending_quad_weight", 0.0)),
                        pending_cross_divisor=task.get("pending_cross_divisor"),
                        use_movement_mean=bool(task.get("use_movement_mean", False)),
                        bottleneck_pending_cross_weight=float(task.get("bottleneck_pending_cross_weight", 0.0)),
                        exact_semimdp_integral=bool(task.get("exact_semimdp_integral", False)),
                    )
                    normal_mult = float(task.get("normal_reward_mult", 1.0))
                    if scenario == "normal" and normal_mult != 1.0:
                        scaled_reward = float(scaled_reward * normal_mult)
                    transitions.append((
                        np.array(obs, dtype=np.float32, copy=True),
                        int(action),
                        scaled_reward,
                        np.array(next_obs, dtype=np.float32, copy=True),
                        bool(terminated),
                        gamma_eff,
                    ))

                ep_reward += float(reward)
                ep_waiting_times.append(float(next_info.get("total_waiting_time", 0.0)))
                obs = next_obs
                info = next_info

            elapsed = time.time() - t_start
            n_step = int(task.get("n_step", 1))
            if training and n_step > 1 and transitions:
                transitions = _compute_n_step_dqn_transitions(transitions, n_step=n_step)
            throughput = int(info.get("throughput", 0))
            throughput_veh_h = float(throughput) * (3600.0 / max(float(sim_max_time), 1.0))
            batch_results.append({
                "scenario": scenario,
                "seed": seed,
                "cumulative_reward": ep_reward,
                "system_avg_wait_s": float(info.get("system_avg_wait_s", 0.0)),
                "mean_step_total_waiting_s": float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0,
                "throughput": throughput,
                "throughput_veh_h": throughput_veh_h,
                "phase_switch_count": int(info.get("phase_switch_count", 0)),
                "active_phases": sorted(active_phases),
                "collisions": int(info.get("collisions", 0)),
                "teleports": int(info.get("teleports", 0)),
                "has_nan": has_nan,
                "duration_sec": elapsed,
                "mean_inference_ms": float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0,
                "transitions": transitions,
            })
    finally:
        env.close()
    return batch_results


def _rollout_dqn_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one DQN episode in an isolated SUMO/libsumo process."""
    return _rollout_dqn_batch_worker([task])[0]


def _score_validation(val_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute validation summary dictionary (overall + per-regime) from parallel rollouts."""
    zero_starvation = all(
        len(r["active_phases"]) == 4 and 10 < int(r["phase_switch_count"]) < 195
        for r in val_results
    )
    mean_wait = float(np.mean([r["system_avg_wait_s"] for r in val_results]))
    mean_thru = float(np.mean([r["throughput_veh_h"] for r in val_results]))
    collisions = int(sum(int(r.get("collisions", 0)) for r in val_results))
    teleports = int(sum(int(r.get("teleports", 0)) for r in val_results))
    has_nan = any(bool(r.get("has_nan", False)) for r in val_results)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in val_results:
        grouped.setdefault(str(r.get("scenario", "unknown")), []).append(r)

    by_regime: dict[str, dict[str, Any]] = {}
    for scen, s_runs in grouped.items():
        by_regime[scen] = {
            "mean_wait": float(np.mean([r["system_avg_wait_s"] for r in s_runs])),
            "mean_thru": float(np.mean([r["throughput_veh_h"] for r in s_runs])),
            "zero_starvation": all(
                len(r["active_phases"]) == 4 and 10 < int(r["phase_switch_count"]) < 195
                for r in s_runs
            ),
        }

    return {
        "zero_starvation": zero_starvation,
        "mean_wait": mean_wait,
        "mean_thru": mean_thru,
        "collisions": collisions,
        "teleports": teleports,
        "has_nan": has_nan,
        "by_regime": by_regime,
    }


def _is_better_checkpoint(
    cand: dict[str, Any],
    best: dict[str, Any] | None,
    regime_baselines: dict[str, dict[str, float]] | None = None,
) -> bool:
    """Prefer zero-starvation & zero-safety-issue across all regimes, then balanced wait/throughput."""
    cand_safe = cand["collisions"] == 0 and cand["teleports"] == 0 and not cand["has_nan"]
    if best is None:
        return cand_safe
    best_safe = best["collisions"] == 0 and best["teleports"] == 0 and not best["has_nan"]
    if cand_safe != best_safe:
        return cand_safe
    if cand["zero_starvation"] != best["zero_starvation"]:
        return bool(cand["zero_starvation"])

    cand_regimes = cand.get("by_regime") or {}
    best_regimes = best.get("by_regime") or {}
    if regime_baselines and cand_regimes and best_regimes:
        cand_norm_waits = [
            float(cand_regimes[s]["mean_wait"]) / max(float(regime_baselines[s]["mean_wait"]), 1e-6)
            for s in regime_baselines
            if s in cand_regimes
        ]
        best_norm_waits = [
            float(best_regimes[s]["mean_wait"]) / max(float(regime_baselines[s]["mean_wait"]), 1e-6)
            for s in regime_baselines
            if s in best_regimes
        ]
        if cand_norm_waits and best_norm_waits and len(cand_norm_waits) == len(best_norm_waits):
            base_thru = float(np.mean([float(v["mean_thru"]) for v in regime_baselines.values()]))
            if "normal" in cand_regimes and "peak" in cand_regimes and "normal" in regime_baselines and "peak" in regime_baselines:
                cand_w = (
                    0.35 * (float(cand_regimes["normal"]["mean_wait"]) / max(float(regime_baselines["normal"]["mean_wait"]), 1e-6))
                    + 0.65 * (float(cand_regimes["peak"]["mean_wait"]) / max(float(regime_baselines["peak"]["mean_wait"]), 1e-6))
                )
                best_w = (
                    0.35 * (float(best_regimes["normal"]["mean_wait"]) / max(float(regime_baselines["normal"]["mean_wait"]), 1e-6))
                    + 0.65 * (float(best_regimes["peak"]["mean_wait"]) / max(float(regime_baselines["peak"]["mean_wait"]), 1e-6))
                )
            else:
                cand_w = float(np.mean(cand_norm_waits))
                best_w = float(np.mean(best_norm_waits))
            cand_score = cand_w - 0.60 * (cand["mean_thru"] / max(base_thru, 1.0))
            best_score = best_w - 0.60 * (best["mean_thru"] / max(base_thru, 1.0))
            return cand_score < best_score

    cand_score = cand["mean_wait"] - 0.005 * cand["mean_thru"]
    best_score = best["mean_wait"] - 0.005 * best["mean_thru"]
    return cand_score < best_score


def _is_fatal_early_stop(
    last_val: dict[str, Any],
    best_val: dict[str, Any] | None,
    has_nan: bool = False,
) -> bool:
    """Return True only when EARLY_STOP_BAD reflects NaN, safety violation, or no safe checkpoint."""
    if has_nan or bool(last_val.get("has_nan", False)):
        return True
    if int(last_val.get("collisions", 0)) > 0 or int(last_val.get("teleports", 0)) > 0:
        return True
    if best_val is None:
        return True
    return not (
        bool(best_val.get("zero_starvation", False))
        and int(best_val.get("collisions", 0)) == 0
        and int(best_val.get("teleports", 0)) == 0
        and not bool(best_val.get("has_nan", False))
    )


def _next_train_seed(base_seed: int, offset: int) -> int:
    """Pick a deterministic non-test, non-validation training seed."""
    candidate = int(base_seed) + int(offset)
    while candidate in TEST_SEEDS or candidate in VALIDATION_SEEDS:
        candidate += 1000
    return candidate


def _swap_q_state_ns_ew(state_idx: int) -> int:
    """Apply exact 90-degree N/S <-> E/W symmetry swap on 864-state Q-Learning index (3x3 symmetric)."""
    rem = int(state_idx)
    load_bin = rem % 2
    rem //= 2
    dur_bin = rem % 3
    rem //= 3
    gap_bin = rem % 3
    rem //= 3
    curr_bin = rem % 3
    rem //= 3
    max_ph = rem % 4
    curr_ph = rem // 4
    swapped_curr = (curr_ph + 2) % 4
    swapped_max = (max_ph + 2) % 4
    return ((((swapped_curr * 4 + swapped_max) * 3 + curr_bin) * 3 + gap_bin) * 3 + dur_bin) * 2 + load_bin


def _augment_3x3_symmetric_q_transitions(
    transitions: list[tuple[int, int, float, int, bool, float]],
) -> list[tuple[int, int, float, int, bool, float]]:
    """Duplicate transitions with exact 90-degree N/S <-> E/W swap for 3x3 symmetric topology."""
    aug: list[tuple[int, int, float, int, bool, float]] = list(transitions)
    for s, a, r, s_next, done, gamma_eff in transitions:
        aug.append((
            _swap_q_state_ns_ew(s),
            (int(a) + 2) % 4,
            r,
            _swap_q_state_ns_ew(s_next),
            done,
            gamma_eff,
        ))
    return aug


def _swap_dqn_obs_ns_ew(obs: np.ndarray) -> np.ndarray:
    """Apply exact 90-degree N/S <-> E/W swap on 36D observation vector (3x3 symmetric)."""
    out = obs.copy()
    # Queues: N/S [0:6] <-> E/W [6:12]
    out[0:6], out[6:12] = obs[6:12], obs[0:6]
    # Occupancies: N/S [12:18] <-> E/W [18:24]
    out[12:18], out[18:24] = obs[18:24], obs[12:18]
    # One-hot phases: (0,1) <-> (2,3)
    out[24:26], out[26:28] = obs[26:28], obs[24:26]
    # Pending backlog: (N,S) [32:34] <-> (E,W) [34:36]
    if len(out) >= 36:
        out[32:34], out[34:36] = obs[34:36], obs[32:34]
    return out


def _swap_dqn_obs_straight_left(obs: np.ndarray) -> np.ndarray:
    """Apply Straight <-> Left phase permutation (0<->1, 2<->3) on 36D obs (3x3 symmetric equivariance).

    Ensures all 4 equal-geometry 2-lane phases on 3x3 share identical high-queue exposure,
    preventing OOD blindspots on EW_LEFT when transferring Zero-Shot from 3x3 to 5x3.
    """
    out = obs.copy()
    # Queues: (N_S=1 <-> N_L=2), (S_S=4 <-> S_L=5), (E_S=7 <-> E_L=8), (W_S=10 <-> W_L=11)
    for s_idx, l_idx in ((1, 2), (4, 5), (7, 8), (10, 11)):
        out[s_idx], out[l_idx] = obs[l_idx], obs[s_idx]
        out[12 + s_idx], out[12 + l_idx] = obs[12 + l_idx], obs[12 + s_idx]
    # One-hot phases: (0 <-> 1) and (2 <-> 3)
    out[24], out[25] = obs[25], obs[24]
    out[26], out[27] = obs[27], obs[26]
    return out


def _swap_dqn_obs_180(obs: np.ndarray) -> np.ndarray:
    """Apply exact 180-degree (N<->S, E<->W) symmetry swap on 36D obs (valid for both 3x3 & 5x3 symmetric)."""
    out = obs.copy()
    # Queues: N [0:3] <-> S [3:6], E [6:9] <-> W [9:12]
    out[0:3], out[3:6] = obs[3:6], obs[0:3]
    out[6:9], out[9:12] = obs[9:12], obs[6:9]
    # Occupancies: N [12:15] <-> S [15:18], E [18:21] <-> W [21:24]
    out[12:15], out[15:18] = obs[15:18], obs[12:15]
    out[18:21], out[21:24] = obs[21:24], obs[18:21]
    # Pending backlog: N(32) <-> S(33), E(34) <-> W(35)
    if len(out) >= 36:
        out[32], out[33] = obs[33], obs[32]
        out[34], out[35] = obs[35], obs[34]
    return out


def _q_state_legal_candidates(state_idx: int) -> tuple[int, int] | None:
    """Return exact legal action pair (curr_ph, max_ph) when max_ph != curr_ph, else None."""
    curr_ph = int(state_idx) // 216
    max_ph = (int(state_idx) // 54) % 4
    if max_ph != curr_ph:
        return (curr_ph, max_ph)
    return None


def _bellman_update_q_table(
    agent: QLearningController,
    transitions: list[tuple[int, int, float, int, bool, float]],
    *,
    update_visits: bool,
    alpha_cap: float | None = None,
    restrict_candidates: bool = False,
) -> list[float]:
    """Apply Bellman backups over a list of (s, a, r, s_next, done, gamma_eff) transitions."""
    td_errors: list[float] = []
    q_table = agent.q_table
    visit_counts = agent.visit_counts
    for s, action_idx, eff_reward, s_next, done, gamma_eff in transitions:
        if restrict_candidates:
            src_cands = _q_state_legal_candidates(s)
            if src_cands is not None and action_idx not in src_cands:
                continue

        state_visits = int(np.sum(visit_counts[s]))
        alpha_eff = max(agent.min_alpha, agent.alpha / (1.0 + agent.lr_decay_rate * state_visits))
        if alpha_cap is not None:
            alpha_eff = min(alpha_eff, alpha_cap)
        if update_visits:
            visit_counts[s, action_idx] = int(visit_counts[s, action_idx]) + 1

        current_q = float(q_table[s, action_idx])
        if done:
            target = eff_reward
        else:
            if restrict_candidates:
                next_cands = _q_state_legal_candidates(s_next)
                if next_cands is not None:
                    valid_next = [a for a in next_cands if visit_counts[s_next, a] > 0]
                else:
                    valid_next = [a for a in range(q_table.shape[1]) if visit_counts[s_next, a] > 0]
                next_max_q = max((float(q_table[s_next, a]) for a in valid_next), default=0.0)
            else:
                next_visited = visit_counts[s_next] > 0
                next_max_q = float(np.max(q_table[s_next, next_visited])) if np.any(next_visited) else 0.0
            target = eff_reward + gamma_eff * next_max_q

        td_error = target - current_q
        q_table[s, action_idx] = current_q + alpha_eff * td_error
        td_errors.append(abs(td_error))
    return td_errors


def _double_bellman_update_q_tables(
    agent: QLearningController,
    q_a: np.ndarray,
    q_b: np.ndarray,
    transitions: list[tuple[int, int, float, int, bool, float]],
    rng: np.random.Generator,
    *,
    update_visits: bool,
    alpha_cap: float | None = None,
    restrict_candidates: bool = True,
) -> list[float]:
    """Apply Double Q-Learning Bellman backups across twin tables (q_a, q_b) to suppress maximization bias."""
    td_errors: list[float] = []
    visit_counts = agent.visit_counts
    n_actions = int(q_a.shape[1])
    for s, action_idx, eff_reward, s_next, done, gamma_eff in transitions:
        if restrict_candidates:
            src_cands = _q_state_legal_candidates(s)
            if src_cands is not None and action_idx not in src_cands:
                continue

        state_visits = int(np.sum(visit_counts[s]))
        alpha_eff = max(agent.min_alpha, agent.alpha / (1.0 + agent.lr_decay_rate * state_visits))
        if alpha_cap is not None:
            alpha_eff = min(alpha_eff, alpha_cap)
        if update_visits:
            visit_counts[s, action_idx] = int(visit_counts[s, action_idx]) + 1

        if bool(rng.random() < 0.5):
            q_upd, q_eval = q_a, q_b
        else:
            q_upd, q_eval = q_b, q_a

        current_q = float(q_upd[s, action_idx])
        if done:
            target = eff_reward
        else:
            next_cands = _q_state_legal_candidates(s_next) if restrict_candidates else None
            if next_cands is not None:
                valid_next = [a for a in next_cands if visit_counts[s_next, a] > 0]
            else:
                valid_next = [a for a in range(n_actions) if visit_counts[s_next, a] > 0]
            if valid_next:
                best_a = valid_next[0]
                best_val = float(q_upd[s_next, best_a])
                for a in valid_next[1:]:
                    val = float(q_upd[s_next, a])
                    if val > best_val:
                        best_val = val
                        best_a = a
                next_q = float(q_eval[s_next, best_a])
            else:
                next_q = 0.0
            target = eff_reward + gamma_eff * next_q

        td_error = target - current_q
        q_upd[s, action_idx] = current_q + alpha_eff * td_error
        td_errors.append(abs(td_error))
    return td_errors


def train_q_learning(
    signal_mode: str = "split",
    max_episodes: int = 0,
    sim_max_time: int = 3600,
    seed: int = 10000,
    workers: int = DEFAULT_WORKERS,
    use_libsumo: bool = True,
    output_model_path: str | None = None,
    compat_model_path: str | None = None,
    log_file: str = "results/training_log.csv",
    q_log_file: str = "results/training_log_q.csv",
    scenarios: list[str] | None = None,
    patience_bad: int = 5,
    patience_good: int = 3,
    min_delta: float = 1.5,
    warmup_cycles: int = 3,
    cache_dir: str | None = None,
    replay_sweeps: int | None = None,
    replay_capacity: int | None = None,
    topology: str = "5x3",
    init_from: str | None = None,
    finetune: bool = False,
    learning_rate: float | None = None,
    min_learning_rate: float = 0.005,
    lr_decay_rate: float = 0.003,
    gamma: float | None = None,
    init_epsilon: float | None = None,
    epsilon_min: float = 0.05,
    cycle_eps_decay: float = 0.85,
    switch_penalty: float = 5.0,
    reward_scale: float | None = None,
    pending_weight: float | None = None,
    holding_weight: float = 0.0,
    delta_weight: float = 1.0,
    use_total_in_network_delta: bool = True,
    throughput_weight: float = 0.0,
    yellow_queue_weight: float | None = None,
    rate_normalize: bool = True,
    uniform_gamma: bool | None = None,
    quad_weight: float | None = None,
    sweep_alpha_floor: float = 0.005,
    finetune_visit_cap: int | None = None,
    use_symmetry_aug: bool | None = None,
    restrict_candidates: bool = True,
    use_double_q: bool = False,
    baseline_cache_path: str | None = None,
) -> list[dict[str, Any]]:
    """Train Compact Semi-MDP Tabular Q-Learning with candidate-restricted Double Q replay, transfer, and 2-branch early stopping."""
    norm_topo = BaseTrafficController.normalize_topology(topology)
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    resolved_cache_dir = cache_dir if cache_dir is not None else _default_cache_dir(norm_topo)
    if output_model_path is None:
        sub_dir = "3x3" if norm_topo == "3x3" else ("5x3_finetuned" if (finetune or init_from) else "")
        output_model_path = (
            os.path.join("models", "saved_models", sub_dir, f"q_learning_{norm_mode}.npz")
            if sub_dir
            else f"models/saved_models/q_learning_{norm_mode}.npz"
        )
    if compat_model_path is None and norm_mode == "split" and norm_topo == "5x3" and not (finetune or init_from):
        compat_model_path = "models/saved_models/q_learning_trained.npz"

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    episodes_per_cycle, balanced_scenarios = _build_balanced_cycle_schedule(scenario_list, workers)
    max_cycles = (max_episodes + episodes_per_cycle - 1) // episodes_per_cycle if max_episodes > 0 else 10_000

    if finetune and warmup_cycles == 3:
        warmup_cycles = 2
    if finetune and patience_bad == 5:
        patience_bad = 6

    eff_replay_sweeps = int(replay_sweeps) if replay_sweeps is not None else (1 if finetune else 2)
    eff_replay_capacity = int(replay_capacity) if replay_capacity is not None else (4000 if finetune else 6000)
    eff_gamma = float(gamma) if gamma is not None else 0.90
    eff_uniform_gamma = bool(uniform_gamma) if uniform_gamma is not None else bool(rate_normalize)
    eff_reward_scale = (
        float(reward_scale)
        if reward_scale is not None
        else (0.025 if (norm_topo == "5x3" and (finetune or init_from)) else 0.04)
    )
    eff_pending_weight = float(pending_weight) if pending_weight is not None else 0.85
    eff_quad_weight = float(quad_weight) if quad_weight is not None else 0.08
    eff_yellow_q_weight = float(yellow_queue_weight) if yellow_queue_weight is not None else 0.0
    eff_use_sym = (
        bool(use_symmetry_aug)
        if use_symmetry_aug is not None
        else (norm_mode == "symmetric" and norm_topo in ("3x3", "5x3"))
    )
    eff_visit_cap = int(finetune_visit_cap) if finetune_visit_cap is not None else (30 if finetune else None)

    baseline = measure_fixed_time_baseline(
        signal_mode=norm_mode,
        scenarios=scenario_list,
        sim_max_time=sim_max_time,
        use_libsumo=use_libsumo,
        workers=workers,
        cache_dir=resolved_cache_dir,
        baseline_cache_path=baseline_cache_path,
        topology=norm_topo,
    )
    monitor = EarlyStoppingMonitor(
        baseline_wait=baseline["mean_system_avg_wait_s"],
        baseline_thru=baseline["mean_throughput_veh_h"],
        warmup_cycles=warmup_cycles,
        patience_bad=patience_bad,
        patience_good=patience_good,
        min_delta=min_delta,
        min_epsilon_for_stop=0.15,
        regime_baselines=baseline.get("by_regime"),
    )

    logger.info("=" * 68)
    logger.info(
        f"Starting Q-Learning ({norm_topo}/{norm_mode}) | finetune={finetune} | init_from={init_from or 'None'} | "
        f"scenarios={scenario_list} | max_episodes={max_episodes or 'UNLIMITED'} | workers={workers} | "
        f"sim_time={sim_max_time}s | gamma={eff_gamma} | pw={eff_pending_weight} | yqw={eff_yellow_q_weight} | "
        f"double_q={use_double_q} | restrict_cand={restrict_candidates} | sym={eff_use_sym} | "
        f"baseline_wait={baseline['mean_system_avg_wait_s']:.2f}s"
    )
    logger.info("=" * 68)

    eff_lr = float(learning_rate) if learning_rate is not None else (0.08 if finetune else 0.20)
    eff_eps = float(init_epsilon) if init_epsilon is not None else (0.20 if finetune else 1.0)
    agent = QLearningController(
        action_dim=4,
        obs_dim=36,
        learning_rate=eff_lr,
        min_learning_rate=min_learning_rate,
        lr_decay_rate=lr_decay_rate,
        discount_factor=eff_gamma,
        epsilon=eff_eps,
        epsilon_min=epsilon_min,
        epsilon_decay=cycle_eps_decay,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=120.0,
        training=True,
        seed=seed,
        signal_mode=norm_mode,
        reward_scale=eff_reward_scale,
        topology=norm_topo,
    )
    if init_from:
        agent.load_pretrained(
            init_from,
            training=True,
            epsilon=eff_eps if finetune else None,
            reset_visits=False,
        )
        if finetune:
            agent.alpha = eff_lr
            agent.min_alpha = float(min_learning_rate)
            agent.lr_decay_rate = float(lr_decay_rate)
            agent.gamma = eff_gamma
            agent.reward_scale = eff_reward_scale
            agent.epsilon_min = float(epsilon_min)
            if eff_visit_cap is not None and eff_visit_cap > 0:
                agent.visit_counts = np.minimum(agent.visit_counts, int(eff_visit_cap)).astype(np.int32)
            if restrict_candidates:
                for s_idx in range(agent.NUM_STATES):
                    cands = _q_state_legal_candidates(s_idx)
                    if cands is not None:
                        for a_idx in range(agent.action_dim):
                            if a_idx not in cands:
                                agent.visit_counts[s_idx, a_idx] = 0
                                agent.q_table[s_idx, a_idx] = 0.0
        logger.info(
            f"Loaded pretrained Q-table from {init_from} into {norm_topo} agent "
            f"(eps={agent.epsilon:.2f}, alpha={agent.alpha:.3f}, rscale={agent.reward_scale:.4f}, vcap={eff_visit_cap})"
        )

    q_a = agent.q_table.astype(np.float64, copy=True)
    q_b = agent.q_table.astype(np.float64, copy=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    per_scen_cap = max(1000, int(eff_replay_capacity) // max(1, len(scenario_list)))
    replay_by_scen: dict[str, deque[tuple[int, int, float, int, bool, float]]] = {
        scen: deque(maxlen=per_scen_cap) for scen in scenario_list
    }
    sweep_rng = np.random.default_rng(seed)
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] = {"zero_starvation": False, "mean_wait": 0.0, "mean_thru": 0.0, "collisions": 0, "teleports": 0, "has_nan": False}
    ep_counter = 0
    total_updates = 0
    seed_offset = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, max_cycles + 1):
            cycle_count = (
                min(episodes_per_cycle, max_episodes - ep_counter)
                if max_episodes > 0
                else episodes_per_cycle
            )
            tasks = []
            for idx in range(cycle_count):
                scen = balanced_scenarios[idx % len(balanced_scenarios)]
                seed_offset += 1
                tr_seed = _next_train_seed(seed, seed_offset)
                route_file = get_cached_route_file(
                    scen,
                    tr_seed,
                    cache_dir=resolved_cache_dir,
                    duration=float(sim_max_time),
                    topology=norm_topo,
                )
                tasks.append({
                    "topology": norm_topo,
                    "scenario": scen,
                    "seed": tr_seed,
                    "sim_max_time": sim_max_time,
                    "use_libsumo": use_libsumo,
                    "signal_mode": norm_mode,
                    "route_file": route_file,
                    "q_table": agent.q_table,
                    "visit_counts": agent.visit_counts,
                    "epsilon": agent.epsilon,
                    "gamma": agent.gamma,
                    "max_red_time": agent.max_red_time,
                    "reward_scale": agent.reward_scale,
                    "switch_penalty": float(switch_penalty),
                    "pending_weight": eff_pending_weight,
                    "holding_weight": float(holding_weight),
                    "delta_weight": float(delta_weight),
                    "use_total_in_network_delta": bool(use_total_in_network_delta),
                    "throughput_weight": float(throughput_weight),
                    "yellow_queue_weight": eff_yellow_q_weight,
                    "rate_normalize": bool(rate_normalize),
                    "uniform_gamma": eff_uniform_gamma,
                    "quad_weight": eff_quad_weight,
                    "training": True,
                    "fast_train_mode": True,
                })

            batches = _pack_worker_batches(tasks, workers)
            raw_results = [r for batch in executor.map(_rollout_q_batch_worker, batches) for r in batch]
            by_seed = {int(r["seed"]): r for r in raw_results}
            results = [by_seed[int(t["seed"])] for t in tasks]
            rollout_nan = any(bool(r.get("has_nan", False)) for r in results)

            apply_sym = bool(eff_use_sym and norm_topo == "3x3" and norm_mode == "symmetric")
            new_transitions: list[tuple[int, int, float, int, bool, float]] = []
            for res in results:
                res_tr = (
                    _augment_3x3_symmetric_q_transitions(res["transitions"])
                    if apply_sym
                    else res["transitions"]
                )
                new_transitions.extend(res_tr)
                scen_key = str(res["scenario"])
                if scen_key in replay_by_scen:
                    replay_by_scen[scen_key].extend(res_tr)

            if use_double_q:
                cycle_td_errors = _double_bellman_update_q_tables(
                    agent,
                    q_a,
                    q_b,
                    new_transitions,
                    sweep_rng,
                    update_visits=True,
                    restrict_candidates=restrict_candidates,
                )
            else:
                cycle_td_errors = _bellman_update_q_table(
                    agent,
                    new_transitions,
                    update_visits=True,
                    restrict_candidates=restrict_candidates,
                )
            total_updates += len(new_transitions)

            if cycle > 1 and agent.epsilon > agent.epsilon_min:
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * cycle_eps_decay)

            # Balanced multi-sweep Bellman replay equalizes normal vs peak sample counts
            # while decaying alpha smoothly toward min_learning_rate.
            active_buffers = [buf for buf in replay_by_scen.values() if buf]
            if eff_replay_sweeps > 0 and active_buffers:
                per_buf_n = min(len(buf) for buf in active_buffers)
                for _ in range(eff_replay_sweeps):
                    balanced_batch: list[tuple[int, int, float, int, bool, float]] = []
                    for buf in active_buffers:
                        buf_arr = list(buf)
                        if len(buf_arr) > per_buf_n:
                            idx_sel = sweep_rng.choice(len(buf_arr), size=per_buf_n, replace=False)
                            balanced_batch.extend(buf_arr[int(i)] for i in idx_sel)
                        else:
                            balanced_batch.extend(buf_arr)
                    perm = sweep_rng.permutation(len(balanced_batch))
                    shuffled = [balanced_batch[int(i)] for i in perm]
                    sweep_alpha_cap = max(float(sweep_alpha_floor), min(0.08, 0.08 * float(agent.epsilon)))
                    if use_double_q:
                        sweep_td = _double_bellman_update_q_tables(
                            agent,
                            q_a,
                            q_b,
                            shuffled,
                            sweep_rng,
                            update_visits=False,
                            alpha_cap=sweep_alpha_cap,
                            restrict_candidates=restrict_candidates,
                        )
                    else:
                        sweep_td = _bellman_update_q_table(
                            agent,
                            shuffled,
                            update_visits=False,
                            alpha_cap=sweep_alpha_cap,
                            restrict_candidates=restrict_candidates,
                        )
                    total_updates += len(shuffled)
                    cycle_td_errors = sweep_td

            if use_double_q:
                agent.q_table = (0.5 * (q_a + q_b)).astype(np.float32)

            visited_states = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
            coverage_pct = float(visited_states / agent.NUM_STATES * 100.0)
            avg_td = float(np.mean(cycle_td_errors)) if cycle_td_errors else 0.0
            q_has_nan = rollout_nan or not np.all(np.isfinite(agent.q_table))

            stop_decision = "CONTINUE"
            stop_reason = ""

            is_last_cycle = cycle == max_cycles or (max_episodes > 0 and ep_counter + len(results) >= max_episodes)
            if cycle % 2 == 0 or is_last_cycle or q_has_nan:
                val_tasks = [
                    {
                        "topology": norm_topo,
                        "scenario": scen,
                        "seed": val_seed,
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "signal_mode": norm_mode,
                        "route_file": get_cached_route_file(
                            scen,
                            val_seed,
                            cache_dir=resolved_cache_dir,
                            duration=float(sim_max_time),
                            topology=norm_topo,
                        ),
                        "q_table": agent.q_table,
                        "visit_counts": agent.visit_counts,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "training": False,
                        "fast_train_mode": True,
                    }
                    for scen in scenario_list
                    for val_seed in VALIDATION_SEEDS
                ]
                val_batches = _pack_worker_batches(val_tasks, workers)
                val_results = [r for batch in executor.map(_rollout_q_batch_worker, val_batches) for r in batch]
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val, regime_baselines=baseline.get("by_regime")):
                    best_val = last_val
                    agent.save(output_model_path)
                    if compat_model_path:
                        shutil.copy2(output_model_path, compat_model_path)
                    reg_str = EarlyStoppingMonitor._format_regime_summary(last_val.get("by_regime") or {})
                    logger.info(
                        f"  >>> Best Q-Learning ({norm_mode}) saved at Cycle {cycle} | "
                        f"Val Wait: {last_val['mean_wait']:.2f}s (base {baseline['mean_system_avg_wait_s']:.2f}s) | "
                        f"Val Thru: {last_val['mean_thru']:.0f} veh/h | ZeroStarve: {last_val['zero_starvation']} | [{reg_str}]"
                    )

                stop_decision, stop_reason = monitor.step(
                    cycle=cycle,
                    epsilon=agent.epsilon,
                    val_metrics=last_val,
                    has_nan=q_has_nan,
                )

            for res in results:
                ep_counter += 1
                history.append({
                    "agent": "Q-Learning",
                    "signal_mode": norm_mode,
                    "episode": ep_counter,
                    "scenario": res["scenario"],
                    "cumulative_reward": round(res["cumulative_reward"], 2),
                    "avg_waiting_time": round(res["system_avg_wait_s"], 2),
                    "mean_step_total_waiting_s": round(res["mean_step_total_waiting_s"], 2),
                    "avg_loss": round(avg_td, 4),
                    "epsilon": round(agent.epsilon, 4),
                    "throughput": res["throughput"],
                    "duration_sec": round(res["duration_sec"], 2),
                    "mean_inference_ms": round(res["mean_inference_ms"], 4),
                    "val_system_avg_wait_s": round(last_val["mean_wait"], 2),
                    "val_throughput_veh_h": round(last_val["mean_thru"], 1),
                    "val_zero_starvation": int(last_val["zero_starvation"]),
                    "grad_steps": total_updates,
                    "q_coverage_pct": round(coverage_pct, 2),
                })

            reg_str_q = EarlyStoppingMonitor._format_regime_summary(last_val.get("by_regime") or {})
            logger.info(
                f"[Q-Learning/{norm_mode}] Cycle {cycle:02d} (ep={ep_counter}) | "
                f"Eps: {agent.epsilon:.3f} | Cov: {visited_states}/{agent.NUM_STATES} ({coverage_pct:4.1f}%) | "
                f"TD: {avg_td:6.2f} | Val Wait: {last_val['mean_wait']:6.1f}s | [{reg_str_q}] | Status: {stop_decision}"
            )

            if stop_decision == "EARLY_STOP_BAD":
                if _is_fatal_early_stop(last_val=last_val, best_val=best_val, has_nan=q_has_nan):
                    _write_agent_log(history, q_log_file)
                    update_training_log(history, log_file=log_file)
                    _log_protocol_message(
                        topic=f"early_stop_bad_q_learning_{norm_mode}",
                        status="BLOCKED",
                        priority="URGENT",
                        title=f"EARLY_STOP_BAD: Q-Learning ({norm_mode})",
                        context=f"Q-Learning training for `{norm_mode}` triggered fatal Branch 1 early stopping at cycle {cycle} (episode {ep_counter}).",
                        content=stop_reason,
                        artifacts=[q_log_file, log_file],
                        evidence=f"Last validation: {last_val} vs FixedTime baseline: {baseline['mean_system_avg_wait_s']:.2f}s",
                        next_steps="Investigate safety violation, NaN/Inf divergence, or phase starvation before retrying.",
                    )
                    raise RuntimeError(f"EARLY_STOP_BAD (Q-Learning/{norm_mode}): {stop_reason}")
                logger.warning(
                    f"[EARLY_STOP_PLATEAU] Q-Learning ({norm_mode}) plateaued safely at Cycle {cycle} "
                    f"(keeping best checkpoint wait={best_val['mean_wait']:.2f}s, thru={best_val['mean_thru']:.0f} veh/h): "
                    f"{stop_reason}"
                )
                break

            if stop_decision == "EARLY_STOP_CONVERGED":
                logger.info(stop_reason)
                break

    if best_val is None:
        agent.save(output_model_path)
        if compat_model_path:
            shutil.copy2(output_model_path, compat_model_path)

    _write_agent_log(history, q_log_file)
    update_training_log(history, log_file=log_file)
    return history


def train_dqn(
    signal_mode: str = "split",
    max_episodes: int = 0,
    sim_max_time: int = 3600,
    seed: int = 20000,
    workers: int = DEFAULT_WORKERS,
    replay_start_size: int | None = None,
    batch_size: int = 256,
    grad_steps_per_transition: float | None = None,
    use_libsumo: bool = True,
    output_model_path: str | None = None,
    compat_model_path: str | None = None,
    log_file: str = "results/training_log.csv",
    dqn_log_file: str = "results/training_log_dqn.csv",
    scenarios: list[str] | None = None,
    patience_bad: int = 6,
    patience_good: int = 3,
    min_delta: float = 1.5,
    warmup_cycles: int = 6,
    cache_dir: str | None = None,
    buffer_capacity: int | None = None,
    topology: str = "5x3",
    init_from: str | None = None,
    finetune: bool = False,
    lr: float | None = None,
    min_lr: float | None = None,
    lr_decay: float | None = None,
    gamma: float | None = None,
    tau: float | None = None,
    init_epsilon: float | None = None,
    epsilon_min: float = 0.05,
    cycle_eps_decay: float | None = None,
    switch_penalty: float | None = None,
    reward_scale: float | None = None,
    pending_weight: float | None = None,
    holding_weight: float | None = None,
    delta_weight: float = 1.0,
    use_total_in_network_delta: bool = True,
    throughput_weight: float | None = None,
    yellow_queue_weight: float | None = None,
    rate_normalize: bool | None = None,
    uniform_gamma: bool | None = None,
    quad_weight: float | None = None,
    decouple_pending: bool | None = None,
    pending_quad_weight: float | None = None,
    pending_cross_divisor: float | None = None,
    use_movement_mean: bool | None = None,
    bottleneck_pending_cross_weight: float | None = None,
    exact_semimdp_integral: bool | None = None,
    normal_reward_mult: float | None = None,
    n_step: int | None = None,
    use_symmetry_aug: bool | None = None,
    baseline_cache_path: str | None = None,
) -> list[dict[str, Any]]:
    """Train Dueling Double-DQN (36D unified) with transfer support and 2-branch early stopping."""
    import torch

    torch.set_num_threads(1)

    norm_topo = BaseTrafficController.normalize_topology(topology)
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    resolved_cache_dir = cache_dir if cache_dir is not None else _default_cache_dir(norm_topo)
    if output_model_path is None:
        sub_dir = "3x3" if norm_topo == "3x3" else ("5x3_finetuned" if (finetune or init_from) else "")
        output_model_path = (
            os.path.join("models", "saved_models", sub_dir, f"dqn_{norm_mode}.pt")
            if sub_dir
            else f"models/saved_models/dqn_{norm_mode}.pt"
        )
    if compat_model_path is None and norm_mode == "split" and norm_topo == "5x3" and not (finetune or init_from):
        compat_model_path = "models/saved_models/dqn_trained.pt"

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    episodes_per_cycle, balanced_scenarios = _build_balanced_cycle_schedule(scenario_list, workers)
    max_cycles = (max_episodes + episodes_per_cycle - 1) // episodes_per_cycle if max_episodes > 0 else 10_000

    if finetune and warmup_cycles == 6:
        warmup_cycles = 3
    if finetune and patience_bad == 6:
        patience_bad = 8

    is_5x3_ft = bool(norm_topo == "5x3" and (finetune or init_from))
    eff_replay_start = int(replay_start_size) if replay_start_size is not None else (1024 if is_5x3_ft else 512)
    eff_grad_steps_ratio = float(grad_steps_per_transition) if grad_steps_per_transition is not None else (0.80 if is_5x3_ft else 1.0)
    eff_buffer_capacity = int(buffer_capacity) if buffer_capacity is not None else 60000
    eff_gamma = float(gamma) if gamma is not None else 0.92
    eff_n_step = int(n_step) if n_step is not None else 1
    eff_cycle_eps_decay = float(cycle_eps_decay) if cycle_eps_decay is not None else 0.85
    eff_exact_semimdp = bool(exact_semimdp_integral) if exact_semimdp_integral is not None else False
    eff_rate_normalize = bool(rate_normalize) if rate_normalize is not None else (not eff_exact_semimdp)
    eff_uniform_gamma = (
        bool(uniform_gamma)
        if uniform_gamma is not None
        else (False if eff_exact_semimdp else bool(eff_rate_normalize))
    )
    eff_min_lr = float(min_lr) if min_lr is not None else (1.5e-5 if is_5x3_ft else 2e-5)
    eff_lr_decay = float(lr_decay) if lr_decay is not None else (0.94 if is_5x3_ft else 0.95)
    eff_tau = float(tau) if tau is not None else 0.002
    eff_switch_penalty = float(switch_penalty) if switch_penalty is not None else (10.0 if is_5x3_ft else 8.0)
    eff_holding_weight = float(holding_weight) if holding_weight is not None else 0.0
    eff_throughput_weight = float(throughput_weight) if throughput_weight is not None else 0.0
    eff_reward_scale = float(reward_scale) if reward_scale is not None else (0.02 if is_5x3_ft else 0.03)
    eff_pending_weight = float(pending_weight) if pending_weight is not None else (0.85 if is_5x3_ft else 0.60)
    eff_quad_weight = float(quad_weight) if quad_weight is not None else (0.07 if is_5x3_ft else 0.06)
    eff_decouple_pending = bool(decouple_pending) if decouple_pending is not None else bool(is_5x3_ft)
    eff_use_movement_mean = bool(use_movement_mean) if use_movement_mean is not None else False
    eff_bottleneck_cross_w = (
        float(bottleneck_pending_cross_weight)
        if bottleneck_pending_cross_weight is not None
        else 0.0
    )
    eff_pending_cross_divisor = (
        float(pending_cross_divisor)
        if pending_cross_divisor is not None
        else (None if (eff_decouple_pending or is_5x3_ft) else (2.0 if norm_topo == "3x3" else None))
    )
    eff_pending_quad_weight = float(pending_quad_weight) if pending_quad_weight is not None else (0.015 if is_5x3_ft else 0.0)
    eff_yellow_q_weight = float(yellow_queue_weight) if yellow_queue_weight is not None else (0.022 if is_5x3_ft else 0.006)
    eff_normal_reward_mult = (
        float(normal_reward_mult)
        if normal_reward_mult is not None
        else (2.5 if is_5x3_ft else 3.0)
    )
    eff_use_sym = (
        bool(use_symmetry_aug)
        if use_symmetry_aug is not None
        else (norm_mode == "symmetric" and norm_topo in ("3x3", "5x3"))
    )

    baseline = measure_fixed_time_baseline(
        signal_mode=norm_mode,
        scenarios=scenario_list,
        sim_max_time=sim_max_time,
        use_libsumo=use_libsumo,
        workers=workers,
        cache_dir=resolved_cache_dir,
        baseline_cache_path=baseline_cache_path,
        topology=norm_topo,
    )
    monitor = EarlyStoppingMonitor(
        baseline_wait=baseline["mean_system_avg_wait_s"],
        baseline_thru=baseline["mean_throughput_veh_h"],
        warmup_cycles=warmup_cycles,
        patience_bad=patience_bad,
        patience_good=patience_good,
        min_delta=min_delta,
        min_epsilon_for_stop=0.15,
        regime_baselines=baseline.get("by_regime"),
    )

    init_lr = float(lr) if lr is not None else (1.5e-4 if is_5x3_ft else (1e-4 if finetune else 2e-4))
    init_eps = float(init_epsilon) if init_epsilon is not None else (0.35 if is_5x3_ft else (0.30 if finetune else 1.0))

    logger.info("=" * 68)
    logger.info(
        f"Starting Dueling Double-DQN ({norm_topo}/{norm_mode}) | finetune={finetune} | init_from={init_from or 'None'} | "
        f"scenarios={scenario_list} | max_episodes={max_episodes or 'UNLIMITED'} | workers={workers} | batch_size={batch_size} | "
        f"sim_time={sim_max_time}s | lr={init_lr}->{eff_min_lr} (decay={eff_lr_decay}) | gamma={eff_gamma} | n_step={eff_n_step} | tau={eff_tau} | "
        f"hold={eff_holding_weight} | thru={eff_throughput_weight} | swp={eff_switch_penalty} | yqw={eff_yellow_q_weight} | qw={eff_quad_weight} | cp={eff_pending_quad_weight} | cb={eff_bottleneck_cross_w} | "
        f"cdiv={eff_pending_cross_divisor} | mvmean={eff_use_movement_mean} | dec={eff_decouple_pending} | "
        f"semimdp={eff_exact_semimdp} | nmult={eff_normal_reward_mult} | pw={eff_pending_weight} | sym={eff_use_sym} | "
        f"baseline_wait={baseline['mean_system_avg_wait_s']:.2f}s"
    )
    logger.info("=" * 68)

    agent = DQNController(
        obs_dim=36,
        action_dim=4,
        lr=init_lr,
        gamma=eff_gamma,
        buffer_capacity=eff_buffer_capacity,
        batch_size=batch_size,
        replay_start_size=eff_replay_start,
        target_update_freq=500,
        grad_clip_norm=1.0,
        tau=eff_tau,
        use_soft_update=True,
        reward_scale=eff_reward_scale,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=120.0,
        epsilon=init_eps,
        epsilon_min=epsilon_min,
        epsilon_decay=1.0,
        training=True,
        device="cpu",
        seed=seed,
        signal_mode=norm_mode,
        topology=norm_topo,
    )
    if init_from:
        agent.load_pretrained(
            init_from,
            training=True,
            reset_optimizer=True,
            finetune_lr=init_lr,
            epsilon=init_eps,
        )
        agent.gamma = eff_gamma
        agent.tau = eff_tau
        agent.reward_scale = eff_reward_scale
        agent.epsilon_min = float(epsilon_min)
        logger.info(
            f"Loaded pretrained DQN weights from {init_from} into {norm_topo} "
            f"(lr={init_lr}, eps={init_eps}, gamma={eff_gamma}, rscale={eff_reward_scale:.4f})"
        )
    agent.buffer = BalancedReplayBuffer(
        scenarios=scenario_list,
        capacity=eff_buffer_capacity,
        obs_dim=36,
        seed=seed,
    )

    _ = agent.act(np.zeros(36, dtype=np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] = {"zero_starvation": False, "mean_wait": 0.0, "mean_thru": 0.0, "collisions": 0, "teleports": 0, "has_nan": False}
    ep_counter = 0
    seed_offset = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, max_cycles + 1):
            cpu_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
            cycle_count = (
                min(episodes_per_cycle, max_episodes - ep_counter)
                if max_episodes > 0
                else episodes_per_cycle
            )
            tasks = []
            for idx in range(cycle_count):
                scen = balanced_scenarios[idx % len(balanced_scenarios)]
                seed_offset += 1
                tr_seed = _next_train_seed(seed, seed_offset)
                route_file = get_cached_route_file(
                    scen,
                    tr_seed,
                    cache_dir=resolved_cache_dir,
                    duration=float(sim_max_time),
                    topology=norm_topo,
                )
                tasks.append({
                    "topology": norm_topo,
                    "scenario": scen,
                    "seed": tr_seed,
                    "sim_max_time": sim_max_time,
                    "use_libsumo": use_libsumo,
                    "signal_mode": norm_mode,
                    "route_file": route_file,
                    "policy_state_dict": cpu_state,
                    "epsilon": agent.epsilon,
                    "gamma": agent.gamma,
                    "max_red_time": agent.max_red_time,
                    "reward_scale": agent.reward_scale,
                    "switch_penalty": eff_switch_penalty,
                    "pending_weight": eff_pending_weight,
                    "holding_weight": eff_holding_weight,
                    "delta_weight": float(delta_weight),
                    "use_total_in_network_delta": bool(use_total_in_network_delta),
                    "throughput_weight": eff_throughput_weight,
                    "yellow_queue_weight": eff_yellow_q_weight,
                    "rate_normalize": eff_rate_normalize,
                    "uniform_gamma": eff_uniform_gamma,
                    "quad_weight": eff_quad_weight,
                    "decouple_pending": eff_decouple_pending,
                    "pending_quad_weight": eff_pending_quad_weight,
                    "pending_cross_divisor": eff_pending_cross_divisor,
                    "use_movement_mean": eff_use_movement_mean,
                    "bottleneck_pending_cross_weight": eff_bottleneck_cross_w,
                    "exact_semimdp_integral": eff_exact_semimdp,
                    "normal_reward_mult": eff_normal_reward_mult,
                    "n_step": eff_n_step,
                    "training": True,
                    "fast_train_mode": True,
                })

            batches = _pack_worker_batches(tasks, workers)
            raw_results = [r for batch in executor.map(_rollout_dqn_batch_worker, batches) for r in batch]
            by_seed = {int(r["seed"]): r for r in raw_results}
            results = [by_seed[int(t["seed"])] for t in tasks]
            rollout_nan = any(bool(r.get("has_nan", False)) for r in results)

            apply_sym_3x3 = bool(eff_use_sym and norm_topo == "3x3" and norm_mode == "symmetric")
            apply_sym_5x3 = bool(eff_use_sym and norm_topo == "5x3" and norm_mode == "symmetric")
            cycle_transitions = 0
            for res in results:
                res_scen = str(res["scenario"])
                for obs, action, scaled_reward, next_obs, done, gamma_eff in res["transitions"]:
                    act_i = int(action)
                    agent.buffer.push(obs, act_i, scaled_reward, next_obs, done, gamma_eff, scenario=res_scen)
                    cycle_transitions += 1
                    if apply_sym_3x3:
                        # Exact 4-fold physical symmetry on 3x3 (NS<->EW and 180-deg N<->S, E<->W)
                        # Preserves true 60/20/20 arrival dynamics without Straight<->Left aliasing.
                        obs_rot = _swap_dqn_obs_ns_ew(obs)
                        nobs_rot = _swap_dqn_obs_ns_ew(next_obs)
                        agent.buffer.push(
                            obs_rot, (act_i + 2) % 4, scaled_reward, nobs_rot, done, gamma_eff, scenario=res_scen
                        )
                        obs_180 = _swap_dqn_obs_180(obs)
                        nobs_180 = _swap_dqn_obs_180(next_obs)
                        agent.buffer.push(
                            obs_180, act_i, scaled_reward, nobs_180, done, gamma_eff, scenario=res_scen
                        )
                        agent.buffer.push(
                            _swap_dqn_obs_ns_ew(obs_180),
                            (act_i + 2) % 4,
                            scaled_reward,
                            _swap_dqn_obs_ns_ew(nobs_180),
                            done,
                            gamma_eff,
                            scenario=res_scen,
                        )
                    elif apply_sym_5x3:
                        # Exact 180-degree (N<->S, E<->W) symmetry preserves all 4 phase actions on 5x3
                        agent.buffer.push(
                            _swap_dqn_obs_180(obs),
                            act_i,
                            scaled_reward,
                            _swap_dqn_obs_180(next_obs),
                            done,
                            gamma_eff,
                            scenario=res_scen,
                        )

            cycle_losses: list[float] = []
            num_grad_steps = max(1, int(round(cycle_transitions * max(0.05, eff_grad_steps_ratio))))
            loss_has_nan = False
            for _ in range(num_grad_steps):
                opt_res = agent.optimize_step()
                if opt_res is not None:
                    loss_val = opt_res["loss"]
                    if not math.isfinite(loss_val):
                        loss_has_nan = True
                        break
                    cycle_losses.append(loss_val)

            avg_loss = float(np.mean(cycle_losses)) if cycle_losses else 0.0
            dqn_has_nan = rollout_nan or loss_has_nan

            if cycle > 2 and agent.epsilon > agent.epsilon_min:
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * eff_cycle_eps_decay)

            if cycle >= warmup_cycles and agent.epsilon <= 0.20:
                for pg in agent.optimizer.param_groups:
                    pg["lr"] = max(eff_min_lr, float(pg["lr"]) * eff_lr_decay)

            stop_decision = "CONTINUE"
            stop_reason = ""

            is_last_cycle = cycle == max_cycles or (max_episodes > 0 and ep_counter + len(results) >= max_episodes)
            if cycle % 2 == 0 or is_last_cycle or dqn_has_nan:
                val_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
                val_tasks = [
                    {
                        "topology": norm_topo,
                        "scenario": scen,
                        "seed": val_seed,
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "signal_mode": norm_mode,
                        "route_file": get_cached_route_file(
                            scen,
                            val_seed,
                            cache_dir=resolved_cache_dir,
                            duration=float(sim_max_time),
                            topology=norm_topo,
                        ),
                        "policy_state_dict": val_state,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "reward_scale": agent.reward_scale,
                        "training": False,
                        "fast_train_mode": True,
                    }
                    for scen in scenario_list
                    for val_seed in VALIDATION_SEEDS
                ]
                val_batches = _pack_worker_batches(val_tasks, workers)
                val_results = [r for batch in executor.map(_rollout_dqn_batch_worker, val_batches) for r in batch]
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val, regime_baselines=baseline.get("by_regime")):
                    best_val = last_val
                    agent.save(output_model_path)
                    if compat_model_path:
                        shutil.copy2(output_model_path, compat_model_path)
                    reg_str = EarlyStoppingMonitor._format_regime_summary(last_val.get("by_regime") or {})
                    logger.info(
                        f"  >>> Best DQN ({norm_mode}) saved at Cycle {cycle} | "
                        f"Val Wait: {last_val['mean_wait']:.2f}s (base {baseline['mean_system_avg_wait_s']:.2f}s) | "
                        f"Val Thru: {last_val['mean_thru']:.0f} veh/h | GradSteps: {agent.total_steps} | [{reg_str}]"
                    )

                stop_decision, stop_reason = monitor.step(
                    cycle=cycle,
                    epsilon=agent.epsilon,
                    val_metrics=last_val,
                    has_nan=dqn_has_nan,
                )

            for res in results:
                ep_counter += 1
                history.append({
                    "agent": "DQN",
                    "signal_mode": norm_mode,
                    "episode": ep_counter,
                    "scenario": res["scenario"],
                    "cumulative_reward": round(res["cumulative_reward"], 2),
                    "avg_waiting_time": round(res["system_avg_wait_s"], 2),
                    "mean_step_total_waiting_s": round(res["mean_step_total_waiting_s"], 2),
                    "avg_loss": round(avg_loss, 4),
                    "epsilon": round(agent.epsilon, 4),
                    "throughput": res["throughput"],
                    "duration_sec": round(res["duration_sec"], 2),
                    "mean_inference_ms": round(res["mean_inference_ms"], 4),
                    "val_system_avg_wait_s": round(last_val["mean_wait"], 2),
                    "val_throughput_veh_h": round(last_val["mean_thru"], 1),
                    "val_zero_starvation": int(last_val["zero_starvation"]),
                    "grad_steps": agent.total_steps,
                    "q_coverage_pct": 0.0,
                })

            reg_str_d = EarlyStoppingMonitor._format_regime_summary(last_val.get("by_regime") or {})
            logger.info(
                f"[DQN/{norm_mode}] Cycle {cycle:02d} (ep={ep_counter}) | "
                f"Eps: {agent.epsilon:.3f} | Buf: {len(agent.buffer):5d} | "
                f"Steps: {agent.total_steps:6d} | Loss: {avg_loss:6.4f} | "
                f"Val Wait: {last_val['mean_wait']:6.1f}s | [{reg_str_d}] | Status: {stop_decision}"
            )

            if stop_decision == "EARLY_STOP_BAD":
                if _is_fatal_early_stop(last_val=last_val, best_val=best_val, has_nan=dqn_has_nan):
                    _write_agent_log(history, dqn_log_file)
                    update_training_log(history, log_file=log_file)
                    _log_protocol_message(
                        topic=f"early_stop_bad_dqn_{norm_mode}",
                        status="BLOCKED",
                        priority="URGENT",
                        title=f"EARLY_STOP_BAD: DQN ({norm_mode})",
                        context=f"DQN training for `{norm_mode}` triggered fatal Branch 1 early stopping at cycle {cycle} (episode {ep_counter}).",
                        content=stop_reason,
                        artifacts=[dqn_log_file, log_file],
                        evidence=f"Last validation: {last_val} vs FixedTime baseline: {baseline['mean_system_avg_wait_s']:.2f}s",
                        next_steps="Investigate safety violation, NaN/Inf divergence, or phase starvation before retrying.",
                    )
                    raise RuntimeError(f"EARLY_STOP_BAD (DQN/{norm_mode}): {stop_reason}")
                logger.warning(
                    f"[EARLY_STOP_PLATEAU] DQN ({norm_mode}) plateaued safely at Cycle {cycle} "
                    f"(keeping best checkpoint wait={best_val['mean_wait']:.2f}s, thru={best_val['mean_thru']:.0f} veh/h): "
                    f"{stop_reason}"
                )
                break

            if stop_decision == "EARLY_STOP_CONVERGED":
                logger.info(stop_reason)
                break

    if best_val is None:
        agent.save(output_model_path)
        if compat_model_path:
            shutil.copy2(output_model_path, compat_model_path)

    _write_agent_log(history, dqn_log_file)
    update_training_log(history, log_file=log_file)
    return history


def _resolve_training_paths(
    topology: str,
    mode: str,
    finetune: bool,
    init_from: str | None,
    output_dir: str | None,
    log_file: str | None,
) -> tuple[str, str, str | None, str, str, str]:
    """Resolve model checkpoint and training log paths per topology and transfer regime."""
    if output_dir:
        model_dir = output_dir
    elif topology == "3x3":
        model_dir = os.path.join("models", "saved_models", "3x3")
    elif finetune or init_from:
        model_dir = os.path.join("models", "saved_models", "5x3_finetuned")
    else:
        model_dir = os.path.join("models", "saved_models")

    if topology == "3x3":
        res_dir = os.path.join("results", "3x3")
    elif finetune or init_from:
        res_dir = os.path.join("results", "5x3_finetuned")
    else:
        res_dir = "results"

    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    q_path = os.path.join(model_dir, f"q_learning_{mode}.npz")
    dqn_path = os.path.join(model_dir, f"dqn_{mode}.pt")
    q_compat = os.path.join(model_dir, "q_learning_trained.npz") if (mode == "split" and topology == "5x3" and not (finetune or init_from)) else None
    dqn_compat = os.path.join(model_dir, "dqn_trained.pt") if (mode == "split" and topology == "5x3" and not (finetune or init_from)) else None
    resolved_log = log_file if log_file is not None else os.path.join(res_dir, "training_log.csv")
    q_log = os.path.join(res_dir, f"training_log_q_{mode}.csv")
    dqn_log = os.path.join(res_dir, f"training_log_dqn_{mode}.csv")
    return q_path, dqn_path, q_compat, dqn_compat, resolved_log, q_log, dqn_log


def main() -> None:
    """Execute parallel training for Q-Learning and/or DQN agents across signal modes and topologies."""
    parser = argparse.ArgumentParser(description="Parallel RL training for SUMO 3x3 & 5x3 (36D) mixed traffic.")
    parser.add_argument(
        "--topology",
        choices=["3x3", "5x3"],
        default="5x3",
        help="Intersection topology: 3x3 (base) or 5x3 (transfer target, default: 5x3).",
    )
    parser.add_argument(
        "--agent",
        choices=["q_learning", "dqn", "all"],
        default="all",
        help="Which agent(s) to train: q_learning, dqn, or all (default: all).",
    )
    parser.add_argument(
        "--signal-mode",
        choices=["split", "symmetric", "both"],
        default="both",
        help="Signal mode(s) to train: split, symmetric, or both (default: both).",
    )
    parser.add_argument(
        "--init-from",
        type=str,
        default=None,
        help="Pretrained checkpoint path (or directory containing 3x3 checkpoints when --agent all).",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help="Enable fine-tuning schedule (lower lr/epsilon and shorter warmup) from --init-from.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save trained checkpoints (default: models/saved_models/{3x3,5x3_finetuned,.}).",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Maximum training episodes per agent/mode (0 = unlimited, controlled by early stopping).",
    )
    parser.add_argument(
        "--sim-time",
        type=int,
        default=3600,
        help="Simulation duration per episode in seconds (default: 3600).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=10000,
        help="Base training seed (must not overlap TEST_SEEDS; default: 10000).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of parallel rollout workers (default: {DEFAULT_WORKERS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="DQN mini-batch size (default: 256).",
    )
    parser.add_argument(
        "--use-libsumo",
        action="store_true",
        default=True,
        help="Use libsumo in workers (default: True).",
    )
    parser.add_argument(
        "--no-libsumo",
        action="store_false",
        dest="use_libsumo",
        help="Disable libsumo and use TraCI instead.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Path to combined training log CSV.",
    )
    parser.add_argument(
        "--patience-bad",
        type=int,
        default=None,
        help="Consecutive failed validations before EARLY_STOP_BAD (default: 4 for Q-Learning, 6 for DQN).",
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=["normal", "peak"],
        default=None,
        help="Scenario(s) to train and validate on (default: normal peak).",
    )
    args = parser.parse_args()
    if args.patience_bad is not None and args.patience_bad < 1:
        parser.error("--patience-bad must be >= 1")
    selected_scenarios = (
        list(dict.fromkeys(args.scenarios)) if args.scenarios is not None else None
    )

    modes = list(DEFAULT_SIGNAL_MODES) if args.signal_mode == "both" else [args.signal_mode]

    def _resolve_init_ckpt(agent_kind: str, mode: str) -> str | None:
        if not args.init_from:
            return None
        if os.path.isdir(args.init_from):
            fname = f"q_learning_{mode}.npz" if agent_kind == "q_learning" else f"dqn_{mode}.pt"
            cand = os.path.join(args.init_from, fname)
            if not os.path.exists(cand):
                raise FileNotFoundError(f"Expected pretrained checkpoint not found: {cand}")
            return cand
        return args.init_from

    try:
        for mode in modes:
            q_path, dqn_path, q_compat, dqn_compat, resolved_log, q_log, dqn_log = _resolve_training_paths(
                topology=args.topology,
                mode=mode,
                finetune=args.finetune,
                init_from=args.init_from,
                output_dir=args.output_dir,
                log_file=args.log_file,
            )

            if args.agent in ("q_learning", "all"):
                train_q_learning(
                    signal_mode=mode,
                    max_episodes=args.max_episodes,
                    sim_max_time=args.sim_time,
                    seed=args.seed,
                    workers=args.workers,
                    use_libsumo=args.use_libsumo,
                    output_model_path=q_path,
                    compat_model_path=q_compat,
                    log_file=resolved_log,
                    q_log_file=q_log,
                    scenarios=selected_scenarios,
                    patience_bad=args.patience_bad if args.patience_bad is not None else 5,
                    topology=args.topology,
                    init_from=_resolve_init_ckpt("q_learning", mode),
                    finetune=args.finetune,
                )

            if args.agent in ("dqn", "all"):
                train_dqn(
                    signal_mode=mode,
                    max_episodes=args.max_episodes,
                    sim_max_time=args.sim_time,
                    seed=args.seed + 10000,
                    workers=args.workers,
                    batch_size=args.batch_size,
                    use_libsumo=args.use_libsumo,
                    output_model_path=dqn_path,
                    compat_model_path=dqn_compat,
                    log_file=resolved_log,
                    dqn_log_file=dqn_log,
                    scenarios=selected_scenarios,
                    patience_bad=args.patience_bad if args.patience_bad is not None else 6,
                    topology=args.topology,
                    init_from=_resolve_init_ckpt("dqn", mode),
                    finetune=args.finetune,
                )
    except RuntimeError as exc:
        logger.error(f"Training aborted by EARLY_STOP_BAD: {exc}")
        sys.exit(1)

    logger.info(
        f"Training completed successfully for topology={args.topology}, agent={args.agent}, modes={modes}."
    )


if __name__ == "__main__":
    main()
