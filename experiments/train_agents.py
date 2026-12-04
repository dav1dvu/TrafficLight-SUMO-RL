"""Parallel Reinforcement Learning Agent Training Script for SUMO 5x3 (40D) Mixed Traffic.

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
import json
import logging
import math
import shutil
import sys
import tempfile
import time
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
    SCENARIO_RATES,
    SCENARIO_SEED_OFFSETS,
    generate_scenario_vehicles,
    write_rou_file,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("TrainAgents")

TEST_SEEDS: frozenset[int] = frozenset({42, 101, 202, 303, 404})
VALIDATION_SEEDS: tuple[int, ...] = (9001, 9002)
DEFAULT_SCENARIOS: list[str] = ["normal", "peak"]
DEFAULT_SIGNAL_MODES: list[str] = ["split", "symmetric"]
DEFAULT_WORKERS: int = min(os.cpu_count() or 4, 6)
DEFAULT_ROUTE_CACHE_DIR: str = os.path.join(tempfile.gettempdir(), "sumo_5x3_train_cache")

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
    cache_dir: str = DEFAULT_ROUTE_CACHE_DIR,
    duration: float = 3600.0,
) -> str:
    """Generate and cache a temporary route file outside scenarios/ to avoid repo pollution."""
    assert_no_test_seed_leakage(seed)
    if scenario not in SCENARIO_RATES:
        raise ValueError(f"Unknown scenario {scenario!r}. Expected one of {list(SCENARIO_RATES)}")

    os.makedirs(cache_dir, exist_ok=True)
    route_path = os.path.join(cache_dir, f"scenario_{scenario}_seed{int(seed)}.rou.xml")
    if not os.path.exists(route_path):
        eff_seed = int(seed) + SCENARIO_SEED_OFFSETS[scenario]
        vehicles = generate_scenario_vehicles(
            SCENARIO_RATES[scenario],
            duration=duration,
            seed=eff_seed,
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
    """Save or merge 5x3 agent+signal_mode training history into results/training_log.csv, pruning legacy 36D rows."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    valid_modes = set(BaseTrafficController.SIGNAL_MODE_ALIASES.keys())
    valid_scenarios = set(SCENARIO_RATES.keys())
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

    env = SumoIntersectionEnv(
        route_file=route_file,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
        signal_mode=signal_mode,
    )
    ctrl = FixedTimeController(
        action_dim=4,
        obs_dim=40,
        signal_mode=signal_mode,
        traffic_regime=scenario,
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


def measure_fixed_time_baseline(
    signal_mode: str,
    scenarios: list[str],
    sim_max_time: int = 3600,
    use_libsumo: bool = True,
    workers: int = DEFAULT_WORKERS,
    cache_dir: str = DEFAULT_ROUTE_CACHE_DIR,
    baseline_cache_path: str | None = None,
) -> dict[str, Any]:
    """Measure or load cached FixedTimeController baseline on VALIDATION_SEEDS."""
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    if baseline_cache_path is None:
        baseline_cache_path = os.path.join(
            PROJECT_ROOT, "results", f"fixed_time_val_baseline_{norm_mode}.json"
        )

    if os.path.exists(baseline_cache_path):
        try:
            with open(baseline_cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("signal_mode") == norm_mode
                and int(cached.get("sim_max_time", 0)) == int(sim_max_time)
                and list(cached.get("scenarios", [])) == list(scenarios)
                and list(cached.get("validation_seeds", [])) == list(VALIDATION_SEEDS)
            ):
                if "by_regime" not in cached and cached.get("runs"):
                    cached["by_regime"] = _compute_baseline_by_regime(cached["runs"])
                logger.info(
                    f"[Baseline] Loaded cached FixedTime ({norm_mode}) val baseline: "
                    f"wait={cached['mean_system_avg_wait_s']:.2f}s, thru={cached['mean_throughput_veh_h']:.1f} veh/h"
                )
                return cached
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            pass

    tasks = []
    for scen in scenarios:
        for val_seed in VALIDATION_SEEDS:
            route_file = get_cached_route_file(scen, val_seed, cache_dir=cache_dir, duration=float(sim_max_time))
            tasks.append({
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
        "signal_mode": norm_mode,
        "sim_max_time": int(sim_max_time),
        "scenarios": list(scenarios),
        "validation_seeds": list(VALIDATION_SEEDS),
        "mean_system_avg_wait_s": mean_wait,
        "mean_throughput_veh_h": mean_thru,
        "by_regime": by_regime,
        "runs": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(baseline_cache_path)), exist_ok=True)
    with open(baseline_cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(
        f"[Baseline] Measured FixedTime ({norm_mode}) val baseline: "
        f"wait={mean_wait:.2f}s, thru={mean_thru:.1f} veh/h"
    )
    return payload


def _compute_eff_reward(
    info: dict[str, Any],
    next_info: dict[str, Any],
    action: int,
    prev_phase: int,
    switch_penalty: float = 5.0,
    reward_scale: float = 0.01,
    dt: float | None = None,
    gamma: float = 0.98,
) -> float:
    """Compute Little's Law Semi-MDP intersection reward (no pending_backlog, no wait_delta).

    Integrates observable local queue rate (total_queue_pcu + 0.1 * total_queue,
    averaged start-to-end of step) over exact Semi-MDP duration `dt` using 1s
    discounting `gamma_1s = gamma ** (1.0 / 5.0)`, plus yellow & switch clearance
    penalties. Strictly non-positive (`<= 0.0`) so switch (18s) pays queue +
    yellow cost proportionally to `dt` vs stay (5s).
    """
    prev_q = max(0.0, float(info.get("total_queue_pcu", 0.0)) + 0.1 * float(info.get("total_queue", 0.0)))
    next_q = max(0.0, float(next_info.get("total_queue_pcu", 0.0)) + 0.1 * float(next_info.get("total_queue", 0.0)))
    avg_q = 0.5 * (prev_q + next_q)

    is_switch = int(action) != int(prev_phase)
    eff_dt = max(
        1.0,
        float(dt if dt is not None else next_info.get("step_dt_s", 18.0 if is_switch else 5.0)),
    )
    gamma_1s = float(gamma) ** (1.0 / 5.0)
    if 0.0 < gamma_1s < 1.0:
        disc_integral = (1.0 - (gamma_1s ** eff_dt)) / (1.0 - gamma_1s)
    else:
        disc_integral = eff_dt

    yellow_s = max(0.0, float(next_info.get("step_yellow_time_s", 0.0)))
    switch_pen = max(0.0, float(switch_penalty)) if is_switch else 0.0
    yellow_pen = 0.5 * yellow_s

    raw_reward = -(avg_q * disc_integral + yellow_pen + switch_pen)
    return float(min(0.0, raw_reward * reward_scale))


class BalancedReplayBuffer:
    """Regime-separated replay buffer ensuring balanced sampling across scenarios."""

    def __init__(
        self,
        scenarios: list[str],
        capacity: int = 60000,
        obs_dim: int = 40,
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


def _rollout_q_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one Q-Learning episode in an isolated SUMO/libsumo process."""
    t_start = time.time()
    scenario = str(task["scenario"])
    seed = int(task["seed"])
    sim_max_time = int(task["sim_max_time"])
    use_libsumo = bool(task["use_libsumo"])
    training = bool(task["training"])
    signal_mode = str(task["signal_mode"])
    route_file = str(task["route_file"])

    env = SumoIntersectionEnv(
        route_file=route_file,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
        signal_mode=signal_mode,
    )
    agent = QLearningController(
        action_dim=4,
        obs_dim=40,
        discount_factor=float(task["gamma"]),
        epsilon=float(task["epsilon"]) if training else 0.0,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=float(task["max_red_time"]),
        training=training,
        seed=seed,
        signal_mode=signal_mode,
    )
    agent.q_table = np.array(task["q_table"], dtype=np.float32, copy=True)
    agent.visit_counts = np.array(task["visit_counts"], dtype=np.int32, copy=True)

    transitions: list[tuple[int, int, float, int, bool, float]] = []
    ep_reward = 0.0
    ep_waiting_times: list[float] = []
    ep_infer_ms: list[float] = []
    active_phases: set[int] = set()
    has_nan = False

    try:
        obs, info = env.reset(seed=seed)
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
                gamma_eff = float(agent.gamma ** (dt / agent.dt_stay))
                eff_reward = _compute_eff_reward(
                    info=info,
                    next_info=next_info,
                    action=int(action),
                    prev_phase=int(prev_phase),
                    switch_penalty=float(task.get("switch_penalty", 5.0)),
                    reward_scale=float(task.get("reward_scale", 0.01)),
                    dt=dt,
                    gamma=agent.gamma,
                )
                transitions.append((s, int(action), eff_reward, s_next, done, gamma_eff))

            ep_reward += float(reward)
            ep_waiting_times.append(float(next_info.get("total_waiting_time", 0.0)))
            obs = next_obs
            info = next_info
    finally:
        env.close()

    elapsed = time.time() - t_start
    throughput = int(info.get("throughput", 0))
    throughput_veh_h = float(throughput) * (3600.0 / max(float(sim_max_time), 1.0))
    return {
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
    }


def _rollout_dqn_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one DQN episode in an isolated SUMO/libsumo process."""
    import torch

    torch.set_num_threads(1)

    t_start = time.time()
    scenario = str(task["scenario"])
    seed = int(task["seed"])
    sim_max_time = int(task["sim_max_time"])
    use_libsumo = bool(task["use_libsumo"])
    training = bool(task["training"])
    reward_scale = float(task["reward_scale"])
    signal_mode = str(task["signal_mode"])
    route_file = str(task["route_file"])

    env = SumoIntersectionEnv(
        route_file=route_file,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
        signal_mode=signal_mode,
    )
    agent = DQNController(
        obs_dim=40,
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
    )
    agent.policy_net.load_state_dict(task["policy_state_dict"])
    agent.policy_net.eval()

    transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = []
    ep_reward = 0.0
    ep_waiting_times: list[float] = []
    ep_infer_ms: list[float] = []
    active_phases: set[int] = set()
    has_nan = False

    try:
        obs, info = env.reset(seed=seed)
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
                prev_act = int(info.get("current_action", 0))
                dt = float(next_info.get("step_dt_s", 5.0 if action == prev_act else 18.0))
                gamma_eff = float(agent.gamma ** (dt / agent.dt_stay))
                scaled_reward = _compute_eff_reward(
                    info=info,
                    next_info=next_info,
                    action=int(action),
                    prev_phase=prev_act,
                    switch_penalty=float(task.get("switch_penalty", 5.0)),
                    reward_scale=reward_scale,
                    dt=dt,
                    gamma=agent.gamma,
                )
                transitions.append((
                    np.array(obs, dtype=np.float32, copy=True),
                    int(action),
                    scaled_reward,
                    np.array(next_obs, dtype=np.float32, copy=True),
                    bool(done),
                    gamma_eff,
                ))

            ep_reward += float(reward)
            ep_waiting_times.append(float(next_info.get("total_waiting_time", 0.0)))
            obs = next_obs
            info = next_info
    finally:
        env.close()

    elapsed = time.time() - t_start
    throughput = int(info.get("throughput", 0))
    throughput_veh_h = float(throughput) * (3600.0 / max(float(sim_max_time), 1.0))
    return {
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
    }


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
            cand_score = float(np.mean(cand_norm_waits)) - 0.0001 * cand["mean_thru"]
            best_score = float(np.mean(best_norm_waits)) - 0.0001 * best["mean_thru"]
            return cand_score < best_score

    cand_score = cand["mean_wait"] - 0.005 * cand["mean_thru"]
    best_score = best["mean_wait"] - 0.005 * best["mean_thru"]
    return cand_score < best_score


def _next_train_seed(base_seed: int, offset: int) -> int:
    """Pick a deterministic non-test, non-validation training seed."""
    candidate = int(base_seed) + int(offset)
    while candidate in TEST_SEEDS or candidate in VALIDATION_SEEDS:
        candidate += 1000
    return candidate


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
    patience_bad: int = 6,
    patience_good: int = 3,
    min_delta: float = 1.5,
    warmup_cycles: int = 3,
    cache_dir: str = DEFAULT_ROUTE_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Train Compact Semi-MDP Tabular Q-Learning with 2-branch early stopping."""
    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    if output_model_path is None:
        output_model_path = f"models/saved_models/q_learning_{norm_mode}.npz"
    if compat_model_path is None and norm_mode == "split":
        compat_model_path = "models/saved_models/q_learning_trained.npz"

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    episodes_per_cycle = max(len(scenario_list), min(workers, len(scenario_list) * 3))
    max_cycles = (max_episodes + episodes_per_cycle - 1) // episodes_per_cycle if max_episodes > 0 else 10_000

    baseline = measure_fixed_time_baseline(
        signal_mode=norm_mode,
        scenarios=scenario_list,
        sim_max_time=sim_max_time,
        use_libsumo=use_libsumo,
        workers=workers,
        cache_dir=cache_dir,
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
        f"Starting Q-Learning ({norm_mode}) | max_episodes={max_episodes or 'UNLIMITED'} | "
        f"workers={workers} | sim_time={sim_max_time}s | baseline_wait={baseline['mean_system_avg_wait_s']:.2f}s"
    )
    logger.info("=" * 68)

    agent = QLearningController(
        action_dim=4,
        obs_dim=40,
        learning_rate=0.25,
        min_learning_rate=0.03,
        lr_decay_rate=0.0005,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9999,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=120.0,
        training=True,
        seed=seed,
        signal_mode=norm_mode,
        reward_scale=0.01,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] = {"zero_starvation": False, "mean_wait": 0.0, "mean_thru": 0.0, "collisions": 0, "teleports": 0, "has_nan": False}
    ep_counter = 0
    total_updates = 0
    seed_offset = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, max_cycles + 1):
            tasks = []
            for idx in range(episodes_per_cycle):
                scen = scenario_list[idx % len(scenario_list)]
                seed_offset += 1
                tr_seed = _next_train_seed(seed, seed_offset)
                route_file = get_cached_route_file(scen, tr_seed, cache_dir=cache_dir, duration=float(sim_max_time))
                tasks.append({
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
                    "training": True,
                })

            results = list(executor.map(_rollout_q_worker, tasks))
            rollout_nan = any(bool(r.get("has_nan", False)) for r in results)

            cycle_td_errors: list[float] = []
            for res in results:
                for s, action_idx, eff_reward, s_next, done, gamma_eff in res["transitions"]:
                    prev_visits = int(agent.visit_counts[s, action_idx])
                    state_visits = int(np.sum(agent.visit_counts[s]))
                    alpha_eff = max(agent.min_alpha, agent.alpha / (1.0 + agent.lr_decay_rate * state_visits))
                    agent.visit_counts[s, action_idx] = prev_visits + 1

                    current_q = float(agent.q_table[s, action_idx])
                    if done:
                        target = eff_reward
                    else:
                        next_visited = agent.visit_counts[s_next] > 0
                        next_max_q = float(np.max(agent.q_table[s_next, next_visited])) if np.any(next_visited) else 0.0
                        target = eff_reward + gamma_eff * next_max_q

                    td_error = target - current_q
                    agent.q_table[s, action_idx] = current_q + alpha_eff * td_error
                    cycle_td_errors.append(abs(td_error))
                    total_updates += 1
                    if cycle > 1 and agent.epsilon > agent.epsilon_min:
                        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

            visited_states = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
            coverage_pct = float(visited_states / agent.NUM_STATES * 100.0)
            avg_td = float(np.mean(cycle_td_errors)) if cycle_td_errors else 0.0
            q_has_nan = rollout_nan or not np.all(np.isfinite(agent.q_table))

            stop_decision = "CONTINUE"
            stop_reason = ""

            if cycle % 2 == 0 or cycle == max_cycles or q_has_nan:
                val_tasks = [
                    {
                        "scenario": scen,
                        "seed": val_seed,
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "signal_mode": norm_mode,
                        "route_file": get_cached_route_file(scen, val_seed, cache_dir=cache_dir, duration=float(sim_max_time)),
                        "q_table": agent.q_table,
                        "visit_counts": agent.visit_counts,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "training": False,
                    }
                    for scen in scenario_list
                    for val_seed in VALIDATION_SEEDS
                ]
                val_results = list(executor.map(_rollout_q_worker, val_tasks))
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val, regime_baselines=baseline.get("by_regime")):
                    best_val = last_val
                    agent.save(output_model_path)
                    if compat_model_path:
                        shutil.copy2(output_model_path, compat_model_path)
                    logger.info(
                        f"  >>> Best Q-Learning ({norm_mode}) saved at Cycle {cycle} | "
                        f"Val Wait: {last_val['mean_wait']:.2f}s (base {baseline['mean_system_avg_wait_s']:.2f}s) | "
                        f"Val Thru: {last_val['mean_thru']:.0f} veh/h | ZeroStarve: {last_val['zero_starvation']}"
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

            logger.info(
                f"[Q-Learning/{norm_mode}] Cycle {cycle:02d} (ep={ep_counter}) | "
                f"Eps: {agent.epsilon:.3f} | Cov: {visited_states}/{agent.NUM_STATES} ({coverage_pct:4.1f}%) | "
                f"TD: {avg_td:6.2f} | Val Wait: {last_val['mean_wait']:6.1f}s | Status: {stop_decision}"
            )

            if stop_decision == "EARLY_STOP_BAD":
                _write_agent_log(history, q_log_file)
                update_training_log(history, log_file=log_file)
                _log_protocol_message(
                    topic=f"early_stop_bad_q_learning_{norm_mode}",
                    status="BLOCKED",
                    priority="URGENT",
                    title=f"EARLY_STOP_BAD: Q-Learning ({norm_mode})",
                    context=f"Q-Learning training for `{norm_mode}` triggered Branch 1 early stopping at cycle {cycle} (episode {ep_counter}).",
                    content=stop_reason,
                    artifacts=[q_log_file, log_file],
                    evidence=f"Last validation: {last_val} vs FixedTime baseline: {baseline['mean_system_avg_wait_s']:.2f}s",
                    next_steps="Investigate reward scaling, hyperparameters, or phase mapping before retrying.",
                )
                raise RuntimeError(f"EARLY_STOP_BAD (Q-Learning/{norm_mode}): {stop_reason}")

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
    replay_start_size: int = 1000,
    batch_size: int = 128,
    grad_steps_per_transition: int = 2,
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
    cache_dir: str = DEFAULT_ROUTE_CACHE_DIR,
) -> list[dict[str, Any]]:
    """Train Dueling Double-DQN with 2-branch early stopping."""
    import torch

    torch.set_num_threads(1)

    norm_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
    if output_model_path is None:
        output_model_path = f"models/saved_models/dqn_{norm_mode}.pt"
    if compat_model_path is None and norm_mode == "split":
        compat_model_path = "models/saved_models/dqn_trained.pt"

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    episodes_per_cycle = max(len(scenario_list), min(workers, len(scenario_list) * 3))
    max_cycles = (max_episodes + episodes_per_cycle - 1) // episodes_per_cycle if max_episodes > 0 else 10_000
    cycle_eps_decay = 0.78  # Delayed decay after warmup: 1.0 -> ~0.14 by cycle 10

    baseline = measure_fixed_time_baseline(
        signal_mode=norm_mode,
        scenarios=scenario_list,
        sim_max_time=sim_max_time,
        use_libsumo=use_libsumo,
        workers=workers,
        cache_dir=cache_dir,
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
        f"Starting Dueling Double-DQN ({norm_mode}) | max_episodes={max_episodes or 'UNLIMITED'} | "
        f"workers={workers} | batch_size={batch_size} | baseline_wait={baseline['mean_system_avg_wait_s']:.2f}s"
    )
    logger.info("=" * 68)

    agent = DQNController(
        obs_dim=40,
        action_dim=4,
        lr=2e-4,
        gamma=0.98,
        buffer_capacity=60000,
        batch_size=batch_size,
        replay_start_size=replay_start_size,
        target_update_freq=500,
        grad_clip_norm=1.0,
        tau=0.005,
        use_soft_update=True,
        reward_scale=0.01,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=120.0,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=1.0,
        training=True,
        device="cpu",
        seed=seed,
        signal_mode=norm_mode,
    )
    agent.buffer = BalancedReplayBuffer(
        scenarios=scenario_list,
        capacity=60000,
        obs_dim=40,
        seed=seed,
    )

    _ = agent.act(np.zeros(40, dtype=np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val: dict[str, Any] | None = None
    last_val: dict[str, Any] = {"zero_starvation": False, "mean_wait": 0.0, "mean_thru": 0.0, "collisions": 0, "teleports": 0, "has_nan": False}
    ep_counter = 0
    seed_offset = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, max_cycles + 1):
            cpu_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
            tasks = []
            for idx in range(episodes_per_cycle):
                scen = scenario_list[idx % len(scenario_list)]
                seed_offset += 1
                tr_seed = _next_train_seed(seed, seed_offset)
                route_file = get_cached_route_file(scen, tr_seed, cache_dir=cache_dir, duration=float(sim_max_time))
                tasks.append({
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
                    "training": True,
                })

            results = list(executor.map(_rollout_dqn_worker, tasks))
            rollout_nan = any(bool(r.get("has_nan", False)) for r in results)

            cycle_transitions = 0
            for res in results:
                res_scen = str(res["scenario"])
                for obs, action, scaled_reward, next_obs, done, gamma_eff in res["transitions"]:
                    agent.buffer.push(obs, action, scaled_reward, next_obs, done, gamma_eff, scenario=res_scen)
                    cycle_transitions += 1

            cycle_losses: list[float] = []
            num_grad_steps = cycle_transitions * max(1, grad_steps_per_transition)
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
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * cycle_eps_decay)

            if cycle >= warmup_cycles and agent.epsilon <= 0.20:
                for pg in agent.optimizer.param_groups:
                    pg["lr"] = max(5e-5, float(pg["lr"]) * 0.92)

            stop_decision = "CONTINUE"
            stop_reason = ""

            if cycle % 2 == 0 or cycle == max_cycles or dqn_has_nan:
                val_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
                val_tasks = [
                    {
                        "scenario": scen,
                        "seed": val_seed,
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "signal_mode": norm_mode,
                        "route_file": get_cached_route_file(scen, val_seed, cache_dir=cache_dir, duration=float(sim_max_time)),
                        "policy_state_dict": val_state,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "reward_scale": agent.reward_scale,
                        "training": False,
                    }
                    for scen in scenario_list
                    for val_seed in VALIDATION_SEEDS
                ]
                val_results = list(executor.map(_rollout_dqn_worker, val_tasks))
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val, regime_baselines=baseline.get("by_regime")):
                    best_val = last_val
                    agent.save(output_model_path)
                    if compat_model_path:
                        shutil.copy2(output_model_path, compat_model_path)
                    logger.info(
                        f"  >>> Best DQN ({norm_mode}) saved at Cycle {cycle} | "
                        f"Val Wait: {last_val['mean_wait']:.2f}s (base {baseline['mean_system_avg_wait_s']:.2f}s) | "
                        f"Val Thru: {last_val['mean_thru']:.0f} veh/h | GradSteps: {agent.total_steps}"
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

            logger.info(
                f"[DQN/{norm_mode}] Cycle {cycle:02d} (ep={ep_counter}) | "
                f"Eps: {agent.epsilon:.3f} | Buf: {len(agent.buffer):5d} | "
                f"Steps: {agent.total_steps:6d} | Loss: {avg_loss:6.4f} | "
                f"Val Wait: {last_val['mean_wait']:6.1f}s | Status: {stop_decision}"
            )

            if stop_decision == "EARLY_STOP_BAD":
                _write_agent_log(history, dqn_log_file)
                update_training_log(history, log_file=log_file)
                _log_protocol_message(
                    topic=f"early_stop_bad_dqn_{norm_mode}",
                    status="BLOCKED",
                    priority="URGENT",
                    title=f"EARLY_STOP_BAD: DQN ({norm_mode})",
                    context=f"DQN training for `{norm_mode}` triggered Branch 1 early stopping at cycle {cycle} (episode {ep_counter}).",
                    content=stop_reason,
                    artifacts=[dqn_log_file, log_file],
                    evidence=f"Last validation: {last_val} vs FixedTime baseline: {baseline['mean_system_avg_wait_s']:.2f}s",
                    next_steps="Investigate reward scaling, network lr, or replay buffer before retrying.",
                )
                raise RuntimeError(f"EARLY_STOP_BAD (DQN/{norm_mode}): {stop_reason}")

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


def main() -> None:
    """Execute parallel training for Q-Learning and/or DQN agents across signal modes."""
    parser = argparse.ArgumentParser(description="Parallel RL training for SUMO 5x3 (40D) mixed traffic.")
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
        default=128,
        help="DQN mini-batch size (default: 128).",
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
        default="results/training_log.csv",
        help="Path to combined training log CSV (default: results/training_log.csv).",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("models/saved_models", exist_ok=True)

    modes = list(DEFAULT_SIGNAL_MODES) if args.signal_mode == "both" else [args.signal_mode]

    try:
        for mode in modes:
            if args.agent in ("q_learning", "all"):
                train_q_learning(
                    signal_mode=mode,
                    max_episodes=args.max_episodes,
                    sim_max_time=args.sim_time,
                    seed=args.seed,
                    workers=args.workers,
                    use_libsumo=args.use_libsumo,
                    output_model_path=f"models/saved_models/q_learning_{mode}.npz",
                    compat_model_path="models/saved_models/q_learning_trained.npz" if mode == "split" else None,
                    log_file=args.log_file,
                    q_log_file=f"results/training_log_q_{mode}.csv",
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
                    output_model_path=f"models/saved_models/dqn_{mode}.pt",
                    compat_model_path="models/saved_models/dqn_trained.pt" if mode == "split" else None,
                    log_file=args.log_file,
                    dqn_log_file=f"results/training_log_dqn_{mode}.csv",
                )
    except RuntimeError as exc:
        logger.error(f"Training aborted by EARLY_STOP_BAD: {exc}")
        sys.exit(1)

    logger.info(f"Training completed successfully for agent={args.agent}, modes={modes}.")


if __name__ == "__main__":
    main()
