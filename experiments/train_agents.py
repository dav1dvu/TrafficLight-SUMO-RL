"""Parallel Reinforcement Learning Agent Training Script for SUMO 5x2 RTOR Mixed Traffic.

Trains Tabular Q-Learning and Dueling Double-DQN agents using parallel `libsumo`
rollout collectors across 4 traffic scenarios (`normal`, `peak`, `asym`, `dynamic_wave`),
with fixed-seed validation checkpointing (`training=False, epsilon=0.0`) selecting
best checkpoints by lowest `system_avg_wait_s`, high `throughput_veh_h`, and zero starvation.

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
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from controllers.dqn import DQNController
from controllers.q_learning import QLearningController
from env.sumo_env import SumoIntersectionEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("TrainAgents")

DEFAULT_SCENARIOS: list[str] = ["normal", "peak", "asym", "dynamic_wave"]
VALIDATION_SEEDS: tuple[int, ...] = (1001, 1002, 1003, 1004)
TRAINING_LOG_FIELDNAMES: list[str] = [
    "agent",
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
    """Save or merge agent training history into results/training_log.csv."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    existing: list[dict[str, Any]] = []
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                agent_names = {r["agent"] for r in records}
                for row in reader:
                    if row.get("agent") not in agent_names:
                        existing.append({k: row.get(k, "") for k in TRAINING_LOG_FIELDNAMES})
        except (OSError, csv.Error):
            existing = []

    combined = existing + records
    with open(log_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAINING_LOG_FIELDNAMES)
        writer.writeheader()
        writer.writerows(combined)
    logger.info(f"Updated training log ({len(combined)} total records) at {log_file}")


def _rollout_q_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one Q-Learning episode in an isolated SUMO/libsumo process."""
    t_start = time.time()
    scenario: str = task["scenario"]
    seed: int = int(task["seed"])
    sim_max_time: int = int(task["sim_max_time"])
    use_libsumo: bool = bool(task["use_libsumo"])
    training: bool = bool(task["training"])

    env = SumoIntersectionEnv(
        route_file=f"scenarios/scenario_{scenario}.rou.xml",
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
    )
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
    )
    agent.q_table = np.array(task["q_table"], dtype=np.float32, copy=True)
    agent.visit_counts = np.array(task["visit_counts"], dtype=np.int32, copy=True)

    transitions: list[tuple[int, int, float, int, bool, float]] = []
    ep_reward = 0.0
    ep_waiting_times: list[float] = []
    ep_infer_ms: list[float] = []
    active_phases: set[int] = set()

    try:
        obs, info = env.reset(seed=seed, options={"scenario": scenario})
        agent.reset()
        done = False
        while not done:
            t_act0 = time.perf_counter_ns()
            action = agent.act(obs, info)
            t_act1 = time.perf_counter_ns()
            ep_infer_ms.append((t_act1 - t_act0) / 1e6)
            active_phases.add(int(action))

            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated

            if training:
                s, prev_phase, s_next = agent._resolve_transition_states(obs, next_obs, info, next_info)
                dt = float(next_info.get("step_dt_s", 5.0 if action == prev_phase else 18.0))
                gamma_eff = float(agent.gamma ** (dt / agent.dt_stay))
                eff_reward = float(next_info.get("step_discounted_reward", reward))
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
        "duration_sec": elapsed,
        "mean_inference_ms": float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0,
        "transitions": transitions,
    }


def _rollout_dqn_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one DQN episode in an isolated SUMO/libsumo process."""
    import torch

    torch.set_num_threads(1)

    t_start = time.time()
    scenario: str = task["scenario"]
    seed: int = int(task["seed"])
    sim_max_time: int = int(task["sim_max_time"])
    use_libsumo: bool = bool(task["use_libsumo"])
    training: bool = bool(task["training"])
    reward_scale: float = float(task["reward_scale"])

    env = SumoIntersectionEnv(
        route_file=f"scenarios/scenario_{scenario}.rou.xml",
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        use_libsumo=use_libsumo,
        seed=seed,
    )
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
    )
    agent.policy_net.load_state_dict(task["policy_state_dict"])
    agent.policy_net.eval()

    transitions: list[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = []
    ep_reward = 0.0
    ep_waiting_times: list[float] = []
    ep_infer_ms: list[float] = []
    active_phases: set[int] = set()

    try:
        obs, info = env.reset(seed=seed, options={"scenario": scenario})
        agent.reset()
        done = False
        while not done:
            t_act0 = time.perf_counter_ns()
            action = agent.act(obs, info)
            t_act1 = time.perf_counter_ns()
            ep_infer_ms.append((t_act1 - t_act0) / 1e6)
            active_phases.add(int(action))

            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated

            if training:
                dt = float(next_info.get("step_dt_s", 5.0 if action == info.get("current_action", 0) else 18.0))
                gamma_eff = float(agent.gamma ** (dt / agent.dt_stay))
                eff_reward = float(next_info.get("step_discounted_reward", reward))
                scaled_reward = float(eff_reward * reward_scale)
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
        "duration_sec": elapsed,
        "mean_inference_ms": float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0,
        "transitions": transitions,
    }


def _score_validation(val_results: list[dict[str, Any]]) -> tuple[bool, float, float]:
    """Compute (zero_starvation, mean_system_avg_wait_s, mean_throughput_veh_h)."""
    zero_starvation = all(
        len(r["active_phases"]) == 4 and 10 < int(r["phase_switch_count"]) < 195
        for r in val_results
    )
    mean_wait = float(np.mean([r["system_avg_wait_s"] for r in val_results]))
    mean_thru = float(np.mean([r["throughput_veh_h"] for r in val_results]))
    return zero_starvation, mean_wait, mean_thru


def _is_better_checkpoint(
    cand: tuple[bool, float, float],
    best: tuple[bool, float, float] | None,
) -> bool:
    """Prefer zero-starvation, then lowest system_avg_wait_s, then highest throughput."""
    if best is None:
        return True
    cand_ok, cand_wait, cand_thru = cand
    best_ok, best_wait, best_thru = best
    if cand_ok != best_ok:
        return cand_ok
    cand_score = cand_wait - 0.005 * cand_thru
    best_score = best_wait - 0.005 * best_thru
    return cand_score < best_score


def train_q_learning(
    episodes: int = 32,
    sim_max_time: int = 3600,
    seed: int = 42,
    workers: int = 4,
    use_libsumo: bool = True,
    output_model_path: str = "models/saved_models/q_learning_trained.npz",
    log_file: str = "results/training_log.csv",
    q_log_file: str = "results/training_log_q.csv",
    scenarios: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Train Compact Semi-MDP Tabular Q-Learning with parallel rollout collectors."""
    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    n_scen = len(scenario_list)
    total_cycles = max(1, (episodes + n_scen - 1) // n_scen)

    logger.info("=" * 60)
    logger.info(
        f"Starting Parallel Q-Learning Training ({total_cycles} cycles x {n_scen} scenarios, "
        f"workers={workers}, sim_time={sim_max_time}s, use_libsumo={use_libsumo})"
    )
    logger.info("=" * 60)

    agent = QLearningController(
        action_dim=4,
        obs_dim=36,
        learning_rate=0.15,
        min_learning_rate=0.02,
        lr_decay_rate=0.002,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
        dt_stay=5.0,
        dt_switch=18.0,
        max_red_time=120.0,
        training=True,
        seed=seed,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val: tuple[bool, float, float] | None = None
    last_val: tuple[bool, float, float] = (False, 0.0, 0.0)
    ep_counter = 0
    total_updates = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, total_cycles + 1):
            tasks = [
                {
                    "scenario": scen,
                    "seed": seed + (cycle - 1) * n_scen + idx + 1,
                    "sim_max_time": sim_max_time,
                    "use_libsumo": use_libsumo,
                    "q_table": agent.q_table,
                    "visit_counts": agent.visit_counts,
                    "epsilon": agent.epsilon,
                    "gamma": agent.gamma,
                    "max_red_time": agent.max_red_time,
                    "training": True,
                }
                for idx, scen in enumerate(scenario_list)
            ]
            results = list(executor.map(_rollout_q_worker, tasks))

            # Central Semi-MDP Bellman update across all 4 parallel rollouts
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
                    if agent.epsilon > agent.epsilon_min:
                        agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)

            visited_states = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
            coverage_pct = float(visited_states / agent.NUM_STATES * 100.0)
            avg_td = float(np.mean(cycle_td_errors)) if cycle_td_errors else 0.0

            # True validation (training=False, epsilon=0.0) every 4 cycles and on final cycle
            if cycle % 4 == 0 or cycle == total_cycles:
                val_tasks = [
                    {
                        "scenario": scen,
                        "seed": VALIDATION_SEEDS[idx % len(VALIDATION_SEEDS)],
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "q_table": agent.q_table,
                        "visit_counts": agent.visit_counts,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "training": False,
                    }
                    for idx, scen in enumerate(scenario_list)
                ]
                val_results = list(executor.map(_rollout_q_worker, val_tasks))
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val):
                    best_val = last_val
                    agent.save(output_model_path)
                    logger.info(
                        f"  >>> Best Q-Learning saved at Cycle {cycle}/{total_cycles} | "
                        f"Val Wait: {last_val[1]:.1f}s | Val Thru: {last_val[2]:.0f} veh/h | "
                        f"ZeroStarve: {last_val[0]} | Cov: {coverage_pct:.1f}%"
                    )

            for res in results:
                ep_counter += 1
                history.append({
                    "agent": "Q-Learning",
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
                    "val_system_avg_wait_s": round(last_val[1], 2),
                    "val_throughput_veh_h": round(last_val[2], 1),
                    "val_zero_starvation": int(last_val[0]),
                    "grad_steps": total_updates,
                    "q_coverage_pct": round(coverage_pct, 2),
                })

            logger.info(
                f"[Q-Learning] Cycle {cycle:02d}/{total_cycles} | "
                f"Eps: {agent.epsilon:.3f} | Cov: {visited_states}/{agent.NUM_STATES} ({coverage_pct:4.1f}%) | "
                f"TD Err: {avg_td:6.2f} | Val Wait: {last_val[1]:6.1f}s | Val Thru: {last_val[2]:6.0f}"
            )

    _write_agent_log(history, q_log_file)
    update_training_log(history, log_file=log_file)
    return history


def train_dqn(
    episodes: int = 20,
    sim_max_time: int = 3600,
    seed: int = 42,
    workers: int = 4,
    replay_start_size: int = 1000,
    batch_size: int = 128,
    grad_steps_per_transition: int = 5,
    use_libsumo: bool = True,
    output_model_path: str = "models/saved_models/dqn_trained.pt",
    log_file: str = "results/training_log.csv",
    dqn_log_file: str = "results/training_log_dqn.csv",
    scenarios: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Train Dueling Double-DQN with parallel rollout collectors and validation checkpointing."""
    import torch

    torch.set_num_threads(1)

    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    n_scen = len(scenario_list)
    total_cycles = max(1, (episodes + n_scen - 1) // n_scen)

    # Decay epsilon smoothly from 1.0 -> 0.05 across ~70% of training cycles
    decay_cycles = max(1, int(0.7 * total_cycles))
    cycle_eps_decay = (0.05 / 1.0) ** (1.0 / decay_cycles)

    logger.info("=" * 60)
    logger.info(
        f"Starting Parallel Dueling Double-DQN Training ({total_cycles} cycles x {n_scen} scenarios, "
        f"workers={workers}, batch_size={batch_size}, grad_per_trans={grad_steps_per_transition}, "
        f"use_libsumo={use_libsumo})"
    )
    logger.info("=" * 60)

    agent = DQNController(
        obs_dim=36,
        action_dim=4,
        lr=3e-4,
        gamma=0.95,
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
        epsilon_decay=1.0,  # Managed per-cycle for parallel rollouts
        training=True,
        device="cpu",
        seed=seed,
    )

    _ = agent.act(np.zeros(36, dtype=np.float32))
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)
    history: list[dict[str, Any]] = []
    best_val: tuple[bool, float, float] | None = None
    last_val: tuple[bool, float, float] = (False, 0.0, 0.0)
    ep_counter = 0

    with ProcessPoolExecutor(max_workers=max(1, workers)) as executor:
        for cycle in range(1, total_cycles + 1):
            cpu_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
            tasks = [
                {
                    "scenario": scen,
                    "seed": seed + (cycle - 1) * n_scen + idx + 1,
                    "sim_max_time": sim_max_time,
                    "use_libsumo": use_libsumo,
                    "policy_state_dict": cpu_state,
                    "epsilon": agent.epsilon,
                    "gamma": agent.gamma,
                    "max_red_time": agent.max_red_time,
                    "reward_scale": agent.reward_scale,
                    "training": True,
                }
                for idx, scen in enumerate(scenario_list)
            ]
            results = list(executor.map(_rollout_dqn_worker, tasks))

            cycle_transitions = 0
            for res in results:
                for obs, action, scaled_reward, next_obs, done, gamma_eff in res["transitions"]:
                    agent.buffer.push(obs, action, scaled_reward, next_obs, done, gamma_eff)
                    cycle_transitions += 1

            cycle_losses: list[float] = []
            num_grad_steps = cycle_transitions * max(1, grad_steps_per_transition)
            for _ in range(num_grad_steps):
                opt_res = agent.optimize_step()
                if opt_res is not None:
                    cycle_losses.append(opt_res["loss"])

            avg_loss = float(np.mean(cycle_losses)) if cycle_losses else 0.0

            if agent.epsilon > agent.epsilon_min:
                agent.epsilon = max(agent.epsilon_min, agent.epsilon * cycle_eps_decay)

            # True validation (training=False, epsilon=0.0) every 4 cycles and on final cycle
            if cycle % 4 == 0 or cycle == total_cycles:
                val_state = {k: v.detach().cpu() for k, v in agent.policy_net.state_dict().items()}
                val_tasks = [
                    {
                        "scenario": scen,
                        "seed": VALIDATION_SEEDS[idx % len(VALIDATION_SEEDS)],
                        "sim_max_time": sim_max_time,
                        "use_libsumo": use_libsumo,
                        "policy_state_dict": val_state,
                        "epsilon": 0.0,
                        "gamma": agent.gamma,
                        "max_red_time": agent.max_red_time,
                        "reward_scale": agent.reward_scale,
                        "training": False,
                    }
                    for idx, scen in enumerate(scenario_list)
                ]
                val_results = list(executor.map(_rollout_dqn_worker, val_tasks))
                last_val = _score_validation(val_results)
                if _is_better_checkpoint(last_val, best_val):
                    best_val = last_val
                    agent.save(output_model_path)
                    logger.info(
                        f"  >>> Best DQN saved at Cycle {cycle}/{total_cycles} | "
                        f"Val Wait: {last_val[1]:.1f}s | Val Thru: {last_val[2]:.0f} veh/h | "
                        f"ZeroStarve: {last_val[0]} | GradSteps: {agent.total_steps}"
                    )

            for res in results:
                ep_counter += 1
                history.append({
                    "agent": "DQN",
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
                    "val_system_avg_wait_s": round(last_val[1], 2),
                    "val_throughput_veh_h": round(last_val[2], 1),
                    "val_zero_starvation": int(last_val[0]),
                    "grad_steps": agent.total_steps,
                    "q_coverage_pct": 0.0,
                })

            logger.info(
                f"[DQN] Cycle {cycle:02d}/{total_cycles} | "
                f"Eps: {agent.epsilon:.3f} | Buf: {len(agent.buffer):5d} | "
                f"Steps: {agent.total_steps:6d} | Loss: {avg_loss:6.4f} | "
                f"Val Wait: {last_val[1]:6.1f}s | Val Thru: {last_val[2]:6.0f}"
            )

    _write_agent_log(history, dqn_log_file)
    update_training_log(history, log_file=log_file)
    return history


def main() -> None:
    """Execute parallel training for Q-Learning and/or DQN agents."""
    parser = argparse.ArgumentParser(description="Parallel RL training for SUMO 5x2 RTOR mixed traffic.")
    parser.add_argument(
        "--agent",
        choices=["q_learning", "dqn", "all"],
        default="all",
        help="Which agent(s) to train: q_learning, dqn, or all (default: all).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of training episodes (default: 80 for Q-Learning, 120 for DQN).",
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
        default=42,
        help="Base random seed (default: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel rollout workers (default: 4).",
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

    if args.agent in ("q_learning", "all"):
        q_eps = args.episodes if args.episodes is not None else 32
        train_q_learning(
            episodes=q_eps,
            sim_max_time=args.sim_time,
            seed=args.seed,
            workers=args.workers,
            use_libsumo=args.use_libsumo,
            output_model_path="models/saved_models/q_learning_trained.npz",
            log_file=args.log_file,
            q_log_file="results/training_log_q.csv",
        )

    if args.agent in ("dqn", "all"):
        dqn_eps = args.episodes if args.episodes is not None else 48
        train_dqn(
            episodes=dqn_eps,
            sim_max_time=args.sim_time,
            seed=args.seed,
            workers=args.workers,
            batch_size=args.batch_size,
            use_libsumo=args.use_libsumo,
            output_model_path="models/saved_models/dqn_trained.pt",
            log_file=args.log_file,
            dqn_log_file="results/training_log_dqn.csv",
        )

    logger.info(f"Training completed successfully for agent={args.agent}.")


if __name__ == "__main__":
    main()
