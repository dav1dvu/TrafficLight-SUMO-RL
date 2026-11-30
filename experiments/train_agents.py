"""Reinforcement Learning Agent Training Script for SUMO 5x2 RTOR Mixed Traffic.

Trains Q-Learning and DQN agents under a fair, identical schedule:
  - 60 episodes cycling ["normal", "peak", "asym", "dynamic_wave"] (15 cycles x 4 scenarios)
  - sim_max_time = 3600s, min_green_time = 15s, yellow_time = 3s, delta_time = 5s
  - Identical per-episode seeds: seed + ep (default seed=42)
  - Best checkpoints selected by 4-scenario cycle rolling average reward:
      models/saved_models/q_learning_trained.npz
      models/saved_models/dqn_trained.pt
  - Full training history logged to results/training_log.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from collections import deque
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
TRAINING_LOG_FIELDNAMES: list[str] = [
    "agent",
    "episode",
    "scenario",
    "cumulative_reward",
    "avg_waiting_time",
    "avg_loss",
    "epsilon",
    "throughput",
    "duration_sec",
    "mean_inference_ms",
]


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


def train_q_learning(
    episodes: int = 20,
    sim_max_time: int = 3600,
    seed: int = 42,
    use_libsumo: bool = False,
    output_model_path: str = "models/saved_models/q_learning_trained.npz",
    log_file: str = "results/training_log.csv",
    scenarios: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Train Compact Semi-MDP Tabular Q-Learning agent across 4 traffic scenarios."""
    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    logger.info("=" * 60)
    logger.info(
        f"Starting Q-Learning Training ({episodes} episodes, sim_time={sim_max_time}s, "
        f"seed={seed}, use_libsumo={use_libsumo})"
    )
    logger.info("=" * 60)

    env = SumoIntersectionEnv(
        route_file=f"scenarios/scenario_{scenario_list[0]}.rou.xml",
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
        learning_rate=0.2,
        min_learning_rate=0.02,
        lr_decay_rate=0.005,
        discount_factor=0.98,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9994,
        dt_stay=5.0,
        dt_switch=18.0,
        training=True,
        seed=seed,
    )

    history: list[dict[str, Any]] = []
    cycle_rewards: deque[float] = deque(maxlen=len(scenario_list))
    best_cycle_reward = -float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)

    try:
        for ep in range(1, episodes + 1):
            t_start = time.time()
            ep_scenario = scenario_list[(ep - 1) % len(scenario_list)]
            ep_seed = seed + ep

            obs, info = env.reset(seed=ep_seed, options={"scenario": ep_scenario})
            agent.reset()

            ep_reward = 0.0
            ep_waiting_times: list[float] = []
            ep_td_errors: list[float] = []
            ep_infer_ms: list[float] = []
            done = False

            while not done:
                t_act0 = time.perf_counter_ns()
                action = agent.act(obs, info)
                t_act1 = time.perf_counter_ns()
                ep_infer_ms.append((t_act1 - t_act0) / 1e6)

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated

                update_res = agent.update(obs, action, reward, next_obs, done, info, next_info)
                if update_res is not None:
                    ep_td_errors.append(abs(update_res["td_error"]))

                ep_reward += reward
                ep_waiting_times.append(next_info["total_waiting_time"])
                obs = next_obs
                info = next_info

            avg_wait = float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0
            avg_td = float(np.mean(ep_td_errors)) if ep_td_errors else 0.0
            mean_infer_ms = float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0
            elapsed = time.time() - t_start

            visited_states = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
            coverage_pct = float(visited_states / agent.NUM_STATES * 100.0)

            record = {
                "agent": "Q-Learning",
                "episode": ep,
                "scenario": ep_scenario,
                "cumulative_reward": round(ep_reward, 2),
                "avg_waiting_time": round(avg_wait, 2),
                "avg_loss": round(avg_td, 4),
                "epsilon": round(agent.epsilon, 4),
                "throughput": info.get("throughput", 0),
                "duration_sec": round(elapsed, 2),
                "mean_inference_ms": round(mean_infer_ms, 4),
            }
            history.append(record)
            cycle_rewards.append(ep_reward)

            logger.info(
                f"[Q-Learning] Ep {ep:02d}/{episodes} ({ep_scenario:>12s}) | "
                f"Reward: {ep_reward:9.1f} | "
                f"Avg Wait: {avg_wait:7.1f}s | "
                f"TD Err: {avg_td:6.3f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Cov: {visited_states}/{agent.NUM_STATES} ({coverage_pct:4.1f}%) | "
                f"Thru: {info.get('throughput', 0):5d} | "
                f"Infer: {mean_infer_ms:.3f}ms | "
                f"Time: {elapsed:5.1f}s"
            )

            # Save best checkpoint using full 4-scenario rolling mean (or ep==1 fallback)
            if len(cycle_rewards) == len(scenario_list):
                cycle_mean = float(np.mean(cycle_rewards))
                if cycle_mean > best_cycle_reward:
                    best_cycle_reward = cycle_mean
                    agent.save(output_model_path)
                    logger.info(
                        f"  >>> Best Q-Learning saved at Ep {ep} "
                        f"(4-scenario mean reward: {best_cycle_reward:.1f})"
                    )
            elif ep == 1:
                agent.save(output_model_path)
    finally:
        env.close()

    update_training_log(history, log_file=log_file)
    logger.info(
        f"Q-Learning training complete across {episodes} episodes. "
        f"Best 4-scenario mean reward: {best_cycle_reward:.1f}"
    )
    return history


def train_dqn(
    episodes: int = 20,
    sim_max_time: int = 3600,
    seed: int = 42,
    replay_start_size: int = 500,
    batch_size: int = 64,
    target_update_freq: int = 500,
    use_libsumo: bool = False,
    output_model_path: str = "models/saved_models/dqn_trained.pt",
    log_file: str = "results/training_log.csv",
    scenarios: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Train Deep Q-Network agent across 4 traffic scenarios with same schedule as Q-Learning."""
    scenario_list = list(scenarios) if scenarios is not None else list(DEFAULT_SCENARIOS)
    logger.info("=" * 60)
    logger.info(
        f"Starting DQN Training ({episodes} episodes, sim_time={sim_max_time}s, "
        f"replay_start={replay_start_size}, batch_size={batch_size}, "
        f"target_freq={target_update_freq}, seed={seed}, use_libsumo={use_libsumo})"
    )
    logger.info("=" * 60)

    env = SumoIntersectionEnv(
        route_file=f"scenarios/scenario_{scenario_list[0]}.rou.xml",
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
        lr=1e-3,
        gamma=0.99,
        buffer_capacity=20000,
        batch_size=batch_size,
        replay_start_size=replay_start_size,
        target_update_freq=target_update_freq,
        grad_clip_norm=1.0,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9994,
        training=True,
        seed=seed,
    )

    # Warm-up PyTorch tensor allocation before timing inference
    _ = agent.act(np.zeros(36, dtype=np.float32))

    history: list[dict[str, Any]] = []
    cycle_rewards: deque[float] = deque(maxlen=len(scenario_list))
    best_cycle_reward = -float("inf")
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)

    try:
        for ep in range(1, episodes + 1):
            t_start = time.time()
            ep_scenario = scenario_list[(ep - 1) % len(scenario_list)]
            ep_seed = seed + ep

            obs, info = env.reset(seed=ep_seed, options={"scenario": ep_scenario})
            agent.reset()

            ep_reward = 0.0
            ep_waiting_times: list[float] = []
            ep_losses: list[float] = []
            ep_infer_ms: list[float] = []
            done = False

            while not done:
                t_act0 = time.perf_counter_ns()
                action = agent.act(obs, info)
                t_act1 = time.perf_counter_ns()
                ep_infer_ms.append((t_act1 - t_act0) / 1e6)

                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated

                update_res = agent.update(obs, action, reward, next_obs, done, next_info)
                if update_res is not None:
                    ep_losses.append(update_res["loss"])

                ep_reward += reward
                ep_waiting_times.append(next_info["total_waiting_time"])
                obs = next_obs
                info = next_info

            avg_wait = float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0
            avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            mean_infer_ms = float(np.mean(ep_infer_ms)) if ep_infer_ms else 0.0
            elapsed = time.time() - t_start

            record = {
                "agent": "DQN",
                "episode": ep,
                "scenario": ep_scenario,
                "cumulative_reward": round(ep_reward, 2),
                "avg_waiting_time": round(avg_wait, 2),
                "avg_loss": round(avg_loss, 4),
                "epsilon": round(agent.epsilon, 4),
                "throughput": info.get("throughput", 0),
                "duration_sec": round(elapsed, 2),
                "mean_inference_ms": round(mean_infer_ms, 4),
            }
            history.append(record)
            cycle_rewards.append(ep_reward)

            logger.info(
                f"[DQN]        Ep {ep:02d}/{episodes} ({ep_scenario:>12s}) | "
                f"Reward: {ep_reward:9.1f} | "
                f"Avg Wait: {avg_wait:7.1f}s | "
                f"Loss: {avg_loss:6.4f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Buf: {len(agent.buffer):5d} | "
                f"Thru: {info.get('throughput', 0):5d} | "
                f"Infer: {mean_infer_ms:.3f}ms | "
                f"Time: {elapsed:5.1f}s"
            )

            # Save best checkpoint using full 4-scenario rolling mean (or ep==1 fallback)
            if len(cycle_rewards) == len(scenario_list):
                cycle_mean = float(np.mean(cycle_rewards))
                if cycle_mean > best_cycle_reward:
                    best_cycle_reward = cycle_mean
                    agent.save(output_model_path)
                    logger.info(
                        f"  >>> Best DQN saved at Ep {ep} "
                        f"(4-scenario mean reward: {best_cycle_reward:.1f})"
                    )
            elif ep == 1:
                agent.save(output_model_path)
    finally:
        env.close()

    update_training_log(history, log_file=log_file)
    logger.info(
        f"DQN training complete across {episodes} episodes. "
        f"Best 4-scenario mean reward: {best_cycle_reward:.1f}"
    )
    return history


def main() -> None:
    """Execute fair comparative training for Q-Learning and/or DQN agents."""
    parser = argparse.ArgumentParser(description="Train RL agents for SUMO 5x2 RTOR mixed traffic.")
    parser.add_argument(
        "--agent",
        choices=["q_learning", "dqn", "all"],
        default="all",
        help="Which agent(s) to train: q_learning, dqn, or all (default: all).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Number of training episodes per agent (default: 20 = 5 cycles x 4 scenarios).",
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
        "--use-libsumo",
        action="store_true",
        help="Use libsumo instead of traci if available.",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default="results/training_log.csv",
        help="Path to output training log CSV (default: results/training_log.csv).",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("models/saved_models", exist_ok=True)

    if args.agent in ("q_learning", "all"):
        train_q_learning(
            episodes=args.episodes,
            sim_max_time=args.sim_time,
            seed=args.seed,
            use_libsumo=args.use_libsumo,
            output_model_path="models/saved_models/q_learning_trained.npz",
            log_file=args.log_file,
        )

    if args.agent in ("dqn", "all"):
        train_dqn(
            episodes=args.episodes,
            sim_max_time=args.sim_time,
            seed=args.seed,
            replay_start_size=500,
            batch_size=64,
            target_update_freq=500,
            use_libsumo=args.use_libsumo,
            output_model_path="models/saved_models/dqn_trained.pt",
            log_file=args.log_file,
        )

    logger.info(f"Training completed successfully for agent={args.agent}.")


if __name__ == "__main__":
    main()
