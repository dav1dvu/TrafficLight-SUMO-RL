"""Reinforcement Learning Agent Training Script for SUMO Mixed Traffic Intersection.

Trains:
  1. Tabular Q-Learning Agent (40 episodes, scenario_medium, seed=42)
  2. PyTorch Deep Q-Network Agent (40 episodes, scenario_medium, seed=42, replay_start=500, batch_size=64)

Saves:
  - Best checkpoints to models/saved_models/q_learning_trained.npz and models/saved_models/dqn_trained.pt
  - Complete training convergence history to results/training_log.csv
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np

from env.sumo_env import SumoIntersectionEnv
from controllers.q_learning import QLearningController
from controllers.dqn import DQNController

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("TrainAgents")


def update_training_log(records: List[Dict[str, Any]], log_file: str = "results/training_log.csv") -> None:
    """Save or merge agent training history into results/training_log.csv."""
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    fieldnames = [
        "agent",
        "episode",
        "cumulative_reward",
        "avg_waiting_time",
        "avg_loss",
        "epsilon",
        "throughput",
        "duration_sec",
    ]
    existing: List[Dict[str, Any]] = []
    if os.path.exists(log_file):
        try:
            with open(log_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                agent_names = {r["agent"] for r in records}
                for row in reader:
                    if row.get("agent") not in agent_names:
                        existing.append(row)
        except Exception:
            existing = []

    combined = existing + records
    with open(log_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)
    logger.info(f"Updated training log ({len(combined)} total records) at {log_file}")


def train_q_learning(
    episodes: int = 120,
    sim_max_time: int = 1000,
    seed: int = 42,
    output_model_path: str = "models/saved_models/q_learning_trained.npz",
    scenarios: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Train Compact Semi-MDP Tabular Q-Learning agent across 5 traffic scenarios.

    Args:
        episodes: Total training episodes (default 120 = 24 cycles x 5 scenarios).
        sim_max_time: Simulation time per episode in seconds.
        seed: Random seed for environment and exploration.
        output_model_path: Target path to save trained Q-table.
        scenarios: List of scenarios to cycle through (default: low, medium, peak, asym, burst).

    Returns:
        List of per-episode performance metric dictionaries.
    """
    logger.info("=" * 60)
    logger.info(f"Starting Q-Learning Training ({episodes} episodes, sim_time={sim_max_time}s, seed={seed})")
    logger.info("=" * 60)

    if scenarios is None:
        scenarios = ["low", "medium", "peak", "asym", "burst"]

    # Initialize environment with first scenario
    initial_route = f"scenarios/scenario_{scenarios[0]}.rou.xml"
    env = SumoIntersectionEnv(
        route_file=initial_route,
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        seed=seed,
    )

    # Initialize agent: uniform state-level decaying alpha + Semi-MDP gamma_eff + smooth epsilon decay
    agent = QLearningController(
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

    history: List[Dict[str, Any]] = []
    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)

    try:
        for ep in range(1, episodes + 1):
            t_start = time.time()
            ep_scenario = scenarios[(ep - 1) % len(scenarios)]
            ep_seed = seed + ep

            obs, info = env.reset(seed=ep_seed, options={"scenario": ep_scenario})
            agent.reset()

            ep_reward = 0.0
            ep_waiting_times: List[float] = []
            ep_td_errors: List[float] = []
            step_count = 0
            done = False

            while not done:
                action = agent.act(obs, info)
                next_obs, reward, terminated, truncated, next_info = env.step(action)
                done = terminated or truncated

                update_res = agent.update(obs, action, reward, next_obs, done, info, next_info)
                if update_res is not None:
                    ep_td_errors.append(abs(update_res["td_error"]))

                ep_reward += reward
                ep_waiting_times.append(next_info["total_waiting_time"])
                obs = next_obs
                info = next_info
                step_count += 1

            avg_wait = float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0
            avg_td = float(np.mean(ep_td_errors)) if ep_td_errors else 0.0
            elapsed = time.time() - t_start

            # Calculate state space coverage and total visits
            visited_states = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
            total_visits = int(np.sum(agent.visit_counts))
            coverage_pct = float(visited_states / agent.NUM_STATES * 100.0)

            record = {
                "agent": "Q-Learning",
                "episode": ep,
                "cumulative_reward": round(ep_reward, 2),
                "avg_waiting_time": round(avg_wait, 2),
                "avg_loss": round(avg_td, 4),
                "epsilon": round(agent.epsilon, 4),
                "throughput": info.get("throughput", 0),
                "duration_sec": round(elapsed, 2),
            }
            history.append(record)

            logger.info(
                f"[Q-Learning] Ep {ep:03d}/{episodes} ({ep_scenario:>6s}) | "
                f"Reward: {ep_reward:8.1f} | "
                f"Avg Wait: {avg_wait:6.1f}s | "
                f"TD Error: {avg_td:6.3f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Coverage: {visited_states}/{agent.NUM_STATES} ({coverage_pct:4.1f}%) | "
                f"Visits: {total_visits} | "
                f"Throughput: {info.get('throughput', 0)} veh | "
                f"Time: {elapsed:4.1f}s"
            )

        # Save final converged multi-scenario Q-table and visit counts
        agent.save(output_model_path)
        visited_final = int(np.sum(np.any(agent.visit_counts > 0, axis=1)))
        total_visits_final = int(np.sum(agent.visit_counts))
        coverage_final = float(visited_final / agent.NUM_STATES * 100.0)
        logger.info(
            f"Final Q-Table saved to {output_model_path}. "
            f"State coverage: {visited_final}/{agent.NUM_STATES} ({coverage_final:.1f}%), "
            f"Total visits: {total_visits_final}"
        )

    finally:
        env.close()

    update_training_log(history)
    logger.info(f"Q-Learning training complete across {episodes} episodes.")
    return history


def train_dqn(
    episodes: int = 40,
    sim_max_time: int = 1000,
    seed: int = 42,
    replay_start_size: int = 500,
    batch_size: int = 64,
    target_update_episodes: int = 5,
    output_model_path: str = "models/saved_models/dqn_trained.pt",
) -> List[Dict[str, Any]]:
    """Train Deep Q-Network agent on scenario_medium.

    Args:
        episodes: Total training episodes.
        sim_max_time: Simulation time per episode in seconds.
        seed: Random seed for PyTorch, NumPy, and environment.
        replay_start_size: Minimum transitions in buffer before starting SGD updates.
        batch_size: Mini-batch size for SGD updates.
        output_model_path: Target path to save best neural network weights.

    Returns:
        List of per-episode performance metric dictionaries.
    """
    logger.info("=" * 60)
    logger.info(
        f"Starting DQN Training ({episodes} episodes, sim_time={sim_max_time}s, "
        f"replay_start={replay_start_size}, batch_size={batch_size}, seed={seed})"
    )
    logger.info("=" * 60)

    # Initialize environment
    env = SumoIntersectionEnv(
        route_file="scenarios/scenario_medium.rou.xml",
        sim_max_time=sim_max_time,
        delta_time=5,
        yellow_time=3,
        min_green_time=15,
        seed=seed,
    )

    # Initialize DQN Agent
    agent = DQNController(
        obs_dim=30,
        action_dim=4,
        lr=1e-3,
        gamma=0.99,
        buffer_capacity=20000,
        batch_size=batch_size,
        replay_start_size=replay_start_size,
        target_update_freq=None,  # Periodic episodic synchronization used
        grad_clip_norm=1.0,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.9995,
        training=True,
        seed=seed,
    )

    history: List[Dict[str, Any]] = []
    best_reward = -float("inf")

    os.makedirs(os.path.dirname(os.path.abspath(output_model_path)), exist_ok=True)

    try:
        for ep in range(1, episodes + 1):
            t_start = time.time()
            obs, info = env.reset(seed=seed)
            agent.reset()

            ep_reward = 0.0
            ep_waiting_times: List[float] = []
            ep_losses: List[float] = []
            step_count = 0
            done = False

            while not done:
                action = agent.act(obs, info)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                update_res = agent.update(obs, action, reward, next_obs, done, info)
                if update_res is not None:
                    ep_losses.append(update_res["loss"])

                ep_reward += reward
                ep_waiting_times.append(info["total_waiting_time"])
                obs = next_obs
                step_count += 1

            avg_wait = float(np.mean(ep_waiting_times)) if ep_waiting_times else 0.0
            avg_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
            elapsed = time.time() - t_start

            record = {
                "agent": "DQN",
                "episode": ep,
                "cumulative_reward": round(ep_reward, 2),
                "avg_waiting_time": round(avg_wait, 2),
                "avg_loss": round(avg_loss, 4),
                "epsilon": round(agent.epsilon, 4),
                "throughput": info.get("throughput", 0),
                "duration_sec": round(elapsed, 2),
            }
            history.append(record)

            logger.info(
                f"[DQN]        Ep {ep:02d}/{episodes} | "
                f"Reward: {ep_reward:8.1f} | "
                f"Avg Wait: {avg_wait:6.1f}s | "
                f"Loss: {avg_loss:6.4f} | "
                f"Eps: {agent.epsilon:.3f} | "
                f"Buffer: {len(agent.buffer):5d} | "
                f"Throughput: {info.get('throughput', 0)} veh | "
                f"Time: {elapsed:4.1f}s"
            )

            # Synchronize target network periodically every target_update_episodes
            if ep % target_update_episodes == 0:
                agent.update_target_network()
                logger.info(f"  >>> Target Network synchronized at Episode {ep}")

            # Checkpoint best model (highest cumulative reward)
            if ep_reward > best_reward:
                best_reward = ep_reward
                agent.save(output_model_path)
                logger.info(f"  >>> Best DQN model saved at Episode {ep} (Reward: {best_reward:.1f})")

    finally:
        env.close()

    update_training_log(history)
    logger.info(f"DQN training complete. Best Reward: {best_reward:.1f}")
    return history


def main():
    """Execute training for Q-Learning and/or DQN agents and save metrics log."""
    import argparse

    parser = argparse.ArgumentParser(description="Train RL agents for SUMO mixed traffic.")
    parser.add_argument(
        "--agent",
        choices=["q_learning", "dqn", "all"],
        default="all",
        help="Which agent(s) to train: q_learning, dqn, or all (default: all).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=120,
        help="Number of training episodes for Q-Learning (default: 120; DQN capped at 40).",
    )
    parser.add_argument(
        "--sim-time",
        type=int,
        default=1000,
        help="Simulation duration per episode in seconds (default: 1000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    os.makedirs("models/saved_models", exist_ok=True)

    all_records: List[Dict[str, Any]] = []

    if args.agent in ("q_learning", "all"):
        ql_history = train_q_learning(
            episodes=args.episodes,
            sim_max_time=args.sim_time,
            seed=args.seed,
            output_model_path="models/saved_models/q_learning_trained.npz",
        )
        all_records.extend(ql_history)

    if args.agent in ("dqn", "all"):
        dqn_history = train_dqn(
            episodes=min(args.episodes, 40),
            sim_max_time=args.sim_time,
            seed=args.seed,
            replay_start_size=500,
            batch_size=64,
            output_model_path="models/saved_models/dqn_trained.pt",
        )
        all_records.extend(dqn_history)

    logger.info(f"Training completed successfully for agent={args.agent}.")


if __name__ == "__main__":
    main()
