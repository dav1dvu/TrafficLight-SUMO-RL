"""Deep Q-Network (DQN) Traffic Signal Controller for Mixed Traffic.

Implements Deep Q-Learning using PyTorch 2.x for traffic signal control:
  - Observation space: 36-dimensional continuous vector.
  - Multi-Layer Perceptron (MLP) architecture:
      Linear(36, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 4)
  - Experience Replay Buffer (capacity: 20,000 transitions).
  - Target Network for stabilization (periodic hard update C=500 or soft update tau=0.005).
  - Smooth L1 Loss (Huber Loss) & Adam Optimizer (lr=1e-3).
  - Epsilon-greedy exploration decaying from 1.0 down to 0.05.

Reference: AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control.
"""

from __future__ import annotations

import os
import random
from collections import deque
from typing import Any

import numpy as np
import torch
from torch import nn, optim

from controllers.base_controller import BaseTrafficController


class QNetwork(nn.Module):
    """Dueling Multi-Layer Perceptron for Deep Q-Learning."""

    def __init__(self, obs_dim: int = 36, action_dim: int = 4) -> None:
        """Initialize Dueling Q-Network layers: V(s) + A(s, a) - mean(A(s, .))."""
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.value_stream = nn.Linear(64, 1)
        self.advantage_stream = nn.Linear(64, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing Dueling Q-values for all discrete actions."""
        features = self.feature(x)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class ReplayBuffer:
    """Cyclic Experience Replay Buffer with Semi-MDP discount factors."""

    def __init__(self, capacity: int = 20000) -> None:
        """Initialize replay buffer with fixed capacity."""
        self.capacity = capacity
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool, float]] = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gamma_eff: float = 0.95,
    ) -> None:
        """Store a transition in the buffer."""
        self.buffer.append((
            np.array(obs, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_obs, dtype=np.float32, copy=True),
            bool(done),
            float(gamma_eff),
        ))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of transitions uniformly at random."""
        batch = random.sample(self.buffer, batch_size)
        obs_b, act_b, rew_b, next_obs_b, done_b, gamma_b = zip(*batch)

        obs_t = torch.as_tensor(np.array(obs_b), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.array(act_b), dtype=torch.int64, device=device)
        rew_t = torch.as_tensor(np.array(rew_b), dtype=torch.float32, device=device)
        next_obs_t = torch.as_tensor(np.array(next_obs_b), dtype=torch.float32, device=device)
        done_t = torch.as_tensor(np.array(done_b), dtype=torch.float32, device=device)
        gamma_t = torch.as_tensor(np.array(gamma_b), dtype=torch.float32, device=device)

        return obs_t, act_t, rew_t, next_obs_t, done_t, gamma_t

    def __len__(self) -> int:
        return len(self.buffer)


class DQNController(BaseTrafficController):
    """Deep Q-Network Controller for Traffic Signal Control."""

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 36,
        lr: float = 3e-4,
        gamma: float = 0.95,
        buffer_capacity: int = 20000,
        batch_size: int = 64,
        replay_start_size: int | None = None,
        target_update_freq: int | None = 500,
        grad_clip_norm: float = 1.0,
        tau: float = 0.005,
        use_soft_update: bool = True,
        reward_scale: float = 0.01,
        dt_stay: float = 5.0,
        dt_switch: float = 18.0,
        max_red_time: float = 120.0,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9997,
        training: bool = True,
        device: str | None = None,
        seed: int | None = None,
    ) -> None:
        """Initialize DQN Controller.

        Args:
            action_dim: Number of discrete green phases (4).
            obs_dim: Dimension of continuous observation vector (36).
            lr: Learning rate for Adam optimizer.
            gamma: Discount factor for Bellman target.
            buffer_capacity: Maximum capacity of replay buffer (20,000).
            batch_size: Mini-batch size for SGD updates (64).
            target_update_freq: Steps C between target network hard updates (500).
            tau: Target network soft-update interpolation parameter.
            use_soft_update: Whether to use Polyak averaging soft update instead of hard update.
            epsilon: Initial exploration rate.
            epsilon_min: Minimum exploration floor.
            epsilon_decay: Exploration decay multiplier.
            training: Whether agent is in training mode.
            device: Computing device ('cpu', 'cuda', or None for auto-detect).
            seed: Random seed for reproducibility.
        """
        super().__init__(action_dim=action_dim, obs_dim=obs_dim)

        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.lr = float(lr)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.replay_start_size = int(replay_start_size) if replay_start_size is not None else self.batch_size
        self.target_update_freq = int(target_update_freq) if target_update_freq is not None else None
        self.grad_clip_norm = float(grad_clip_norm)
        self.tau = float(tau)
        self.use_soft_update = bool(use_soft_update)
        self.reward_scale = float(reward_scale)
        self.dt_stay = float(dt_stay)
        self.dt_switch = float(dt_switch)
        self.max_red_time = float(max_red_time)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.training = bool(training)

        # Neural Networks
        self.policy_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        # Optimizer & Loss Function
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss(beta=1.0)  # Huber loss

        # Replay Buffer
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

        # Step counter & anti-starvation timers
        self.total_steps: int = 0
        self.time_since_served: list[float] = [0.0] * self.action_dim
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
        # Networks and buffer are preserved across episodes
        self.time_since_served = [0.0] * self.action_dim
        self.last_step_time = 0.0

    def update_target_network(self) -> None:
        """Synchronize target network weights with policy network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def _update_starvation_timers(
        self, current_phase: int, info: dict[str, Any] | None
    ) -> None:
        """Update per-phase red-time starvation counters."""
        if info is not None and "step_time" in info:
            now = float(info["step_time"])
            dt = max(0.0, now - self.last_step_time)
            self.last_step_time = now
        else:
            dt = self.dt_stay
            self.last_step_time += dt

        for p in range(self.action_dim):
            if p == current_phase:
                self.time_since_served[p] = 0.0
            else:
                self.time_since_served[p] += dt

    def _get_phase_demands(
        self, obs: np.ndarray, info: dict[str, Any] | None
    ) -> list[float]:
        """Extract per-phase demand for anti-starvation guard (excluding RTOR N2J0_0/S2J0_0)."""
        pcu_dict = None
        if info is not None:
            if info.get("lane_effective_pcu"):
                pcu_dict = info["lane_effective_pcu"]
            elif info.get("lane_queues_pcu"):
                pcu_dict = info["lane_queues_pcu"]
        if pcu_dict is not None:
            q0 = float(
                pcu_dict.get("N2J0_1", 0.0) + pcu_dict.get("N2J0_2", 0.0) + pcu_dict.get("N2J0_3", 0.0)
                + pcu_dict.get("S2J0_1", 0.0) + pcu_dict.get("S2J0_2", 0.0) + pcu_dict.get("S2J0_3", 0.0)
            )
            q1 = float(pcu_dict.get("N2J0_4", 0.0) + pcu_dict.get("S2J0_4", 0.0))
            q2 = float(pcu_dict.get("E2J0_0", 0.0) + pcu_dict.get("E2J0_1", 0.0))
            q3 = float(pcu_dict.get("W2J0_0", 0.0) + pcu_dict.get("W2J0_1", 0.0))
            return [q0, q1, q2, q3]
        if len(obs) >= 14:
            q0 = float(obs[1] + obs[2] + obs[3] + obs[6] + obs[7] + obs[8])
            q1 = float(obs[4] + obs[9])
            q2 = float(obs[10] + obs[11])
            q3 = float(obs[12] + obs[13])
            return [q0, q1, q2, q3]
        return [0.0] * self.action_dim

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action via max_red_time anti-starvation guard and epsilon-greedy policy."""
        current_phase = self._infer_prev_phase(obs, info)
        self._update_starvation_timers(current_phase, info)
        phase_demands = self._get_phase_demands(obs, info)

        starved_phase = -1
        worst_red = self.max_red_time
        for p in range(self.action_dim):
            if p != current_phase and phase_demands[p] > 0.0 and self.time_since_served[p] >= worst_red:
                worst_red = self.time_since_served[p]
                starved_phase = p

        if starved_phase >= 0:
            return starved_phase

        if self.training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if not self.training:
            if self.policy_net.training:
                self.policy_net.eval()
            with torch.inference_mode():
                q_values = self.policy_net(obs_tensor)
                return int(torch.argmax(q_values, dim=1).item())

        self.policy_net.eval()
        with torch.no_grad():
            q_values = self.policy_net(obs_tensor)
            action = int(torch.argmax(q_values, dim=1).item())
        self.policy_net.train()

        return action

    def _infer_prev_phase(self, obs: np.ndarray, info: dict[str, Any] | None) -> int:
        """Infer pre-step active green phase from obs[28:32] or info."""
        if len(obs) >= 32 and float(np.sum(obs[28:32])) > 0.5:
            return int(np.argmax(obs[28:32])) % self.action_dim
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        return 0

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any] | None = None,
        next_info: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Store transition in replay buffer and perform single Double-DQN Semi-MDP SGD step."""
        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            prev_phase = self._infer_prev_phase(obs, info)
            dt = self.dt_stay if int(action) == prev_phase else self.dt_switch
        gamma_eff = float(self.gamma ** (dt / self.dt_stay))

        if step_info is not None and "step_discounted_reward" in step_info:
            effective_reward = float(step_info["step_discounted_reward"])
        else:
            effective_reward = float(reward)

        scaled_reward = float(effective_reward * self.reward_scale)

        # 1. Push scaled Semi-MDP transition to replay buffer (no hard clipping)
        self.buffer.push(obs, action, scaled_reward, next_obs, done, gamma_eff)

        return self.optimize_step()

    def optimize_step(self) -> dict[str, Any] | None:
        """Perform one Double-DQN Semi-MDP SGD step from the replay buffer."""
        # 2. Check if enough experiences are accumulated for sampling
        if len(self.buffer) < self.replay_start_size:
            return None

        # 3. Sample mini-batch
        states, actions, rewards, next_states, dones, gammas = self.buffer.sample(
            self.batch_size, self.device
        )

        # 4. Compute predicted Q(s, a)
        self.policy_net.train()
        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 5. Compute Double-DQN Semi-MDP target Q-values
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_max = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            q_target = rewards + (1.0 - dones) * gammas * next_q_max

        # 6. Compute Huber Loss and backpropagate
        loss = self.loss_fn(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to stabilize training
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()

        self.total_steps += 1

        # 7. Update target network
        if self.use_soft_update:
            with torch.no_grad():
                for param, target_param in zip(self.policy_net.parameters(), self.target_net.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        elif self.target_update_freq is not None and self.target_update_freq > 0 and self.total_steps % self.target_update_freq == 0:
            self.update_target_network()

        # 8. Epsilon decay
        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "loss": float(loss.item()),
            "epsilon": float(self.epsilon),
            "step": self.total_steps,
        }

    def save(self, filepath: str) -> None:
        """Save network state and hyperparameters to checkpoint file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
            "lr": self.lr,
            "gamma": self.gamma,
            "reward_scale": self.reward_scale,
            "dt_stay": self.dt_stay,
            "dt_switch": self.dt_switch,
            "max_red_time": self.max_red_time,
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
        }
        torch.save(checkpoint, filepath)

    def load(self, filepath: str) -> None:
        """Load network weights and training state from checkpoint file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        ckpt_obs_dim = int(checkpoint.get("obs_dim", self.obs_dim))
        ckpt_action_dim = int(checkpoint.get("action_dim", self.action_dim))
        if ckpt_obs_dim != self.obs_dim or ckpt_action_dim != self.action_dim:
            raise ValueError(
                f"Checkpoint dimensions (obs_dim={ckpt_obs_dim}, action_dim={ckpt_action_dim}) "
                f"do not match controller (obs_dim={self.obs_dim}, action_dim={self.action_dim})."
            )
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.total_steps = int(checkpoint.get("total_steps", self.total_steps))
        self.lr = float(checkpoint.get("lr", self.lr))
        self.gamma = float(checkpoint.get("gamma", self.gamma))
        self.reward_scale = float(checkpoint.get("reward_scale", self.reward_scale))
        self.dt_stay = float(checkpoint.get("dt_stay", self.dt_stay))
        self.dt_switch = float(checkpoint.get("dt_switch", self.dt_switch))
        self.max_red_time = float(checkpoint.get("max_red_time", self.max_red_time))
        self.action_dim = ckpt_action_dim
        self.obs_dim = ckpt_obs_dim
        self.policy_net.eval()
        self.target_net.eval()
