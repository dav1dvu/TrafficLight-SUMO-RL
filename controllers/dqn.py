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
    """Multi-Layer Perceptron for Deep Q-Learning."""

    def __init__(self, obs_dim: int = 36, action_dim: int = 4) -> None:
        """Initialize Q-Network layers.

        Architecture:
          Linear(obs_dim, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, action_dim)
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing Q-values for all discrete actions."""
        return self.net(x)


class ReplayBuffer:
    """Cyclic Experience Replay Buffer."""

    def __init__(self, capacity: int = 20000) -> None:
        """Initialize replay buffer with fixed capacity."""
        self.capacity = capacity
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store a transition in the buffer."""
        self.buffer.append((
            np.array(obs, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_obs, dtype=np.float32, copy=True),
            bool(done),
        ))

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of transitions uniformly at random."""
        batch = random.sample(self.buffer, batch_size)
        obs_b, act_b, rew_b, next_obs_b, done_b = zip(*batch)

        obs_t = torch.as_tensor(np.array(obs_b), dtype=torch.float32, device=device)
        act_t = torch.as_tensor(np.array(act_b), dtype=torch.int64, device=device)
        rew_t = torch.as_tensor(np.array(rew_b), dtype=torch.float32, device=device)
        next_obs_t = torch.as_tensor(np.array(next_obs_b), dtype=torch.float32, device=device)
        done_t = torch.as_tensor(np.array(done_b), dtype=torch.float32, device=device)

        return obs_t, act_t, rew_t, next_obs_t, done_t

    def __len__(self) -> int:
        return len(self.buffer)


class DQNController(BaseTrafficController):
    """Deep Q-Network Controller for Traffic Signal Control."""

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 36,
        lr: float = 1e-3,
        gamma: float = 0.99,
        buffer_capacity: int = 20000,
        batch_size: int = 64,
        replay_start_size: int | None = None,
        target_update_freq: int | None = 500,
        grad_clip_norm: float = 1.0,
        tau: float = 0.005,
        use_soft_update: bool = False,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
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
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # Replay Buffer
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

        # Step counter
        self.total_steps: int = 0

    def reset(self) -> None:
        """Reset transient episode variables."""
        # Networks and buffer are preserved across episodes

    def update_target_network(self) -> None:
        """Synchronize target network weights with policy network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action via epsilon-greedy strategy.

        Args:
            obs: Observation vector of shape (obs_dim,).
            info: Optional environment telemetry dictionary.

        Returns:
            int: Selected action index in [0, action_dim - 1].
        """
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

    def update(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        info: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Store transition in replay buffer and perform single SGD update step."""
        # 1. Push transition to replay buffer
        self.buffer.push(obs, action, reward, next_obs, done)

        # 2. Check if enough experiences are accumulated for sampling
        if len(self.buffer) < self.replay_start_size:
            return None

        # 3. Sample mini-batch
        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size, self.device
        )

        # 4. Compute predicted Q(s, a)
        self.policy_net.train()
        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # 5. Compute target Q-values using Target Network
        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1)[0]
            q_target = rewards + (1.0 - dones) * self.gamma * next_q_max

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
        self.action_dim = ckpt_action_dim
        self.obs_dim = ckpt_obs_dim
        self.policy_net.eval()
        self.target_net.eval()
