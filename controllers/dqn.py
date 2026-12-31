"""Deep Q-Network (DQN) Traffic Signal Controller for Mixed Traffic (3x3 & 5x3, 36D).

Implements Dueling Double-DQN Semi-MDP using PyTorch 2.x for traffic signal control:
  - Unified observation space: 36-dimensional movement-level + boundary-pending continuous vector.
  - Dueling Multi-Layer Perceptron (MLP) architecture:
      Linear(36, 128) -> LayerNorm(128) -> ReLU -> Linear(128, 64) -> ReLU
      -> Value(64, 1) + Advantage(64, 4) - mean(Advantage)
  - Direct weight transfer (3x3 -> 5x3) for Zero-Shot and Fine-Tuning.
  - Vectorized Experience Replay Buffer with preallocated NumPy arrays.
  - Target Network for stabilization (soft update tau=0.005 or periodic hard update).
  - Smooth L1 Loss (Huber Loss) & Adam Optimizer.
  - Supports dual signal modes ('split' and 'symmetric').

Reference: AndreaVidali/Deep-QLearning-Agent-for-Traffic-Signal-Control.
"""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch
from torch import nn, optim

from controllers.base_controller import BaseTrafficController


class QNetwork(nn.Module):
    """Dueling Residual Multi-Layer Perceptron for Deep Q-Learning (36D -> 4 actions)."""

    def __init__(self, obs_dim: int = 36, action_dim: int = 4) -> None:
        """Initialize Dueling Residual Q-Network: V(s) + A(s, a) - mean(A(s, .))."""
        super().__init__()
        self.input_layer = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.res_block = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.act_fn = nn.SiLU()
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, action_dim),
        )
        self.apply(self._init_weights)
        nn.init.orthogonal_(self.value_stream[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.advantage_stream[-1].weight, gain=0.01)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Apply orthogonal initialization for stable deep RL value estimation."""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=float(np.sqrt(2.0)))
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass computing Dueling Q-values for all discrete actions."""
        h = self.input_layer(x)
        h = self.act_fn(h + self.res_block(h))
        value = self.value_stream(h)
        advantage = self.advantage_stream(h)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


class ReplayBuffer:
    """Vectorized Cyclic Experience Replay Buffer with preallocated NumPy arrays."""

    def __init__(self, capacity: int = 20000, obs_dim: int = 36, seed: int | None = None) -> None:
        """Initialize preallocated replay buffer arrays."""
        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)
        self.obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, self.obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.gammas = np.zeros((self.capacity,), dtype=np.float32)
        self._ptr: int = 0
        self._size: int = 0
        self._rng = np.random.default_rng(seed)

    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
        gamma_eff: float = 0.95,
    ) -> None:
        """Store a single transition into preallocated NumPy ring buffers."""
        idx = self._ptr
        self.obs[idx] = np.asarray(obs, dtype=np.float32)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_obs[idx] = np.asarray(next_obs, dtype=np.float32)
        self.dones[idx] = 1.0 if done else 0.0
        self.gammas[idx] = float(gamma_eff)
        self._ptr = (idx + 1) % self.capacity
        if self._size < self.capacity:
            self._size += 1

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a batch of transitions uniformly at random using vectorized NumPy indexing."""
        indices = self._rng.integers(0, self._size, size=batch_size)
        obs_t = torch.as_tensor(self.obs[indices], dtype=torch.float32, device=device)
        act_t = torch.as_tensor(self.actions[indices], dtype=torch.int64, device=device)
        rew_t = torch.as_tensor(self.rewards[indices], dtype=torch.float32, device=device)
        next_obs_t = torch.as_tensor(self.next_obs[indices], dtype=torch.float32, device=device)
        done_t = torch.as_tensor(self.dones[indices], dtype=torch.float32, device=device)
        gamma_t = torch.as_tensor(self.gammas[indices], dtype=torch.float32, device=device)
        return obs_t, act_t, rew_t, next_obs_t, done_t, gamma_t

    def __len__(self) -> int:
        return self._size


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
        signal_mode: str = "split",
        topology: str = "5x3",
    ) -> None:
        """Initialize DQN Controller."""
        super().__init__(action_dim=action_dim, obs_dim=obs_dim, topology=topology)
        self.signal_mode: str = self.normalize_signal_mode(signal_mode)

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

        self.policy_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.lr, weight_decay=1e-4, eps=1e-5)
        self.loss_fn = nn.SmoothL1Loss(beta=1.0)

        self.buffer = ReplayBuffer(capacity=buffer_capacity, obs_dim=self.obs_dim, seed=seed)

        self.total_steps: int = 0
        self.time_since_served: list[float] = [0.0] * self.action_dim
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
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
        """Extract per-phase demand for anti-starvation guard (excluding RTOR _0 lanes)."""
        return self.extract_phase_demands(
            obs, info, self.signal_mode, use_pcu=True, topology=self.topology
        )

    def _infer_prev_phase(self, obs: np.ndarray, info: dict[str, Any] | None) -> int:
        """Infer pre-step active green phase from 36D/32D obs[24:28] (or legacy 40D obs[32:36]) or info."""
        if len(obs) in (32, 36) and float(np.sum(obs[24:28])) > 0.5:
            return int(np.argmax(obs[24:28])) % self.action_dim
        if len(obs) >= 40 and float(np.sum(obs[32:36])) > 0.5:
            return int(np.argmax(obs[32:36])) % self.action_dim
        if len(obs) >= 28 and float(np.sum(obs[24:28])) > 0.5:
            return int(np.argmax(obs[24:28])) % self.action_dim
        if info is not None and "current_action" in info:
            return int(info["current_action"]) % self.action_dim
        return 0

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
        if not self.training and self.policy_net.training:
            self.policy_net.eval()
        # QNetwork uses LayerNorm (no Dropout/BatchNorm), so inference_mode matches eval semantics
        # without toggling submodule modes on every training decision step.
        with torch.inference_mode():
            q_values = self.policy_net(obs_tensor)
            return int(torch.argmax(q_values, dim=1).item())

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
        self.buffer.push(obs, action, scaled_reward, next_obs, done, gamma_eff)

        return self.optimize_step()

    def optimize_step(self) -> dict[str, Any] | None:
        """Perform one Double-DQN Semi-MDP SGD step from the replay buffer."""
        if len(self.buffer) < self.replay_start_size:
            return None

        states, actions, rewards, next_states, dones, gammas = self.buffer.sample(
            self.batch_size, self.device
        )

        self.policy_net.train()
        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q_max = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            q_target = rewards + (1.0 - dones) * gammas * next_q_max

        loss = self.loss_fn(q_current, q_target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()

        self.total_steps += 1

        if self.use_soft_update:
            with torch.no_grad():
                for param, target_param in zip(self.policy_net.parameters(), self.target_net.parameters()):
                    target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
        elif self.target_update_freq is not None and self.target_update_freq > 0 and self.total_steps % self.target_update_freq == 0:
            self.update_target_network()

        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "loss": float(loss.item()),
            "epsilon": float(self.epsilon),
            "step": self.total_steps,
        }

    def save(self, filepath: str) -> None:
        """Save network state, signal_mode, and hyperparameters to checkpoint file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            "policy_net_state_dict": self.policy_net.state_dict(),
            "target_net_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "topology": self.topology,
            "signal_mode": self.signal_mode,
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

    def load(
        self,
        filepath: str,
        *,
        reset_optimizer: bool = False,
        finetune_lr: float | None = None,
        reset_epsilon: float | None = None,
        preserve_topology: bool = True,
    ) -> None:
        """Load network weights and training state from checkpoint file (supports 3x3 -> 5x3 transfer)."""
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
        if not preserve_topology and "topology" in checkpoint:
            self.topology = self.normalize_topology(str(checkpoint["topology"]))
        if "signal_mode" in checkpoint:
            self.signal_mode = self.normalize_signal_mode(str(checkpoint["signal_mode"]))
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])

        self.lr = float(finetune_lr if finetune_lr is not None else checkpoint.get("lr", self.lr))
        if reset_optimizer:
            self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=self.lr, weight_decay=1e-4, eps=1e-5)
        else:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if finetune_lr is not None:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr

        self.epsilon = float(reset_epsilon if reset_epsilon is not None else checkpoint.get("epsilon", self.epsilon))
        self.total_steps = 0 if reset_optimizer else int(checkpoint.get("total_steps", self.total_steps))
        self.gamma = float(checkpoint.get("gamma", self.gamma))
        self.reward_scale = float(checkpoint.get("reward_scale", self.reward_scale))
        self.dt_stay = float(checkpoint.get("dt_stay", self.dt_stay))
        self.dt_switch = float(checkpoint.get("dt_switch", self.dt_switch))
        self.max_red_time = float(checkpoint.get("max_red_time", self.max_red_time))
        self.action_dim = ckpt_action_dim
        self.obs_dim = ckpt_obs_dim
        self.policy_net.eval()
        self.target_net.eval()

    def load_pretrained(
        self,
        filepath: str,
        *,
        training: bool = True,
        reset_optimizer: bool = True,
        finetune_lr: float | None = 5e-5,
        epsilon: float | None = 0.35,
    ) -> None:
        """Load pretrained 32D weights for zero-shot transfer or fine-tuning on target topology."""
        self.load(
            filepath,
            reset_optimizer=reset_optimizer,
            finetune_lr=finetune_lr,
            reset_epsilon=epsilon,
            preserve_topology=True,
        )
        self.training = bool(training)
