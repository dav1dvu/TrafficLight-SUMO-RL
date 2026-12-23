"""Standard MLP Deep Q-Network (DQN) Controller (Mnih et al. 2015 / AndreaVidali / RESCO IDQN).

Architecture:
  - Input: unified 32D movement-level observation vector (invariant across 3x3 and 5x3).
  - Network: Linear(32, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 4).
  - ReplayBuffer: uniform circular buffer (capacity=50,000, batch_size=64).
  - Target Network: hard synchronization every `target_update_freq = 500` gradient steps.
  - Loss: Smooth L1 (Huber) with standard Bellman target:
      y_t = r_t + gamma_eff * (1 - d_t) * max_{a'} Q(s_{t+1}, a'; theta^-).
  - Mandatory operational constraint: min_green = 15.0s; no max_red_time override, no switch_penalty.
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
    """Standard MLP Q-Network: obs_dim -> 128 -> 64 -> action_dim."""

    def __init__(self, obs_dim: int = 32, action_dim: int = 4) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.net = nn.Sequential(
            nn.Linear(self.obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Uniform Circular Experience Replay Buffer backed by preallocated NumPy arrays."""

    def __init__(self, capacity: int = 50000, obs_dim: int = 32, seed: int | None = None) -> None:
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
        gamma_eff: float = 0.96,
    ) -> None:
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
    """Standard MLP DQN Controller (32 -> 128 -> 64 -> 4) with hard target network sync."""

    MIN_GREEN_TIME: float = 15.0

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        lr: float = 5e-4,
        gamma: float = 0.96,
        buffer_capacity: int = 50000,
        batch_size: int = 64,
        replay_start_size: int | None = None,
        target_update_freq: int = 500,
        grad_clip_norm: float = 1.0,
        reward_scale: float = 0.1,
        dt_stay: float = 5.0,
        dt_switch: float = 18.0,
        min_green: float = 15.0,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9997,
        training: bool = True,
        device: str | None = None,
        seed: int | None = None,
        signal_mode: str = "split",
        topology: str = "5x3",
    ) -> None:
        """Initialize standard MLP DQN Controller."""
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
        self.replay_start_size = (
            int(replay_start_size) if replay_start_size is not None else self.batch_size
        )
        self.target_update_freq = max(1, int(target_update_freq))
        self.grad_clip_norm = float(grad_clip_norm)
        self.reward_scale = float(reward_scale)
        self.dt_stay = float(dt_stay)
        self.dt_switch = float(dt_switch)
        self.min_green = max(float(min_green), self.MIN_GREEN_TIME)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.training = bool(training)

        self.policy_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim=self.obs_dim, action_dim=self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.loss_fn = nn.SmoothL1Loss(beta=1.0)
        self.buffer = ReplayBuffer(capacity=buffer_capacity, obs_dim=self.obs_dim, seed=seed)

        self.total_steps: int = 0
        self.last_phase: int | None = None
        self.time_in_phase: float = 0.0
        self.last_step_time: float = 0.0

    def reset(self) -> None:
        """Reset transient episode variables."""
        self.last_phase = None
        self.time_in_phase = 0.0
        self.last_step_time = 0.0

    def update_target_network(self) -> None:
        """Hard-sync target network weights with policy network."""
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def _infer_prev_phase(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        del info
        return self.infer_active_phase_from_obs(obs, self.action_dim, fallback=0)

    def _update_phase_timer(
        self,
        curr_phase: int,
        obs: np.ndarray,
        info: dict[str, Any] | None,
    ) -> float:
        """Update and return effective elapsed green time in current phase."""
        if self.last_phase is not None and curr_phase != self.last_phase:
            self.time_in_phase = self.infer_time_in_phase_from_obs(obs)

        if info is not None and info.get("step_time") is not None:
            now = float(info["step_time"])
            dt = max(0.0, now - self.last_step_time)
            self.last_step_time = now
            yellow_s = max(0.0, float(info.get("step_yellow_time_s", 0.0) or 0.0))
            self.time_in_phase += max(0.0, dt - yellow_s)
        elif info is not None:
            self.time_in_phase = max(self.time_in_phase, self.infer_time_in_phase_from_obs(obs))
        else:
            self.time_in_phase = self.infer_time_in_phase_from_obs(obs)

        if len(obs) >= 32:
            return max(self.time_in_phase, self.infer_time_in_phase_from_obs(obs))
        return self.time_in_phase

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select green phase a in {0, 1, 2, 3} with min_green=15s enforcement."""
        current_phase = self._infer_prev_phase(obs)
        elapsed_green = self._update_phase_timer(current_phase, obs, info)

        if elapsed_green < self.min_green:
            action = current_phase
        elif self.training and random.random() < self.epsilon:
            action = random.randint(0, self.action_dim - 1)
        else:
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            self.policy_net.eval()
            with torch.inference_mode():
                q_values = self.policy_net(obs_tensor)
                action = int(torch.argmax(q_values, dim=1).item())

        if action != current_phase:
            self.time_in_phase = 0.0
        self.last_phase = current_phase
        return action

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
        """Store transition in replay buffer and perform one standard DQN SGD step."""
        prev_phase = self._infer_prev_phase(obs)
        is_switch = int(action) != prev_phase
        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            dt = self.dt_switch if is_switch else self.dt_stay
        gamma_eff = float(self.gamma ** (max(dt, 1.0) / 5.0))

        if step_info is not None and "step_discounted_reward" in step_info:
            effective_reward = float(step_info["step_discounted_reward"])
        else:
            effective_reward = float(reward)

        scaled_reward = float(effective_reward * self.reward_scale)
        self.buffer.push(obs, action, scaled_reward, next_obs, done, gamma_eff)

        return self.optimize_step()

    def optimize_step(self) -> dict[str, Any] | None:
        """Perform one standard DQN SGD step using uniform replay buffer and target_net."""
        if len(self.buffer) < self.replay_start_size:
            return None

        states, actions, rewards, next_states, dones, gammas = self.buffer.sample(
            self.batch_size, self.device
        )

        self.policy_net.train()
        q_current = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_max = self.target_net(next_states).max(dim=1)[0]
            q_target = rewards + gammas * (1.0 - dones) * next_q_max

        loss = self.loss_fn(q_current, q_target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=self.grad_clip_norm)
        self.optimizer.step()

        self.total_steps += 1
        if self.total_steps % self.target_update_freq == 0:
            self.update_target_network()

        if self.training and self.epsilon > self.epsilon_min:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return {
            "loss": float(loss.item()),
            "epsilon": float(self.epsilon),
            "step": self.total_steps,
        }

    def save(self, filepath: str) -> None:
        """Save MLP DQN weights, signal_mode, and hyperparameters to checkpoint file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            "arch": "MLP_32_128_64_4",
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
            "min_green": self.min_green,
            "target_update_freq": self.target_update_freq,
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
        """Load MLP DQN weights from checkpoint (supports 3x3 -> 5x3 transfer)."""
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

        self.policy_net = QNetwork(obs_dim=ckpt_obs_dim, action_dim=ckpt_action_dim).to(self.device)
        self.target_net = QNetwork(obs_dim=ckpt_obs_dim, action_dim=ckpt_action_dim).to(self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])

        self.lr = float(finetune_lr if finetune_lr is not None else checkpoint.get("lr", self.lr))
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        if not reset_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if finetune_lr is not None:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr

        self.epsilon = float(
            reset_epsilon if reset_epsilon is not None else checkpoint.get("epsilon", self.epsilon)
        )
        self.total_steps = 0 if reset_optimizer else int(checkpoint.get("total_steps", self.total_steps))
        self.gamma = float(checkpoint.get("gamma", self.gamma))
        self.reward_scale = float(checkpoint.get("reward_scale", self.reward_scale))
        self.dt_stay = float(checkpoint.get("dt_stay", self.dt_stay))
        self.dt_switch = float(checkpoint.get("dt_switch", self.dt_switch))
        self.min_green = max(float(checkpoint.get("min_green", self.min_green)), self.MIN_GREEN_TIME)
        self.target_update_freq = max(
            1, int(checkpoint.get("target_update_freq", self.target_update_freq))
        )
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
        finetune_lr: float | None = 1e-4,
        epsilon: float | None = 0.25,
    ) -> None:
        """Load pretrained 32D MLP DQN weights for zero-shot transfer or fine-tuning."""
        self.load(
            filepath,
            reset_optimizer=reset_optimizer,
            finetune_lr=finetune_lr,
            reset_epsilon=epsilon,
            preserve_topology=True,
        )
        self.training = bool(training)
