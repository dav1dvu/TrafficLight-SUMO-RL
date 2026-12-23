"""FRAP-Based Dueling Double-DQN Controller for Mixed Traffic (Pure 32D, 3x3 & 5x3).

Upgrades the internal QNetwork from a position-locked flat MLP to the symmetric
phase-competition architecture FRAP (Zheng et al., CIKM 2019 — "Learning Phase
Competition for Traffic Signal Control"):
  - Takes the exact unified 32D movement-level observation vector:
      * obs[0:12]:  halting PCU/lane in 150m detector zone (/ 40.0)
      * obs[12:24]: effective PCU/lane in 85m ATS zone (/ 30.0)
      * obs[24:28]: one-hot active green phase (4)
      * obs[28:31]: fleet mix ratios [moto, car, bus]
      * obs[31]:    normalized green elapsed time (t / 120.0)
  - Shared movement embedding across all 8 controlled movements (parameter-efficient,
    rotation-equivariant, includes non-persistent static lane-scale feature so 3x3
    weights transfer 100% cleanly into asymmetric 5x3!).
  - Pairwise phase-competition layer over all 4x3 = 12 ordered phase pairs with
    symmetric relation embedding (same-axis / opposite vs cross-axis / perpendicular).
  - Dueling Double-DQN output: V(s) + (A(s, p) - mean(A(s, .))).
  - Unified Semi-MDP update consuming env's `step_discounted_reward` + `switch_penalty`.
  - Pure 32D anti-starvation guard (zero TraCI `info` lane dict peeking).
"""

from __future__ import annotations

import math
import os
import random
from typing import Any

import numpy as np
import torch
from torch import nn, optim

from controllers.base_controller import BaseTrafficController


class FRAPQNetwork(nn.Module):
    """Symmetric FRAP Phase-Competition Dueling Q-Network consuming 32D observations."""

    def __init__(
        self,
        obs_dim: int = 32,
        action_dim: int = 4,
        signal_mode: str = "symmetric",
        topology: str = "5x3",
        embed_dim: int = 32,
        comp_dim: int = 16,
    ) -> None:
        """Initialize FRAP shared-weight phase competition layers."""
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.signal_mode = BaseTrafficController.normalize_signal_mode(signal_mode)
        self.topology = BaseTrafficController.normalize_topology(topology)

        phase_mov_tuples = BaseTrafficController.PHASE_MOVEMENT_INDICES_32D[self.signal_mode]
        # 8 controlled movement indices ordered by phase: [p0_m0, p0_m1, p1_m0, p1_m1, ...]
        mov_indices = [idx for pair in phase_mov_tuples for idx in pair]
        topo_mov_counts = BaseTrafficController.TOPOLOGY_CONFIGS[self.topology]["movement_lane_counts"]
        lane_scales = [
            math.log1p(float(topo_mov_counts[idx])) / math.log1p(3.0)
            for idx in mov_indices
        ]

        # Non-persistent buffers: allow exact state_dict transfer across 3x3 <-> 5x3!
        self.register_buffer(
            "mov_indices",
            torch.tensor(mov_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "lane_scales",
            torch.tensor(lane_scales, dtype=torch.float32),
            persistent=False,
        )

        # Pairwise phase competition mask (4 x 3 competitor indices & binary relation type)
        # Relation 0: shares axis/opposite (symmetric: NS_S<->NS_L, EW_S<->EW_L; split: N<->S, E<->W)
        # Relation 1: orthogonal/conflicting axis
        comp_idx = []
        comp_rel = []
        for p in range(self.action_dim):
            for q in range(self.action_dim):
                if p == q:
                    continue
                comp_idx.append(q)
                if self.signal_mode == "symmetric":
                    same_group = (p // 2) == (q // 2)
                else:
                    same_group = (p % 2) == (q % 2)
                comp_rel.append(0 if same_group else 1)

        self.register_buffer(
            "pair_self_idx",
            torch.tensor([p for p in range(self.action_dim) for _ in range(self.action_dim - 1)], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "pair_other_idx",
            torch.tensor(comp_idx, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "pair_rel_idx",
            torch.tensor(comp_rel, dtype=torch.long),
            persistent=False,
        )

        # Shared movement encoder: [halting_pcu, eff_pcu_85m, is_green, green_elapsed, lane_scale, p_moto, p_car, p_bus]
        self.mov_encoder = nn.Sequential(
            nn.Linear(8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
        )
        self.rel_embedding = nn.Embedding(2, 8)
        self.pair_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2 + 8, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, comp_dim),
            nn.ReLU(),
        )
        self.advantage_head = nn.Linear(comp_dim, 1)
        self.value_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def set_topology(self, topology: str) -> None:
        """Update non-persistent lane_scales buffer when transferring weights across topologies."""
        self.topology = BaseTrafficController.normalize_topology(topology)
        phase_mov_tuples = BaseTrafficController.PHASE_MOVEMENT_INDICES_32D[self.signal_mode]
        mov_indices = [idx for pair in phase_mov_tuples for idx in pair]
        topo_mov_counts = BaseTrafficController.TOPOLOGY_CONFIGS[self.topology]["movement_lane_counts"]
        lane_scales = torch.tensor(
            [math.log1p(float(topo_mov_counts[idx])) / math.log1p(3.0) for idx in mov_indices],
            dtype=torch.float32,
            device=self.lane_scales.device,
        )
        self.lane_scales.copy_(lane_scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, 32) -> (B, 4) Dueling FRAP Q-values."""
        batch_size = x.size(0)
        halting = x[:, self.mov_indices]          # (B, 8)
        eff_85m = x[:, 12 + self.mov_indices]     # (B, 8)
        phase_oh = x[:, 24:28]                    # (B, 4)
        is_green = phase_oh.repeat_interleave(2, dim=1)  # (B, 8)
        elapsed = x[:, 31:32].expand(batch_size, 8) * is_green  # (B, 8)
        lane_scale = self.lane_scales.unsqueeze(0).expand(batch_size, 8)  # (B, 8)
        fleet = x[:, 28:31].unsqueeze(1).expand(batch_size, 8, 3)  # (B, 8, 3)

        mov_feat = torch.cat(
            [
                halting.unsqueeze(-1),
                eff_85m.unsqueeze(-1),
                is_green.unsqueeze(-1),
                elapsed.unsqueeze(-1),
                lane_scale.unsqueeze(-1),
                fleet,
            ],
            dim=-1,
        )  # (B, 8, 8)

        mov_emb = self.mov_encoder(mov_feat)  # (B, 8, embed_dim)
        # Aggregate 2 movements per phase (symmetric sum preserves capacity scaling)
        phase_emb = mov_emb.view(batch_size, self.action_dim, 2, -1).sum(dim=2)  # (B, 4, embed_dim)

        # Pairwise phase competition over 4 x 3 = 12 ordered pairs
        h_self = phase_emb[:, self.pair_self_idx, :]   # (B, 12, embed_dim)
        h_other = phase_emb[:, self.pair_other_idx, :]  # (B, 12, embed_dim)
        rel_emb = self.rel_embedding(self.pair_rel_idx).unsqueeze(0).expand(batch_size, -1, -1)  # (B, 12, 8)
        pair_in = torch.cat([h_self, h_other, rel_emb], dim=-1)  # (B, 12, 2*embed_dim + 8)
        pair_out = self.pair_mlp(pair_in)  # (B, 12, comp_dim)

        phase_comp = pair_out.view(batch_size, self.action_dim, self.action_dim - 1, -1).sum(dim=2)  # (B, 4, comp_dim)
        advantage = self.advantage_head(phase_comp).squeeze(-1)  # (B, 4)
        value = self.value_head(phase_emb.mean(dim=1))           # (B, 1)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


# Backward-compatible class alias
QNetwork = FRAPQNetwork


class ReplayBuffer:
    """Vectorized Cyclic Experience Replay Buffer with preallocated NumPy arrays."""

    def __init__(self, capacity: int = 20000, obs_dim: int = 32, seed: int | None = None) -> None:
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
    """Pure-32D FRAP Dueling Double-DQN Controller for Traffic Signal Control."""

    def __init__(
        self,
        action_dim: int = 4,
        obs_dim: int = 32,
        lr: float = 3e-4,
        gamma: float = 0.96,
        buffer_capacity: int = 20000,
        batch_size: int = 64,
        replay_start_size: int | None = None,
        target_update_freq: int | None = 500,
        grad_clip_norm: float = 1.0,
        tau: float = 0.005,
        use_soft_update: bool = True,
        reward_scale: float = 0.01,
        switch_penalty: float = 120.0,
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
        """Initialize FRAP Dueling Double-DQN Controller."""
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
        self.switch_penalty = float(switch_penalty)
        self.dt_stay = float(dt_stay)
        self.dt_switch = float(dt_switch)
        self.max_red_time = float(max_red_time)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.training = bool(training)

        self.policy_net = FRAPQNetwork(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            signal_mode=self.signal_mode,
            topology=self.topology,
        ).to(self.device)
        self.target_net = FRAPQNetwork(
            obs_dim=self.obs_dim,
            action_dim=self.action_dim,
            signal_mode=self.signal_mode,
            topology=self.topology,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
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
        """Update per-phase red-time starvation counters from timing scalars only."""
        if info is not None and info.get("step_time") is not None:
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
        self, obs: np.ndarray, info: dict[str, Any] | None = None
    ) -> list[float]:
        """Extract per-phase demand strictly from 32D obs (zero info dict leakage)."""
        del info
        curr_ph = self._infer_prev_phase(obs, None)
        return self.extract_phase_demands_32d(
            obs=obs,
            signal_mode=self.signal_mode,
            topology=self.topology,
            curr_phase=curr_ph,
            per_lane=False,
        )

    def _infer_prev_phase(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Infer pre-step active green phase strictly from 32D obs[24:28]."""
        del info
        return self.infer_active_phase_from_obs(obs, self.action_dim, fallback=0)

    def act(self, obs: np.ndarray, info: dict[str, Any] | None = None) -> int:
        """Select action strictly from 32D obs via max_red_time guard and FRAP epsilon-greedy policy."""
        current_phase = self._infer_prev_phase(obs)
        self._update_starvation_timers(current_phase, info)
        phase_demands = self._get_phase_demands(obs)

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
        # FRAPQNetwork uses LayerNorm (no Dropout/BatchNorm), so inference_mode matches eval semantics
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
        prev_phase = self._infer_prev_phase(obs)
        is_switch = int(action) != prev_phase
        step_info = next_info if (next_info is not None and "step_dt_s" in next_info) else info
        if step_info is not None and "step_dt_s" in step_info:
            dt = float(step_info["step_dt_s"])
        else:
            dt = self.dt_switch if is_switch else self.dt_stay
        gamma_eff = float(self.gamma ** (max(dt, 1.0) / self.dt_stay))

        if step_info is not None and "step_discounted_reward" in step_info:
            effective_reward = float(step_info["step_discounted_reward"])
        else:
            effective_reward = float(reward)
        if is_switch:
            effective_reward -= self.switch_penalty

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
        """Save FRAP network weights, signal_mode, and hyperparameters to checkpoint file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        checkpoint = {
            "arch": "FRAPQNetwork",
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
            "switch_penalty": self.switch_penalty,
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
        """Load FRAP weights and training state from checkpoint (supports 3x3 -> 5x3 transfer)."""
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

        # Rebuild network buffers if signal_mode/topology changed
        self.policy_net = FRAPQNetwork(
            obs_dim=ckpt_obs_dim,
            action_dim=ckpt_action_dim,
            signal_mode=self.signal_mode,
            topology=self.topology,
        ).to(self.device)
        self.target_net = FRAPQNetwork(
            obs_dim=ckpt_obs_dim,
            action_dim=ckpt_action_dim,
            signal_mode=self.signal_mode,
            topology=self.topology,
        ).to(self.device)
        self.policy_net.load_state_dict(checkpoint["policy_net_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_net_state_dict"])

        self.lr = float(finetune_lr if finetune_lr is not None else checkpoint.get("lr", self.lr))
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        if not reset_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if finetune_lr is not None:
                for pg in self.optimizer.param_groups:
                    pg["lr"] = self.lr

        self.epsilon = float(reset_epsilon if reset_epsilon is not None else checkpoint.get("epsilon", self.epsilon))
        self.total_steps = 0 if reset_optimizer else int(checkpoint.get("total_steps", self.total_steps))
        self.gamma = float(checkpoint.get("gamma", self.gamma))
        self.reward_scale = float(checkpoint.get("reward_scale", self.reward_scale))
        self.switch_penalty = float(checkpoint.get("switch_penalty", self.switch_penalty))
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
        epsilon: float | None = 0.25,
    ) -> None:
        """Load pretrained 32D FRAP weights for zero-shot transfer or fine-tuning on target topology."""
        self.load(
            filepath,
            reset_optimizer=reset_optimizer,
            finetune_lr=finetune_lr,
            reset_epsilon=epsilon,
            preserve_topology=True,
        )
        self.training = bool(training)
