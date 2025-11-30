from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQNNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    replay_size: int = 100_000
    min_replay_size: int = 1_000
    target_update_interval: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 50_000
    device: str = "cpu"


class ReplayBuffer:
    def __init__(self, obs_dim: int, capacity: int):
        self.capacity = capacity
        self._ptr = 0
        self._size = 0

        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.bool_)

    def add(self, obs, action, reward, next_obs, done):
        idx = self._ptr
        self.obs[idx] = obs
        self.next_obs[idx] = next_obs
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = done

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int):
        idxs = np.random.randint(0, self._size, size=batch_size)
        return (
            self.obs[idxs],
            self.actions[idxs],
            self.rewards[idxs],
            self.next_obs[idxs],
            self.dones[idxs],
        )


class DQNAgent:
    def __init__(self, obs_dim: int, n_actions: int, config: DQNConfig | None = None):
        self.config = config or DQNConfig()
        self.device = torch.device(self.config.device)

        self.q_net = DQNNetwork(obs_dim, n_actions).to(self.device)
        self.target_net = DQNNetwork(obs_dim, n_actions).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.config.lr)

        self.replay = ReplayBuffer(obs_dim, self.config.replay_size)
        self.n_actions = n_actions
        self.total_steps = 0

    def act(self, obs: np.ndarray, eval_mode: bool = False) -> int:
        epsilon = self._epsilon() if not eval_mode else 0.0
        if np.random.rand() < epsilon:
            return np.random.randint(self.n_actions)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(obs_t)
        return int(torch.argmax(q_values, dim=-1).item())

    def _epsilon(self) -> float:
        frac = min(1.0, self.total_steps / self.config.epsilon_decay_steps)
        return self.config.epsilon_start + frac * (self.config.epsilon_end - self.config.epsilon_start)

    def update(self, batch_size: int | None = None) -> float | None:
        batch_size = batch_size or self.config.batch_size
        if self.replay._size < self.config.min_replay_size:
            return None

        (
            obs,
            actions,
            rewards,
            next_obs,
            dones,
        ) = self.replay.sample(batch_size)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.bool, device=self.device)

        q_values = self.q_net(obs_t)
        q_action = q_values.gather(1, actions_t.unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            next_q_values = self.target_net(next_obs_t)
            next_q_max = next_q_values.max(dim=-1).values
            target = rewards_t + self.config.gamma * next_q_max * (~dones_t)

        loss = torch.nn.functional.mse_loss(q_action, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.total_steps % self.config.target_update_interval == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return float(loss.item())
