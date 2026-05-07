"""GridPPO: Proximal Policy Optimization with grid-based action space.

Adapted from the report's Algorithm 2 (GridPPO) and WebRLED's DQN-based grid value learning.
Uses PPO for more stable training on the grid action space.

Key insight from WebRLED:
  - Grid value learning: DQN predicts value per grid cell (not per action)
  - Upsampling: action value = sum of surrounding cell values within radius
  - This prevents action misalignment across similar pages
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict
from collections import deque
import random
from config.settings import settings
from utils import logger


class GridActor(nn.Module):
    """Policy network: state -> grid action probabilities."""

    def __init__(self, state_dim: int = 256, grid_size: int = 20, hidden_dim: int = 512):
        super().__init__()
        self.grid_size = grid_size
        self.num_actions = grid_size * grid_size

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return action logits (B, num_actions)."""
        return self.net(state)

    def get_action(self, state: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Sample action with optional masking of invalid actions."""
        logits = self.forward(state)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action.item(), log_prob


class GridCritic(nn.Module):
    """Value network: state -> scalar value."""

    def __init__(self, state_dim: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state).squeeze(-1)


class GridValueDQN(nn.Module):
    """
    DQN that predicts grid cell values (WebRLED Section 3.4).

    Unlike standard DQN predicting action values directly, this network
    predicts the value of each grid cell. Action values are then derived
    via upsampling (summing surrounding cell values).
    """

    def __init__(self, state_dim: int = 256, grid_size: int = 20, hidden_dim: int = 512):
        super().__init__()
        self.grid_size = grid_size
        self.num_cells = grid_size * grid_size

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.num_cells),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Return grid cell values (B, grid_size*grid_size)."""
        return self.net(state)


class GridPPO:
    """
    PPO agent with grid-based action space for mini-program UI exploration.

    Incorporates WebRLED's grid value upsampling technique:
      1. DQN predicts per-cell values
      2. Action value = sum(surrounding cell values within radius)
      3. Select action via epsilon-greedy on derived action values
    """

    def __init__(self, state_dim: int = 256, grid_size: int = None,
                 lr: float = None, gamma: float = None, epsilon: float = None):
        self.grid_size = grid_size or settings.grid_size
        self.num_actions = self.grid_size * self.grid_size
        self.gamma = gamma or settings.gamma
        self.epsilon = epsilon or settings.epsilon
        lr = lr or settings.lr_ppo

        self.device = torch.device(settings.device)

        # Networks
        self.actor = GridActor(state_dim, self.grid_size).to(self.device)
        self.critic = GridCritic(state_dim).to(self.device)
        self.grid_dqn = GridValueDQN(state_dim, self.grid_size).to(self.device)

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.dqn_optimizer = torch.optim.Adam(self.grid_dqn.parameters(), lr=lr)

        # Experience buffer
        self.buffer: deque = deque(maxlen=settings.replay_buffer_size)
        self.dqn_buffer: deque = deque(maxlen=2000)

        # PPO hyperparameters
        self.clip_epsilon = 0.2
        self.ppo_epochs = 5
        self.batch_size = 64

        self.train_step = 0

    def select_action(self, state: np.ndarray, grid_values: np.ndarray,
                      valid_actions: List[int]) -> Tuple[int, float, float]:
        """
        Select action using epsilon-greedy with grid value upsampling.

        Args:
            state: (256,) state embedding
            grid_values: (grid_size, grid_size) per-cell heuristic values
            valid_actions: list of valid action indices

        Returns:
            (action_idx, log_prob, state_value)
        """
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Get DQN grid cell predictions
            cell_values = self.grid_dqn(state_t).squeeze(0)  # (N*N,)
            cell_values_2d = cell_values.reshape(self.grid_size, self.grid_size)

            # Upsampling: compute action value from surrounding cells (WebRLED 3.4)
            action_values = torch.zeros(self.num_actions, device=self.device)
            radius = 1  # 1-cell radius (matches WebRLED's 1.5x cell side)
            for r in range(self.grid_size):
                for c in range(self.grid_size):
                    total = 0.0
                    count = 0
                    for dr in range(-radius, radius + 1):
                        for dc in range(-radius, radius + 1):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < self.grid_size and 0 <= nc < self.grid_size:
                                total += cell_values_2d[nr, nc].item()
                                count += 1
                    action_idx = r * self.grid_size + c
                    action_values[action_idx] = total / max(count, 1)

            # Combine with heuristic grid values
            gv_flat = torch.FloatTensor(grid_values.flatten()).to(self.device)
            combined = action_values * 0.6 + gv_flat * 0.4

            # Mask invalid actions
            mask = torch.full((self.num_actions,), float("-inf"), device=self.device)
            for a in valid_actions:
                mask[a] = 0.0
            combined = combined + mask

        # Epsilon-greedy selection
        if random.random() < self.epsilon:
            action = random.choice(valid_actions)
        else:
            # Softmax over combined values for smoother selection
            probs = F.softmax(combined, dim=0)
            action = torch.multinomial(probs, 1).item()

        # Get log_prob and state value for PPO
        logits = self.actor(state_t)
        logits_masked = logits + mask.unsqueeze(0)
        probs_all = F.softmax(logits_masked, dim=-1)
        dist = torch.distributions.Categorical(probs_all)
        log_prob = dist.log_prob(torch.tensor(action, device=self.device))
        state_value = self.critic(state_t)

        return action, log_prob.item(), state_value.item()

    def store_transition(self, state: np.ndarray, action: int, log_prob: float,
                         reward: float, next_state: np.ndarray, done: bool,
                         grid_values: np.ndarray, next_grid_values: np.ndarray):
        self.buffer.append((
            state.copy(), action, log_prob, reward,
            next_state.copy(), done,
            grid_values.copy(), next_grid_values.copy(),
        ))

    def update(self):
        """PPO update + DQN update."""
        if len(self.buffer) < self.batch_size:
            return {}

        # --- PPO Update ---
        batch = random.sample(list(self.buffer), min(self.batch_size, len(self.buffer)))
        states, actions, old_log_probs, rewards, next_states, dones, _, _ = zip(*batch)

        states_t = torch.FloatTensor(np.array(states)).to(self.device)
        actions_t = torch.LongTensor(actions).to(self.device)
        old_log_probs_t = torch.FloatTensor(old_log_probs).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Compute advantages
        with torch.no_grad():
            values = self.critic(states_t)
            next_values = self.critic(next_states_t)
            targets = rewards_t + self.gamma * next_values * (1 - dones_t)
            advantages = targets - values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        actor_losses, critic_losses = [], []
        for _ in range(self.ppo_epochs):
            logits = self.actor(states_t)
            probs = F.softmax(logits, dim=-1)
            dist = torch.distributions.Categorical(probs)
            new_log_probs = dist.log_prob(actions_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(new_log_probs - old_log_probs_t)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -torch.min(surr1, surr2).mean() - 0.01 * entropy
            critic_loss = F.mse_loss(self.critic(states_t), targets)

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.critic_optimizer.step()

            actor_losses.append(actor_loss.item())
            critic_losses.append(critic_loss.item())

        # --- DQN Update (grid value learning) ---
        dqn_loss = 0.0
        if len(self.dqn_buffer) >= 16:
            dqn_batch = random.sample(list(self.dqn_buffer), min(32, len(self.dqn_buffer)))
            dqn_states, dqn_grid_values = zip(*dqn_batch)
            dqn_states_t = torch.FloatTensor(np.array(dqn_states)).to(self.device)
            dqn_gv_t = torch.FloatTensor(np.array(dqn_grid_values)).to(self.device)

            pred = self.grid_dqn(dqn_states_t)
            dqn_loss = F.mse_loss(pred, dqn_gv_t)
            self.dqn_optimizer.zero_grad()
            dqn_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.grid_dqn.parameters(), 1.0)
            self.dqn_optimizer.step()
            dqn_loss = dqn_loss.item()

        # Store DQN training data
        if len(batch) > 0:
            last_state = states_t[-1:]
            last_gv = torch.FloatTensor(batch[-1][-1]).flatten().unsqueeze(0).to(self.device)
            self.dqn_buffer.append((last_state.squeeze(0).cpu().numpy(), last_gv.squeeze(0).cpu().numpy()))

        self.train_step += 1
        return {
            "actor_loss": np.mean(actor_losses) if actor_losses else 0,
            "critic_loss": np.mean(critic_losses) if critic_losses else 0,
            "dqn_loss": dqn_loss,
        }

    def save(self, path: str):
        torch.save({
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "grid_dqn": self.grid_dqn.state_dict(),
        }, path)
        logger.info(f"GridPPO model saved to {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.grid_dqn.load_state_dict(ckpt["grid_dqn"])
        logger.info(f"GridPPO model loaded from {path}")
