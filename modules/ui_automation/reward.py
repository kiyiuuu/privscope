"""Curiosity-driven reward model adapted from WebRLED.

Combines episodic novelty (count-based within an episode) with global novelty
(autoencoder reconstruction error over the full exploration history).

Adapted from WebRLED paper Section 3.5:
  reward = r_episodic * clip(alpha_global, min_val, max_scale)
  r_episodic = 1 / sqrt(n_similar_in_buffer)
  alpha_global = ||AE(state) - state||^2
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple
from config.settings import settings
from utils import logger


class EpisodicNovelty:
    """Count-based episodic novelty using feature vector similarity."""

    def __init__(self, similarity_threshold: float = 0.85):
        self.buffer: List[torch.Tensor] = []
        self.threshold = similarity_threshold

    def reset(self):
        self.buffer = []

    def count_similar(self, state: torch.Tensor) -> int:
        """Count states in buffer similar to the given state."""
        if not self.buffer:
            return 0
        count = 0
        for saved in self.buffer:
            sim = torch.cosine_similarity(state.flatten(), saved.flatten(), dim=0)
            if sim > self.threshold:
                count += 1
        return count

    def compute_reward(self, state: torch.Tensor) -> float:
        """r_episodic = 1 / sqrt(n_similar + 1)"""
        n_similar = self.count_similar(state)
        self.buffer.append(state.detach().clone())
        reward = 1.0 / np.sqrt(n_similar + 1)
        return reward


class GlobalNovelty(nn.Module):
    """Autoencoder-based global novelty. Higher reconstruction error = more novel."""

    def __init__(self, input_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 32),
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return torch.mean((recon - x) ** 2, dim=1)


class CuriosityReward:
    """
    Full curiosity-driven reward model (WebRLED Section 3.5).

    r = r_episodic * clip(alpha_global, 0, max_scale)
    Plus privacy-specific bonuses from report Table 3.3/3.4.
    """

    def __init__(self, state_dim: int = 256, max_scale: float = 5.0):
        self.episodic = EpisodicNovelty()
        self.global_ae = GlobalNovelty(input_dim=state_dim)
        self.max_scale = max_scale
        self.device = torch.device(settings.device)
        self.global_ae.to(self.device)
        self.training_data: List[torch.Tensor] = []

    def reset_episode(self):
        self.episodic.reset()

    def compute_reward(self, state: torch.Tensor, privacy_bonus: float = 0.0) -> float:
        """Compute total curiosity-driven reward.

        Args:
            state: 256-dim state embedding (flattened or 1D)
            privacy_bonus: additional bonus from privacy-specific events

        Returns:
            Total reward value
        """
        state_flat = state.flatten()
        if state_flat.shape[0] != 256:
            state_flat = state_flat[:256] if len(state_flat) > 256 else \
                torch.cat([state_flat, torch.zeros(256 - len(state_flat))])

        r_ep = self.episodic.compute_reward(state_flat)

        with torch.no_grad():
            s = state_flat.unsqueeze(0).to(self.device)
            recon_err = self.global_ae.reconstruction_error(s).item()
            alpha_g = min(recon_err, self.max_scale)

        reward = r_ep * max(alpha_g, 0.1) + privacy_bonus
        self.training_data.append(state_flat.clone())
        return reward

    def update_global_ae(self, lr: float = None):
        if lr is None:
            lr = settings.lr_autoencoder
        if len(self.training_data) < 4:
            return

        self.global_ae.train()
        optimizer = torch.optim.Adam(self.global_ae.parameters(), lr=lr)
        loss_fn = nn.MSELoss()

        data = torch.stack(self.training_data).to(self.device)
        batch_size = min(32, len(data))

        total_loss = 0.0
        for _ in range(10):  # Training iterations
            perm = torch.randperm(len(data))
            for i in range(0, len(data), batch_size):
                idx = perm[i:i + batch_size]
                batch = data[idx]
                recon = self.global_ae(batch)
                loss = loss_fn(recon, batch)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

        self.global_ae.eval()
        self.training_data = self.training_data[-500:]  # Keep recent
        logger.debug(f"Updated AE, avg loss: {total_loss / max(1, len(data)):.4f}")
