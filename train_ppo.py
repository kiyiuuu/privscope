#!/usr/bin/env python3
"""
Train GridPPO agent for mini-program UI exploration.

Uses a simulated grid environment for offline training without a real device.
Once trained, the model can be loaded for real-device exploration.

VRAM: ~500MB for RL networks (lightweight MLPs).
"""

import os
import sys
import argparse
import numpy as np
from collections import deque
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config.settings import settings
from modules.ui_automation import GridPPO, CuriosityReward
from utils import logger


class SimulatedGridEnv:
    """
    Simulated grid environment for offline GridPPO training.

    Simulates a mini-program with:
    - 20x20 grid cells
    - Some cells contain "controls" with varying risk levels
    - Clicking controls may reveal new pages (new grid configurations)
    - Privacy-sensitive controls give higher rewards
    """

    def __init__(self, grid_size: int = 20, state_dim: int = 256):
        self.grid_size = grid_size
        self.state_dim = state_dim
        self.num_actions = grid_size * grid_size

        # Simulated pages (each page has a different control layout)
        self.pages = self._generate_pages()
        self.current_page_idx = 0
        self.visited = set()
        self.step_count = 0
        self.max_steps = 100

    def _generate_pages(self, num_pages: int = 20) -> list:
        """Generate simulated UI pages with random control placements."""
        pages = []
        for _ in range(num_pages):
            # Random state embedding
            state = np.random.randn(self.state_dim).astype(np.float32)
            state /= np.linalg.norm(state)

            # Random control placements (5-20 controls per page)
            num_controls = np.random.randint(5, 21)
            grid_values = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
            controls = {}

            for _ in range(num_controls):
                r, c = np.random.randint(0, self.grid_size, 2)
                is_sensitive = np.random.random() < 0.3
                val = np.random.uniform(5, 15)
                if is_sensitive:
                    val += np.random.uniform(30, 70)
                grid_values[r, c] = max(grid_values[r, c], val)
                controls[(r, c)] = {
                    "value": val,
                    "is_sensitive": is_sensitive,
                    "leads_to_page": np.random.randint(0, num_pages) if np.random.random() < 0.4 else None,
                }

            pages.append({
                "state": state,
                "grid_values": grid_values,
                "controls": controls,
            })
        return pages

    def reset(self):
        self.current_page_idx = 0
        self.visited = {0}
        self.step_count = 0
        return self._current_state(), self._current_grid_values()

    def step(self, action: int):
        self.step_count += 1
        row, col = action // self.grid_size, action % self.grid_size
        page = self.pages[self.current_page_idx]

        # Compute reward
        reward = 0.0
        control = page["controls"].get((row, col))

        if control:
            reward += control["value"] * 0.1
            if control["is_sensitive"]:
                reward += 50.0  # High-risk control bonus
            if control["leads_to_page"] is not None:
                new_page = control["leads_to_page"]
                if new_page not in self.visited:
                    reward += 15.0  # New page discovery
                    self.visited.add(new_page)
                self.current_page_idx = new_page
        else:
            reward -= 2.0  # Empty cell penalty
            if (row, col) in page["controls"]:
                reward -= 5.0  # Repeat penalty

        done = self.step_count >= self.max_steps or len(self.visited) >= len(self.pages)
        return self._current_state(), self._current_grid_values(), reward, done

    def _current_state(self):
        return self.pages[self.current_page_idx]["state"]

    def _current_grid_values(self):
        return self.pages[self.current_page_idx]["grid_values"]

    def get_valid_actions(self):
        """Return list of valid (unvisited or has-control) actions."""
        page = self.pages[self.current_page_idx]
        valid = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                idx = r * self.grid_size + c
                if (r, c) in page["controls"] or np.random.random() < 0.3:
                    valid.append(idx)
        return valid if valid else list(range(self.num_actions))


def train(args):
    device = torch.device(settings.device)
    logger.info(f"Using device: {device}")

    env = SimulatedGridEnv(grid_size=settings.grid_size, state_dim=256)
    ppo = GridPPO(state_dim=256, grid_size=settings.grid_size,
                   lr=args.lr, gamma=settings.gamma, epsilon=settings.epsilon)
    curiosity = CuriosityReward(state_dim=256)

    all_rewards = []
    best_avg_reward = -float("inf")

    for episode in tqdm(range(args.episodes), desc="Training GridPPO"):
        state, grid_values = env.reset()
        curiosity.reset_episode()
        episode_reward = 0.0

        for step in range(settings.max_steps_per_episode):
            valid_actions = env.get_valid_actions()
            action, log_prob, state_value = ppo.select_action(state, grid_values, valid_actions)

            next_state, next_grid_values, reward, done = env.step(action)
            curiosity_reward = curiosity.compute_reward(torch.FloatTensor(next_state))
            total_reward = reward + curiosity_reward * 0.1

            ppo.store_transition(state, action, log_prob, total_reward,
                                  next_state, done, grid_values, next_grid_values)
            ppo.dqn_buffer.append((state, next_grid_values.flatten()))

            episode_reward += total_reward
            state, grid_values = next_state, next_grid_values

            if done:
                break

        # Update after each episode
        ppo_info = ppo.update()
        curiosity.update_global_ae()

        all_rewards.append(episode_reward)

        if (episode + 1) % 50 == 0:
            avg_reward = np.mean(all_rewards[-50:])
            logger.info(f"Episode {episode + 1}: avg_reward={avg_reward:.1f}, "
                          f"actor_loss={ppo_info.get('actor_loss', 0):.4f}, "
                          f"dqn_loss={ppo_info.get('dqn_loss', 0):.4f}")

            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                ppo.save(os.path.join(args.output_dir, "grid_ppo_best.pt"))

    # Final save
    ppo.save(os.path.join(args.output_dir, "grid_ppo.pt"))
    logger.info(f"Training complete. Best avg reward: {best_avg_reward:.1f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train GridPPO agent")
    parser.add_argument("--output-dir", type=str, default="models", help="Model output directory")
    parser.add_argument("--episodes", type=int, default=500, help="Training episodes")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train(args)
