"""DFS + RL hybrid exploration strategy for mini-program UI testing.

Combines depth-first search for systematic page traversal with reinforcement
learning for intelligent action prioritization.

Key design (from competition report Section 3.4):
  - DFS backbone with RL-guided action priority
  - GridPPO selects which cell to tap
  - ADB executes actions
  - Privacy-sensitive controls get exploration priority
  - Page transition tracking
"""

import json
import time
import os
from pathlib import Path
from typing import List, Dict, Set, Optional, Tuple
from collections import defaultdict
import torch
import numpy as np
from config.settings import settings
from utils import logger, timeit


class UIExplorer:
    """
    Hybrid DFS-RL explorer for mini-program UI automation.

    Maintains a DFS stack of (page_hash, explored_cells, snapshot_path).
    GridPPO provides action priorities; DFS ensures systematic coverage.
    """

    def __init__(self, adb_controller, dino_detector, ocr_labeler, grid_env, grid_ppo):
        self.adb = adb_controller
        self.detector = dino_detector
        self.labeler = ocr_labeler
        self.env = grid_env
        self.ppo = grid_ppo

        # Exploration state
        self.interaction_log: List[Dict] = []
        self.page_snapshots: Dict[int, str] = {}
        self.visited_pages: Set[int] = set()

        # DFS stack items: (page_hash, screenshot_path, explored_actions)
        self.dfs_stack: List[Tuple[int, str, Set[int]]] = []

        # Page transition graph: page_a -> {action -> page_b}
        self.transition_graph: Dict[int, Dict[int, int]] = defaultdict(dict)

        self.current_page: Optional[str] = None
        self.total_actions: int = 0

    @timeit
    def explore(self, max_actions: int = None, episodes: int = None) -> List[Dict]:
        """
        Run UI exploration on the mini-program.

        Args:
            max_actions: maximum total actions (overrides settings)
            episodes: number of RL episodes (overrides settings)

        Returns:
            interaction_log: list of interaction records
        """
        max_actions = max_actions or settings.max_steps_per_episode
        episodes = episodes or settings.max_episodes
        logger.info(f"Starting exploration: {episodes} episodes, {max_actions} max actions/ep")

        for episode in range(episodes):
            logger.info(f"=== Episode {episode + 1}/{episodes} ===")
            self.env.reset()
            self.env.curiosity.reset_episode()
            state = self.env._get_grid_values()
            current_page = self.env.current_screenshot
            explored_cells: Set[int] = set()

            for step in range(max_actions):
                valid_actions = self.env.get_valid_actions()
                if not valid_actions:
                    logger.info("No valid actions remaining, ending episode")
                    break

                action, log_prob, state_value = self.ppo.select_action(
                    self.env.current_state.numpy().flatten(),
                    state,
                    valid_actions,
                )

                next_state, reward, done, info = self._execute_action(action)

                # Store transition for training
                self.ppo.store_transition(
                    self.env.current_state.numpy().flatten(),
                    action, log_prob, reward,
                    next_state, done,
                    state, next_state,
                )
                self.ppo.dqn_buffer.append((
                    self.env.current_state.numpy().flatten(),
                    next_state.flatten(),
                ))

                explored_cells.add(action)
                state = next_state
                self.total_actions += 1

                logger.debug(
                    f"  Step {step}: action={action}, reward={reward:.1f}, "
                    f"page_changed={info['page_changed']}, "
                    f"pages={info.get('unique_pages', 0)}"
                )

                if done:
                    break

            # End of episode: update models
            ppo_info = self.ppo.update()
            self.env.curiosity.update_global_ae()
            logger.info(
                f"Episode {episode + 1} done: unique_pages={self.env.unique_pages}, "
                f"actions={step + 1}, a_loss={ppo_info.get('actor_loss', 0):.3f}"
            )

        # Save model
        model_path = os.path.join(settings.models_dir, "grid_ppo.pt")
        self.ppo.save(model_path)

        logger.info(f"Exploration complete: {self.total_actions} total actions, "
                      f"{len(self.visited_pages)} unique pages")
        return self.interaction_log

    def _execute_action(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """Execute a single UI action and record the interaction."""
        row, col = action // self.env.grid_size, action % self.env.grid_size
        current_page_hash = self.env._state_hash()

        next_state, reward, done, info = self.env.step(action)

        # Record interaction
        record = {
            "timestamp": time.time(),
            "action_idx": action,
            "grid_cell": (row, col),
            "tap_coord": info["tap_coord"],
            "reward": float(reward),
            "page_changed": info["page_changed"],
            "source_page_hash": current_page_hash,
            "target_page_hash": self.env._state_hash() if info["page_changed"] else current_page_hash,
            "detections": [
                {
                    "class_name": d["class_name"],
                    "center": d["center"],
                    "ocr_text": d.get("ocr_text", ""),
                    "is_sensitive": d.get("is_sensitive", False),
                }
                for d in info.get("detections", [])
            ],
        }
        self.interaction_log.append(record)

        # Track page transitions
        if info["page_changed"]:
            new_hash = self.env._state_hash()
            self.transition_graph[current_page_hash][action] = new_hash
            self.visited_pages.add(new_hash)
            if new_hash not in self.page_snapshots:
                self.page_snapshots[new_hash] = info["screenshot"]

        return next_state, reward, done, info

    def save_interaction_log(self, app_name: str):
        """Save the interaction log as JSON."""
        path = os.path.join(settings.outputs_dir, f"{app_name}_interaction_log.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "app_name": app_name,
                "total_actions": self.total_actions,
                "unique_pages": len(self.visited_pages),
                "records": self.interaction_log,
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"Interaction log saved to {path}")
        return path

    def back(self):
        """Navigate back to the previous page via ADB back button."""
        self.adb.press_back()
        self.adb.wait(1000)
