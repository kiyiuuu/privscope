"""Grid-based RL environment for mini-program UI exploration.

Adapts the WebRLED grid paradigm (20x20 over web pages) to mini-program screenshots.
Each grid cell corresponds to a tappable screen region.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple, Optional, Set
from collections import deque
from transformers import Dinov2Model
from config.settings import settings
from utils import logger, grid_to_coord, coord_to_grid, bbox_to_grids


class StateEncoder(nn.Module):
    """Encode a screenshot into a compact state representation using DINOv2."""

    def __init__(self, output_dim: int = 256):
        super().__init__()
        self.backbone = Dinov2Model.from_pretrained(settings.dino_model_name)
        for param in self.backbone.parameters():
            param.requires_grad = False
        hidden = self.backbone.config.hidden_size
        self.projector = nn.Sequential(
            nn.Linear(hidden, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """pixel_values: (B, 3, 518, 518) -> (B, output_dim)"""
        out = self.backbone(pixel_values=pixel_values)
        cls_token = out.last_hidden_state[:, 0, :]
        return self.projector(cls_token)


class GridEnvironment:
    """
    Grid-based exploration environment for mini-program UI testing.

    State: screenshot embedding (256-dim)
    Action: grid cell index [0, N*N) representing a tap at that cell center
    Reward: curiosity-driven (episodic + global novelty) + privacy bonuses
    """

    def __init__(self, adb_controller, dino_detector, ocr_labeler,
                 grid_size: int = None, screen_w: int = 1080, screen_h: int = 1920):
        self.adb = adb_controller
        self.detector = dino_detector
        self.labeler = ocr_labeler
        self.grid_size = grid_size or settings.grid_size
        self.screen_w = screen_w
        self.screen_h = screen_h

        # State encoding
        self.device = torch.device(settings.device)
        self.state_encoder = StateEncoder().to(self.device)
        self.state_encoder.eval()

        # Current state
        self.current_state: Optional[torch.Tensor] = None
        self.current_screenshot: Optional[str] = None
        self.current_detections: List[Dict] = []
        self.current_grid_values: Optional[np.ndarray] = None  # (grid_size, grid_size)

        # Exploration state
        self.visited_states: Set[int] = set()
        self.visited_cells: Set[Tuple[int, int]] = set()
        self.action_history: deque = deque(maxlen=50)

        # Grid-to-control mapping
        self.grid_controls: Dict[Tuple[int, int], List[Dict]] = {}

        # Statistics
        self.total_steps: int = 0
        self.unique_pages: int = 0

    def reset(self) -> np.ndarray:
        """Reset environment to initial page state."""
        self.current_screenshot = self.adb.screenshot()
        self.current_state = self._encode_state(self.current_screenshot)
        self._update_detections()
        self._build_grid_control_map()
        self.visited_states.clear()
        self.visited_cells.clear()
        self.action_history.clear()
        state_hash = self._state_hash()
        self.visited_states.add(state_hash)
        return self._get_grid_values()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action (tap grid cell) and return (next_state, reward, done, info).

        Args:
            action: grid cell index [0, grid_size*grid_size)

        Returns:
            (next_grid_values, reward, done, info_dict)
        """
        row, col = action // self.grid_size, action % self.grid_size
        x, y = grid_to_coord(row, col, self.grid_size, self.screen_w, self.screen_h)

        # Execute tap via ADB
        self.adb.tap(x, y)
        self.adb.wait(1500)  # Wait for page transition

        # Capture new state
        new_screenshot = self.adb.screenshot()
        new_state = self._encode_state(new_screenshot)
        new_hash = self._state_hash(new_state)

        # Check if page changed
        page_changed = new_hash not in self.visited_states
        if page_changed:
            self.visited_states.add(new_hash)
            self.unique_pages += 1
            self.current_screenshot = new_screenshot
            self.current_state = new_state
            self._update_detections()
            self._build_grid_control_map()

        self.visited_cells.add((row, col))
        self.action_history.append((action, page_changed))
        self.total_steps += 1

        # Compute reward
        reward = self._compute_reward(action, row, col, page_changed, new_screenshot)

        # Check termination
        done = (self.total_steps >= settings.max_steps_per_episode or
                len(self.visited_cells) >= self.grid_size * self.grid_size * 0.9)

        info = {
            "page_changed": page_changed,
            "grid_cell": (row, col),
            "tap_coord": (x, y),
            "screenshot": new_screenshot,
            "detections": self.current_detections,
            "unique_pages": self.unique_pages,
        }

        self.current_grid_values = self._get_grid_values()
        return self.current_grid_values, reward, done, info

    def _encode_state(self, screenshot_path: str) -> torch.Tensor:
        """Encode screenshot to 256-dim state vector."""
        image = Image.open(screenshot_path).convert("RGB")
        from torchvision import transforms
        transform = transforms.Compose([
            transforms.Resize((settings.dino_image_size, settings.dino_image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        tensor = transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.state_encoder(tensor).cpu()

    def _state_hash(self, state: torch.Tensor = None) -> int:
        """Compute a hash of the state for quick comparison."""
        if state is None:
            state = self.current_state
        return int(state.sum().item() * 1000) % (2**31)

    def _update_detections(self):
        """Run DINOv2 + OCR detection on current screenshot."""
        if self.current_screenshot:
            self.current_detections = self.detector.detect(self.current_screenshot)
            self.current_detections = self.labeler.label_all(
                self.current_screenshot, self.current_detections
            )

    def _build_grid_control_map(self):
        """Map grid cells to the UI controls they contain."""
        self.grid_controls = {}
        for det in self.current_detections:
            cells = bbox_to_grids(det["bbox"], self.grid_size, self.screen_w, self.screen_h)
            for cell in cells:
                if cell not in self.grid_controls:
                    self.grid_controls[cell] = []
                self.grid_controls[cell].append(det)

    def _compute_reward(self, action: int, row: int, col: int,
                        page_changed: bool, new_screenshot: str) -> float:
        """Compute reward following WebRLED's curiosity-driven model.

        Reward = episodic_novelty * clip(global_novelty, 0, max_scale)
        Plus privacy-specific bonuses from the competition report's reward rules.
        """
        reward = 0.0

        # 1. Page change reward (episodic novelty)
        if page_changed:
            reward += 15.0  # Per Table 3.3: first identification

        # 2. Cell novelty
        if (row, col) not in self.visited_cells:
            reward += 5.0

        # 3. Privacy-specific rewards (from Table 3.3 / 3.4 in report)
        cell = (row, col)
        controls = self.grid_controls.get(cell, [])

        for ctrl in controls:
            # High-risk control interaction (Risk >= 80)
            if ctrl.get("is_sensitive"):
                reward += 50.0  # Table 3.3: high-risk control
                logger.debug(f"High-risk control reward at ({row},{col}): +50")

            # Dynamic control detection (modal/popup)
            if ctrl.get("class_name") in ("modal", "drawer"):
                reward += 20.0  # Table 3.3: dynamic control

        # 4. Repeat penalty
        if (row, col) in self.visited_cells:
            repeat_count = sum(1 for a, _ in self.action_history if a == action)
            if repeat_count > 1:
                reward -= 5.0  # Table 3.4: repeat interaction

        # 5. Error state penalty
        if not controls and not page_changed:
            reward -= 2.0  # Tapping empty area with no effect

        return reward

    def _get_grid_values(self) -> np.ndarray:
        """Compute current grid cell values based on controls and risk scores."""
        values = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)

        for det in self.current_detections:
            cells = bbox_to_grids(det["bbox"], self.grid_size, self.screen_w, self.screen_h)
            base_val = 5.0

            # Risk-based value boost (Formula 3.1 from report)
            alpha, beta, gamma_val = settings.alpha_risk, settings.beta_risk, settings.gamma_risk
            is_sensitive = 1.0 if det.get("is_sensitive") else 0.0
            is_interactive = 1.0 if det.get("is_interactive") else 0.3
            region_risk = 0.5  # Default region risk

            # Text-based risk: check OCR keywords
            if det.get("sensitive_keywords"):
                is_sensitive = min(1.0, len(det["sensitive_keywords"]) * 0.3)

            risk_score = alpha * is_sensitive + beta * is_interactive + gamma_val * region_risk
            risk_score = risk_score * 100  # Scale to 0-100

            cell_value = base_val + risk_score * 0.5
            if risk_score >= settings.risk_threshold:
                cell_value += 50.0  # High-risk bonus

            for cell in cells:
                if cell[0] < self.grid_size and cell[1] < self.grid_size:
                    values[cell] = max(values[cell], cell_value)

        # Penalize visited cells
        for cell in self.visited_cells:
            if cell[0] < self.grid_size and cell[1] < self.grid_size:
                values[cell] *= 0.3

        return values

    def get_valid_actions(self) -> List[int]:
        """Return list of valid (non-depleted) grid cell actions."""
        valid = []
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                idx = r * self.grid_size + c
                if (r, c) not in self.visited_cells or self.grid_controls.get((r, c)):
                    valid.append(idx)
        return valid if valid else list(range(self.grid_size * self.grid_size))
