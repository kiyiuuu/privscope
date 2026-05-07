"""Module 2: RL-based UI Automation Testing.

Core pipeline:
  1. DINOv2 detects UI components from screenshots
  2. OCR labels controls with text for privacy sensitivity
  3. Grid environment maps controls to 20x20 grid cells
  4. GridPPO selects optimal actions via reinforced exploration
  5. ADB executes tap/swipe/input on the device
  6. Curiosity-driven reward guides exploration toward novel states
"""

from .adb_controller import ADBController
from .dino_detector import DinoDetector, UIComponentDetector
from .ocr_labeler import OCRLabeler
from .grid_env import GridEnvironment, StateEncoder
from .grid_ppo import GridPPO, GridActor, GridCritic, GridValueDQN
from .reward import CuriosityReward, EpisodicNovelty, GlobalNovelty
from .explorer import UIExplorer

__all__ = [
    "ADBController",
    "DinoDetector",
    "UIComponentDetector",
    "OCRLabeler",
    "GridEnvironment",
    "StateEncoder",
    "GridPPO",
    "GridActor",
    "GridCritic",
    "GridValueDQN",
    "CuriosityReward",
    "EpisodicNovelty",
    "GlobalNovelty",
    "UIExplorer",
]
