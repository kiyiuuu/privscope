"""Global configuration for PrivScope system."""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Settings:
    """Central configuration dataclass with sensible defaults."""

    # ---- Paths ----
    base_dir: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    models_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    outputs_dir: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs"))

    # ---- Device ----
    device: str = "cuda"

    # ---- Module 1: Policy Extractor ----
    ocr_lang: str = "ch"
    ocr_use_gpu: bool = True
    llm_model_name: str = "qwen2.5:0.5b"  # Ollama model name
    llm_api_base: str = "http://localhost:11434/v1"  # Ollama API
    llm_api_key: str = "ollama"  # Ollama default
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    # Fallback: use OpenAI API if Ollama not available
    use_openai_fallback: bool = True
    openai_api_key: str = ""
    openai_model: str = "gpt-3.5-turbo"

    # ---- Module 2: UI Automation ----
    dino_model_name: str = "facebook/dinov2-small"  # ViT-S/14 ~21M params
    dino_image_size: int = 518  # DINOv2 input size
    dino_confidence_threshold: float = 0.5
    grid_size: int = 20  # NxN grid
    epsilon: float = 0.4  # ε-greedy exploration
    gamma: float = 0.95  # RL discount factor
    lr_ppo: float = 3e-4
    lr_autoencoder: float = 1e-3
    max_steps_per_episode: int = 100
    max_episodes: int = 50
    replay_buffer_size: int = 10000
    adb_serial: Optional[str] = None  # ADB device serial
    ui_component_classes: int = 14  # Number of UI component classes
    risk_threshold: float = 80.0  # High-risk control threshold
    # Risk scoring weights (from AHP in report)
    alpha_risk: float = 0.35  # Isensitive weight
    beta_risk: float = 0.40   # Itype(DINOv2) weight
    gamma_risk: float = 0.25  # Iregion weight

    # ---- Module 3: Traffic Analyzer ----
    mitm_port: int = 8080
    mitm_listen_host: str = "0.0.0.0"

    # ---- Module 4: Compliance Checker ----
    semantic_similarity_threshold: float = 0.75

    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.outputs_dir, exist_ok=True)
        import torch
        if self.device == "cuda" and not torch.cuda.is_available():
            self.device = "cpu"


# Global singleton
settings = Settings()
