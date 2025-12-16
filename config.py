"""
Configuration classes for Torus Moduli Space RL training.

This module defines dataclass configurations for:
- Environment parameters (moduli space ranges, episode length)
- DQN agent hyperparameters (network architecture, learning rates, exploration)
- Training loop settings (episode count, logging frequency)
"""

from dataclasses import dataclass, field
from typing import List

import torch


def get_device() -> torch.device:
    """Detect and return the best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device


DEVICE = get_device()


@dataclass
class EnvironmentConfig:
    """Configuration for TorusModuliSpaceEnv."""

    max_steps: int = 100
    tau_im_range: float = 10
    tau_re_range: float = 10


@dataclass
class DQNConfig:
    """Configuration for DQN Agent."""

    state_dim: int = 2
    action_dim: int = 3
    hidden_dims: List[int] = field(default_factory=lambda: [128])
    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.01
    epsilon_decay: float = 0.9999 
    buffer_capacity: int = 10000
    batch_size: int = 64
    target_update_freq: int = 100
    device: torch.device = DEVICE


@dataclass
class TrainingConfig:
    """Configuration for training loop."""

    num_episodes: int = 1000
    train_freq: int = 1
    log_freq: int = 50