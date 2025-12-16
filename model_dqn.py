"""
Neural network models and replay buffer for DQN.

This module provides:
- MLP: very basic MLP for Q-value function approximation
- ReplayBuffer: Standard experience replay buffer for stable DQN training
"""

import random
from collections import deque

import torch
import torch.nn as nn


class MLP(nn.Module):
    """MLP for Q-network."""

    def __init__(self, hidden_dims, input_dim=2, output_dim=3):
        """
        Initialize MLP.

        Args:
            hidden_dims: List of hidden layer dimensions
            input_dim: Input dimension (default: 2 for tau_re, tau_im)
            output_dim: Output dimension (default: 3 for actions T+1, T-1, S,S^-1)
        """
        super().__init__()
        self.layers = nn.ModuleList()
        prev_dim = input_dim

        for hdim in hidden_dims:
            self.layers.append(nn.Linear(prev_dim, hdim))
            prev_dim = hdim

        self.out = nn.Linear(prev_dim, output_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        """
        Forward pass through network.

        Args:
            x: Input tensor of shape (batch_size, input_dim)

        Returns:
            Q-values tensor of shape (batch_size, output_dim)
        """
        for layer in self.layers:
            x = self.activation(layer(x))
        x = self.out(x)
        return x


class ReplayBuffer:
    """Experience replay buffer for DQN training."""

    def __init__(self, capacity, device="cpu"):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of experiences to store
            device: Device for sampled batches (cpu/cuda/mps)
        """
        self.buffer = deque(maxlen=capacity)
        self.device = device

    def push(self, state, action, reward, next_state, done):
        """
        Store experience in buffer. Moves tensors to CPU for storage.

        Args:
            state: Current state tensor
            action: Action taken (int or tensor)
            reward: Reward received (float or tensor)
            next_state: Next state tensor
            done: Episode termination flag (bool)
        """
        state = state.cpu() if isinstance(state, torch.Tensor) else torch.tensor(state)
        next_state = (
            next_state.cpu()
            if isinstance(next_state, torch.Tensor)
            else torch.tensor(next_state)
        )

        if not isinstance(action, torch.Tensor):
            action = torch.tensor([action], dtype=torch.long)
        if not isinstance(reward, torch.Tensor):
            reward = torch.tensor([reward], dtype=torch.float32)
        if not isinstance(done, torch.Tensor):
            done = torch.tensor([done], dtype=torch.bool)

        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """
        Sample random batch from buffer.

        Args:
            batch_size: Number of experiences to sample

        Returns:
            states: Tensor of shape (batch_size, state_dim)
            actions: Tensor of shape (batch_size,)
            rewards: Tensor of shape (batch_size,)
            next_states: Tensor of shape (batch_size, state_dim)
            dones: Tensor of shape (batch_size,)
        """
        experiences = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*experiences)

        states = torch.stack(states).to(self.device)
        actions = torch.cat(actions).to(self.device)
        rewards = torch.cat(rewards).to(self.device)
        next_states = torch.stack(next_states).to(self.device)
        dones = torch.cat(dones).to(self.device)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return current buffer size."""
        return len(self.buffer)

    