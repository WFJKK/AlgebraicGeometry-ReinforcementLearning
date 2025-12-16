"""
DQN Agent implementation for Torus Moduli Space navigation.

This module provides:
- DQN_agent: Deep Q-Network agent with experience replay and target networks
- train_dqn: Training loop for the DQN agent with logging and statistics tracking
"""

import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from model_dqn import MLP, ReplayBuffer


class DQN_agent:
    """Deep Q-Network agent with experience replay and epsilon-greedy exploration."""

    def __init__(
        self,
        state_dim,
        hidden_dims,
        action_dim,
        lr,
        gamma,
        epsilon_initial,
        epsilon_decay_rate,
        epsilon_final,
        buffer_capacity,
        batch_size,
        target_update_freq,
        device,
    ):
        """
        Initialize DQN agent.

        Args:
            state_dim: Dimension of state space
            hidden_dims: List of hidden layer dimensions
            action_dim: Dimension of action space
            lr: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_initial: Initial exploration rate
            epsilon_decay_rate: Multiplicative decay rate for epsilon
            epsilon_final: Minimum exploration rate
            buffer_capacity: Maximum size of replay buffer
            batch_size: Number of samples per training batch
            target_update_freq: Steps between target network updates
            device: torch device (cuda/mps/cpu)
        """
        self.action_dim = action_dim
        self.hidden_dim = hidden_dims
        self.state_dim = state_dim
        self.gamma = gamma
        self.epsilon = epsilon_initial
        self.epsilon_dr = epsilon_decay_rate
        self.epsilon_f = epsilon_final
        self.batch_size = batch_size
        self.device = device
        self.target_update_freq = target_update_freq

        self.q_network = MLP(hidden_dims, state_dim, action_dim).to(device)
        self.target_network = MLP(hidden_dims, state_dim, action_dim).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.training_steps = 0

        self.buffer = ReplayBuffer(buffer_capacity, device=device)

    def select_action(self, state, training=True):
        """
        Epsilon-greedy action selection.

        Args:
            state: Current state tensor
            training: If True, use epsilon-greedy. If False, use greedy.

        Returns:
            action: Selected action (int)
        """
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        else:
            with torch.no_grad():
                state = state.to(self.device)
                q_values = self.q_network(state.unsqueeze(0))
                return q_values.argmax().item()

    def train_step(self):
        """
        Perform single training step using sampled batch from replay buffer.

        Returns:
            loss: Training loss (float) or None if insufficient samples
        """
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(
            self.batch_size
        )

        q_values = self.q_network(states)
        q_values_action = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q_values = next_q_values.max(1)[0]
            targets = rewards + self.gamma * max_next_q_values * (1 - dones.float())

        loss = nn.MSELoss()(q_values_action, targets)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.training_steps += 1
        if self.training_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        self.epsilon = max(self.epsilon_f, self.epsilon * self.epsilon_dr)

        return loss.item()

    def store_transition(self, state, action, reward, next_state, done):
        """
        Store transition in replay buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Resulting state
            done: Episode termination flag
        """
        self.buffer.push(state, action, reward, next_state, done)


def train_dqn(
    env, agent, num_episodes: int, train_freq: int = 1, log_freq: int = 50
) -> Tuple[List[float], List[int], List[float], List[bool]]:
    """
    Train DQN agent.

    Args:
        env: Environment (TorusModuliSpaceEnv)
        agent: DQN agent
        num_episodes: Number of training episodes
        train_freq: Training frequency (train every N steps)
        log_freq: Logging frequency (log every N episodes)

    Returns:
        episode_rewards: List of total rewards per episode
        episode_lengths: List of episode lengths
        losses: List of average losses per episode
        successes: List of success indicators per episode
    """
    episode_rewards = []
    episode_lengths = []
    losses = []
    successes = []

    print(f"Starting training for {num_episodes} episodes...")
    print("=" * 60)

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_losses = []
        done = False
        steps = 0

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, done = env.step(action)
            agent.store_transition(state, action, reward, next_state, done)

            if steps % train_freq == 0:
                loss = agent.train_step()
                if loss is not None:
                    episode_losses.append(loss)

            episode_reward += reward
            state = next_state
            steps += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        successes.append(reward > 0)

        if episode_losses:
            losses.append(np.mean(episode_losses))
        else:
            losses.append(0.0)

        if (episode + 1) % log_freq == 0:
            avg_reward = np.mean(episode_rewards[-log_freq:])
            avg_length = np.mean(episode_lengths[-log_freq:])
            avg_loss = np.mean(losses[-log_freq:])
            success_rate = np.mean(successes[-log_freq:]) * 100

            print(
                f"Episode {episode+1:4d}/{num_episodes} | "
                f"Reward: {avg_reward:7.2f} | "
                f"Length: {avg_length:5.1f} | "
                f"Loss: {avg_loss:7.4f} | "
                f"Success: {success_rate:5.1f}% | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Buffer: {len(agent.buffer)}"
            )

    print("=" * 60)
    print("Training complete!")

    return episode_rewards, episode_lengths, losses, successes