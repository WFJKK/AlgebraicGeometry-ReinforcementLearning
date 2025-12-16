"""
Main training script for DQN on Torus Moduli Space
"""
import torch
import matplotlib.pyplot as plt
import numpy as np

from environment import TorusModuliSpaceEnv
from train_utils_dqn import DQN_agent, train_dqn
from config import EnvironmentConfig, DQNConfig, TrainingConfig, DEVICE


def plot_training_results(episode_rewards, episode_lengths, losses, successes, save_path='training_results.png'):
    """Plot training statistics"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Plot 1: Episode Rewards
    axes[0, 0].plot(episode_rewards, alpha=0.3, color='blue', label='Raw')
    window = 50
    if len(episode_rewards) >= window:
        moving_avg = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        axes[0, 0].plot(range(window-1, len(episode_rewards)), moving_avg, 
                       color='red', label=f'{window}-episode MA', linewidth=2)
    axes[0, 0].set_title('Episode Rewards', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Episode')
    axes[0, 0].set_ylabel('Total Reward')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Episode Lengths
    axes[0, 1].plot(episode_lengths, alpha=0.3, color='green', label='Raw')
    if len(episode_lengths) >= window:
        moving_avg = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        axes[0, 1].plot(range(window-1, len(episode_lengths)), moving_avg, 
                       color='darkgreen', label=f'{window}-episode MA', linewidth=2)
    axes[0, 1].set_title('Episode Lengths', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Episode')
    axes[0, 1].set_ylabel('Steps')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Training Loss
    if losses:
        axes[1, 0].plot(losses, alpha=0.6, color='orange')
        axes[1, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Success Rate
    if len(successes) >= window:
        success_rate = np.convolve(successes, np.ones(window)/window, mode='valid') * 100
        axes[1, 1].plot(range(window-1, len(successes)), success_rate, 
                       linewidth=2, color='purple')
        axes[1, 1].set_title(f'Success Rate ({window}-episode window)', 
                            fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Success Rate (%)')
        axes[1, 1].set_ylim([0, 105])
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nTraining plots saved to '{save_path}'")
    plt.show()


def test_agent(env, agent, num_test_episodes=20, verbose=True):
    """Test trained agent"""
    successes = 0
    episode_lengths = []
    
    action_names = {0: 'T', 1: 'T⁻¹', 2: 'S'}
    
    print("\n" + "="*60)
    print("Testing Trained Agent")
    print("="*60)
    
    for ep in range(num_test_episodes):
        state = env.reset()
        done = False
        steps = 0
        actions_taken = []
        
        while not done and steps < env.max_steps:
            action = agent.select_action(state, training=False)  # Greedy
            actions_taken.append(action_names[action])
            state, reward, done = env.step(action)
            steps += 1
        
        episode_lengths.append(steps)
        
        if done and reward > 0:
            successes += 1
            if verbose:
                print(f"✓ Test {ep+1:2d}: SUCCESS in {steps:2d} steps | "
                      f"Actions: {' → '.join(actions_taken)}")
        else:
            if verbose:
                print(f"✗ Test {ep+1:2d}: FAILED after {steps:2d} steps")
    
    success_rate = 100 * successes / num_test_episodes
    avg_length = np.mean(episode_lengths)
    
    print("="*60)
    print(f"Test Results:")
    print(f"  Success Rate: {successes}/{num_test_episodes} = {success_rate:.1f}%")
    print(f"  Avg Steps (successes): {avg_length:.1f}")
    print("="*60)
    
    return success_rate, avg_length


def main():
    """Main training function"""
    
    # Print header
    print("\n" + "="*60)
    print("DQN Training for Torus Moduli Space Navigation")
    print("="*60)
    
    # Load configurations
    env_config = EnvironmentConfig()
    agent_config = DQNConfig()
    train_config = TrainingConfig()
    
    print(f"\nDevice: {DEVICE}")
    print(f"\nEnvironment Configuration:")
    print(f"  max_steps: {env_config.max_steps}")
    print(f"  tau_im_range: {env_config.tau_im_range}")
    print(f"  tau_re_range: {env_config.tau_re_range}")
    
    
    print(f"\nAgent Configuration:")
    print(f"  hidden_dims: {agent_config.hidden_dims}")
    print(f"  lr: {agent_config.lr}")
    print(f"  gamma: {agent_config.gamma}")
    print(f"  epsilon: {agent_config.epsilon_start} → {agent_config.epsilon_end} (decay: {agent_config.epsilon_decay})")
    print(f"  batch_size: {agent_config.batch_size}")
    print(f"  buffer_capacity: {agent_config.buffer_capacity}")
    print(f"  target_update_freq: {agent_config.target_update_freq}")
    
    print(f"\nTraining Configuration:")
    print(f"  num_episodes: {train_config.num_episodes}")
    print(f"  train_freq: {train_config.train_freq}")
    print(f"  log_freq: {train_config.log_freq}")
    
    # Create environment
    env = TorusModuliSpaceEnv(
        max_steps=env_config.max_steps,
        tau_im_range=env_config.tau_im_range,
        tau_re_range=env_config.tau_re_range
    )
    
    # Create agent
    agent = DQN_agent(
        state_dim=agent_config.state_dim,
        action_dim=agent_config.action_dim,
        hidden_dims=agent_config.hidden_dims,
        lr=agent_config.lr,
        gamma=agent_config.gamma,
        epsilon_initial=agent_config.epsilon_start,
        epsilon_final=agent_config.epsilon_end,
        epsilon_decay_rate=agent_config.epsilon_decay,
        buffer_capacity=agent_config.buffer_capacity,
        batch_size=agent_config.batch_size,
        target_update_freq=agent_config.target_update_freq,
        device=agent_config.device
    )
    
    print(f"\nQ-Network Architecture:")
    print(agent.q_network)
    
    # Train
    episode_rewards, episode_lengths, losses, successes = train_dqn(
        env=env,
        agent=agent,
        num_episodes=train_config.num_episodes,
        train_freq=train_config.train_freq,
        log_freq=train_config.log_freq
    )
    
    # Final statistics
    print("\n" + "="*60)
    print("Final Training Statistics")
    print("="*60)
    final_window = 100
    print(f"Last {final_window} episodes:")
    print(f"  Avg Reward: {np.mean(episode_rewards[-final_window:]):.2f}")
    print(f"  Avg Length: {np.mean(episode_lengths[-final_window:]):.1f}")
    print(f"  Success Rate: {np.mean(successes[-final_window:])*100:.1f}%")
    print(f"  Final Epsilon: {agent.epsilon:.4f}")
    
    # Save model
    model_path = 'dqn_torus_model.pt'
    torch.save({
        'q_network_state_dict': agent.q_network.state_dict(),
        'target_network_state_dict': agent.target_network.state_dict(),
        'optimizer_state_dict': agent.optimizer.state_dict(),
        'training_steps': agent.training_steps,
        'epsilon': agent.epsilon,
        'config': {
            'env': env_config,
            'agent': agent_config,
            'training': train_config
        }
    }, model_path)
    print(f"\nModel saved to '{model_path}'")
    
    # Plot results
    plot_training_results(episode_rewards, episode_lengths, losses, successes)
    
    # Test agent
    test_agent(env, agent, num_test_episodes=20, verbose=True)
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

