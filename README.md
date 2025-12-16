# Algebraic Geometry - (Deep) Reinforcement Learning

**Reinforcement learning approach to finding a canonical representative of a randomly generated complex structure modulus tau of a toric Riemann surface.**

This project is part of a series teaching neural networks about algebraic geometry. Here we train deep RL agents to navigate the moduli space of the torus. More specifically, starting from a random tau the agents learn to use successive S and T (and T^-1) operations of the SL(2,Z) modular group to "move" tau into the fundamental domain.

## Development Status

So far I have implemented DQN, which works quite well (100% training success, 95% test success). I would also like to implement PPO and compare with regard to sample efficiency and how well the algorithm generalises to larger spaces of the random initialization of tau. For DQN itself I have not yet searched the hyperparameter space for the best setup.

## Overview

This project trains deep RL agents to navigate the Cayley graph of the modular group SL(2,ℤ), learning to transform arbitrary points in the upper half-plane into the fundamental domain using group operations (T, T⁻¹, S). The agent achieves 100% training success and 95% test success on a challenging 10×10 sampling region, discovering mathematically interpretable strategies.

Finding an efficient algorithm for this setup can be quite useful as it is similar to some problems in number theory over finite fields or in general Cayley graph traversal problems.

## Problem Setup

**Environment**: Upper half-plane ℍ = {τ ∈ ℂ : Im(τ) > 0}

**Actions**: 
- **T**: τ → τ + 1 (horizontal translation)
- **T⁻¹**: τ → τ - 1 
- **S**: τ → -1/τ (inversion) 

**Goal**: Transform any τ to the fundamental domain F defined by:
```
(-0.5 ≤ Re(τ) ≤ 0 and |τ| ≥ 1 and Im(τ) > 0) 
OR 
(0 < Re(τ) ≤ 0.5 and |τ| > 1 and Im(τ) > 0)
```

**Rewards**: +100 for reaching fundamental domain, -1 per step

## Architecture

- **Q-Network**: Multi-layer perceptron (configurable hidden dimensions)
  - Default: Single hidden layer (128 units)
  - Activation: ReLU
  - Output: Q-values for 3 actions
- **Algorithm**: Deep Q-Network (DQN) with:
  - Experience replay buffer (10,000 transitions)
  - Target network (updated every 100 training steps)
  - Epsilon-greedy exploration (1.0 → 0.01 with 0.9999 decay)
  - Batch size: 64
  - Learning rate: 0.001
  - Discount factor (γ): 0.99

## Key Results

- **100% training success rate** (last 100 episodes) with 95% test accuracy
- **Learned optimal policies**: Agent discovered pure transformation strategies (e.g. 10 consecutive T operations)
- **Sample efficient**: Converged in <1000 episodes despite sparse rewards and 100-step horizons

## Performance

| Configuration | Training Success | Test Success | Avg Steps | Convergence |
|--------------|------------------|--------------|-----------|-------------|
| tau_range=3 | 98% | 90% | 5.7 | ~200 episodes |
| **tau_range=10** | **100%** | **95%** | **8.3** | ~450 episodes |

Slower epsilon decay (0.9999) enabled sustained exploration, achieving perfect training from episode 450 onwards.

## Quick Start
```bash
git clone https://github.com/WFJKK/AlgebraicGeometry-ReinforcementLearning.git
cd AlgebraicGeometry-ReinforcementLearning
pip install -r requirements.txt
python main.py
```

Customize hyperparameters in `config.py` (sampling region size, network architecture, learning rate, etc.)

## Project Structure
```
.
├── config.py             # Hyperparameter configurations (dataclasses)
├── environment.py        # TorusModuliSpaceEnv + ReplayBuffer
├── model_dqn.py          # MLP Q-network architecture
├── train_utils_dqn.py    # DQN agent + training loop
├── main.py               # Main training script
├── requirements.txt      # Dependencies
└── README.md             # This file
```

## Future Work

### Phase 2: Algorithm Comparison (Next)
- Implement PPO (on-policy) for comparison with DQN (off-policy)
- Evaluate sample efficiency: episodes to 90% success
- Test generalization: train on tau_range=5, test on tau_range=10
- Run multiple seeds for statistical significance

### Phase 3: Connections to Recent Research
- Explore connections to arXiv:2502.18663
- Scale to higher-dimensional moduli spaces (SL(3,ℤ))
- Compare learned policies vs classical algorithms

## License

MIT License

## Contact

Joshua Kames-King - joshua.kames@proton.me

