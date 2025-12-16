"""
Novel reinforcement learning environment for torus moduli space navigation.


"""

import torch


class TorusModuliSpaceEnv:
    """
    Environment for navigating complex tori to fundamental domain.

    The agent navigates the upper half-plane using modular transformations:
    - Action 0: T transformation (tau -> tau + 1)
    - Action 1: T^-1 transformation (tau -> tau - 1)
    - Action 2: S transformation (tau -> -1/tau) (keep in mind S^-1 is the same as S)

    Goal: Reach the fundamental domain which is accurately defined in the class.
    """

    def __init__(self, max_steps, tau_im_range, tau_re_range):
        """
        Initialize environment.

        Args:
            max_steps: Maximum steps per episode
            tau_im_range: Range for imaginary part sampling
            tau_re_range: Range for real part sampling
        """
        self.max_steps = max_steps
        self.current_steps = 0
        self.tau_im_range = tau_im_range
        self.tau_re_range = tau_re_range
        self.tau_im = None
        self.tau_re = None

    def reset(self, tau=None):
        """
        Reset environment to initial state.

        Args:
            tau: Optional tuple (re, im) for testing. If None, samples randomly
                 outside fundamental domain.

        Returns:
            Initial state tensor of shape (2,)

        Raises:
            ValueError: If tau is provided but not a 2-tuple
        """
        if tau is not None:
            if not isinstance(tau, tuple) or len(tau) != 2:
                raise ValueError("tau must be tuple (re, im)")
            self.tau_re = torch.tensor([tau[0]], dtype=torch.float32)
            self.tau_im = torch.tensor([tau[1]], dtype=torch.float32)
        else:
            while True:
                self.tau_im = torch.rand(1) * (self.tau_im_range - 0.1) + 0.1
                self.tau_re = (
                    torch.rand(1) * 2 * self.tau_re_range - self.tau_re_range
                )
                if not self._in_fundamental_domain():
                    break

        self.current_steps = 0
        return self._get_state()

    def step(self, action):
        """
        Execute action and return next state.

        Args:
            action: Integer action (0=T+1, 1=T-1, 2=S)

        Returns:
            state: Next state tensor of shape (2,)
            reward: Reward (float)
            done: Episode termination flag (bool)

        Raises:
            ValueError: If action is not in {0, 1, 2}
        """
        if action == 0:
            self.tau_re = self.tau_re + 1
        elif action == 1:
            self.tau_re = self.tau_re - 1
        elif action == 2:
            den = self.tau_re**2 + self.tau_im**2
            self.tau_re = -self.tau_re / den
            self.tau_im = self.tau_im / den
        else:
            raise ValueError("Action must be 0, 1, or 2")

        self.current_steps += 1
        done = self.current_steps >= self.max_steps or self._in_fundamental_domain()
        reward = self._compute_reward()

        return self._get_state(), reward, done

    def _get_state(self):
        """
        Get current state as tensor.

        Returns:
            State tensor of shape (2,) containing [tau_re, tau_im]
        """
        return torch.cat([self.tau_re, self.tau_im])

    def _in_fundamental_domain(self, epsilon=1e-6):
        """
        Check if current tau is in fundamental domain.

        The fundamental domain is defined by:
        - |tau| >= 1 (with appropriate tolerance based on Re(tau))
        - |Re(tau)| <= 0.5

        Args:
            epsilon: Numerical tolerance for boundary conditions

        Returns:
            True if tau is in fundamental domain, False otherwise
        """
        re = self.tau_re.item()
        im = self.tau_im.item()
        modulus = (im**2 + re**2) ** 0.5

        return (
            -0.5 - epsilon <= re <= 0 + epsilon
            and 1.0 - epsilon <= modulus
            and 0 < im
        ) or (
            0 - epsilon < re <= 0.5 + epsilon and 1.0 + epsilon < modulus and 0 < im
        )

    def _compute_reward(self):
        """
        Compute reward based on current state.

        Returns:
            100.0 if in fundamental domain, -1.0 otherwise
        """
        if self._in_fundamental_domain():
            return 100.0
        else:
            return -1.0

        
        

    def _get_state(self):
        return torch.cat([self.tau_re, self.tau_im]) 
    
    def _in_fundamental_domain(self,epsilon=1e-6):
        re = self.tau_re.item()
        im = self.tau_im.item()
        modulus = (im**2 + re**2)**0.5


        return (
    (-0.5 - epsilon <= re <= 0 + epsilon and 
     1.0 - epsilon <= modulus and 
     0 < im) 
    or 
    (0 - epsilon < re <= 0.5 + epsilon and 
     1.0 + epsilon < modulus and 
     0 < im)
)
    
    def _compute_reward(self):
        if self._in_fundamental_domain():
            return 100.0 
        else:
            return -1.0 
        




class ReplayBuffer:
    """
    Replay buffer for exploration phase 
    """
    
    def __init__(self, capacity, device='cpu'):
        """
        Args:
            capacity: Maximum buffer size
            device: Device to store tensors on ('cpu' or 'cuda')
        """
        self.buffer = deque(maxlen=capacity)
        self.device = device
    
    def push(self, state, action, reward, next_state, done):
        """
        Store experience. Moves tensors to CPU for storage.
        
        Args:
            state: torch.Tensor
            action: int or torch.Tensor
            reward: float or torch.Tensor
            next_state: torch.Tensor
            done: bool
        """
        # Move to CPU for storage (saves GPU memory)
        state = state.cpu() if isinstance(state, torch.Tensor) else torch.tensor(state)
        next_state = next_state.cpu() if isinstance(next_state, torch.Tensor) else torch.tensor(next_state)
        
        # Convert scalars to tensors if needed
        if not isinstance(action, torch.Tensor):
            action = torch.tensor([action], dtype=torch.long)
        if not isinstance(reward, torch.Tensor):
            reward = torch.tensor([reward], dtype=torch.float32)
        if not isinstance(done, torch.Tensor):
            done = torch.tensor([done], dtype=torch.bool)
        
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """
        Sample a batch and return as stacked tensors on self.device.
        
        Returns:
            states: torch.Tensor of shape (batch_size, state_dim)
            actions: torch.Tensor of shape (batch_size,)
            rewards: torch.Tensor of shape (batch_size,)
            next_states: torch.Tensor of shape (batch_size, state_dim)
            dones: torch.Tensor of shape (batch_size,)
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
        return len(self.buffer)



    
        





        
         