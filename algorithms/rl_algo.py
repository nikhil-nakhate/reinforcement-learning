import numpy as np
import gymnasium as gym
from abc import ABC, abstractmethod
import math

class RLAlgo(ABC):
    def __init__(self, env_name="LunarLander-v3", num_bins=(8, 8, 8, 8, 8, 8, 2, 2)):
        """Initialize RL algorithm base class.
        
        Args:
            env_name: Name of the Gym environment
            num_bins: Number of bins for each state dimension
        """
        self.env = gym.make(env_name)
        self.num_bins = num_bins
        self.n_actions = self.env.action_space.n
        
        # Initialize Q-table with state space from discretization
        self.total_states = np.prod(num_bins)
        self.Q = np.zeros((self.total_states, self.n_actions))
        
        # Learning parameters
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.01
        
        # Training tracking
        self.all_rewards = []
        self.episode_count = 0
    
    def __repr__(self):
        """Return string representation with current state."""
        avg_reward = (
            sum(self.all_rewards[-100:]) / 100
            if len(self.all_rewards) >= 100
            else sum(self.all_rewards) / len(self.all_rewards)
        ) if self.all_rewards else 0
        
        return f"{self.__class__.__name__} - Episodes: {self.episode_count}, Avg Reward: {avg_reward:.2f}"
    
    def discretize(self, state):
        """Discretize continuous state into bins.
        
        Args:
            state: Continuous state vector from environment
            
        Returns:
            int: Discretized state index
        """
        # Define bounds for each dimension
        # Predefined bounds
        obs_space_low = np.array([-1.5, -1.5, -1.5, -2.0, -math.pi, -5.0, 0.0, 0.0])
        obs_space_high = np.array([1.5, 1.5, 1.5, 2.0, math.pi, 5.0, 1.0, 1.0])
        obs_range = obs_space_high - obs_space_low
        
        ratios = np.clip((state - obs_space_low) / obs_range, 0, 0.999)
        bins = (ratios * self.num_bins).astype(int)

        multipliers = np.array([self.num_bins[1] * self.num_bins[2] * self.num_bins[3] * self.num_bins[4] * self.num_bins[5] * self.num_bins[6] * self.num_bins[7],
                            self.num_bins[2] * self.num_bins[3] * self.num_bins[4] * self.num_bins[5] * self.num_bins[6] * self.num_bins[7],
                            self.num_bins[3] * self.num_bins[4] * self.num_bins[5] * self.num_bins[6] * self.num_bins[7],
                            self.num_bins[4] * self.num_bins[5] * self.num_bins[6] * self.num_bins[7],
                            self.num_bins[5] * self.num_bins[6] * self.num_bins[7],
                            self.num_bins[6] * self.num_bins[7],
                            self.num_bins[7],
                            1])
        return np.dot(bins, multipliers)
    
    def choose_action(self, state):
        """Choose action using epsilon-greedy policy.
        
        Args:
            state: Current state index
            
        Returns:
            int: Chosen action
        """
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        return np.argmax(self.Q[state])
    
    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    @abstractmethod
    def update(self, state, action, reward, next_state, done):
        """Update Q-values based on experience.
        
        Args:
            state: Current state index
            action: Action taken
            reward: Reward received
            next_state: Next state index
            done: Whether episode is done
        """
        pass
    
    @abstractmethod
    def train_episode(self):
        """Run one training episode.
        
        Returns:
            float: Total episode reward
        """
        pass
    
    def close(self):
        """Close environment."""
        self.env.close()
