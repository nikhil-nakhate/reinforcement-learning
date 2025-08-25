import numpy as np
from .rl_algo import RLAlgo

class MonteCarlo(RLAlgo):
    def __init__(self, env_name="LunarLander-v3", num_bins=(8, 8, 8, 8, 8, 8, 2, 2)):
        super().__init__(env_name, num_bins)
        self.returns_count = np.zeros_like(self.Q)
        self.returns_sum = np.zeros_like(self.Q)
    
    def __repr__(self):
        """Return string representation with current state and states visited."""
        base_repr = super().__repr__()
        states_visited = (self.returns_count > 0).sum()
        return f"{base_repr} - States Visited: {states_visited}"
    
    def update(self, state, action, reward, next_state, done):
        """Update Q-values using Monte Carlo returns.
        
        Args:
            state: Current state index
            action: Action taken
            reward: Reward received
            next_state: Next state index
            done: Whether episode is done
        """
        # Monte Carlo updates are done at the end of the episode
        pass
    
    def train_episode(self):
        """Run one training episode.
        
        Returns:
            float: Total episode reward
        """
        state, _ = self.env.reset()
        state = self.discretize(state)
        episode_data = []
        episode_rewards = []
        
        # Collect episode data
        while True:
            action = self.choose_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            next_state = self.discretize(next_state)
            done = terminated or truncated
            
            episode_data.append((state, action))
            episode_rewards.append(reward)
            
            if done:
                break
            
            state = next_state
        
        # Calculate returns and update Q-values
        G = 0
        for t in range(len(episode_rewards) - 1, -1, -1):
            G = self.gamma * G + episode_rewards[t]
            state, action = episode_data[t]
            
            # Update running averages
            self.returns_sum[state, action] += G
            self.returns_count[state, action] += 1
            self.Q[state, action] = self.returns_sum[state, action] / self.returns_count[state, action]
        
        # Track progress
        self.episode_count += 1
        total_reward = sum(episode_rewards)
        self.all_rewards.append(total_reward)
        
        # Decay exploration
        self.decay_epsilon()
        
        return total_reward
