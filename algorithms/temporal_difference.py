import numpy as np
from .rl_algo import RLAlgo

class TemporalDifference(RLAlgo):
    def __init__(self, env_name="LunarLander-v3", num_bins=(8, 8, 8, 8, 8, 8, 2, 2), alpha=0.1):
        super().__init__(env_name, num_bins)
        self.alpha = alpha
    
    def __repr__(self):
        """Return string representation with current state and learning rate."""
        base_repr = super().__repr__()
        return f"{base_repr} - Learning Rate: {self.alpha:.3f}"
    
    def update(self, state, action, reward, next_state, done):
        """Update Q-values using TD(0) method.
        
        Args:
            state: Current state index
            action: Action taken
            reward: Reward received
            next_state: Next state index
            done: Whether episode is done
        """
        if not done:
            td_target = reward + self.gamma * np.max(self.Q[next_state])
        else:
            td_target = reward
        
        self.Q[state, action] += self.alpha * (td_target - self.Q[state, action])
    
    def train_episode(self):
        """Run one training episode.
        
        Returns:
            float: Total episode reward
        """
        state, _ = self.env.reset()
        state = self.discretize(state)
        episode_rewards = []
        
        while True:
            action = self.choose_action(state)
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            next_state = self.discretize(next_state)
            done = terminated or truncated
            
            # Update Q-values immediately
            self.update(state, action, reward, next_state, done)
            episode_rewards.append(reward)
            
            if done:
                break
            
            state = next_state
        
        # Track progress
        self.episode_count += 1
        total_reward = sum(episode_rewards)
        self.all_rewards.append(total_reward)
        
        # Decay exploration
        self.decay_epsilon()
        
        return total_reward
