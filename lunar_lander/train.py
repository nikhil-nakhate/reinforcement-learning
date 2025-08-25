from lunar_lander.loggers import TensorBoardLogger

def train_agent(agent, num_episodes=30000, log_dir=None):
    """Train a reinforcement learning agent.
    
    Args:
        agent: An instance of RLAlgo subclass
        num_episodes: Number of episodes to train for
        log_dir: Directory for TensorBoard logs
    """
    # Setup logging
    logger = TensorBoardLogger(log_dir=log_dir) if log_dir else None
    
    print(f"Starting {agent.__class__.__name__} training...")
    print(f"State space size: {agent.total_states:,}")
    print(f"Total episodes to train: {num_episodes:,}")
    print("=" * 50)
    
    for episode in range(num_episodes):
        # Run one training episode
        total_reward = agent.train_episode()
        agent.all_rewards.append(total_reward)
        
        # Logging
        if logger and episode % 50 == 0:
            logger.log_training(episode, agent)
        
        # Progress tracking
        if (episode + 1) % 1000 == 0:
            print(f"{agent} - Progress: {episode + 1:5d}/{num_episodes}")
    
    agent.close()
    if logger:
        logger.close()
    
    return agent.Q, agent.all_rewards
