import gymnasium as gym
from gymnasium.wrappers import RecordVideo
import numpy as np
from lunar_lander.loggers import TensorBoardLogger

def test_agent(agent, num_episodes=50, record_video=True, video_folder=None, log_dir=None):
    """Test a trained reinforcement learning agent.
    
    Args:
        agent: A trained RLAlgo instance
        num_episodes: Number of test episodes
        record_video: Whether to record videos
        video_folder: Folder to save videos
        log_dir: Directory for TensorBoard logs
    """
    # Setup test environment
    test_env = gym.make("LunarLander-v3", render_mode="rgb_array")
    if record_video and video_folder:
        test_env = RecordVideo(
            test_env,
            video_folder=video_folder,
            episode_trigger=lambda ep_id: ep_id < 5,
            name_prefix=f"{agent.__class__.__name__.lower()}_lander"
        )
    
    # Setup logging
    logger = TensorBoardLogger(log_dir=log_dir) if log_dir else None
    
    total_test_rewards = []
    successful_landings = 0
    
    print("\nStarting evaluation...")
    
    for test_episode in range(num_episodes):
        state, _ = test_env.reset()
        state = agent.discretize(state)
        done = False
        test_reward = 0
        steps = 0
        
        while not done and steps < 1000:
            # Use greedy policy for testing
            action = np.argmax(agent.Q[state])
            next_state, reward, done, truncated, _ = test_env.step(action)
            test_reward += reward
            state = agent.discretize(next_state)
            steps += 1
        
        total_test_rewards.append(test_reward)
        if test_reward >= 200:  # Consider landing successful if reward >= 200
            successful_landings += 1
        
        if logger and test_episode % 10 == 0:
            logger.log_test(test_episode, test_reward)
    
    # Calculate final statistics
    avg_test_reward = np.mean(total_test_rewards)
    success_rate = successful_landings / len(total_test_rewards) * 100
    final_training_avg = (
        np.mean(agent.all_rewards[-100:])
        if len(agent.all_rewards) >= 100
        else np.mean(agent.all_rewards)
    )
    
    # Log final stats
    if logger:
        logger.log_final_stats(agent, avg_test_reward, success_rate)
    
    # Print results
    print(f"\n=== {agent.__class__.__name__.upper()} RESULTS ===")
    print(f"Final State: {agent}")
    print(f"Average Test Reward: {avg_test_reward:.2f}")
    print(f"Successful Landings: {successful_landings}/{len(total_test_rewards)} ({success_rate:.1f}%)")
    print(f"Best Test Episode: {max(total_test_rewards):.2f}")
    
    test_env.close()
    if logger:
        logger.close()
    
    return avg_test_reward, success_rate
