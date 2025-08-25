import argparse
from algorithms.monte_carlo import MonteCarlo
from algorithms.temporal_difference import TemporalDifference
from lunar_lander.train import train_agent
from lunar_lander.test import test_agent

def get_agent(algo_type):
    if algo_type == 'monte_carlo':
        return MonteCarlo(), 30000
    elif algo_type == 'td':
        return TemporalDifference(), 50000
    else:
        raise ValueError(f"Unknown algorithm type: {algo_type}")

def main():
    parser = argparse.ArgumentParser(description='Train and test RL algorithms on LunarLander')
    parser.add_argument('algo', choices=['monte_carlo', 'td'], 
                      help='Algorithm type: monte_carlo or td')
    args = parser.parse_args()
    
    # Create agent based on algorithm type
    agent, num_episodes = get_agent(args.algo)
    algo_name = args.algo.replace('_', '')
    
    # Train and test the agent
    train_agent(
        agent,
        num_episodes=num_episodes,
        log_dir=f"lunar_lander/runs/{algo_name}"
    )
    test_agent(
        agent,
        video_folder=f"lunar_lander/videos/{algo_name}",
        log_dir=f"lunar_lander/runs/{algo_name}"
    )

if __name__ == "__main__":
    main()
