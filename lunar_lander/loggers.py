from abc import ABC, abstractmethod
from torch.utils.tensorboard import SummaryWriter

class AbstractLogger(ABC):
    @abstractmethod
    def log_training(self, episode: int, agent):
        """Log training metrics.
        
        Args:
            episode: Current episode number
            agent: The RL agent being trained
        """
        pass

    @abstractmethod
    def log_test(self, episode: int, test_reward: float):
        """Log test metrics.
        
        Args:
            episode: Current test episode number
            test_reward: Reward achieved in the test episode
        """
        pass

    @abstractmethod
    def log_final_stats(self, agent, avg_test_reward: float, success_rate: float):
        """Log final statistics.
        
        Args:
            agent: The trained RL agent
            avg_test_reward: Average reward across all test episodes
            success_rate: Percentage of successful landings
        """
        pass

    @abstractmethod
    def close(self):
        """Close the logger."""
        pass

class TensorBoardLogger(AbstractLogger):
    def __init__(self, log_dir: str):
        """Initialize TensorBoard logger.
        
        Args:
            log_dir: Directory to save TensorBoard logs
        """
        self.writer = SummaryWriter(log_dir=log_dir)

    def log_training(self, episode: int, agent):
        """Log training metrics to TensorBoard.
        
        Args:
            episode: Current episode number
            agent: The RL agent being trained
        """
        total_reward = agent.all_rewards[-1] if agent.all_rewards else 0
        avg_reward = (
            sum(agent.all_rewards[-100:]) / len(agent.all_rewards[-100:])
            if len(agent.all_rewards) >= 100
            else sum(agent.all_rewards) / len(agent.all_rewards)
        ) if agent.all_rewards else 0
        
        self.writer.add_scalar("Train/EpisodeReward", total_reward, episode)
        self.writer.add_scalar("Train/MovingAverageReward", avg_reward, episode)
        self.writer.add_scalar("Train/Epsilon", agent.epsilon, episode)
        
        # Log algorithm-specific metrics
        if agent.__class__.__name__ == 'MonteCarlo':
            states_visited = (agent.returns_count > 0).sum()
            self.writer.add_scalar("Train/StatesVisited", states_visited, episode)

    def log_test(self, episode: int, test_reward: float):
        """Log test metrics to TensorBoard.
        
        Args:
            episode: Current test episode number
            test_reward: Reward achieved in the test episode
        """
        self.writer.add_scalar("Test/EpisodeReward", test_reward, episode)

    def log_final_stats(self, agent, avg_test_reward: float, success_rate: float):
        """Log final statistics to TensorBoard.
        
        Args:
            agent: The trained RL agent
            avg_test_reward: Average reward across all test episodes
            success_rate: Percentage of successful landings
        """
        final_training_avg = (
            sum(agent.all_rewards[-100:]) / 100
            if len(agent.all_rewards) >= 100
            else sum(agent.all_rewards) / len(agent.all_rewards)
        ) if agent.all_rewards else 0
        
        self.writer.add_scalar("Test/AverageReward", avg_test_reward, 0)
        self.writer.add_scalar("Test/SuccessRate", success_rate, 0)
        self.writer.add_scalar("Final/TrainingAverage", final_training_avg, 0)
        
        if agent.__class__.__name__ == 'MonteCarlo':
            states_visited = (agent.returns_count > 0).sum()
            self.writer.add_scalar("Final/StatesVisited", states_visited, 0)

    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()
