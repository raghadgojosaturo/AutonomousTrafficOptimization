import numpy as np
from typing import Dict, List, Tuple
import torch


class ReplayBuffer:
    
    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        self.buffer = []
        self.position = 0
    
    def add(self, experience):
        if len(self.buffer) < self.max_size:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        self.position = (self.position + 1) % self.max_size
    
    def sample(self, batch_size: int):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        return [self.buffer[i] for i in indices]
    
    def __len__(self):
        return len(self.buffer)


class NetworkStatistics:
    
    @staticmethod
    def compute_network_efficiency(
        throughput: float,
        total_vehicles: int,
        time_steps: int,
    ) -> float:
        if total_vehicles == 0:
            return 0.0
        
        efficiency = min(throughput / total_vehicles, 1.0)
        return float(efficiency)
    
    @staticmethod
    def compute_fairness_index(rewards: Dict[str, float]) -> float:
        if not rewards:
            return 1.0
        
        values = np.array(list(rewards.values()))
        sorted_values = np.sort(values)
        n = len(values)
        
        index = (2 * np.sum(np.arange(1, n + 1) * sorted_values)) / (n * np.sum(sorted_values))
        fairness = 1 - (index - 1) / (n - 1)
        
        return float(np.clip(fairness, 0, 1))
    
    @staticmethod
    def compute_coordination_score(
        embeddings: Dict[str, np.ndarray],
        adjacency: np.ndarray,
    ) -> float:
        if not embeddings or len(embeddings) < 2:
            return 0.0
        
        agent_ids = sorted(embeddings.keys())
        embeddings_array = np.array([embeddings[a] for a in agent_ids])
        
        embeddings_norm = embeddings_array / (np.linalg.norm(embeddings_array, axis=1, keepdims=True) + 1e-8)
        
        similarities = []
        for i, agent_i in enumerate(agent_ids):
            for j, agent_j in enumerate(agent_ids):
                if i < j and adjacency[i, j] > 0:
                    sim = np.dot(embeddings_norm[i], embeddings_norm[j])
                    similarities.append(sim)
        
        if not similarities:
            return 0.0
        
        return float(np.mean(similarities))


class Logger:
    
    def __init__(self, log_file: str = "training.log"):
        self.log_file = log_file
    
    def log(self, message: str, level: str = "INFO"):
        import datetime
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] [{level}] {message}"
        
        print(log_message)
        
        with open(self.log_file, "a") as f:
            f.write(log_message + "\n")
    
    def log_metrics(self, episode: int, metrics: Dict):
        message = f"Episode {episode}: "
        message += " | ".join([f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                              for k, v in metrics.items()])
        self.log(message)


def normalize_state(state: np.ndarray, mean: np.ndarray = None, std: np.ndarray = None) -> np.ndarray:
    if mean is None:
        mean = np.zeros_like(state)
    if std is None:
        std = np.ones_like(state)
    
    return (state - mean) / (std + 1e-8)


def compute_returns(
    rewards: List[float],
    gamma: float = 0.99,
    normalize: bool = True,
) -> np.ndarray:
    returns = np.zeros(len(rewards))
    running_return = 0
    
    for t in reversed(range(len(rewards))):
        running_return = rewards[t] + gamma * running_return
        returns[t] = running_return
    
    if normalize:
        returns = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
    
    return returns


def create_adjacency_from_edges(edges: List[Tuple[int, int]], num_nodes: int) -> np.ndarray:
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    
    for i, j in edges:
        if 0 <= i < num_nodes and 0 <= j < num_nodes:
            adj[i, j] = 1.0
    
    return adj


def mask_invalid_actions(
    action_logits: torch.Tensor,
    valid_actions: np.ndarray,
) -> torch.Tensor:
    batch_size = action_logits.shape[0]
    
    for i in range(batch_size):
        for j in range(action_logits.shape[1]):
            if not valid_actions[i, j]:
                action_logits[i, j] = -1e9
    
    return action_logits
