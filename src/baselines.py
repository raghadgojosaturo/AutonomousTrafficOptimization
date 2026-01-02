"""
Baseline policies for comparison with RL agents
"""

import numpy as np
from typing import Dict
from enum import Enum


class BaselinePolicy(Enum):
    """Available baseline policies"""
    FIXED_TIME = "fixed_time"
    ROUND_ROBIN = "round_robin"
    GREEDY_QUEUE = "greedy_queue"
    MAX_PRESSURE = "max_pressure"


class FixedTimePolicy:
    """Fixed-time traffic light control (traditional)"""
    
    def __init__(self, cycle_length: int = 60, num_phases: int = 4):
        self.cycle_length = cycle_length
        self.num_phases = num_phases
        self.phase_duration = cycle_length // num_phases
        self.step_counter = {}
    
    def get_action(self, agent_id: str, observation: np.ndarray) -> int:
        """Get action using fixed timing"""
        if agent_id not in self.step_counter:
            self.step_counter[agent_id] = 0
        
        phase = (self.step_counter[agent_id] // self.phase_duration) % self.num_phases
        self.step_counter[agent_id] += 1
        
        return phase


class RoundRobinPolicy:
    """Round-robin phase cycling"""
    
    def __init__(self, num_phases: int = 4):
        self.num_phases = num_phases
        self.step_counter = {}
    
    def get_action(self, agent_id: str, observation: np.ndarray) -> int:
        """Get action by cycling through phases"""
        if agent_id not in self.step_counter:
            self.step_counter[agent_id] = 0
        
        phase = self.step_counter[agent_id] % self.num_phases
        self.step_counter[agent_id] += 1
        
        return phase


class GreedyQueuePolicy:
    """Greedy policy based on queue length"""
    
    def __init__(self, num_phases: int = 4):
        self.num_phases = num_phases
    
    def get_action(self, agent_id: str, observation: np.ndarray) -> int:
        """
        Select phase with longest queue
        Assumes observation contains queue lengths for each lane
        """
        # Parse observation (assuming structure: vehicle_counts, queue_lengths, ...)
        if len(observation) < 4:
            return 0
        
        # Try to extract queue information
        queue_info = observation[:4]  # First 4 elements assumed to be queue-related
        
        # Return action for phase with max queue
        action = np.argmax(queue_info)
        
        return int(action % self.num_phases)


class MaxPressurePolicy:
    """Max pressure control policy"""
    
    def __init__(self, num_phases: int = 4):
        self.num_phases = num_phases
    
    def get_action(self, agent_id: str, observation: np.ndarray) -> int:
        """
        Max pressure: maximize difference between incoming and outgoing pressure
        Higher pressure on certain lanes → give them green light
        """
        if len(observation) < 4:
            return 0
        
        # Assume observation has incoming and outgoing vehicle counts
        # This is a simplified version
        pressures = observation[:self.num_phases]
        action = np.argmax(pressures)
        
        return int(action)


class BaselineController:
    """Controller implementing multiple baseline policies"""
    
    def __init__(
        self,
        agent_ids: list,
        policy_type: str = "fixed_time",
        num_phases: int = 4,
    ):
        self.agent_ids = agent_ids
        self.policy_type = policy_type
        self.num_phases = num_phases
        
        # Initialize policy
        if policy_type == BaselinePolicy.FIXED_TIME.value:
            self.policy = FixedTimePolicy(cycle_length=60, num_phases=num_phases)
        elif policy_type == BaselinePolicy.ROUND_ROBIN.value:
            self.policy = RoundRobinPolicy(num_phases=num_phases)
        elif policy_type == BaselinePolicy.GREEDY_QUEUE.value:
            self.policy = GreedyQueuePolicy(num_phases=num_phases)
        elif policy_type == BaselinePolicy.MAX_PRESSURE.value:
            self.policy = MaxPressurePolicy(num_phases=num_phases)
        else:
            self.policy = FixedTimePolicy(num_phases=num_phases)
    
    def select_actions(self, observations: Dict[str, np.ndarray]) -> Dict[str, int]:
        """Select actions for all agents using baseline policy"""
        actions = {}
        
        for agent_id in self.agent_ids:
            if agent_id in observations:
                action = self.policy.get_action(agent_id, observations[agent_id])
                actions[agent_id] = action
            else:
                actions[agent_id] = 0
        
        return actions


def evaluate_baseline(
    env,
    policy_type: str = "fixed_time",
    num_episodes: int = 5,
) -> Dict:
    """Evaluate baseline policy performance"""
    
    controller = BaselineController(
        agent_ids=list(env.traffic_graph.nodes()),
        policy_type=policy_type,
        num_phases=4,
    )
    
    episode_rewards = []
    all_metrics = []
    
    for episode in range(num_episodes):
        observations = env.reset()
        episode_reward = 0
        step = 0
        
        while step < 3600:
            actions = controller.select_actions(observations)
            next_obs, rewards, dones, info = env.step(actions)
            
            episode_reward += sum(rewards.values())
            observations = next_obs
            step += 1
            
            if dones.get("__all__", False):
                break
        
        episode_rewards.append(episode_reward)
        
        metrics = {
            "episode": episode,
            "reward": float(episode_reward),
            "departed": info.get("departed", 0),
            "arrived": info.get("arrived", 0),
        }
        all_metrics.append(metrics)
    
    return {
        "policy": policy_type,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "metrics": all_metrics,
    }
