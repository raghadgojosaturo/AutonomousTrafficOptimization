"""City-Scale Autonomous Traffic Optimization using Multi-Agent RL"""

__version__ = "1.0.0"
__author__ = "AI Assistant"

from .environment import TrafficEnvironment
from .agents import TrafficAgent, MultiAgentController
from .network import GraphNetworkCoordinator
from .training import TrainingPipeline
from .metrics import TrafficMetrics

__all__ = [
    "TrafficEnvironment",
    "TrafficAgent",
    "MultiAgentController",
    "GraphNetworkCoordinator",
    "TrainingPipeline",
    "TrafficMetrics",
]
