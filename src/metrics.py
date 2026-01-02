import numpy as np
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns


class TrafficMetrics:
    
    def __init__(self):
        self.congestion_history = []
        self.throughput_history = []
        self.waiting_time_history = []
        self.avg_speed_history = []
    
    @staticmethod
    def compute_congestion(queue_lengths: Dict[str, float]) -> float:
        if not queue_lengths:
            return 0.0
        
        total_queue = sum(queue_lengths.values())
        avg_queue = total_queue / len(queue_lengths)
        return avg_queue
    
    @staticmethod
    def compute_throughput(vehicles_passed: Dict[str, int]) -> float:
        if not vehicles_passed:
            return 0.0
        
        return sum(vehicles_passed.values())
    
    @staticmethod
    def compute_waiting_time(waiting_times: Dict[str, float]) -> float:
        if not waiting_times:
            return 0.0
        
        return np.mean(list(waiting_times.values()))
    
    @staticmethod
    def compute_avg_speed(speeds: Dict[str, float]) -> float:
        if not speeds:
            return 0.0
        
        return np.mean(list(speeds.values()))
    
    def record_metrics(
        self,
        congestion: float,
        throughput: float,
        waiting_time: float,
        avg_speed: float,
    ):
        self.congestion_history.append(congestion)
        self.throughput_history.append(throughput)
        self.waiting_time_history.append(waiting_time)
        self.avg_speed_history.append(avg_speed)
    
    def get_summary(self) -> Dict:
        return {
            "avg_congestion": np.mean(self.congestion_history) if self.congestion_history else 0,
            "min_congestion": np.min(self.congestion_history) if self.congestion_history else 0,
            "max_congestion": np.max(self.congestion_history) if self.congestion_history else 0,
            "total_throughput": np.sum(self.throughput_history) if self.throughput_history else 0,
            "avg_waiting_time": np.mean(self.waiting_time_history) if self.waiting_time_history else 0,
            "avg_speed": np.mean(self.avg_speed_history) if self.avg_speed_history else 0,
        }
    
    def reset(self):
        self.congestion_history = []
        self.throughput_history = []
        self.waiting_time_history = []
        self.avg_speed_history = []
    
    @staticmethod
    def compare_policies(
        baseline_metrics: Dict,
        optimized_metrics: Dict,
    ) -> Dict:
        improvements = {}
        
        if baseline_metrics["avg_congestion"] > 0:
            improvement = (
                (baseline_metrics["avg_congestion"] - optimized_metrics["avg_congestion"])
                / baseline_metrics["avg_congestion"]
                * 100
            )
            improvements["congestion_reduction"] = improvement
        
        if baseline_metrics["total_throughput"] > 0:
            improvement = (
                (optimized_metrics["total_throughput"] - baseline_metrics["total_throughput"])
                / baseline_metrics["total_throughput"]
                * 100
            )
            improvements["throughput_improvement"] = improvement
        
        if baseline_metrics["avg_waiting_time"] > 0:
            improvement = (
                (baseline_metrics["avg_waiting_time"] - optimized_metrics["avg_waiting_time"])
                / baseline_metrics["avg_waiting_time"]
                * 100
            )
            improvements["waiting_time_reduction"] = improvement
        
        if baseline_metrics["avg_speed"] > 0:
            improvement = (
                (optimized_metrics["avg_speed"] - baseline_metrics["avg_speed"])
                / baseline_metrics["avg_speed"]
                * 100
            )
            improvements["speed_improvement"] = improvement
        
        return improvements


class MetricsVisualizer:
    
    @staticmethod
    def plot_training_history(
        episode_metrics: List[Dict],
        save_path: str = "./metrics_plot.png",
    ):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        avg_rewards = [m["avg_reward"] for m in episode_metrics]
        avg_vehicles = [m["total_vehicles"] for m in episode_metrics]
        departed = [m["departed"] for m in episode_metrics]
        arrived = [m["arrived"] for m in episode_metrics]
        
        axes[0, 0].plot(avg_rewards, linewidth=2)
        axes[0, 0].set_title("Average Episode Reward", fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Reward")
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(avg_vehicles, linewidth=2, color="orange")
        axes[0, 1].set_title("Total Vehicles in Simulation", fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Vehicle Count")
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].plot(departed, label="Departed", linewidth=2)
        axes[1, 0].plot(arrived, label="Arrived", linewidth=2)
        axes[1, 0].set_title("Vehicle Throughput", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("Count")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        throughput_ratio = [
            arrived[i] / max(departed[i], 1) * 100 for i in range(len(departed))
        ]
        axes[1, 1].plot(throughput_ratio, linewidth=2, color="green")
        axes[1, 1].set_title("Throughput Efficiency (%)", fontsize=12, fontweight="bold")
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Efficiency (%)")
        axes[1, 1].set_ylim([0, 110])
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Metrics plot saved to {save_path}")
        plt.close()
    
    @staticmethod
    def plot_policy_comparison(
        baseline_metrics: Dict,
        optimized_metrics: Dict,
        improvements: Dict,
        save_path: str = "./policy_comparison.png",
    ):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        metrics_names = ["Congestion", "Throughput", "Waiting Time", "Avg Speed"]
        baseline_vals = [
            baseline_metrics["avg_congestion"],
            baseline_metrics["total_throughput"],
            baseline_metrics["avg_waiting_time"],
            baseline_metrics["avg_speed"],
        ]
        optimized_vals = [
            optimized_metrics["avg_congestion"],
            optimized_metrics["total_throughput"],
            optimized_metrics["avg_waiting_time"],
            optimized_metrics["avg_speed"],
        ]
        
        positions = np.arange(2)
        width = 0.35
        
        for idx, (ax, metric_name, base, opt) in enumerate(
            zip(axes.flat, metrics_names, baseline_vals, optimized_vals)
        ):
            values = [base, opt]
            labels = ["Baseline", "RL-Optimized"]
            colors = ["#FF6B6B", "#4ECDC4"]
            
            bars = ax.bar(positions, values, width, color=colors, alpha=0.8, edgecolor="black")
            
            for bar, val in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2f}', ha='center', va='bottom', fontweight="bold")
            
            ax.set_ylabel("Value", fontweight="bold")
            ax.set_title(metric_name, fontsize=12, fontweight="bold")
            ax.set_xticks(positions)
            ax.set_xticklabels(labels)
            ax.grid(True, alpha=0.3, axis="y")
        
        plt.suptitle("Baseline vs RL-Optimized Policy", fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Policy comparison plot saved to {save_path}")
        plt.close()
    
    @staticmethod
    def plot_agent_performance(
        agent_rewards: Dict[str, List[float]],
        save_path: str = "./agent_performance.png",
    ):
        fig, ax = plt.subplots(figsize=(14, 6))
        
        for agent_id, rewards in agent_rewards.items():
            ax.plot(rewards, label=agent_id, linewidth=2, alpha=0.8)
        
        ax.set_title("Individual Agent Rewards Over Training", fontsize=14, fontweight="bold")
        ax.set_xlabel("Episode", fontweight="bold")
        ax.set_ylabel("Cumulative Reward", fontweight="bold")
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Agent performance plot saved to {save_path}")
        plt.close()
