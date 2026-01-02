import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation
import networkx as nx
from typing import Dict, List, Tuple


class TrafficNetworkVisualizer:
    
    def __init__(self, traffic_graph: nx.DiGraph):
        self.graph = traffic_graph
        self.pos = None
    
    def compute_layout(self, layout_type: str = "spring"):
        if layout_type == "spring":
            self.pos = nx.spring_layout(self.graph, k=2, iterations=50, seed=42)
        elif layout_type == "circular":
            self.pos = nx.circular_layout(self.graph)
        elif layout_type == "spectral":
            self.pos = nx.spectral_layout(self.graph)
        else:
            self.pos = nx.spring_layout(self.graph)
        
        return self.pos
    
    def plot_network(
        self,
        agent_states: Dict[str, float] = None,
        save_path: str = "./network_topology.png",
    ):
        if self.pos is None:
            self.compute_layout()
        
        fig, ax = plt.subplots(figsize=(14, 10))
        
        nx.draw_networkx_edges(
            self.graph, self.pos,
            ax=ax,
            edge_color="gray",
            width=2,
            alpha=0.6,
            arrowsize=20,
            arrowstyle="->"
        )
        
        if agent_states:
            node_colors = [agent_states.get(node, 0) for node in self.graph.nodes()]
            cmap = plt.cm.RdYlGn_r
            
            nodes = nx.draw_networkx_nodes(
                self.graph, self.pos,
                ax=ax,
                node_color=node_colors,
                node_size=1500,
                cmap=cmap,
                vmin=0,
                vmax=1
            )
            
            cbar = plt.colorbar(nodes, ax=ax, label="Congestion Level")
        else:
            nx.draw_networkx_nodes(
                self.graph, self.pos,
                ax=ax,
                node_color="lightblue",
                node_size=1500,
                edgecolors="black",
                linewidths=2
            )
        
        nx.draw_networkx_labels(
            self.graph, self.pos,
            ax=ax,
            font_size=8,
            font_weight="bold"
        )
        
        ax.set_title("Traffic Network Topology", fontsize=16, fontweight="bold")
        ax.axis("off")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Network topology plot saved to {save_path}")
        plt.close()
    
    def plot_adjacency_heatmap(
        self,
        adjacency_matrix: np.ndarray,
        save_path: str = "./adjacency_heatmap.png",
    ):
        fig, ax = plt.subplots(figsize=(12, 10))
        
        im = ax.imshow(adjacency_matrix, cmap="Blues", aspect="auto")
        
        node_names = sorted(list(self.graph.nodes()))
        ax.set_xticks(np.arange(len(node_names)))
        ax.set_yticks(np.arange(len(node_names)))
        ax.set_xticklabels(node_names, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(node_names, fontsize=9)
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Connection Strength", rotation=270, labelpad=20)
        
        ax.set_title("Traffic Network Adjacency Matrix", fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Adjacency heatmap saved to {save_path}")
        plt.close()


class SimulationVisualizer:
    
    @staticmethod
    def plot_traffic_flow_over_time(
        time_steps: List[int],
        vehicle_counts: List[int],
        queue_lengths: List[int],
        save_path: str = "./traffic_flow.png",
    ):
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))
        
        axes[0].plot(time_steps, vehicle_counts, linewidth=2, color="blue", label="Total Vehicles")
        axes[0].fill_between(time_steps, vehicle_counts, alpha=0.3, color="blue")
        axes[0].set_ylabel("Vehicle Count", fontweight="bold")
        axes[0].set_title("Traffic Flow Analysis", fontsize=14, fontweight="bold")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        axes[1].plot(time_steps, queue_lengths, linewidth=2, color="red", label="Total Queue Length")
        axes[1].fill_between(time_steps, queue_lengths, alpha=0.3, color="red")
        axes[1].set_xlabel("Time Step", fontweight="bold")
        axes[1].set_ylabel("Queue Length", fontweight="bold")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Traffic flow plot saved to {save_path}")
        plt.close()
    
    @staticmethod
    def plot_agent_coordination_heatmap(
        coordinator_states: Dict[str, np.ndarray],
        save_path: str = "./coordination_heatmap.png",
    ):
        embeddings = np.array([coordinator_states[agent_id] for agent_id in sorted(coordinator_states.keys())])
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        im = ax.imshow(embeddings.T, cmap="viridis", aspect="auto")
        
        agent_ids = sorted(coordinator_states.keys())
        ax.set_yticks(np.arange(embeddings.shape[1]))
        ax.set_xticks(np.arange(len(agent_ids)))
        ax.set_xticklabels(agent_ids, rotation=45, ha="right", fontsize=9)
        ax.set_ylabel("Embedding Dimension", fontweight="bold")
        ax.set_xlabel("Agent ID", fontweight="bold")
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("Embedding Value", rotation=270, labelpad=20)
        
        ax.set_title("Agent Coordination Embeddings", fontsize=14, fontweight="bold")
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Coordination heatmap saved to {save_path}")
        plt.close()
    
    @staticmethod
    def create_episode_summary(
        episode: int,
        metrics: Dict,
        save_path: str = "./episode_summary.png",
    ):
        fig = plt.figure(figsize=(14, 8))
        gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
        
        fig.suptitle(f"Episode {episode} Summary", fontsize=16, fontweight="bold")
        
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.axis("off")
        
        metrics_text = f"""
        Average Reward: {metrics.get('avg_reward', 0):.4f}
        Min Reward: {metrics.get('min_reward', 0):.4f}
        Max Reward: {metrics.get('max_reward', 0):.4f}
        """
        ax1.text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment="center",
                family="monospace", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
        
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.axis("off")
        
        traffic_text = f"""
        Total Vehicles: {metrics.get('total_vehicles', 0)}
        Departed: {metrics.get('departed', 0)}
        Arrived: {metrics.get('arrived', 0)}
        """
        ax2.text(0.1, 0.5, traffic_text, fontsize=12, verticalalignment="center",
                family="monospace", bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5))
        
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Episode summary saved to {save_path}")
        plt.close()


class RewardDistributionVisualizer:
    
    @staticmethod
    def plot_agent_reward_distribution(
        agent_rewards: Dict[str, List[float]],
        save_path: str = "./reward_distribution.png",
    ):
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        agent_names = list(agent_rewards.keys())
        final_rewards = [agent_rewards[agent][- 1] if agent_rewards[agent] else 0 for agent in agent_names]
        
        colors = plt.cm.RdYlGn([(r - min(final_rewards)) / (max(final_rewards) - min(final_rewards) + 1e-8)
                                 for r in final_rewards])
        axes[0].bar(range(len(agent_names)), final_rewards, color=colors, edgecolor="black")
        axes[0].set_xlabel("Agent ID", fontweight="bold")
        axes[0].set_ylabel("Final Reward", fontweight="bold")
        axes[0].set_title("Final Reward Distribution", fontsize=12, fontweight="bold")
        axes[0].set_xticks(range(len(agent_names)))
        axes[0].set_xticklabels(agent_names, rotation=45, ha="right")
        axes[0].grid(True, alpha=0.3, axis="y")
        
        axes[1].boxplot([agent_rewards[agent] for agent in agent_names],
                       labels=agent_names)
        axes[1].set_xlabel("Agent ID", fontweight="bold")
        axes[1].set_ylabel("Reward", fontweight="bold")
        axes[1].set_title("Reward Distribution Over Time", fontsize=12, fontweight="bold")
        axes[1].grid(True, alpha=0.3, axis="y")
        plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Reward distribution plot saved to {save_path}")
        plt.close()
