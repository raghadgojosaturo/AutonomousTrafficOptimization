import sys
import os
import yaml
import argparse
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.environment import TrafficEnvironment
from src.agents import MultiAgentController
from src.network import DecentralizedCoordinator
from src.metrics import TrafficMetrics, MetricsVisualizer
from src.visualization import SimulationVisualizer, TrafficNetworkVisualizer


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def evaluate_policy(
    env: TrafficEnvironment,
    controller: MultiAgentController,
    coordinator: DecentralizedCoordinator,
    num_episodes: int = 10,
    max_steps: int = 3600,
    render: bool = False,
) -> dict:
    
    metrics_list = []
    all_rewards = {agent_id: [] for agent_id in controller.agents.keys()}
    
    for episode in range(num_episodes):
        observations = env.reset()
        episode_reward = {agent_id: 0.0 for agent_id in controller.agents.keys()}
        episode_done = False
        step = 0
        while not episode_done and step < max_steps:
            messages = {
                agent_id: coordinator.get_agent_messages(agent_id)
                for agent_id in controller.agents.keys()
            }
            
            embeddings = coordinator.compute_coordination_embeddings(observations, messages)
            
            actions = controller.select_actions(observations, training=False)
            
            next_observations, rewards, dones, info = env.step(actions)
            
            for agent_id, reward in rewards.items():
                episode_reward[agent_id] += reward
                all_rewards[agent_id].append(reward)
            
            coordinator.propagate_messages(embeddings)
            
            observations = next_observations
            step += 1
            episode_done = dones.get("__all__", False)
        
        coordinator.clear_communication()
        
        avg_reward = np.mean(list(episode_reward.values()))
        metrics_list.append({
            "episode": episode,
            "avg_reward": float(avg_reward),
            "total_reward": float(sum(episode_reward.values())),
            "vehicles_departed": info.get("departed", 0),
            "vehicles_arrived": info.get("arrived", 0),
        })
        
        print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.4f}, "
              f"Departed = {info.get('departed', 0)}, "
              f"Arrived = {info.get('arrived', 0)}")
    
    rewards_array = np.array([list(r.values()) for r in [
        {agent_id: all_rewards[agent_id][i] if i < len(all_rewards[agent_id]) else 0 
         for agent_id in controller.agents.keys()}
        for i in range(max(len(r) for r in all_rewards.values()))
    ]])
    
    evaluation_results = {
        "num_episodes": num_episodes,
        "mean_reward": float(np.mean([m["avg_reward"] for m in metrics_list])),
        "std_reward": float(np.std([m["avg_reward"] for m in metrics_list])),
        "min_reward": float(np.min([m["avg_reward"] for m in metrics_list])),
        "max_reward": float(np.max([m["avg_reward"] for m in metrics_list])),
        "metrics_per_episode": metrics_list,
        "agent_rewards": all_rewards,
    }
    
    return evaluation_results


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained traffic optimization agents')
    parser.add_argument('--config', type=str, default='./configs/default_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model-dir', type=str, default='./models/final',
                       help='Path to trained model directory')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of evaluation episodes')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots')
    
    args = parser.parse_args()
    
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    print("Creating traffic environment...")
    env = TrafficEnvironment(
        config_file=config['environment'].get('sumo_config', './sumo_configs/default.sumocfg'),
        gui=config['environment'].get('gui', False),
        max_steps=config['training'].get('max_steps_per_episode', 3600),
    )
    
    env.start_simulation()
    agent_ids = list(env.traffic_graph.nodes())
    adjacency = env.get_graph_adjacency()
    env.close()
    
    print("Recreating agent structures...")
    state_sizes = {agent_id: config['agents'].get('state_size', 10) for agent_id in agent_ids}
    action_sizes = {agent_id: config['agents'].get('action_size', 4) for agent_id in agent_ids}
    
    controller = MultiAgentController(
        agent_ids=agent_ids,
        state_sizes=state_sizes,
        action_sizes=action_sizes,
        learning_rate=config['training'].get('learning_rate', 3e-4),
    )
    
    coordinator = DecentralizedCoordinator(
        agent_ids=agent_ids,
        adjacency_matrix=adjacency,
        state_dim=config['agents'].get('state_size', 10),
        message_dim=config['coordinator'].get('message_dim', 32),
        hidden_dim=config['coordinator'].get('hidden_dim', 64),
    )
    
    print(f"Loading models from {args.model_dir}")
    if os.path.exists(args.model_dir):
        controller.load_models(args.model_dir)
        coordinator_path = os.path.join(args.model_dir, 'coordinator.pth')
        if os.path.exists(coordinator_path):
            coordinator.load_checkpoint(coordinator_path)
    else:
        print(f"Warning: Model directory {args.model_dir} not found")
    
    print("\n" + "="*80)
    print("Starting Evaluation")
    print("="*80)
    
    results = evaluate_policy(
        env=env,
        controller=controller,
        coordinator=coordinator,
        num_episodes=args.episodes,
        max_steps=config['training'].get('max_steps_per_episode', 3600),
    )
    
    print("\n" + "="*80)
    print("Evaluation Results")
    print("="*80)
    print(f"Mean Reward: {results['mean_reward']:.4f} ± {results['std_reward']:.4f}")
    print(f"Reward Range: [{results['min_reward']:.4f}, {results['max_reward']:.4f}]")
    
    if args.visualize:
        print("\nGenerating visualizations...")
        
        results_dir = config['paths'].get('results_dir', './results')
        os.makedirs(results_dir, exist_ok=True)
        
        try:
            if 'metrics_per_episode' in results:
                MetricsVisualizer.plot_training_history(
                    results['metrics_per_episode'],
                    save_path=os.path.join(results_dir, 'eval_history.png')
                )
            
            if 'agent_rewards' in results:
                from src.visualization import RewardDistributionVisualizer
                agent_reward_lists = {
                    agent_id: results['agent_rewards'][agent_id][:args.episodes]
                    for agent_id in controller.agents.keys()
                }
                RewardDistributionVisualizer.plot_agent_reward_distribution(
                    agent_reward_lists,
                    save_path=os.path.join(results_dir, 'agent_rewards.png')
                )
            
            net_viz = TrafficNetworkVisualizer(env.traffic_graph)
            net_viz.compute_layout()
            net_viz.plot_network(save_path=os.path.join(results_dir, 'network_topology.png'))
            net_viz.plot_adjacency_heatmap(adjacency, save_path=os.path.join(results_dir, 'adjacency.png'))
            
            print(f"Visualizations saved to {results_dir}")
        except Exception as e:
            print(f"Visualization error: {e}")
    
    env.close()
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
