import sys
import os
import yaml
import argparse
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.environment import TrafficEnvironment
from src.agents import MultiAgentController
from src.network import DecentralizedCoordinator
from src.training import TrainingPipeline
from src.metrics import TrafficMetrics, MetricsVisualizer
from src.visualization import TrafficNetworkVisualizer


def load_config(config_path: str) -> dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_environment(config: dict) -> TrafficEnvironment:
    env_config = config.get('environment', {})
    
    env = TrafficEnvironment(
        config_file=env_config.get('sumo_config', './sumo_configs/default.sumocfg'),
        gui=env_config.get('gui', False),
        max_steps=config['training'].get('max_steps_per_episode', 3600),
    )
    
    return env


def create_controller(env: TrafficEnvironment, config: dict) -> MultiAgentController:
    agent_config = config.get('agents', {})
    
    env.start_simulation()
    agent_ids = list(env.traffic_graph.nodes())
    env.close()
    
    state_sizes = {agent_id: agent_config.get('state_size', 10) for agent_id in agent_ids}
    action_sizes = {agent_id: agent_config.get('action_size', 4) for agent_id in agent_ids}
    
    controller = MultiAgentController(
        agent_ids=agent_ids,
        state_sizes=state_sizes,
        action_sizes=action_sizes,
        learning_rate=config['training'].get('learning_rate', 3e-4),
    )
    
    return controller


def create_coordinator(env: TrafficEnvironment, config: dict) -> DecentralizedCoordinator:
    env.start_simulation()
    adjacency = env.get_graph_adjacency()
    agent_ids = list(env.traffic_graph.nodes())
    env.close()
    
    coord_config = config.get('coordinator', {})
    
    coordinator = DecentralizedCoordinator(
        agent_ids=agent_ids,
        adjacency_matrix=adjacency,
        state_dim=config['agents'].get('state_size', 10),
        message_dim=coord_config.get('message_dim', 32),
        hidden_dim=coord_config.get('hidden_dim', 64),
    )
    
    return coordinator


def main():
    parser = argparse.ArgumentParser(description='Train traffic optimization agents')
    parser.add_argument('--config', type=str, default='./configs/default_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--episodes', type=int, default=None,
                       help='Override number of training episodes')
    parser.add_argument('--eval-only', action='store_true',
                       help='Only run evaluation, no training')
    
    args = parser.parse_args()
    
    print(f"Loading configuration from {args.config}")
    config = load_config(args.config)
    
    if args.episodes:
        config['training']['num_episodes'] = args.episodes
    
    print("Creating traffic environment...")
    env = create_environment(config)
    
    print("Creating multi-agent controller...")
    controller = create_controller(env, config)
    
    print("Creating decentralized coordinator...")
    coordinator = create_coordinator(env, config)
    
    print("Initializing training pipeline...")
    pipeline = TrainingPipeline(
        env=env,
        controller=controller,
        coordinator=coordinator,
        num_episodes=config['training']['num_episodes'],
        max_steps_per_episode=config['training']['max_steps_per_episode'],
        batch_size=config['training']['batch_size'],
        save_dir=config['paths']['models_dir'],
        log_dir=config['paths']['logs_dir'],
    )
    
    if not args.eval_only:
        print("\n" + "="*80)
        print("Starting Training Phase")
        print("="*80)
        
        training_summary = pipeline.train()
        
        print("\n" + "="*80)
        print("Training Summary")
        print("="*80)
        for key, value in training_summary.items():
            print(f"{key}: {value}")
        
        print("\nGenerating visualization...")
        try:
            MetricsVisualizer.plot_training_history(
                pipeline.episode_metrics,
                save_path=os.path.join(config['paths']['results_dir'], 'training_history.png')
            )
        except Exception as e:
            print(f"Visualization error: {e}")
    
    print("\n" + "="*80)
    print("Starting Evaluation Phase")
    print("="*80)
    
    eval_summary = pipeline.evaluate(num_episodes=config['evaluation']['num_episodes'])
    
    print("\n" + "="*80)
    print("Evaluation Summary")
    print("="*80)
    for key, value in eval_summary.items():
        if key != 'metrics_per_episode':
            print(f"{key}: {value}")
    
    env.close()
    
    print("\nTraining and evaluation complete!")


if __name__ == "__main__":
    main()
