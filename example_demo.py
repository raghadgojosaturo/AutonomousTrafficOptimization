import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.environment import TrafficEnvironment
from src.agents import MultiAgentController
from src.network import DecentralizedCoordinator
from src.training import TrainingPipeline
from src.metrics import TrafficMetrics, MetricsVisualizer


def run_simple_demo():
    print("="*80)
    print("City-Scale Autonomous Traffic Optimization System")
    print("="*80)
    try:
        print("\n1. Creating traffic environment...")
        env = TrafficEnvironment(
            config_file="./sumo_configs/default.sumocfg",
            gui=False,
            max_steps=3600,
        )
        env.start_simulation()
        agent_ids = list(env.traffic_graph.nodes())
        adjacency = env.get_graph_adjacency()
        print(f"   Created {len(agent_ids)} intersection agents")
        print("\n2. Creating multi-agent controller...")
        state_sizes = {agent_id: 10 for agent_id in agent_ids}
        action_sizes = {agent_id: 4 for agent_id in agent_ids}
        controller = MultiAgentController(
            agent_ids=agent_ids,
            state_sizes=state_sizes,
            action_sizes=action_sizes,
            learning_rate=3e-4,
        )
        print(f"   Initialized {len(controller.agents)} RL agents")
        print("\n3. Creating decentralized coordinator (Graph Network)...")
        coordinator = DecentralizedCoordinator(
            agent_ids=agent_ids,
            adjacency_matrix=adjacency,
            state_dim=10,
            message_dim=32,
            hidden_dim=64,
        )
        print("   Coordinator ready for message passing")
        print("\n4. Setting up training pipeline...")
        pipeline = TrainingPipeline(
            env=env,
            controller=controller,
            coordinator=coordinator,
            num_episodes=5,  # Short demo
            max_steps_per_episode=300,
            batch_size=16,
            save_dir="./models",
            log_dir="./logs",
        )
        print("\n5. Running demonstration training (5 episodes)...")
        for episode in range(3):  # Run 3 episodes
            observations = env.reset()
            episode_reward = 0
            for step in range(100):  # 100 steps per episode
                actions = controller.select_actions(observations, training=True)
                next_obs, rewards, dones, info = env.step(actions)
                controller.store_experiences(observations, actions, rewards, next_obs, dones)
                if step % 10 == 0:
                    controller.update_all(batch_size=16)
                episode_reward += sum(rewards.values())
                observations = next_obs
                if dones.get("__all__", False):
                    break
            coordinator.clear_communication()
            print(f"   Episode {episode + 1}: Total Reward = {episode_reward:.2f}")
        print("\n6. Running evaluation...")
        eval_results = pipeline.evaluate(num_episodes=2)
        print("\n" + "="*80)
        print("Demo Results Summary")
        print("="*80)
        print(f"Mean Reward: {eval_results['mean_reward']:.4f}")
        print(f"Std Reward: {eval_results['std_reward']:.4f}")
        print(f"Best Episode: {eval_results['max_reward']:.4f}")
        print(f"Worst Episode: {eval_results['min_reward']:.4f}")
        env.close()
        print("\n✓ Demo completed successfully!")
        print("\nNext steps:")
        print("  1. Train full model: python scripts/train.py --episodes 100")
        print("  2. Evaluate trained model: python scripts/evaluate.py --visualize")
        print("  3. Generate SUMO config: python scripts/generate_sumo_config.py")
    except Exception as e:
        print(f"\nError: {e}")
        print("\nSetup instructions:")
        print("  1. Install SUMO: http://sumo.dlr.de/wiki/Downloads")
        print("  2. Install Python dependencies: pip install -r requirements.txt")
        print("  3. Generate SUMO config: python scripts/generate_sumo_config.py")
        print("  4. Run training: python scripts/train.py")


if __name__ == "__main__":
    run_simple_demo()
