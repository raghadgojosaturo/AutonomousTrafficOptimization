import numpy as np
import torch
from typing import Dict, List
from tqdm import tqdm
import json
import os
from datetime import datetime


class TrainingPipeline:
    
    def __init__(
        self,
        env,
        controller,
        coordinator,
        num_episodes: int = 100,
        max_steps_per_episode: int = 3600,
        batch_size: int = 32,
        save_dir: str = "./models",
        log_dir: str = "./logs",
    ):
        self.env = env
        self.controller = controller
        self.coordinator = coordinator
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.batch_size = batch_size
        
        self.save_dir = save_dir
        self.log_dir = log_dir
        
        os.makedirs(save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.episode_rewards = []
        self.episode_metrics = []
    
    def train(self) -> Dict:
        print("Starting training...")
        
        for episode in tqdm(range(self.num_episodes), desc="Episodes"):
            observations = self.env.reset()
            episode_reward = {agent_id: 0.0 for agent_id in self.controller.agents.keys()}
            episode_done = False
            step = 0
            
            while not episode_done and step < self.max_steps_per_episode:
                messages = {
                    agent_id: self.coordinator.get_agent_messages(agent_id)
                    for agent_id in self.controller.agents.keys()
                }
                
                embeddings = self.coordinator.compute_coordination_embeddings(
                    observations,
                    messages,
                )
                
                actions = self.controller.select_actions(observations, training=True)
                
                next_observations, rewards, dones, info = self.env.step(actions)
                
                self.controller.store_experiences(
                    observations,
                    actions,
                    rewards,
                    next_observations,
                    dones,
                )
                
                for agent_id, reward in rewards.items():
                    episode_reward[agent_id] += reward
                
                self.coordinator.propagate_messages(embeddings)
                
                if step % 10 == 0:  # Update every 10 steps
                    self.controller.update_all(self.batch_size)
                
                observations = next_observations
                step += 1
                
                episode_done = dones.get("__all__", False)
            
            self.coordinator.clear_communication()
            
            self.episode_rewards.append(episode_reward)
            
            metrics = self._compute_episode_metrics(episode_reward, info)
            self.episode_metrics.append(metrics)
            
            if (episode + 1) % 10 == 0:
                self.save_checkpoint(episode)
                self.log_progress(episode)
        
        print("Training completed!")
        self.save_final_checkpoint()
        return self._get_training_summary()
    
    def evaluate(self, num_episodes: int = 10) -> Dict:
        print(f"Evaluating for {num_episodes} episodes...")
        
        eval_rewards = []
        eval_metrics = []
        
        for episode in tqdm(range(num_episodes), desc="Evaluation"):
            observations = self.env.reset()
            episode_reward = {agent_id: 0.0 for agent_id in self.controller.agents.keys()}
            episode_done = False
            step = 0
            
            while not episode_done and step < self.max_steps_per_episode:
                messages = {
                    agent_id: self.coordinator.get_agent_messages(agent_id)
                    for agent_id in self.controller.agents.keys()
                }
                
                embeddings = self.coordinator.compute_coordination_embeddings(
                    observations,
                    messages,
                )
                
                actions = self.controller.select_actions(observations, training=False)
                
                next_observations, rewards, dones, info = self.env.step(actions)
                
                for agent_id, reward in rewards.items():
                    episode_reward[agent_id] += reward
                
                self.coordinator.propagate_messages(embeddings)
                
                observations = next_observations
                step += 1
                episode_done = dones.get("__all__", False)
            
            self.coordinator.clear_communication()
            
            eval_rewards.append(episode_reward)
            metrics = self._compute_episode_metrics(episode_reward, info)
            eval_metrics.append(metrics)
        
        return self._get_evaluation_summary(eval_rewards, eval_metrics)
    
    def _compute_episode_metrics(self, rewards: Dict, info: Dict) -> Dict:
        avg_reward = np.mean(list(rewards.values()))
        
        return {
            "avg_reward": float(avg_reward),
            "min_reward": float(np.min(list(rewards.values()))),
            "max_reward": float(np.max(list(rewards.values()))),
            "total_vehicles": info.get("total_vehicles", 0),
            "departed": info.get("departed", 0),
            "arrived": info.get("arrived", 0),
        }
    
    def _get_training_summary(self) -> Dict:
        rewards_array = np.array([
            [r[agent_id] for agent_id in self.controller.agents.keys()]
            for r in self.episode_rewards
        ])
        
        return {
            "total_episodes": self.num_episodes,
            "mean_episode_reward": float(np.mean(rewards_array)),
            "best_episode_reward": float(np.max(np.mean(rewards_array, axis=1))),
            "worst_episode_reward": float(np.min(np.mean(rewards_array, axis=1))),
            "num_agents": len(self.controller.agents),
        }
    
    def _get_evaluation_summary(
        self,
        eval_rewards: List[Dict],
        eval_metrics: List[Dict],
    ) -> Dict:
        rewards_array = np.array([
            [r[agent_id] for agent_id in self.controller.agents.keys()]
            for r in eval_rewards
        ])
        
        mean_rewards = np.mean(rewards_array, axis=1)
        
        return {
            "num_evaluation_episodes": len(eval_rewards),
            "mean_episode_reward": float(np.mean(mean_rewards)),
            "std_episode_reward": float(np.std(mean_rewards)),
            "best_episode_reward": float(np.max(mean_rewards)),
            "worst_episode_reward": float(np.min(mean_rewards)),
            "avg_vehicles_departed": float(np.mean([m["departed"] for m in eval_metrics])),
            "avg_vehicles_arrived": float(np.mean([m["arrived"] for m in eval_metrics])),
            "metrics_per_episode": eval_metrics,
        }
    
    def save_checkpoint(self, episode: int):
        checkpoint_dir = os.path.join(self.save_dir, f"checkpoint_ep{episode}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        self.controller.save_models(checkpoint_dir)
        
        self.coordinator.save_checkpoint(os.path.join(checkpoint_dir, "coordinator.pth"))
        
        metadata = {
            "episode": episode,
            "timestamp": datetime.now().isoformat(),
            "num_agents": len(self.controller.agents),
        }
        with open(os.path.join(checkpoint_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
    
    def save_final_checkpoint(self):
        final_dir = os.path.join(self.save_dir, "final")
        os.makedirs(final_dir, exist_ok=True)
        
        self.controller.save_models(final_dir)
        self.coordinator.save_checkpoint(os.path.join(final_dir, "coordinator.pth"))
        
        history = {
            "episode_rewards": self.episode_rewards,
            "episode_metrics": self.episode_metrics,
        }
        with open(os.path.join(final_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)
    
    def log_progress(self, episode: int):
        if len(self.episode_metrics) > 0:
            latest_metric = self.episode_metrics[-1]
            log_file = os.path.join(self.log_dir, "training_log.txt")
            
            with open(log_file, "a") as f:
                f.write(f"Episode {episode}: ")
                f.write(f"Avg Reward: {latest_metric['avg_reward']:.4f}, ")
                f.write(f"Vehicles Departed: {latest_metric['departed']}, ")
                f.write(f"Vehicles Arrived: {latest_metric['arrived']}\n")
