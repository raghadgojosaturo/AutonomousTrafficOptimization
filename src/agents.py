import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple, List
from collections import deque
import random


class ActorNetwork(nn.Module):
    
    def __init__(self, state_size: int, action_size: int, hidden_size: int = 128):
        super(ActorNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, action_size)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


class CriticNetwork(nn.Module):
    
    def __init__(self, state_size: int, hidden_size: int = 128):
        super(CriticNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)
        
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class TrafficAgent:
    
    def __init__(
        self,
        agent_id: str,
        state_size: int,
        action_size: int,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
    ):
        self.agent_id = agent_id
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.actor = ActorNetwork(state_size, action_size).to(self.device)
        self.critic = CriticNetwork(state_size).to(self.device)
        
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate)
        
        self.experience_buffer = deque(maxlen=1000)
        
    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs = self.actor(state_tensor)
        
        action_probs = action_probs.cpu().numpy()[0]
        
        if training:
            action = np.random.choice(len(action_probs), p=action_probs)
        else:
            action = np.argmax(action_probs)
        
        return action
    
    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        self.experience_buffer.append((state, action, reward, next_state, done))
    
    def update(self, batch_size: int = 32):
        if len(self.experience_buffer) < batch_size:
            return
        
        batch = random.sample(self.experience_buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        with torch.no_grad():
            next_values = self.critic(next_states).squeeze()
            targets = rewards + self.gamma * next_values * (1 - dones)
        
        values = self.critic(states).squeeze()
        critic_loss = F.mse_loss(values, targets)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        advantages = targets.detach() - values.detach()
        action_probs = self.actor(states)
        action_log_probs = torch.log(action_probs.gather(1, actions.unsqueeze(1)).squeeze())
        
        actor_loss = -(action_log_probs * advantages).mean()
        entropy = -(action_probs * torch.log(action_probs + 1e-8)).sum(dim=1).mean()
        actor_loss = actor_loss - 0.01 * entropy  # Entropy regularization
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
        }


class MultiAgentController:
    
    def __init__(
        self,
        agent_ids: List[str],
        state_sizes: Dict[str, int],
        action_sizes: Dict[str, int],
        learning_rate: float = 3e-4,
    ):
        self.agents = {}
        
        for agent_id in agent_ids:
            state_size = state_sizes.get(agent_id, 10)
            action_size = action_sizes.get(agent_id, 4)
            
            self.agents[agent_id] = TrafficAgent(
                agent_id=agent_id,
                state_size=state_size,
                action_size=action_size,
                learning_rate=learning_rate,
            )
    
    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        training: bool = True,
    ) -> Dict[str, int]:
        actions = {}
        for agent_id, observation in observations.items():
            if agent_id in self.agents:
                actions[agent_id] = self.agents[agent_id].select_action(
                    observation,
                    training=training,
                )
        return actions
    
    def store_experiences(
        self,
        observations: Dict[str, np.ndarray],
        actions: Dict[str, int],
        rewards: Dict[str, float],
        next_observations: Dict[str, np.ndarray],
        dones: Dict[str, bool],
    ):
        for agent_id in self.agents.keys():
            if agent_id in observations:
                self.agents[agent_id].store_experience(
                    state=observations[agent_id],
                    action=actions.get(agent_id, 0),
                    reward=rewards.get(agent_id, 0.0),
                    next_state=next_observations.get(agent_id, np.zeros_like(observations[agent_id])),
                    done=dones.get(agent_id, False),
                )
    
    def update_all(self, batch_size: int = 32) -> Dict[str, Dict]:
        update_results = {}
        for agent_id, agent in self.agents.items():
            result = agent.update(batch_size)
            if result:
                update_results[agent_id] = result
        return update_results
    
    def save_models(self, save_dir: str):
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        for agent_id, agent in self.agents.items():
            torch.save(
                agent.actor.state_dict(),
                os.path.join(save_dir, f"{agent_id}_actor.pth")
            )
            torch.save(
                agent.critic.state_dict(),
                os.path.join(save_dir, f"{agent_id}_critic.pth")
            )
    
    def load_models(self, load_dir: str):
        import os
        
        for agent_id, agent in self.agents.items():
            actor_path = os.path.join(load_dir, f"{agent_id}_actor.pth")
            critic_path = os.path.join(load_dir, f"{agent_id}_critic.pth")
            
            if os.path.exists(actor_path):
                agent.actor.load_state_dict(torch.load(actor_path))
            if os.path.exists(critic_path):
                agent.critic.load_state_dict(torch.load(critic_path))
