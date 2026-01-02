import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple
from torch_geometric.nn import GCNConv, GraphConv
from torch_geometric.data import Data


class GraphNetworkLayer(nn.Module):
    
    def __init__(self, in_channels: int, out_channels: int):
        super(GraphNetworkLayer, self).__init__()
        self.conv = GCNConv(in_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv(x, edge_index)
        x = self.bn(x)
        x = F.relu(x)
        return x


class GraphNetworkCoordinator(nn.Module):
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 32,
        num_layers: int = 2,
    ):
        super(GraphNetworkCoordinator, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        self.node_embedding = nn.Linear(input_dim, hidden_dim)
        
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i > 0 else hidden_dim
            out_dim = hidden_dim if i < num_layers - 1 else output_dim
            self.layers.append(GraphNetworkLayer(in_dim, out_dim))
        
        self.output_mlp = nn.Sequential(
            nn.Linear(output_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
    
    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor = None,
    ) -> torch.Tensor:
        x = self.node_embedding(node_features)
        x = F.relu(x)
        
        for layer in self.layers:
            x = layer(x, edge_index)
        
        x = self.output_mlp(x)
        
        return x


class CommunicationBuffer:
    
    def __init__(self, num_agents: int, message_dim: int = 32):
        self.num_agents = num_agents
        self.message_dim = message_dim
        self.messages = {}
    
    def post_message(self, from_agent: str, to_agent: str, message: np.ndarray):
        if to_agent not in self.messages:
            self.messages[to_agent] = []
        self.messages[to_agent].append(message)
    
    def get_messages(self, agent_id: str) -> np.ndarray:
        if agent_id not in self.messages or not self.messages[agent_id]:
            return np.zeros(self.message_dim, dtype=np.float32)
        
        messages = np.array(self.messages[agent_id])
        aggregated = np.mean(messages, axis=0)
        self.messages[agent_id] = []
        
        return aggregated
    
    def clear_all(self):
        self.messages = {}


class DecentralizedCoordinator:
    
    def __init__(
        self,
        agent_ids: list,
        adjacency_matrix: np.ndarray,
        state_dim: int = 10,
        message_dim: int = 32,
        hidden_dim: int = 64,
    ):
        self.agent_ids = agent_ids
        self.adjacency_matrix = adjacency_matrix
        self.state_dim = state_dim
        self.message_dim = message_dim
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.graph_network = GraphNetworkCoordinator(
            input_dim=state_dim + message_dim,
            hidden_dim=hidden_dim,
            output_dim=message_dim,
        ).to(self.device)
        
        self.message_encoder = nn.Sequential(
            nn.Linear(message_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, message_dim),
        ).to(self.device)
        
        self.comm_buffer = CommunicationBuffer(len(agent_ids), message_dim)
        
        self.optimizer = torch.optim.Adam(
            list(self.graph_network.parameters()) + list(self.message_encoder.parameters()),
            lr=1e-3,
        )
        
        self.edge_index = self._build_edge_index()
    
    def _build_edge_index(self) -> torch.Tensor:
        edges = np.argwhere(self.adjacency_matrix > 0)
        if len(edges) > 0:
            edge_index = torch.LongTensor(edges.T).to(self.device)
        else:
            edge_index = self._build_fully_connected_edges()
        
        return edge_index
    
    def _build_fully_connected_edges(self) -> torch.Tensor:
        n = len(self.agent_ids)
        edges = []
        for i in range(n):
            for j in range(n):
                if i != j:
                    edges.append([i, j])
        
        if edges:
            return torch.LongTensor(np.array(edges).T).to(self.device)
        else:
            return torch.zeros((2, 0), dtype=torch.long).to(self.device)
    
    def compute_coordination_embeddings(
        self,
        observations: Dict[str, np.ndarray],
        messages: Dict[str, np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if messages is None:
            messages = {agent_id: np.zeros(self.message_dim) for agent_id in self.agent_ids}
        
        node_features = []
        for agent_id in self.agent_ids:
            obs = observations.get(agent_id, np.zeros(self.state_dim))
            msg = messages.get(agent_id, np.zeros(self.message_dim))
            
            if len(obs) < self.state_dim:
                obs = np.pad(obs, (0, self.state_dim - len(obs)))
            else:
                obs = obs[:self.state_dim]
            
            combined = np.concatenate([obs, msg])
            node_features.append(combined)
        
        node_features = torch.FloatTensor(np.array(node_features)).to(self.device)
        
        with torch.no_grad():
            embeddings = self.graph_network(node_features, self.edge_index)
        
        embeddings_dict = {}
        for i, agent_id in enumerate(self.agent_ids):
            embeddings_dict[agent_id] = embeddings[i].detach().cpu().numpy()
        
        return embeddings_dict
    
    def propagate_messages(
        self,
        embeddings: Dict[str, np.ndarray],
    ):
        adjacency = self.adjacency_matrix
        
        for i, agent_id in enumerate(self.agent_ids):
            embedding = embeddings[agent_id]
            embedding_tensor = torch.FloatTensor(embedding).unsqueeze(0).to(self.device)
            
            message = self.message_encoder(embedding_tensor).squeeze().detach().cpu().numpy()
            
            neighbors = np.where(adjacency[i] > 0)[0]
            for neighbor_idx in neighbors:
                neighbor_id = self.agent_ids[neighbor_idx]
                self.comm_buffer.post_message(agent_id, neighbor_id, message)
    
    def get_agent_messages(self, agent_id: str) -> np.ndarray:
        return self.comm_buffer.get_messages(agent_id)
    
    def clear_communication(self):
        self.comm_buffer.clear_all()
    
    def update_coordination(
        self,
        observations: Dict[str, np.ndarray],
        loss_signal: torch.Tensor = None,
    ):
        if loss_signal is None:
            return
        
        self.optimizer.zero_grad()
        loss_signal.backward()
        torch.nn.utils.clip_grad_norm_(self.graph_network.parameters(), 1.0)
        self.optimizer.step()
    
    def save_checkpoint(self, path: str):
        torch.save({
            'graph_network': self.graph_network.state_dict(),
            'message_encoder': self.message_encoder.state_dict(),
        }, path)
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path)
        self.graph_network.load_state_dict(checkpoint['graph_network'])
        self.message_encoder.load_state_dict(checkpoint['message_encoder'])
