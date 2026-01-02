import numpy as np
from typing import Dict, List, Tuple, Any
import networkx as nx
from dataclasses import dataclass

try:
    import traci  # Provided by SUMO installation
except ImportError:
    traci = None


@dataclass
class TrafficState:
    vehicle_counts: np.ndarray
    waiting_times: np.ndarray
    queue_lengths: np.ndarray
    throughput: np.ndarray
    vehicle_speeds: np.ndarray
    
    
class TrafficEnvironment:
    
    def __init__(
        self,
        config_file: str,
        gui: bool = False,
        max_steps: int = 3600,
        num_agents: int = None,
    ):
        self.config_file = config_file
        self.gui = gui
        self.max_steps = max_steps
        self.current_step = 0
        self.sumocmd = ["sumo-gui" if gui else "sumo", "-c", config_file]
        self.traffic_graph = None
        self.intersection_agents = {}
        self.num_agents = num_agents
        self.mock = traci is None
        self._mock_state: Dict[str, Dict[str, float]] = {}
        self._mock_phase: Dict[str, int] = {}
        
    def start_simulation(self):
        if not self.mock:
            traci.start(self.sumocmd)
            self._build_traffic_graph()
        else:
            self._build_mock_graph()
        
    def _build_traffic_graph(self):
        self.traffic_graph = nx.DiGraph()
        junctions = traci.junction.getIDList()
        for junction_id in junctions:
            self.traffic_graph.add_node(junction_id, type="intersection")
        edges = traci.edge.getIDList()
        for edge_id in edges:
            from_junc = traci.edge.getFromJunction(edge_id)
            to_junc = traci.edge.getToJunction(edge_id)
            if from_junc and to_junc:
                self.traffic_graph.add_edge(
                    from_junc,
                    to_junc,
                    edge_id=edge_id
                )
        self.num_agents = len(self.traffic_graph.nodes())

    def _build_mock_graph(self):
        self.traffic_graph = nx.DiGraph()
        size = 3
        nodes = []
        for i in range(size):
            for j in range(size):
                nid = f"j_{i}_{j}"
                nodes.append(nid)
                self.traffic_graph.add_node(nid, type="intersection")
        for i in range(size):
            for j in range(size):
                if j < size - 1:
                    self.traffic_graph.add_edge(f"j_{i}_{j}", f"j_{i}_{j+1}", edge_id=f"e_{i}_{j}_r")
                    self.traffic_graph.add_edge(f"j_{i}_{j+1}", f"j_{i}_{j}", edge_id=f"e_{i}_{j}_l")
                if i < size - 1:
                    self.traffic_graph.add_edge(f"j_{i}_{j}", f"j_{i+1}_{j}", edge_id=f"e_{i}_{j}_d")
                    self.traffic_graph.add_edge(f"j_{i+1}_{j}", f"j_{i}_{j}", edge_id=f"e_{i}_{j}_u")
        self.num_agents = len(self.traffic_graph.nodes())
        self._mock_state = {nid: {"vehicles": 0.0, "queue": 0.0, "speed": 10.0} for nid in self.traffic_graph.nodes()}
        self._mock_phase = {nid: 0 for nid in self.traffic_graph.nodes()}
        
    def reset(self) -> Dict[str, np.ndarray]:
        if not self.mock:
            if traci.isLoaded():
                traci.close()
        self.start_simulation()
        self.current_step = 0
        return self.get_observations()
    
    def step(self, actions: Dict[str, int]) -> Tuple[Dict, Dict, bool, Dict]:
        for agent_id, action in actions.items():
            try:
                self._set_traffic_light_phase(agent_id, action)
            except Exception:
                pass
        if not self.mock:
            traci.simulationStep()
        else:
            for nid in self._mock_state:
                v = max(0.0, self._mock_state[nid]["vehicles"] + np.random.randn() * 0.5)
                q = max(0.0, self._mock_state[nid]["queue"] + np.random.randn() * 0.3 - (1 if self._mock_phase[nid] % 2 == 0 else 0))
                s = max(0.0, min(15.0, self._mock_state[nid]["speed"] + np.random.randn() * 0.2))
                self._mock_state[nid]["vehicles"] = v
                self._mock_state[nid]["queue"] = q
                self._mock_state[nid]["speed"] = s
        self.current_step += 1
        observations = self.get_observations()
        rewards = self.calculate_rewards()
        dones = {"__all__": self.current_step >= self.max_steps}
        info = self.get_info()
        
        return observations, rewards, dones, info
    
    def get_observations(self) -> Dict[str, np.ndarray]:
        observations = {}
        junctions = list(self.traffic_graph.nodes())
        
        for junction_id in junctions:
            if not self.mock:
                try:
                    incoming_edges = list(self.traffic_graph.in_edges(junction_id, data=True))
                    state_list = []
                    for _, _, edge_data in incoming_edges:
                        edge_id = edge_data.get('edge_id', '')
                        if edge_id:
                            vehicles = traci.edge.getLastStepVehicleNumber(edge_id)
                            queue = traci.edge.getLastStepHaltingNumber(edge_id)
                            speed = traci.edge.getLastStepMeanSpeed(edge_id)
                            state_list.extend([vehicles, queue, speed])
                    tl_state = traci.trafficlight.getRedYellowGreenState(junction_id)
                    tl_phase = traci.trafficlight.getPhase(junction_id)
                    state_list.extend([
                        tl_phase,
                        len([c for c in tl_state if c == 'G']),
                    ])
                    observations[junction_id] = np.array(state_list, dtype=np.float32)
                except Exception:
                    observations[junction_id] = np.zeros(10, dtype=np.float32)
            else:
                v = self._mock_state[junction_id]["vehicles"]
                q = self._mock_state[junction_id]["queue"]
                s = self._mock_state[junction_id]["speed"]
                phase = self._mock_phase[junction_id]
                greens = 2 if phase % 2 == 0 else 1
                observations[junction_id] = np.array([v, q, s, phase, greens, 0, 0, 0, 0, 0], dtype=np.float32)
        
        return observations
    
    def calculate_rewards(self) -> Dict[str, float]:
        rewards = {}
        total_waiting_time = 0.0
        total_vehicles = 0.0
        
        junctions = list(self.traffic_graph.nodes())
        
        if not self.mock:
            for junction_id in junctions:
                try:
                    incoming_edges = list(self.traffic_graph.in_edges(junction_id, data=True))
                    for _, _, edge_data in incoming_edges:
                        edge_id = edge_data.get('edge_id', '')
                        if edge_id:
                            waiting = traci.edge.getWaitingTime(edge_id)
                            vehicles = traci.edge.getLastStepVehicleNumber(edge_id)
                            total_waiting_time += waiting
                            total_vehicles += vehicles
                except Exception:
                    pass
        else:
            for nid in junctions:
                total_waiting_time += self._mock_state[nid]["queue"]
                total_vehicles += max(1.0, self._mock_state[nid]["vehicles"]) 
        
        global_reward = -total_waiting_time / max(total_vehicles, 1)
        
        for junction_id in junctions:
            if not self.mock:
                try:
                    incoming_edges = list(self.traffic_graph.in_edges(junction_id, data=True))
                    local_wait = 0.0
                    local_vehicles = 0.0
                    for _, _, edge_data in incoming_edges:
                        edge_id = edge_data.get('edge_id', '')
                        if edge_id:
                            local_wait += traci.edge.getWaitingTime(edge_id)
                            local_vehicles += traci.edge.getLastStepVehicleNumber(edge_id)
                    local_reward = -local_wait / max(local_vehicles, 1)
                    rewards[junction_id] = 0.7 * global_reward + 0.3 * local_reward
                except Exception:
                    rewards[junction_id] = 0.0
            else:
                local_wait = self._mock_state[junction_id]["queue"]
                local_vehicles = max(1.0, self._mock_state[junction_id]["vehicles"])
                local_reward = -local_wait / local_vehicles
                rewards[junction_id] = 0.7 * global_reward + 0.3 * local_reward
        
        return rewards
    
    def _set_traffic_light_phase(self, junction_id: str, phase: int):
        if not self.mock:
            num_phases = traci.trafficlight.getCompleteRedYellowGreenDefinition(junction_id)[0].phases
            phase = phase % len(num_phases)
            traci.trafficlight.setPhase(junction_id, phase)
        else:
            self._mock_phase[junction_id] = int(phase) % 4
    
    def get_info(self) -> Dict[str, Any]:
        if not self.mock:
            try:
                total_vehicles = traci.vehicle.getIDCount()
                departed = traci.simulation.getDepartedNumber()
                arrived = traci.simulation.getArrivedNumber()
                return {
                    "total_vehicles": total_vehicles,
                    "departed": departed,
                    "arrived": arrived,
                    "step": self.current_step,
                }
            except Exception:
                return {}
        else:
            return {
                "total_vehicles": int(sum(self._mock_state[n]["vehicles"] for n in self._mock_state)),
                "departed": 0,
                "arrived": 0,
                "step": self.current_step,
            }
    
    def get_graph_adjacency(self) -> np.ndarray:
        nodes = sorted(list(self.traffic_graph.nodes()))
        n = len(nodes)
        adj = np.zeros((n, n), dtype=np.float32)
        
        node_to_idx = {node: i for i, node in enumerate(nodes)}
        
        for u, v in self.traffic_graph.edges():
            if u in node_to_idx and v in node_to_idx:
                adj[node_to_idx[u], node_to_idx[v]] = 1.0
        
        return adj
    
    def close(self):
        if not self.mock:
            if traci.isLoaded():
                traci.close()
    
    def __enter__(self):
        self.start_simulation()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
