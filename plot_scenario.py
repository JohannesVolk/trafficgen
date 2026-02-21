#!/usr/bin/env python
import matplotlib.pyplot as plt
import networkx as nx
import random
import numpy as np

from metadrive.scenario.utils import read_scenario_data
from metadrive.scenario.scenario_description import ScenarioDescription as SD
from tqdm import tqdm 
from trafficgen.utils.trans20 import RoadLineType

class ScenarioGraphGenerator:
    DEFAULT_CONFIG = {
        'track_to_map_percentile': 1,
        'track_to_map_edges': 5,
        'map_to_map_percentile': 1,
        'map_to_map_edges': 1,
        'map_to_map_nodes_to_process_percent': 1,
        'post_process_N': 3,
        'track_to_track_percentile': 1,
        'track_to_track_edges': 0,  # Default to 0 to match old behavior
        'track_node_drop_probability': 0.5,
    }

    def __init__(self, config=None):
        if config is None:
            config = {}
        self.config = self.DEFAULT_CONFIG.copy()
        self.config.update(config)

    def generate_graph_and_plots(self, map_features, tracks_data, i):
        """Main method to orchestrate the graph generation and plotting."""
        print(f"--- Generating graphs for Scenario {i} ---")
        G_before = self._build_graph(map_features, tracks_data)
        
        self.print_graph_statistics(G_before, "Before Processing")
        self._draw_graph(G_before, "before", i)
        
        G_after = self._postprocess_graph(G_before.copy()) # Use a copy!
        
        self.print_graph_statistics(G_after, "After Processing")
        self._draw_graph(G_after, "after", i)

    def _build_graph(self, map_features, tracks_data):
        """Constructs the full graph by calling helper methods."""
        G = nx.Graph()
        
        map_nodes_coords = self._add_map_features(G, map_features)
        track_nodes_coords = self._add_tracks(G, tracks_data)

        self._connect_map_polylines(G, map_features)
        self._connect_track_polylines(G, tracks_data)
        
        self._connect_track_to_map(G, track_nodes_coords, map_nodes_coords)
        self._connect_map_to_map(G, map_nodes_coords)
        self._connect_track_to_track(G, track_nodes_coords)

        return G

    def _add_map_features(self, G, map_features):
        map_nodes_coords = []
        for feature_id, feature_data in map_features.items():
            if "polyline" in feature_data:
                for point in feature_data["polyline"]:
                    node = tuple(point[:2])
                    if node not in map_nodes_coords:
                        map_nodes_coords.append(node)
        G.add_nodes_from(map_nodes_coords, type='map_feature')
        return map_nodes_coords

    def _add_tracks(self, G, tracks_data):
        track_nodes_coords = []
        drop_prob = self.config.get('track_node_drop_probability', 0.0)
        for track_id, track_data in tracks_data.items():
            if "state" in track_data and "position" in track_data["state"]:
                positions = track_data["state"]["position"]
                valid_indices = track_data["state"]["valid"].astype(bool) if "valid" in track_data["state"] else np.ones(len(positions), dtype=bool)
                track_polyline = positions[valid_indices][:, :2]
                for point in track_polyline:
                    if random.random() < drop_prob:
                        continue
                    
                    node = tuple(point)
                    if not G.has_node(node):
                        G.add_node(node, type='track', track_id=track_id)
                    
                    if node not in track_nodes_coords:
                        track_nodes_coords.append(node)
        return track_nodes_coords

    def _connect_map_polylines(self, G, map_features):
        for feature_id, feature_data in map_features.items():
            if "polyline" in feature_data:
                polyline = feature_data["polyline"]
                for i in range(1, len(polyline)):
                    G.add_edge(tuple(polyline[i-1][:2]), tuple(polyline[i][:2]), weight=[random.random() for _ in range(10)], type='map_feature')

    def _connect_track_polylines(self, G, tracks_data):
        for track_id, track_data in tracks_data.items():
            if "state" in track_data and "position" in track_data["state"]:
                positions = track_data["state"]["position"]
                valid_indices = track_data["state"]["valid"].astype(bool) if "valid" in track_data["state"] else np.ones(len(positions), dtype=bool)
                track_polyline = positions[valid_indices][:, :2]
                for i in range(1, len(track_polyline)):
                    u, v = tuple(track_polyline[i-1]), tuple(track_polyline[i])
                    if G.has_node(u) and G.has_node(v):
                        G.add_edge(u, v, weight=[random.random() for _ in range(10)], type='track')

    def _connect_track_to_map(self, G, track_nodes_coords, map_nodes_coords):
        if not map_nodes_coords: return
        map_nodes_np = np.array(map_nodes_coords)
        for track_node in tqdm(track_nodes_coords, desc="Connecting track to map"):
            track_node_np = np.array(track_node)
            distances = np.linalg.norm(map_nodes_np - track_node_np, axis=1)
            proximity_threshold = np.percentile(distances, self.config['track_to_map_percentile'])
            nearby_map_nodes_indices = np.where(distances <= proximity_threshold)[0]
            nearby_map_nodes = [map_nodes_coords[i] for i in nearby_map_nodes_indices]
            
            num_edges = self.config['track_to_map_edges']
            if len(nearby_map_nodes) >= num_edges:
                nodes_to_connect = random.sample(nearby_map_nodes, num_edges)
            else:
                nodes_to_connect = nearby_map_nodes
            for map_node in nodes_to_connect:
                G.add_edge(track_node, map_node, weight=[random.random() for _ in range(10)], type='track_to_map')

    def _connect_map_to_map(self, G, map_nodes_coords):
        if len(map_nodes_coords) <= 1: return
        map_nodes_np = np.array(map_nodes_coords)
        
        num_nodes_to_process = max(1, int(self.config['map_to_map_nodes_to_process_percent'] * len(map_nodes_coords)))
        process_indices = random.sample(range(len(map_nodes_coords)), num_nodes_to_process)
        
        added_edges = set()
        for i in tqdm(process_indices, desc="Connecting map to map"):
            current_node = map_nodes_coords[i]
            current_node_np = map_nodes_np[i]
            other_indices = [j for j in range(len(map_nodes_coords)) if j != i]
            if not other_indices: continue

            other_nodes_np = map_nodes_np[other_indices]
            distances = np.linalg.norm(other_nodes_np - current_node_np, axis=1)
            if distances.size == 0: continue

            proximity_threshold = np.percentile(distances, self.config['map_to_map_percentile'])
            nearby_indices = np.where(distances <= proximity_threshold)[0]
            nearby_original_indices = [other_indices[idx] for idx in nearby_indices]
            nearby_nodes = [map_nodes_coords[idx] for idx in nearby_original_indices]

            num_edges = self.config['map_to_map_edges']
            if len(nearby_nodes) > num_edges:
                nodes_to_connect = random.sample(nearby_nodes, num_edges)
            else:
                nodes_to_connect = nearby_nodes

            for node_to_connect in nodes_to_connect:
                edge = tuple(sorted((current_node, node_to_connect)))
                if edge not in added_edges:
                    G.add_edge(current_node, node_to_connect, weight=[random.random() for _ in range(10)], type='map_to_map')
                    added_edges.add(edge)

    def _connect_track_to_track(self, G, track_nodes_coords):
        num_edges = self.config.get('track_to_track_edges', 0)
        if num_edges <= 0 or len(track_nodes_coords) <= 1:
            return

        track_nodes_np = np.array(track_nodes_coords)
        added_edges = set()

        for i in tqdm(range(len(track_nodes_coords)), desc="Connecting track to track"):
            current_node = track_nodes_coords[i]
            current_node_np = track_nodes_np[i]
            other_indices = [j for j in range(len(track_nodes_coords)) if j != i]
            if not other_indices: continue

            other_nodes_np = track_nodes_np[other_indices]
            distances = np.linalg.norm(other_nodes_np - current_node_np, axis=1)
            if distances.size == 0: continue
            
            proximity_threshold = np.percentile(distances, self.config['track_to_track_percentile'])
            nearby_indices = np.where(distances <= proximity_threshold)[0]
            nearby_original_indices = [other_indices[idx] for idx in nearby_indices]
            nearby_nodes = [track_nodes_coords[idx] for idx in nearby_original_indices]
            
            if len(nearby_nodes) > num_edges:
                nodes_to_connect = random.sample(nearby_nodes, num_edges)
            else:
                nodes_to_connect = nearby_nodes

            for node_to_connect in nodes_to_connect:
                edge = tuple(sorted((current_node, node_to_connect)))
                if edge not in added_edges and not G.has_edge(current_node, node_to_connect):
                    G.add_edge(current_node, node_to_connect, weight=[random.random() for _ in range(10)], type='track_to_track')
                    added_edges.add(edge)

    def _postprocess_graph(self, G):
        N = self.config['post_process_N']
        track_nodes = [n for n, attr in G.nodes(data=True) if attr.get('type') == 'track']
        if not track_nodes:
            print("No track nodes found. Skipping graph postprocessing.")
            return G

        reachable_nodes = set()
        for source_node in tqdm(track_nodes, desc="Finding reachable nodes"):
            paths = nx.single_source_shortest_path_length(G, source_node, cutoff=N)
            reachable_nodes.update(paths.keys())

        nodes_to_remove = [n for n, attr in G.nodes(data=True) if attr.get('type') == 'map_feature' and n not in reachable_nodes]
        G.remove_nodes_from(nodes_to_remove)
        print(f"Postprocessed graph: Removed {len(nodes_to_remove)} unreachable map nodes.")
        return G

    def _draw_graph(self, G, file_suffix, i):
        fig, ax = plt.subplots(figsize=(20, 20), dpi=150)
        pos = {node: node for node in G.nodes()}
        
        node_types = {'map_feature': 'black', 'track': 'blue'}
        for n_type, color in node_types.items():
            nodelist = [n for n, attr in G.nodes(data=True) if attr.get('type') == n_type]
            nx.draw_networkx_nodes(G, pos, nodelist=nodelist, ax=ax, node_size=0.1, node_color=color, label=f'{n_type.replace("_", " ").title()} Nodes')

        edge_types = {
            'map_feature': ('black', 0.5, 'solid'),
            'track': ('green', 0.42, 'solid'),
            'track_to_map': ('red', 0.1, 'dashed'),
            'map_to_map': ('green', 0.3, 'dashed'),
            'track_to_track': ('purple', 0.2, 'dotted'),
        }
        for e_type, (color, width, style) in edge_types.items():
            edgelist = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('type') == e_type]
            nx.draw_networkx_edges(G, pos, edgelist=edgelist, ax=ax, edge_color=color, width=width, style=style, alpha=0.6, label=f'{e_type.replace("_", " ").title()} Edges')

        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_title(f"Scenario Map Graph with Tracks ({file_suffix})")
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True)
        leg = ax.legend(fontsize=20, markerscale=80, handlelength=5)
        for line in leg.get_lines():
            line.set_linewidth(2.5)

        plt.savefig(f"graphplots/scenario_map_graph_{i}_{file_suffix}.png")
        plt.close(fig)

    def print_graph_statistics(self, G, graph_name="Graph"):
        """Calculates and prints various statistics for the given graph."""
        print(f"\n--- Statistics for {graph_name} ---")

        # Node counts
        node_counts = {}
        for _, data in G.nodes(data=True):
            node_type = data.get('type', 'unknown')
            node_counts[node_type] = node_counts.get(node_type, 0) + 1
        
        print(f"Total Nodes: {G.number_of_nodes()}")
        if node_counts:
            for n_type, count in sorted(node_counts.items()):
                print(f"  - {n_type.title()} Nodes: {count}")

        # Edge counts
        edge_counts = {}
        for _, _, data in G.edges(data=True):
            edge_type = data.get('type', 'unknown')
            edge_counts[edge_type] = edge_counts.get(edge_type, 0) + 1

        print(f"Total Edges: {G.number_of_edges()}")
        if edge_counts:
            for e_type, count in sorted(edge_counts.items()):
                print(f"  - {e_type.replace('_', ' ').title()} Edges: {count}")

        # Other graph metrics
        if G.number_of_nodes() > 0:
            print("Graph Metrics:")
            # Density
            density = nx.density(G)
            print(f"  - Density: {density:.6f}")

            # Connected components
            num_components = nx.number_connected_components(G)
            print(f"  - Number of Connected Components: {num_components}")
            if num_components > 1:
                largest_cc = max(nx.connected_components(G), key=len)
                print(f"    - Size of Largest Component: {len(largest_cc)} nodes")

            # Degree statistics
            degrees = [d for n, d in G.degree()]
            if degrees:
                print("  - Degree Stats:")
                print(f"    - Min: {np.min(degrees)}")
                print(f"    - Max: {np.max(degrees)}")
                print(f"    - Mean: {np.mean(degrees):.2f}")
        
        print("--- End of Statistics ---\n")

    @staticmethod
    def preprocess_scenario_data(raw_scenario_data):
        processed_map_features = {}
        lane_data = raw_scenario_data['lane']
        unique_ids = np.unique(lane_data[:, 3])
        for feature_id in unique_ids:
            feature_rows = lane_data[lane_data[:, 3] == feature_id]
            polyline = feature_rows[:, :2]
            feature_type = feature_rows[0, 2] 
            processed_map_features[str(int(feature_id))] = {"polyline": polyline.tolist(), "type": feature_type}

        processed_tracks_data = {}
        all_agent_data = raw_scenario_data['all_agent']
        num_time_steps, num_agents = all_agent_data.shape[0], all_agent_data.shape[1]
        for agent_idx in range(num_agents):
            agent_track_data = all_agent_data[:, agent_idx, :]
            positions = agent_track_data[:, :2]
            valid = agent_track_data[:, 8].astype(bool)
            agent_id = str(agent_idx) 
            processed_tracks_data[agent_id] = {"state": {"position": positions, "valid": valid}}
        
        return processed_map_features, processed_tracks_data

if __name__ == '__main__':
    # Example configuration
    config = {
        'map_to_map_edges': 2,
        'track_to_map_edges': 5,
        'map_to_map_nodes_to_process_percent': 1,
        'post_process_N': 2,
        'track_to_track_edges': 2, # Enable new feature
        'track_node_drop_probability': 0.1,
    }
    graph_generator = ScenarioGraphGenerator(config=config)

    for i in tqdm(range(1, 16)):
        file_path = f"/home/johannes/thesis/trafficgen/data/waymo_processed_scenarios/{i}.pkl" 
        # file_path = "/home/johannes/thesis/trafficgen/data/trafficgen_result/0.pkl" 


        scenario_data = read_scenario_data(file_path)
        
        if isinstance(scenario_data, SD):
            final_map_features, final_tracks_data = scenario_data.get(SD.MAP_FEATURES, {}), scenario_data.get(SD.TRACKS, {})
            if not final_map_features:
                 final_map_features, final_tracks_data = ScenarioGraphGenerator.preprocess_scenario_data(scenario_data)
        else:
            print(f"Loaded data from {file_path}. Preprocessing...")
            final_map_features, final_tracks_data = ScenarioGraphGenerator.preprocess_scenario_data(scenario_data)

        graph_generator.generate_graph_and_plots(final_map_features, final_tracks_data, i)
    