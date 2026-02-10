#!/usr/bin/env python
import matplotlib.pyplot as plt
import networkx as nx # Import networkx
import random # Needed for mock weights
import numpy as np # Added for track plotting (astype(bool))

# from metadrive.envs.scenario_env import ScenarioOnlineEnv # Not used for direct plotting
# from metadrive.utils.draw_top_down_map # Not used for direct plotting
from metadrive.scenario.utils import read_scenario_data
from metadrive.scenario.scenario_description import ScenarioDescription as SD # Needed for SD.DATASET and SD.MAP_FEATURES
from tqdm import tqdm 

# Imports for OpenDrive conversion
from metadrive.utils.opendrive.map_load import load_opendrive_map
from metadrive.utils.opendrive.elements.geometry import Line, Arc
from metadrive.type import MetaDriveType


def read_opendrive_map_to_metadrive_format(xodr_file_path):
    """
    Reads an OpenDrive .xodr file and converts its road network into a MetaDrive-compatible
    scenario data dictionary, focusing on map features (polylines).

    Args:
        xodr_file_path (str): Path to the OpenDrive .xodr file.

    Returns:
        dict: A dictionary mimicking MetaDrive's scenario_data format, containing
              metadata and map_features.
    """
    opendrive_map = load_opendrive_map(xodr_file_path)
    
    print(opendrive_map.roads)
    if not opendrive_map:
        raise ValueError(f"Failed to load OpenDrive map from {xodr_file_path}")

    map_features = {}
    feature_id_counter = 0
    ARC_SEGMENT_LENGTH = 1.0 # meters

    for road in opendrive_map.roads:
        for geometry in road.planView._geometries:
            points = []
            if isinstance(geometry, Line):
                start_x, start_y = geometry.start_position
                end_x = start_x + np.cos(geometry.heading) * geometry.length
                end_y = start_y + np.sin(geometry.heading) * geometry.length
                points.append([start_x, start_y])
                points.append([end_x, end_y])
            elif isinstance(geometry, Arc):
                # Approximate arc with line segments
                num_segments = max(2, int(geometry.length / ARC_SEGMENT_LENGTH)) # At least 2 segments
                
                # Parameters for the arc
                curvature = geometry.curvature
                radius = 1.0 / curvature if curvature != 0 else float('inf')
                start_heading = geometry.heading
                start_pos = geometry.start_position

                # Calculate the center of the circle for the arc
                # This logic is derived from how OpenDrive arcs are typically handled:
                # The center of the circle can be found by moving perpendicular from the start point
                # by the radius. The direction of movement depends on the sign of curvature.
                if curvature != 0:
                    # Angle perpendicular to start_heading, adjusting for curvature direction
                    perp_angle = start_heading + (np.pi / 2.0 if curvature > 0 else -np.pi / 2.0)
                    center_x = start_pos[0] + radius * np.cos(perp_angle)
                    center_y = start_pos[1] + radius * np.sin(perp_angle)
                    center = np.array([center_x, center_y])
                else: # Fallback to straight line approximation if curvature is 0
                    num_segments = 2 # Ensure at least two points for a line
                    
                # Calculate points along the arc
                for i in range(num_segments + 1):
                    s_offset = i * (geometry.length / num_segments)
                    
                    if curvature == 0: # Treat as a straight line if curvature is zero
                        x = start_pos[0] + s_offset * np.cos(start_heading)
                        y = start_pos[1] + s_offset * np.sin(start_heading)
                    else:
                        # Determine the angle from the center to the start of the arc
                        # This involves finding the angle of the vector from center to start_pos
                        angle_to_start = np.arctan2(start_pos[1] - center[1], start_pos[0] - center[0])
                        
                        # Calculate the angular displacement for the current s_offset
                        # The total angle covered by the arc is length * curvature
                        angular_displacement = curvature * s_offset
                        
                        # Calculate the current point's angle from the center
                        current_angle = angle_to_start + angular_displacement
                        
                        # Point on circle relative to origin
                        x = center[0] + radius * np.cos(current_angle)
                        y = center[1] + radius * np.sin(current_angle)
                    points.append([x, y])
            else:
                # Skip unsupported geometry types for now
                continue

            if points:
                map_features[f"road_geometry_{feature_id_counter}"] = {
                    "polyline": points,
                    "type": MetaDriveType.LANE_SURFACE_STREET # Default type, can be refined if needed
                }
                feature_id_counter += 1

    scenario_data = {
        SD.METADATA: {
            SD.DATASET: "OpenDrive",
            "coordinate": "metadrive", # Assuming MetaDrive coordinate system post-conversion
            "scenario_id": xodr_file_path,
        },
        SD.MAP_FEATURES: map_features,
        SD.TRACKS: {} # No track data in raw OpenDrive maps
    }
    return scenario_data



if __name__ == '__main__':
    # Load the scenario from the pkl file
    file_path = "/home/johannes/thesis/trafficgen/trafficgen/traffic_generator/output/scene_pkl/0.pkl"
    open_drive_path = "/home/johannes/thesis/trafficgen/basemaps/opendrive/0_superc/superc.xodr"
    
    scenario_data = read_scenario_data(file_path)
    scenario_data = read_opendrive_map_to_metadrive_format(open_drive_path)

    print(scenario_data)
    exit()
    # Add missing 'dataset' key to metadata for compatibility with ScenarioMapManager
    if SD.DATASET not in scenario_data[SD.METADATA]: # Use SD.DATASET for robustness
        scenario_data[SD.METADATA][SD.DATASET] = 'metadrive' # Use SD.DATASET for robustness

    # Define helper function to create and draw a NetworkX graph from map features
    def create_and_draw_graph_from_map_features(map_features, tracks_data):
        """
        Creates a NetworkX graph from map features and draws it,
        then overlays track data.
        """
        G = nx.Graph()

        # Step 1: Collect all map nodes and track nodes
        map_nodes_coords = []
        for feature_id, feature_data in map_features.items():
            if "polyline" in feature_data:
                for point in feature_data["polyline"]:
                    node = tuple(point[:2])
                    if node not in map_nodes_coords:
                        map_nodes_coords.append(node)
        G.add_nodes_from(map_nodes_coords, type='map_feature')

        track_nodes_coords = []
        for track_id, track_data in tracks_data.items():
            if "state" in track_data and "position" in track_data["state"]:
                positions = track_data["state"]["position"]
                valid_indices = track_data["state"]["valid"].astype(bool) if "valid" in track_data["state"] else np.ones(len(positions), dtype=bool)
                track_polyline = positions[valid_indices][:, :2]

                for point in track_polyline:
                    node = tuple(point)
                    if node not in track_nodes_coords:
                        G.add_node(node, type='track', track_id=track_id)
                        track_nodes_coords.append(node)

        # Step 2: Add edges within map polylines
        for feature_id, feature_data in map_features.items():
            if "polyline" in feature_data:
                polyline = feature_data["polyline"]
                for i in range(1, len(polyline)):
                    G.add_edge(tuple(polyline[i-1][:2]), tuple(polyline[i][:2]), weight=[random.random() for _ in range(10)], type='map_feature')

        # Step 3: Add edges within tracks
        for track_id, track_data in tracks_data.items():
            if "state" in track_data and "position" in track_data["state"]:
                positions = track_data["state"]["position"]
                valid_indices = track_data["state"]["valid"].astype(bool) if "valid" in track_data["state"] else np.ones(len(positions), dtype=bool)
                track_polyline = positions[valid_indices][:, :2]
                for i in range(1, len(track_polyline)):
                    G.add_edge(tuple(track_polyline[i-1]), tuple(track_polyline[i]), weight=[random.random() for _ in range(10)], type='track')

        # Step 4: Add edges between track nodes and nearby map nodes
        if map_nodes_coords: # Proceed only if there are map nodes
            map_nodes_np = np.array(map_nodes_coords)
            for track_node in tqdm(track_nodes_coords, desc="Connecting track nodes to map nodes"):
                track_node_np = np.array(track_node)
                distances = np.linalg.norm(map_nodes_np - track_node_np, axis=1)
                
                # Calculate the 1st percentile distance
                proximity_threshold = np.percentile(distances, 1)
                
                # Find nearby map nodes
                nearby_map_nodes_indices = np.where(distances <= proximity_threshold)[0]
                nearby_map_nodes = [map_nodes_coords[i] for i in nearby_map_nodes_indices]
                
                # Randomly connect to 5 of them
                if len(nearby_map_nodes) >= 5:
                    nodes_to_connect = random.sample(nearby_map_nodes, 5)
                else:
                    nodes_to_connect = nearby_map_nodes

                for map_node in nodes_to_connect:
                    G.add_edge(track_node, map_node, weight=[random.random() for _ in range(10)], type='track_to_map')

        # Step 5: Add map to map edges (randomly selected for 10% of nodes, 1 connection to 1st percentile proximity)
        if map_nodes_coords and len(map_nodes_coords) > 1:
            map_nodes_np = np.array(map_nodes_coords)
            
            # Select 10% of map nodes to process
            num_map_nodes_to_process = max(1, int(0.5 * len(map_nodes_coords))) # Ensure at least 1 node
            map_nodes_to_process_indices = random.sample(range(len(map_nodes_coords)), num_map_nodes_to_process)
            
            added_map_to_map_edges = set()

            for i in tqdm(map_nodes_to_process_indices, desc="Connecting selected map nodes to other map nodes"):
                current_map_node = map_nodes_coords[i]
                current_map_node_np = map_nodes_np[i]

                # Calculate distances from current_map_node to all *other* map nodes
                # Exclude itself from potential connections.
                other_map_nodes_indices = [j for j in range(len(map_nodes_coords)) if j != i]
                if not other_map_nodes_indices:
                    continue # No other nodes to connect to

                other_map_nodes_np = map_nodes_np[other_map_nodes_indices]
                distances_to_others = np.linalg.norm(other_map_nodes_np - current_map_node_np, axis=1)
                
                # Calculate the 1st percentile distance for these distances
                # Ensure distances_to_others is not empty
                if distances_to_others.size > 0:
                    proximity_threshold = np.percentile(distances_to_others, 1)
                else:
                    continue # No distances to compute percentile from

                # Find nearby map nodes within this threshold
                nearby_map_nodes_in_others_indices = np.where(distances_to_others <= proximity_threshold)[0]
                
                # Map these indices back to the original map_nodes_coords
                nearby_map_nodes_original_indices = [other_map_nodes_indices[idx] for idx in nearby_map_nodes_in_others_indices]
                nearby_map_nodes = [map_nodes_coords[idx] for idx in nearby_map_nodes_original_indices]
                
                # If there are nearby nodes, randomly select one to connect to
                if nearby_map_nodes:
                    node_to_connect = random.choice(nearby_map_nodes)
                    
                    # Ensure edge is added only once (e.g., (A,B) not (B,A))
                    edge = tuple(sorted((current_map_node, node_to_connect)))
                    if edge not in added_map_to_map_edges:
                        G.add_edge(current_map_node, node_to_connect, weight=[random.random() for _ in range(10)], type='map_to_map')
                        added_map_to_map_edges.add(edge)
        # Drawing part
        fig, ax = plt.subplots(figsize=(30, 30), dpi = 300) # Create figure and axes
        pos = {node: node for node in G.nodes()}
        
        map_nodes = [n for n, attr in G.nodes(data=True) if attr.get('type') == 'map_feature']
        track_nodes = [n for n, attr in G.nodes(data=True) if attr.get('type') == 'track']
        
        map_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('type') == 'map_feature']
        track_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('type') == 'track']
        track_to_map_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('type') == 'track_to_map']
        map_to_map_edges = [(u, v) for u, v, attr in G.edges(data=True) if attr.get('type') == 'map_to_map'] # New edge type

        nx.draw_networkx_nodes(G, pos, nodelist=map_nodes, ax=ax, node_size=0.1, node_color='black', label='Map Feature Nodes')
        nx.draw_networkx_nodes(G, pos, nodelist=track_nodes, ax=ax, node_size=0.1, node_color='blue', label='Track Nodes')
        
        nx.draw_networkx_edges(G, pos, edgelist=map_edges, ax=ax, edge_color='black', width=0.5, label='Map Feature Edges')
        nx.draw_networkx_edges(G, pos, edgelist=track_edges, ax=ax, edge_color='green', width=0.42, alpha=1, label='Track Edges')
        nx.draw_networkx_edges(G, pos, edgelist=track_to_map_edges, ax=ax, edge_color='red', width=0.1, alpha=0.6, style='dashed', label='Track to Map Edges')
        nx.draw_networkx_edges(G, pos, edgelist=map_to_map_edges, ax=ax, edge_color='green', width=0.3, alpha=0.6, style='dashed', label='Map to Map Edges') # New edges
        
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.set_title("Scenario Map Graph with Tracks (NetworkX)")
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True)
        # Create legend with increased fontsize, markerscale, and handlelength
        leg = ax.legend(fontsize=20, markerscale=80, handlelength=5)
        # Increase linewidth for legend edges
        for line in leg.get_lines():
            line.set_linewidth(2.5)
    
    # Create and draw the graph from map features and tracks
    create_and_draw_graph_from_map_features(scenario_data[SD.MAP_FEATURES], scenario_data[SD.TRACKS])

    plt.savefig("scenario_map_graph.png")
    
    # Display the plot

    # The ScenarioOnlineEnv part is no longer needed for direct feature plotting, so it's commented out.
    # env = ScenarioOnlineEnv(
    #     config=dict(
    #         store_map=False,
    #     )
    # )
    # env.set_scenario(scenario_data)
    # env.reset()
    # env.close() # Close environment if it was initialized.