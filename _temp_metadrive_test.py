import os
import argparse
from metadrive.engine.asset_loader import AssetLoader
from metadrive.envs.scenario_env import ScenarioEnv
import numpy as np

# Set up asset loader path if not already set
if not AssetLoader.asset_path:
    AssetLoader.asset_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "metadrive", "assets"
    )

def load_metadrive_scenario(scenario_id=0, data_source="waymo"):
    """
    Loads a MetaDrive scenario using ScenarioEnv and extracts data
    to match the structure of the original pickled scenarios.
    """
    asset_path = AssetLoader.asset_path
    cfg = {
        "use_render": False,
        "data_directory": AssetLoader.file_path(asset_path, data_source, unix_style=False),
        "num_scenarios": 1,
        "start_scenario_index": scenario_id,
        "sequential_seed": True,
        # Potentially increase episode length to get longer trajectories if needed
        "horizon": 250 # Example: 25 seconds at 10 Hz
    }

    env = None
    extracted_scenario_data = None
    try:
        env = ScenarioEnv(cfg)
        obs, info = env.reset()

        if hasattr(env.engine, 'map_manager') and hasattr(env.engine.map_manager, 'current_map'):
            current_map = env.engine.map_manager.current_map
            
            # 1. Extract 'map_features'
            # current_map.map_data contains parsed information, which should be sufficient.
            map_features = current_map.map_data # This is a dictionary
            
            # 2. Extract 'tracks' (agent trajectories)
            tracks = {}
            # Need to run the environment for a few steps to collect trajectories
            # The scenario env automatically provides replay data for agents.
            # I can access agent history via env.agent_manager.active_agents or env.vehicles
            # The 'info' dictionary after a step usually contains agent-specific info.
            
            # For now, let's just get the initial state and assume the 'tracks'
            # will be a time-series of states.
            
            # To get full trajectories, I need to run env.step() multiple times.
            # I'll store states for each agent.
            
            agent_trajectories = {}
            for agent_id in env.agents.keys():
                agent_trajectories[agent_id] = []
            
            # Collect data for a few steps
            for t in range(cfg["horizon"]):
                actions = {agent_id: [0.0, 0.0] for agent_id in env.agents.keys()} # No-op actions
                # If using ReplayEgoCarPolicy, actions are ignored for replay agents
                obs, reward, terminated, truncated, info = env.step(actions)
                
                for agent_id, agent_obj in env.vehicles.items():
                    # Simplified state: position, heading, speed
                    agent_trajectories[agent_id].append({
                        'position': agent_obj.position.tolist(), # Convert to list for easier serialization
                        'heading': agent_obj.heading,
                        'speed': agent_obj.speed,
                        'valid': True # Assuming agent is valid
                    })
                if terminated["__all__"] or truncated["__all__"]:
                    break
            
            # Convert collected trajectories to a format similar to 'tracks'
            # The exact format of 'tracks' from 0.pkl is unknown, but typically it's a dict
            # where keys are agent IDs and values are list of states (time series).
            
            # The 'metadata' might also contain information like `sdc_id`.
            metadata = {
                "id": current_map.map_index,
                "sdc_id": None # Need to find the ego agent ID if any
            }
            if env.ego_id:
                metadata["sdc_id"] = env.ego_id

            extracted_scenario_data = {
                'id': f"{data_source}_{scenario_id}",
                'length': t + 1, # Number of steps collected
                'version': "MetaDrive_0.4.3", # Placeholder
                'dynamic_map_states': {}, # Complex, leaving as empty for now or extracting if simple
                'metadata': metadata,
                'tracks': agent_trajectories,
                'map_features': map_features
            }
            print(f"Successfully loaded scenario {extracted_scenario_data['id']} from MetaDrive.")
            
            print(f"Current map ID: {current_map.map_index}")
            print(f"Number of vehicles in scenario: {len(env.vehicles)}")
            print(f"Collected {extracted_scenario_data['length']} steps of trajectories.")

    finally:
        if env:
            env.close()
    return extracted_scenario_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario_id", type=int, default=0, help="ID of the scenario to load.")
    parser.add_argument("--data_source", type=str, default="waymo", choices=["waymo", "nuscenes"], help="Data source for scenarios.")
    args = parser.parse_args()

    loaded_scenario = load_metadrive_scenario(args.scenario_id, args.data_source)
    if loaded_scenario:
        print("\n--- Extracted Scenario Data (Partial) ---")
        print(f"Scenario ID: {loaded_scenario['id']}")
        print(f"Length (steps): {loaded_scenario['length']}")
        print(f"Number of agents in tracks: {len(loaded_scenario['tracks'])}")
        # print(f"Map Features Keys: {loaded_scenario['map_features'].keys()}")
        # You would then pass this 'loaded_scenario' to your traffic generation pipeline.
    else:
        print("Failed to load scenario.")