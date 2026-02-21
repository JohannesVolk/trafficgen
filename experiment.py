#!/usr/bin/env python
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from pathlib import Path

# Set headless mode for rendering
os.environ['SDL_VIDEODRIVER'] = 'dummy'

from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.policy.idm_policy import IDMPolicy
from plot_scenario import ScenarioGraphGenerator 

# ==========================================
# Configuration
# ==========================================
OUTPUT_DIR = Path("graphplots")
USE_SCENARIO_ENV = False  # Toggle between ScenarioEnv and MetaDriveEnv
RENDER_GIF = True 

NUM_EPISODES = 4
SIMULATION_STEPS = 256 
WARMUP_STEPS = 128 

CONFIG_GRAPH = {
    'map_to_map_edges': 2,
    'track_to_map_edges': 5,
    'map_to_map_nodes_to_process_percent': 1,
    'post_process_N': 2,
    'track_to_track_edges': 2,
    'track_node_drop_probability': 0.1,
}

# ==========================================
# Environment Setup
# ==========================================
def setup_environment():
    if USE_SCENARIO_ENV:
        # Simplified: MetaDrive handles internal assets automatically
        return ScenarioEnv(dict(start_scenario_index=0, num_scenarios=NUM_EPISODES, lidar=dict(num_lasers=0, distance=0),))
    else:
        return MetaDriveEnv(dict(num_scenarios=100, map="CC", start_seed=0))

def extract_map_features(env):
    map_features = {}
    for lane in env.current_map.road_network.get_all_lanes():
        lane_id = str(lane.id)
        lane_type = getattr(lane, 'lane_type', getattr(lane, 'metadrive_type', 'UNKNOWN'))
        map_features[lane_id] = {
            "polyline": lane.get_polyline().tolist(), 
            "type": lane_type
        }
    return map_features

# ==========================================
# Main Simulation
# ==========================================
def main():    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = setup_environment()
    graph_generator = ScenarioGraphGenerator(config=CONFIG_GRAPH)
    
    try:
        for i in tqdm(range(NUM_EPISODES), desc="Processing Episodes"):
            # Reset logic (Works for both envs)
            env.reset(seed=i) 
            
            # Setup Policy
            ego_policy = IDMPolicy(control_object=env.vehicle, random_seed=i)
            raw_tracks = {}
            frames = []

            # Simulation Loop
            for step_i in tqdm(range(WARMUP_STEPS + SIMULATION_STEPS)):
                action = ego_policy.act()
                env.step(action)
                
                if step_i >= WARMUP_STEPS:
                    # Record positions
                    for v_id, vehicle in env.engine.traffic_manager.spawned_objects.items():
                        aid = str(v_id)
                        if aid not in raw_tracks: raw_tracks[aid] = []
                        raw_tracks[aid].append(vehicle.position.tolist())

                    if RENDER_GIF:
                        frame = env.render(mode="top_down", scaling=4, screen_size=(1200, 1200))
                        frames.append(frame)

            # Map features must be extracted per episode for ScenarioEnv
            map_features = extract_map_features(env)
            
            # Saving Results
            if RENDER_GIF and frames:
                gif_name = f"env_{'scenario' if USE_SCENARIO_ENV else 'sim'}_{i}.gif"
                imgs = [Image.fromarray(f) for f in frames]
                imgs[0].save(OUTPUT_DIR / gif_name, save_all=True, append_images=imgs[1:], duration=50, loop=0)

            # Graph Processing
            tracks_data = {
                aid: {"state": {"position": np.array(pos), "valid": np.ones(len(pos), dtype=bool)}}
                for aid, pos in raw_tracks.items() if len(pos) > 10
            }
            
            graph_generator.generate_graph_and_plots(map_features, tracks_data, i=i)

            
    finally:
        env.close()
        print(f"\nCompleted. Data in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()