#!/usr/bin/env python
import os
import math
import pickle
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# Force headless mode for MetaDrive (Must be before importing metadrive)
os.environ["SDL_VIDEODRIVER"] = "dummy"

from metadrive.component.map.base_map import BaseMap
from metadrive.envs.marl_envs import MultiAgentRoundaboutEnv
from metadrive.policy.idm_policy import IDMPolicy
from metadrive.envs.safe_metadrive_env import SafeMetaDriveEnv 
from metadrive.component.map.pg_map import MapGenerateMethod
from metadrive.engine.engine_utils import close_engine

# ==========================================
# Configuration
# ==========================================
OUTPUT_DIR = Path("dataset_raw")
PLOT_DIR = Path("graph_visualizations")
STATS_PATH = PLOT_DIR / "graph_stats.png"

USE_MULTI_AGENT = False 
NUM_AGENTS = 2          

# Simulation Budget
TOTAL_EPISODES = 2**8 # ~4096
BATCH_SIZE = 8         # <--- Reuse Env for 8 episodes at a time
SIM_STEPS = 162
WARMUP = 32

RENDER_PLOT = True      # Save static graph plots
RENDER_GIF = True       # Enable GIF generation
RENDER_GIF_INTERVAL = 1 # Only save a GIF every N episodes to save disk/time

# Graph Extraction Constants
DIM_POLYLINE = 100
DIM_ROAD_META = 10
DIM_OBSTACLE = 30
DIST_THRESH = 50.0

# ==========================================
# Visualization & Helper Logic
# ==========================================

def _plot_roads_layer(ax, raw_map_data, cmap):
    road_centers = {}
    for i, (lane_id, lane_info) in enumerate(raw_map_data.items()):
        poly = np.array(lane_info["polyline"])
        color = cmap(i % 20)
        ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=2, alpha=0.2, zorder=1)
        center = np.mean(poly, axis=0)
        road_centers[i] = center
        ax.scatter(center[0], center[1], color=color, s=150, marker="s", edgecolors="black", zorder=5)
        ax.plot([center[0], poly[0, 0]], [center[1], poly[0, 1]], color=color, linestyle=":", alpha=0.3, zorder=2)
        ax.plot([center[0], poly[-1, 0]], [center[1], poly[-1, 1]], color=color, linestyle=":", alpha=0.3, zorder=2)
    return road_centers

def _plot_obstacles_layer(ax, graph_dict):
    obs_x = graph_dict["obstacle_x"]
    ax.scatter(obs_x[:, 0], obs_x[:, 1], color="#1f77b4", s=30, alpha=0.6, edgecolors="none", zorder=10)
    time_e = graph_dict["edge_index_time"]
    if time_e.shape[1] > 0:
        for k in range(time_e.shape[1]):
            u, v = time_e[0, k], time_e[1, k]
            ax.plot([obs_x[u, 0], obs_x[v, 0]], [obs_x[u, 1], obs_x[v, 1]], color="#1f77b4", alpha=0.3, linewidth=1, zorder=9)
    return obs_x

def save_scenario_plots(graph_dict, episode_idx, raw_map_data):
    # CRITICAL: Use Agg backend to prevent crashes in multiprocessing
    matplotlib.use('Agg') 
    
    cmap = plt.get_cmap("tab20")
    base_title = f"Episode {episode_idx} ({'Multi' if USE_MULTI_AGENT else 'Single'}-Agent)"
    
    h_road = mlines.Line2D([], [], color="gray", marker="s", linestyle="None", markersize=10, label="Road Node")
    
    # Plot 1: Roads
    fig1, ax1 = plt.subplots(figsize=(12, 12))
    _plot_roads_layer(ax1, raw_map_data, cmap)
    ax1.set_title(f"{base_title}: Road Network")
    ax1.legend(handles=[h_road], loc="upper right")
    ax1.axis("equal")
    fig1.savefig(PLOT_DIR / f"graph_{episode_idx}_1_roads.png", dpi=100, bbox_inches="tight")
    plt.close(fig1)

    # Plot 2: Vehicles & O2O
    fig2, ax2 = plt.subplots(figsize=(12, 12))
    obs_x = _plot_obstacles_layer(ax2, graph_dict)
    o2o = graph_dict["edge_index_o2o"]
    if o2o.shape[1] > 0:
        step = max(1, o2o.shape[1] // 2000)
        for k in range(0, o2o.shape[1], step):
            u, v = o2o[0, k], o2o[1, k]
            ax2.plot([obs_x[u, 0], obs_x[v, 0]], [obs_x[u, 1], obs_x[v, 1]], color="red", alpha=0.05, linewidth=0.5, zorder=8)
    ax2.set_title(f"{base_title}: Social Interactions")
    fig2.savefig(PLOT_DIR / f"graph_{episode_idx}_2_vehicles_o2o.png", dpi=100, bbox_inches="tight")
    plt.close(fig2)

    # Plot 3: Assignment
    fig3, ax3 = plt.subplots(figsize=(12, 12))
    road_centers = _plot_roads_layer(ax3, raw_map_data, cmap)
    _plot_obstacles_layer(ax3, graph_dict)
    o2r = graph_dict["edge_index_o2r"]
    if o2r.shape[1] > 0:
        for k in range(o2r.shape[1]):
            u, r_idx = o2r[0, k], o2r[1, k]
            ax3.plot([obs_x[u, 0], road_centers[r_idx][0]], [obs_x[u, 1], road_centers[r_idx][1]], color="green", alpha=0.15, linestyle="--", linewidth=1, zorder=11)
    ax3.set_title(f"{base_title}: Vehicle Assignments")
    fig3.savefig(PLOT_DIR / f"graph_{episode_idx}_3_map_assignment.png", dpi=100, bbox_inches="tight")
    plt.close(fig3)

def resample_polyline(points, target_n=100):
    points = np.array(points)
    if len(points) < 2: return np.zeros((target_n, 2))
    indices = np.linspace(0, len(points) - 1, target_n).astype(int)
    return points[indices]

def build_graph(env, tracks):
    graph = {}
    lanes = env.current_map.road_network.get_all_lanes()
    lane_id_map = {lane.index: i for i, lane in enumerate(lanes)}

    # 1. Road Nodes
    r_feats = []
    for l in lanes:
        p = resample_polyline(l.get_polyline(), DIM_POLYLINE).flatten()
        m = np.array([l.speed_limit / 100, l.width / 10] + [0] * (DIM_ROAD_META - 2))
        r_feats.append(np.concatenate([p, m]))
    graph["road_x"] = np.array(r_feats, dtype=np.float32)

    # 2. Obstacle Nodes
    o_feats, node_lookup = [], {}
    curr = 0
    for vid in sorted(tracks.keys()):
        for t, s in enumerate(tracks[vid]):
            f = np.zeros(DIM_OBSTACLE)
            f[:7] = s[:7] 
            f[28:30] = [math.sin(t / 10), math.cos(t / 10)]
            o_feats.append(f)
            node_lookup[(vid, t)] = curr
            curr += 1
    graph["obstacle_x"] = np.array(o_feats, dtype=np.float32)

    # 3. Edges (Time & Assignment)
    t_src, t_dst, t_attr = [], [], []
    o2r_src, o2r_dst, o2r_attr = [], [], []
    for (vid, t), idx in node_lookup.items():
        if (vid, t + 1) in node_lookup:
            t_src.append(idx); t_dst.append(node_lookup[(vid, t + 1)]); t_attr.append([1.0])
        l_key = tracks[vid][t][7]
        if l_key in lane_id_map:
            o2r_src.append(idx); o2r_dst.append(lane_id_map[l_key]); o2r_attr.append(np.zeros(5))

    graph["edge_index_time"] = np.array([t_src, t_dst], dtype=np.int64) if t_src else np.empty((2, 0), dtype=np.int64)
    graph["edge_attr_time"] = np.array(t_attr, dtype=np.float32) if t_attr else np.empty((0, 1), dtype=np.float32)
    graph["edge_index_o2r"] = np.array([o2r_src, o2r_dst], dtype=np.int64) if o2r_src else np.empty((2, 0), dtype=np.int64)
    graph["edge_attr_o2r"] = np.array(o2r_attr, dtype=np.float32) if o2r_attr else np.empty((0, 5), dtype=np.float32)

    # 4. Social Edges (O2O)
    o2o_src, o2o_dst, o2o_attr = [], [], []
    for t in range(SIM_STEPS + WARMUP):
        v_at_t = [v for v in tracks.keys() if t < len(tracks[v])]
        for i in range(len(v_at_t)):
            for j in range(i + 1, len(v_at_t)):
                id1, id2 = v_at_t[i], v_at_t[j]
                p1, p2 = np.array(tracks[id1][t][:2]), np.array(tracks[id2][t][:2])
                dist = np.linalg.norm(p1 - p2)
                if dist < DIST_THRESH:
                    idx1, idx2 = node_lookup[(id1, t)], node_lookup[(id2, t)]
                    o2o_src.extend([idx1, idx2]); o2o_dst.extend([idx2, idx1])
                    feat = np.zeros(14)
                    feat[0] = dist
                    feat[1:3] = p1 - p2
                    o2o_attr.extend([feat, -feat])

    graph["edge_index_o2o"] = np.array([o2o_src, o2o_dst], dtype=np.int64) if o2o_src else np.empty((2, 0), dtype=np.int64)
    graph["edge_attr_o2o"] = np.array(o2o_attr, dtype=np.float32) if o2o_attr else np.empty((0, 14), dtype=np.float32)
    
    return graph

# ==========================================
# Worker Function (Runs in Batch Mode)
# ==========================================
def process_batch(batch_tuple):
    """
    Worker process that initializes ONE environment and runs MULTIPLE episodes.
    batch_tuple: (start_seed, end_seed)
    """
    start_seed, end_seed = batch_tuple
    num_scenarios_in_batch = end_seed - start_seed

    # 1. Config: Set num_scenarios to match batch size to optimize map generation
    config = {
        "start_seed": start_seed,
        "num_scenarios": num_scenarios_in_batch, 
        "traffic_density": 0.1,
        "use_render": False,
        "traffic_mode": "basic",
        "map_config": {
            BaseMap.GENERATE_TYPE: MapGenerateMethod.BIG_BLOCK_SEQUENCE,
            BaseMap.GENERATE_CONFIG: "T",
            BaseMap.LANE_WIDTH: 7,
            BaseMap.LANE_NUM: 1,
        },
        # === OPTIMIZATION: Disable Lidar/Sensors ===
        "vehicle_config": {
            "lidar": {"num_lasers": 0, "distance": 0},
            "side_detector": {"num_lasers": 0, "distance": 0},
            "lane_line_detector": {"num_lasers": 0, "distance": 0},
        },
    }

    if USE_MULTI_AGENT:
        EnvClass = MultiAgentRoundaboutEnv
        config.update({
            "num_agents": NUM_AGENTS, 
            "crash_done": False,
            "out_of_road_done": False,
            "random_spawn_lane_index": True,
            "traffic_density": 0.0,
        })
    else:
        EnvClass = SafeMetaDriveEnv
        config.update({
            "accident_prob": 0.0, 
            "crash_vehicle_done": False,
            "out_of_road_done": False,
            "traffic_density": 0.5,
        })

    # 2. Initialize Environment (Done once per batch)
    env = EnvClass(config)
    success_count = 0
    
    try:
        # 3. Loop through episodes in this batch
        for current_seed in range(start_seed, end_seed):
            try:
                # Should we record this episode?
                should_record = RENDER_GIF and (current_seed % RENDER_GIF_INTERVAL == 0)

                env.reset(seed=current_seed)
                policies = {}
                raw_tracks = {}
                
                # Capture map once per episode
                raw_map = {
                    str(l.index): {"polyline": l.get_polyline().tolist()}
                    for l in env.current_map.road_network.get_all_lanes()
                }

                # --- Simulation Loop ---
                for step in range(WARMUP + SIM_STEPS):
                    # Actions
                    if USE_MULTI_AGENT:
                        actions = {}
                        for agent_id in env.agents.keys():
                            vehicle = env.agents.get(agent_id)
                            if vehicle:
                                if agent_id not in policies:
                                    policies[agent_id] = IDMPolicy(control_object=vehicle, random_seed=current_seed)
                                if policies[agent_id].control_object is not vehicle:
                                    policies[agent_id].control_object = vehicle
                                actions[agent_id] = policies[agent_id].act()
                        env.step(actions)
                    else:
                        if "ego" not in policies:
                            policies["ego"] = IDMPolicy(control_object=env.vehicle, random_seed=current_seed)
                        env.step(policies["ego"].act())

                    # --- GIF RENDER STEP ---
                    if should_record:
                        # top_down render is generally safe for headless
                        # screen_record=True accumulates frames in memory
                        env.render(
                            mode="top_down",
                            screen_record=True,
                            screen_size=(1024, 1024)
                        )

                    # Data Capture
                    if step >= WARMUP:
                        all_objs = env.engine.traffic_manager.spawned_objects.copy()
                        if USE_MULTI_AGENT: all_objs.update(env.vehicles)
                        else: all_objs["ego"] = env.vehicle

                        for vid, v in all_objs.items():
                            if vid not in raw_tracks: raw_tracks[vid] = []
                            if v is None: continue 
                            raw_tracks[vid].append([
                                v.position[0], v.position[1],
                                v.velocity[0], v.velocity[1],
                                v.heading_theta,
                                v.LENGTH, v.WIDTH,
                                getattr(v.lane, "index", None),
                            ])

                # --- Build & Save ---
                valid_tracks = {k: v for k, v in raw_tracks.items() if len(v) > 5}
                if valid_tracks:
                    g = build_graph(env, valid_tracks)
                    
                    # Save Graph Data
                    with open(OUTPUT_DIR / f"graph_{current_seed}.pkl", "wb") as f:
                        pickle.dump(g, f)
                    
                    # Save Plots (if enabled)
                    if RENDER_PLOT:
                        save_scenario_plots(g, current_seed, raw_map)

                    # Save GIF (if enabled and scheduled)
                    if should_record:
                        gif_path = PLOT_DIR / f"video_{current_seed}.gif"
                        env.top_down_renderer.generate_gif(str(gif_path))
                    
                    success_count += 1

            except Exception as e_inner:
                print(f"Skipping seed {current_seed}: {e_inner}")
                continue

    except Exception as e_outer:
        print(f"Batch failed: {e_outer}")
    finally:
        env.close()
        close_engine()
    
    return success_count

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Prepare Batches
    batches = []
    for i in range(0, TOTAL_EPISODES, BATCH_SIZE):
        end = min(i + BATCH_SIZE, TOTAL_EPISODES)
        batches.append((i, end))

    # 2. Determine Workers
    # Leave 2 cores free for system/plotting overhead
    num_workers = max(1, os.cpu_count() - 2)
    
    print(f"--- MetaDrive Parallel Data Generation ---")
    print(f"Total Episodes: {TOTAL_EPISODES}")
    print(f"Batch Size:     {BATCH_SIZE} (Reusing envs)")
    print(f"Workers:        {num_workers}")
    print(f"Lidar:          DISABLED")
    print(f"Plotting:       ENABLED")
    print(f"GIF Generation: {'ENABLED (Interval: ' + str(RENDER_GIF_INTERVAL) + ')' if RENDER_GIF else 'DISABLED'}")
    
    # 3. Execute
    total_success = 0
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(executor.map(process_batch, batches), total=len(batches), desc="Processing Batches"))
        total_success = sum(results)

    # 4. Final Stats
    print(f"\nProcessing complete. Generated {total_success}/{TOTAL_EPISODES} datasets.")
    
    # Compute stats for the generated files
    def compute_stats(dataset_path):
        files = list(dataset_path.glob("*.pkl"))
        if not files: return
        all_stats = []
        print(f"Computing statistics for {len(files)} graphs...")
        for f_path in files:
            with open(f_path, "rb") as f: data = pickle.load(f)
            all_stats.append({
                "n_r": data["road_x"].shape[0],
                "n_o": data["obstacle_x"].shape[0],
                "e_t": data["edge_index_time"].shape[1],
                "e_o2r": data["edge_index_o2r"].shape[1],
                "e_o2o": data["edge_index_o2o"].shape[1],
            })
        df = pd.DataFrame(all_stats)
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        df[["n_r", "n_o"]].mean().plot.bar(ax=ax[0], color=["gray", "blue"], rot=0)
        ax[0].set_title("Avg Nodes")
        df[["e_t", "e_o2r", "e_o2o"]].mean().plot.bar(ax=ax[1], color=["blue", "green", "red"], rot=0)
        ax[1].set_title("Avg Edges")
        plt.savefig(STATS_PATH)
        print("Stats saved.")

    compute_stats(OUTPUT_DIR)