import pickle
import os

pkl_file_path = '/home/johannes/thesis/trafficgen/trafficgen/traffic_generator/output/scene_pkl/0.pkl'

if os.path.exists(pkl_file_path):
    with open(pkl_file_path, 'rb') as f:
        data = pickle.load(f)
        print(f"Keys in {pkl_file_path}: {data.keys()}")
else:
    print(f"File not found: {pkl_file_path}")
