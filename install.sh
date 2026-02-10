# Create virtual environment
conda create -n trafficgen python=3.8
conda run -n trafficgen sudo apt-get install -y libgdal-dev libgeos-dev
# Install basic dependency
conda run -n trafficgen pip install -e .