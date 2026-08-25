# 1. Disable uv and pip package caches
export UV_NO_CACHE=1
export PIP_NO_CACHE_DIR=1

# 2. Redirect PyTorch model downloads to a folder in your current directory
export TORCH_HOME="./.torch_cache"
export HF_HOME="./.hf_cache" # Just in case HuggingFace is used as a backend

# 3. Redirect temporary build files to your current directory (prevents /tmp from filling up)
mkdir -p ./.tmp_builds
export TMPDIR="$(pwd)/.tmp_builds"

pip install uv
uv venv --python 3.09 --clear .run_venv
source .run_venv/bin/activate
uv pip install "numpy<2.0.0"
ln -s $(python -c "import numpy; print(numpy.get_include())")/numpy .run_venv/include/numpy
uv pip install "setuptools<70" wheel
uv pip install chainercv==0.13.1 --no-build-isolation
uv pip install -r requirements.txt
uv pip install pycocotools
uv pip install "numpy<1.20.0"
uv pip install  --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install  --no-cache-dir numpy scipy matplotlib Pillow tqdm tensorboard
uv pip install opencv-python-headless
uv pip install scikit-learn
uv pip install "numpy<1.23.0"
mkdir -p .run_venv/include
uv pip install tqdm
uv pip install yacs
uv pip install pandas
uv pip install matplotlib
uv pip install "numpy<1.25.0"


python testing1-Copy1.py --root_dir data/VOCdevkit/VOC2012 --backbone hrnet48 --resume checkpoints/test1/best.pt