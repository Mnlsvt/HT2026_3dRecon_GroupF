#!/bin/bash
# One-time setup on the Pelle LOGIN node (it has internet; run the GPU work later with sbatch):
#
#   hf auth login                     # once: paste a read token (huggingface.co/settings/tokens)
#   bash comparison/uppmax/setup.sh      # from the repo root; ~20 min, ~25 GB
#
# Creates a conda env and puts every model's weights in checkpoints/<model>/ (skipping any you already
# have there), so the GPU job needs no internet and no Hugging Face login. Your token stays in
# ~/.cache/huggingface (home, private).
set -euo pipefail

BASE=${BASE:-/proj/uppmax2026-1-299/task3groupF}
ENV=$BASE/envs/splat
export HF_HUB_CACHE=$BASE/hf_cache          # model files only (not the token)
REPO=$(cd "$(dirname "$0")/../.." && pwd)

module load Miniforge3/25.3.0-3 2>/dev/null || module --ignore_cache load Miniforge3/25.3.0-3 2>/dev/null || module load Miniforge3/24.11.3-0
source "$(conda info --base)/etc/profile.d/conda.sh"

if [ ! -d "$ENV" ]; then
  conda create -y -p "$ENV" python=3.11
fi
conda activate "$ENV"

# PyTorch with CUDA 12.4 (L40s = sm_89, H100 = sm_90 are both supported)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install numpy pillow opencv-python plyfile huggingface_hub tqdm matplotlib \
            einops omegaconf addict safetensors imageio

# Models
pip install git+https://github.com/facebookresearch/vggt.git
pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git   # its full deps pull in xformers/open3d/gsplat
# what depth_anything_3.api imports at load time (moviepy 1.x for moviepy.editor); pinned so torch/numpy stay put
pip install "moviepy==1.0.3" pycolmap trimesh typer pillow-heif plyfile requests scipy e3nn evo "numpy==1.26.4" "torch==2.6.0"
if [ ! -d "$BASE/vggt-omega" ]; then
  git clone https://github.com/facebookresearch/vggt-omega.git "$BASE/vggt-omega"
fi
pip install -r "$BASE/vggt-omega/requirements.txt"
pip install -e "$BASE/vggt-omega"
# The app's own extras (SAM2, server). gsplat is left out: it compiles CUDA kernels on a GPU node,
# and the model comparison doesn't need it. See README if you also want to train splats on Pelle.
SAM2_BUILD_CUDA=0 pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git
pip install fastapi "uvicorn[standard]" python-multipart

# Weights -> checkpoints/<model>/ (skipped for any folder that already holds weights)
has_weights() { compgen -G "$1/*.pt" >/dev/null || compgen -G "$1/*.safetensors" >/dev/null; }
need_login() { hf auth whoami >/dev/null 2>&1 || { echo "Run 'hf auth login' first."; exit 1; }; }
C=$REPO/checkpoints
if ! has_weights "$C/vggt-omega"; then   # gated: needs your approved account. 416 = the benchmarking checkpoint
  need_login; hf download facebook/VGGT-Omega vggt_omega_1b_416_reproduce.pt --local-dir "$C/vggt-omega"; fi
if ! has_weights "$C/vggt"; then
  need_login; hf download facebook/VGGT-1B model.pt config.json --local-dir "$C/vggt"; fi
if ! has_weights "$C/da3"; then
  need_login; hf download "${DA3_MODEL:-depth-anything/DA3-GIANT-1.1}" model.safetensors config.json --local-dir "$C/da3"; fi

python -c "import torch, vggt, vggt_omega, depth_anything_3.api, matplotlib; print('env ok, torch', torch.__version__)"
ls -la "$C"/*
