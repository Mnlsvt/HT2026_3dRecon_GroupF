#!/bin/bash
# Model comparison (Figure 1 + Figure 2) on one L40s (48 GB). Submit from the repo root:
#
#   mkdir -p logs
#   sbatch --export=ALL,JOB=data/jobs/<id> comparison/uppmax/compare_l40s.sbatch
#   sbatch --export=ALL,FRAMES=/path/to/images,MODELS="vggt omega da3",REFERENCE=gt.npz comparison/uppmax/compare_l40s.sbatch
#
# Variables (all optional except JOB or FRAMES):
#   JOB / FRAMES    a job folder (uses its key frames) or a folder of images
#   MODELS          default "vggt omega da3"
#   MAX_FRAMES      default 16 (48 GB is plenty; VGGT-1B needs ~1 GB per frame in bf16)
#   REFERENCE       recon.npz-format ground truth. Without it, Figure 1 uses REFERENCE_MODEL's own
#                   prediction (default vggt), which the figures mark as biased.
#   OUT             default results/cmp_<slurm job id>
#   Weights are read from checkpoints/vggt, checkpoints/vggt-omega and checkpoints/da3
#   (override with VGGT_WEIGHTS, VGGT_OMEGA_CKPT, DA3_MODEL; VGGT_OMEGA_RES if the file name lacks 416/512).
#   WHAT            "attention knockout" (default), or just one of them
#
#SBATCH -A uppmax2026-1-299
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 6
# no --mem: the gpu partition gives 6 GB per core (36 GB). Peak RAM is ~15 GB (one model's checkpoint
# loading on the CPU); 6 cores + 36 GB is one GPU's share of an L40s node (64 cores, 386 GB, 10 GPUs).
#SBATCH -t 04:00:00
#SBATCH -J compare_models
#SBATCH -o logs/%x_%j.out
set -euo pipefail

BASE=${BASE:-/proj/uppmax2026-1-299/task3groupF}
module load Miniforge3/25.3.0-3 2>/dev/null || module --ignore_cache load Miniforge3/25.3.0-3 2>/dev/null || module load Miniforge3/24.11.3-0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$BASE/envs/splat"
PY=$BASE/envs/splat/bin/python                # explicit, in case PATH from the submitting shell wins
export PYTHONNOUSERSITE=1                     # ignore packages in ~/.local

export HF_HUB_CACHE=$BASE/hf_cache
export HF_HUB_OFFLINE=1                       # weights were downloaded by setup.sh; don't need the internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODELS=${MODELS:-"vggt omega da3"}
MAX_FRAMES=${MAX_FRAMES:-16}
OUT=${OUT:-results/cmp_${SLURM_JOB_ID}}
WHAT=${WHAT:-"attention knockout"}

if [ -n "${JOB:-}" ]; then SRC=(--job "$JOB"); elif [ -n "${FRAMES:-}" ]; then SRC=(--frames "$FRAMES");
else echo "set JOB=data/jobs/<id> or FRAMES=<folder of images>"; exit 1; fi
OMEGA_CKPT=$("$PY" -c "import sys; sys.path.insert(0, '.')
from comparison.models.vggt_omega import omega_checkpoint; print(omega_checkpoint() or '')")
if [[ " $MODELS " == *" omega "* && -z "$OMEGA_CKPT" ]]; then
  echo "No VGGT-Omega checkpoint in checkpoints/vggt-omega/ (or \$VGGT_OMEGA_CKPT); skipping omega"
  MODELS=$(echo " $MODELS " | sed 's/ omega / /; s/^ *//; s/ *$//')
fi
# Figure 1 needs true matches; Figure 2 only uses a reference if it's real ground truth
if [ -n "${REFERENCE:-}" ]; then ATT_REF=(--reference "$REFERENCE"); KO_REF=(--reference "$REFERENCE");
else ATT_REF=(--reference-model "${REFERENCE_MODEL:-vggt}"); KO_REF=()
  echo "No REFERENCE: Figure 1 uses ${REFERENCE_MODEL:-vggt}'s prediction as the reference (biased)."; fi

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "models: $MODELS | frames: ${SRC[*]} (max $MAX_FRAMES) | out: $OUT"

for cmd in $WHAT; do
  if [ "$cmd" = attention ]; then REF=("${ATT_REF[@]}"); else REF=("${KO_REF[@]}"); fi
  "$PY" comparison/compare_models.py "$cmd" "${SRC[@]}" --models $MODELS --max-frames "$MAX_FRAMES" \
      --out "$OUT" "${REF[@]}"
done
echo "Figures in $OUT"
