# Comparing VGGT-1B, VGGT-Omega and Depth Anything 3

This folder is separate from the app (`backend/`, `frontend/`). It only reads two things from the app,
`pipeline.reconstruct.Recon` (the cameras + depth container) and `pipeline.device`, and the app never
imports it. Run everything from the repo root.

| Path | What |
|---|---|
| `models/` | one wrapper per model (VGGT-1B, VGGT-Ω, Depth Anything 3), same interface, also usable for plain inference |
| `probe.py` | capture or switch off the models' cross-view attention |
| `metrics.py` | pose / depth / consistency metrics and true correspondences between reconstructions |
| `compare_models.py` | the experiments and figures: `attention`, `knockout`, `plot` |
| `eth3d_to_reference.py` | turns an ETH3D scene into a frames folder + ground-truth reference |
| `uppmax/setup.sh`, `uppmax/compare_l40s.sbatch` | environment setup and GPU job on UPPMAX (Pelle) |
| `requirements.txt` | what this folder needs on top of the app's requirements |

## Install and weights

```bash
pip install -r comparison/requirements.txt
pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
pip install git+https://github.com/facebookresearch/vggt.git
# VGGT-Omega: git clone https://github.com/facebookresearch/vggt-omega && pip install -e vggt-omega
```

Each model loads from its folder in `checkpoints/` (git-ignored) when it has one, under any file name, and
otherwise downloads from Hugging Face:

| Folder | Contents | Override |
|---|---|---|
| `checkpoints/vggt/` | `.pt` or `.safetensors` state dict + optional JSON (`img_size`, `patch_size`, `embed_dim`) | `VGGT_WEIGHTS` |
| `checkpoints/vggt-omega/` | the `.pt` checkpoint; input resolution from its name (`_416_` → 416, `_512` → 512) | `VGGT_OMEGA_CKPT`, `VGGT_OMEGA_RES` |
| `checkpoints/da3/` | `config.json` + one `.safetensors` (`model_name` in the config picks the network, e.g. `da3-giant`) | `DA3_MODEL` |

Use `vggt_omega_1b_416_reproduce.pt` for comparisons: the VGGT-Omega authors ask that it be used for
benchmarking. Its loader keeps about 416×416 pixels' worth of tokens (a 3:2 photo becomes 512×336).
DA3-GIANT (1.15B) is the size match for VGGT-1B (1.2B); DA3-LARGE is 0.35B. All three are
noncommercial-licence weights.

All models share one interface, usable from any script:

```python
import comparison                          # puts backend/ on sys.path
from comparison.models import load_model
model = load_model("da3")                  # "vggt", "omega" or "da3"
recon = model(frame_paths)                 # Recon: cameras, depth, confidence (upright frames)
```

## The experiments

Both look at the models' **cross-view layers**: the blocks where tokens of different frames attend to each
other. In VGGT-1B those are the 24 global layers of the aggregator. In VGGT-Ω, 19 are global and 5 are
register-only. In DA3 they are the odd blocks from `alt_start` on: 14 layers in DA3-Giant (blocks 13–39
of 40), 8 in DA3-Large (blocks 9–23 of 24).

```bash
# Figure 1, "Where do they look?": attention of a point in frame A over frame B, layer by layer,
# plus, over 256 points, how much attention lands near the true match.
python comparison/compare_models.py attention --job data/courtyard --models vggt omega da3 \
    --reference data/courtyard/reference.npz --out results/eth3d_courtyard [--example 0 2 --point 410 620]

# Figure 2, "What matters?": restrict cross-view layers to the token's own frame (each layer alone,
# the first p% together, and a random-keys control) and measure how pose, depth and consistency change.
python comparison/compare_models.py knockout --job data/courtyard --models vggt omega da3 \
    --reference data/courtyard/reference.npz --out results/eth3d_courtyard

# redraw all figures from the saved numbers, without running any model
python comparison/compare_models.py plot --out results/eth3d_courtyard
```

- **Input.** `--job DIR` uses `DIR/frames/`, `--frames DIR` any folder of images. `--max-frames` (default 8;
  the UPPMAX job uses 16) picks that many, evenly spaced. Each model runs at its own native resolution.
- **Reference.** True matches need cameras + depth that come from none of the models: a `.npz` with
  `extrinsics` (S×3×4 world-to-camera), `intrinsics` (in depth-map pixels), `depth` (0 = unknown) and
  optionally `conf`, for the same frames in the same order. `--reference-model vggt` uses a model's own
  prediction instead; the figures then say it is biased. The knockout works without a reference (change
  from the model's own output); with one it also reports the error against ground truth.
- **Outputs** in `--out`: `fig1_where_mean.png`, `fig1_where_best.png`, `fig1_match_by_layer.png`,
  `fig2_knockout.png` (`fig2_knockout_vs_reference.png` with a reference), `fig2_clouds.png`; the numbers
  behind them (`attention_<model>.npz`, `knockout_<model>.json`); each model's normal prediction
  (`<model>/recon_normal.npz`); point clouds as `.ply`. Use one `--out` folder per scene.
- **How it works.** `probe.py` hooks each cross-view block and briefly wraps PyTorch's
  `scaled_dot_product_attention`. It checks that each block calls it exactly once, so a model update that
  changes the attention code fails with an error instead of measuring nothing. DA3 is run with
  `ref_view_strategy="first"` so that it doesn't reorder the frames.

## Ground truth from ETH3D

Download three archives per scene from the "High-res multi-view" training data at eth3d.net:
`<scene>_dslr_depth.7z` (laser-scan depth), `<scene>_dslr_jpg.7z` (calibration of the original photos, which
the depth belongs to) and `<scene>_dslr_undistorted.7z` (the photos the models see). Extract them into
`data/<scene>/`, then:

```bash
python comparison/eth3d_to_reference.py data/courtyard     # ~1 min: data/courtyard/frames/ + reference.npz
```

It resamples the depth onto the undistorted images (z-depth, metres; pixels without a scan value become 0)
and prints, per image, how well the result agrees with COLMAP's 3D points (about 0.1–0.3% is normal).

## UPPMAX (Pelle)

```bash
bash comparison/uppmax/setup.sh        # once, on the login node: conda env + any missing weights
mkdir -p logs
for s in courtyard relief_2; do
  sbatch -t 03:00:00 -J cmp_$s \
    --export=ALL,JOB=data/$s,REFERENCE=data/$s/reference.npz,OUT=results/eth3d_$s \
    comparison/uppmax/compare_l40s.sbatch
done
```

The job runs offline on one L40s. Its variables (`MODELS`, `MAX_FRAMES`, `WHAT`, `REFERENCE_MODEL`, …) are
listed at the top of `compare_l40s.sbatch`.
