# HT2026_3dRecon_GroupF — Room Splat Editor

Upload a short video of a room. The app reconstructs it as 3D Gaussian splats using **VGGT-Ω**
and **gsplat**. You click an object (a vase, a chair…) in a frame, **SAM 2.1-tiny** segments it, and
the app lifts it out of the room as its own splat that you can move, rotate, scale and duplicate.

```
video ─► key frames ─► VGGT-Ω (cameras + depth) ─► per-pixel point cloud ─► gsplat optimisation ─► room.ply
                                                                                         │
click ─► SAM2 (preview on 1 frame) ─► SAM2 video propagation (masks in all frames) ──────┤
                                                                                         ▼
                                           multi-view voting + depth test ─► object.ply + scene.ply (with hole)
                                                                                         │
                                         three.js + Spark viewer, TransformControls gizmo ◄┘
```

## Layout

| Path | What |
|---|---|
| `backend/pipeline/frames.py` | sample the sharpest frame in each time window of the video |
| `backend/pipeline/reconstruct.py` | VGGT-1B, VGGT-Ω or Depth Anything 3 → cameras, depth, confidence |
| `backend/pipeline/train_splat.py` | initialise Gaussians from VGGT's points, optimise with gsplat (CUDA) |
| `backend/pipeline/opensplat.py` | alternative trainer for Apple Silicon: exports to nerfstudio format, runs OpenSplat (Metal) |
| `backend/third_party/` | bundled code of VGGT-Ω and Depth Anything 3 (unmodified copies, see its README) |
| `backend/pipeline/device.py` | picks the device (CUDA → MPS → CPU) and the splat trainer |
| `backend/pipeline/segment.py` | SAM 2.1-tiny preview + video propagation |
| `backend/pipeline/lift.py` | 2D masks → set of Gaussians (multi-view voting, depth test) |
| `backend/pipeline/jobs.py` | stages that operate on a job folder |
| `backend/server.py` | FastAPI server, one GPU worker thread |
| `frontend/` | static web viewer (three.js + Spark from CDN, no build step) |
| `scripts/run_pipeline.py` | same pipeline from the command line |
| `comparison/` | separate analysis of VGGT-1B vs. VGGT-Ω vs. Depth Anything 3 (see `comparison/README.md`) |

## Setup (Linux, NVIDIA GPU with ≥ 8 GB, tested target: RTX 3070 Ti 8 GB)

```bash
conda create -n splat python=3.11 -y && conda activate splat
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# --no-build-isolation: build SAM2 against the torch above. Without it, pip downloads a second full
# torch + CUDA (~2.5 GB) into a temporary build env. SAM2_BUILD_CUDA=0 skips its optional CUDA extension.
# Note: `pip install sam2` (PyPI) is an old upload. Always install from the GitHub URL in requirements.txt.
SAM2_BUILD_CUDA=0 pip install --no-build-isolation -r backend/requirements.txt

# Original VGGT-1B: open weights, downloaded automatically on first run.
pip install git+https://github.com/facebookresearch/vggt.git

# VGGT-Omega and Depth Anything 3: their code is bundled in backend/third_party/ (see the README there),
# so there's nothing to clone. DA3 needs a few extra packages to import:
pip install addict imageio "moviepy==1.0.3" pycolmap trimesh typer evo

# VGGT-Omega weights (gated, approved by hand). Request access at huggingface.co/facebook/VGGT-Omega
# with a Hugging Face account. Once approved:
hf auth login     # paste a read token from huggingface.co/settings/tokens
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt --local-dir checkpoints/vggt-omega
# Found automatically in checkpoints/vggt-omega/ or as vggt_omega*.pt in the repo root, or set
# VGGT_OMEGA_CKPT. The input resolution comes from the file name (_416_ -> 416, _512 -> 512).

# Depth Anything 3 weights (depth-anything/DA3-LARGE-1.1) download on first use, or put config.json +
# .safetensors in checkpoints/da3/ (e.g. DA3-GIANT), or set DA3_MODEL to a folder or Hugging Face id.
```

**Choosing the model.** The upload form has a *Model* dropdown (VGGT-1B, VGGT-Ω, Depth Anything 3).
Models that can't run on the server are greyed out, with the reason below the dropdown. The default is
`RECON_BACKEND` (`vggt`, `omega` or `da3`) if it can run, else the first available of VGGT-Ω, VGGT-1B, DA3.
The model used is stored in `meta.json` and shown in the scene lists.

`gsplat` compiles its CUDA kernels the first time it runs, so you need a CUDA toolkit (`nvcc`) that matches your PyTorch build.
Each parallel compiler process can use 2–3 GB of RAM, and by default the build starts one per CPU thread,
which can **freeze a 16 GB machine**. The pipeline caps this (`MAX_JOBS` ≈ RAM / 5 GB), but it's best to
compile once up front, before starting the server:

```bash
MAX_JOBS=3 TORCH_CUDA_ARCH_LIST=8.6 python -c "from gsplat.cuda._backend import _C"   # 8.6 = RTX 30xx
```

With a conda-installed CUDA toolkit, the C++ part of the build can fail with `cuda_runtime.h: No such file`.
The pipeline handles this by adding `$CONDA_PREFIX/targets/x86_64-linux/include` to `CPATH`. If you compile by hand
as shown above, `export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include` first.
If a build is ever interrupted, delete `~/.cache/torch_extensions/*/gsplat_cuda` before retrying (a leftover lock file makes the next build hang).

## Run

```bash
cd backend
uvicorn server:app --host 0.0.0.0 --port 8000     # RECON_BACKEND=vggt|omega|da3 sets the default model
# open http://localhost:8000
```

Or headless:

```bash
python scripts/run_pipeline.py build --input room.mp4 --job data/jobs/test
python scripts/run_pipeline.py extract --job data/jobs/test --frame 0 --point 210 300
```

## Saving and reopening scenes

Every result is kept in the job folder (`data/jobs/<id>/`), so a scene reopens without running VGGT,
training or SAM again:

| File | Produced by |
|---|---|
| `recon.npz`, `frames/`, `frames_proc/` | VGGT: cameras, depth, confidence, and the frames it saw |
| `full.ply` | splat training (never changed afterwards) |
| `depth_render.npy` | depth of every frame rendered from `full.ply` on the GPU, right after training (used by object extraction) |
| `labels.npy`, `scene.ply`, `objects/<k>.ply`, `cameras.json` | object extraction |
| `layout.json` | where you moved, rotated, scaled or copied the objects (saved automatically) |
| `meta.json` | name, settings, seed, timings, library versions |

- **Reopen:** the *Recent scenes* list in the sidebar (or `http://localhost:8000/#<id>`). Objects come back where you left them, and you can keep extracting more.
- **Export / import:** *Export .zip* downloads the results (not the video). *Import scene* opens them on any machine running the app, e.g. build on the cluster and edit on a laptop. A zip that has only `recon.npz` gets its splats trained on import.
- **Retrain splats:** trains again from the saved `recon.npz` with the iterations chosen in the form, without VGGT inference. Training is seeded (`seed` in `meta.json`), but gsplat's GPU backward pass is not bit-exact, so two runs come out close but not identical. That's why `full.ply` itself is what gets saved.
- **Clear all objects:** puts every object back into the room.

### Live demo without a GPU (*Save* → *Saved*)

*Save* (under the open scene) copies everything the GPU produced into `data/saved/<id>/`
(`SAVED_DIR` to change it): `recon.npz`, `frames/`, `frames_proc/`, `full.ply`, `cameras.json`,
`meta.json` and `depth_render.npy`, plus a `saved.json` manifest (name, date, settings). Extracted
objects are **not** saved: SAM and the extraction are what you run live.

Clicking an entry in the *Saved* list opens a fresh working copy of it, which needs no GPU. The saved
version never changes, so you can reopen it for every demo. To present on a laptop without CUDA, copy
the `data/saved/<id>/` folder to that laptop's `data/saved/`, start the server there and open the entry.
SAM 2.1-tiny then runs on the CPU (or MPS). On the CPU, extracting an object from 20 frames takes about 3 minutes.

The occlusion test in the mask → Gaussians step uses `depth_render.npy`, so a CPU extraction selects the
same Gaussians as a GPU one (IoU 0.998 in our test). Without that file the CPU falls back to VGGT's depth
maps, which gave IoU 0.45. Scenes trained before this file existed get it rendered when you press *Save*
on the GPU machine. An entry marked "no GPU depth" was saved on a machine without CUDA.

Command line:

```bash
python scripts/run_pipeline.py build --job data/jobs/test --reuse --iterations 15000   # skip VGGT
python scripts/run_pipeline.py export --job data/jobs/test --out test.zip              # --with-input adds the video
python scripts/run_pipeline.py import --zip test.zip --job data/jobs/test2
python scripts/run_pipeline.py reset --job data/jobs/test
```

## Setup on a Mac (Apple Silicon, e.g. M3 with 24 GB)

The app runs on a Mac, but one part has to change. gsplat (the splat trainer above) only works on NVIDIA
GPUs, so on a Mac the app uses **[OpenSplat](https://github.com/pierotofy/OpenSplat)**, which trains
splats on the Apple GPU through Metal. VGGT, VGGT-Ω and SAM2 run on the Apple GPU via PyTorch's `mps`
backend. Everything is picked automatically:

| Stage | NVIDIA (Linux) | Mac (Apple Silicon) |
|---|---|---|
| VGGT / VGGT-Ω | CUDA, bf16 backbone | MPS, fp32 |
| Splat training | gsplat | OpenSplat (Metal), or none (see below) |
| SAM 2.1-tiny | CUDA, bf16 | MPS, fp32 |
| Mask → Gaussians | GPU, depth rendered from splats | CPU, VGGT depth maps |

Expect it to be slower than on an RTX 3070 Ti, especially training. 24 GB of unified memory
holds more frames than an 8 GB card, but macOS lets the GPU use only part of it, so start with
**16–20 frames**.

### 1. Python environment

```bash
xcode-select --install                      # compilers + Metal tools (needed for OpenSplat too)
brew install cmake opencv libomp

conda create -n splat python=3.11 -y && conda activate splat
pip install torch torchvision               # the default macOS wheels include MPS support
pip install numpy pillow opencv-python plyfile huggingface_hub tqdm fastapi "uvicorn[standard]" python-multipart
SAM2_BUILD_CUDA=0 pip install --no-build-isolation git+https://github.com/facebookresearch/sam2.git
pip install git+https://github.com/facebookresearch/vggt.git
# (do NOT install gsplat on the Mac, it needs CUDA)
# VGGT-Omega: same steps as in the Linux section, if you have access.
```

Check that the GPU is visible: `python -c "import torch; print(torch.backends.mps.is_available())"` should print `True`.

### 2. Build OpenSplat (Metal)

OpenSplat links against libtorch. The simplest way is to reuse the PyTorch you just installed:

```bash
# Metal compiler: if `xcrun -sdk macosx metal --version` fails, install Xcode from the App Store, then:
#   sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
#   xcodebuild -downloadComponent MetalToolchain

git clone https://github.com/pierotofy/OpenSplat ../OpenSplat
cd ../OpenSplat && mkdir build && cd build
cmake -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" ..
make -j$(sysctl -n hw.logicalcpu)
export OPENSPLAT_BIN=$PWD/opensplat         # add this line to ~/.zshrc
cd -
```

When OpenSplat runs it should print `Using MPS`. If it builds without the Metal compiler it falls
back to the CPU, which is very slow. Known macOS issues: a *"libc10.dylib cannot be opened"* prompt
(allow it under System Settings → Privacy & Security), or *"Library not loaded: @rpath/libomp.dylib"*
(run `brew link libomp --force`).

### 3. Run

Same commands as above (`uvicorn server:app ...` or `scripts/run_pipeline.py`). The trainer is chosen like this:

- `SPLAT_TRAINER=opensplat`: used automatically when no CUDA GPU is present and OpenSplat is found
  (`OPENSPLAT_BIN` or `opensplat` on `PATH`).
- `SPLAT_TRAINER=none`: no training. Each confident VGGT pixel becomes a splat. It runs in seconds and needs
  nothing extra, so it's good for trying the app out, but it looks noisy away from the input viewpoints.
  This is the automatic fallback when OpenSplat isn't installed.

With the command-line script, use `--trainer opensplat|none|gsplat` instead of the environment variable.

## Capture tips

- 10–30 s video, move slowly **around** the object you want to lift (that's how its back gets captured).
- Good lighting, no motion blur, avoid people or pets moving through the frame.
- 16–24 frames is a good fit for 8 GB.

## Fitting in 8 GB

- Stages run **one at a time** and each frees the GPU before the next starts (VGGT ≈ 6–8 GB peak,
  gsplat ≈ 2–4 GB, SAM2-tiny < 1 GB).
- VGGT-Ω's aggregator is cast to **bf16 on the CPU** before moving to the GPU, so its weights take ~2.3 GB instead of 4.6 GB.
  The official README reports ~7.8 GB for 25 frames at fp32 on an A100. With bf16, 20–24 frames should fit.
  If you run out of memory, lower the frame count.
- Close other GPU-heavy apps (browsers use VRAM too).

## Known limitations / next steps

- **Hole behind a moved object.** Anything never seen behind the object is empty. Next step:
  inpaint the masked region in each frame (e.g. LaMa) and fine-tune the background splats on it.
- **Partial objects.** The object only has the sides the video saw. Stretch goal: complete it with an
  image-to-3D model (TRELLIS / Hunyuan3D / SF3D) and align the result to the extracted splats.
- **No pose refinement.** Cameras come straight from VGGT-Ω. gsplat's pose optimisation could be added.
- Training runs at the model's resolution (~512 px). Rescaling the intrinsics to the full-resolution frames would sharpen the result.
- VGGT-Ω is released under a **noncommercial research licence**, which is fine for coursework.
