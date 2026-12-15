# Bundled model code

Plain copies of two upstream Python packages, so the app runs VGGT-Omega and Depth Anything 3 without
installing them as packages or keeping nested git repositories in this repo. `backend/pipeline/__init__.py`
appends this folder to `sys.path`. A pip-installed copy of either package comes first and takes precedence.

| Folder | Upstream | Commit | Copied from | Licence |
|---|---|---|---|---|
| `vggt_omega/` | https://github.com/facebookresearch/vggt-omega | 48b23c8 | `vggt_omega/` | FAIR Noncommercial Research License (`vggt_omega/LICENSE`) |
| `depth_anything_3/` | https://github.com/ByteDance-Seed/Depth-Anything-3 | 3d835ec | `src/depth_anything_3/` | Apache 2.0 (`depth_anything_3/LICENSE`) |

The code is unmodified. Only the package folders were copied (no demos, training, eval or notebooks).
The weights are not in this folder: VGGT-Omega's `.pt` lives in `checkpoints/vggt-omega/` or the repo root
(git-ignored), and DA3's weights come from the Hugging Face cache. See the main README.

Extra pip packages Depth Anything 3 needs to import (its own dependency list also pulls in xformers,
open3d and gsplat, which aren't needed here):

    pip install addict imageio "moviepy==1.0.3" pycolmap trimesh typer evo

To update, clone the upstream repo outside this one, copy the package folder over this one and
update the commit in the table above.
