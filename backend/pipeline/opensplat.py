"""Train splats with OpenSplat (https://github.com/pierotofy/OpenSplat), our trainer on Apple Silicon.

gsplat only runs on CUDA. OpenSplat is a C++/libtorch reimplementation with a Metal backend.
We export VGGT's cameras and points in nerfstudio format, run the binary, and read the .ply back.
OpenSplat keeps the input coordinate system by default (unless --center is passed), so the result
stays aligned with our cameras, which is what lift.py needs.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from .device import opensplat_binary
from .gaussians import SH_C0, Gaussians, load_ply
from .reconstruct import Recon
from .train_splat import init_from_recon

OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)


def export_nerfstudio(recon: Recon, frames_dir: Path, project: Path, max_points: int = 300_000,
                      targets: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """Write project/{images/, transforms.json, points.ply} in the layout OpenSplat reads.

    targets: optional higher-resolution (images, intrinsics) to train on instead of the model frames.
    """
    if project.exists():
        shutil.rmtree(project)
    (project / "images").mkdir(parents=True)
    S, H, W = recon.depth.shape
    Ks = recon.intrinsics
    if targets is not None:
        H, W = targets[0].shape[1:3]
        Ks = targets[1]
    c2w = recon.cam_to_world()
    frames = []
    for s in range(S):
        name = f"{s:05d}.jpg"
        if targets is not None:
            Image.fromarray(targets[0][s]).save(project / "images" / name, quality=95)
        else:
            shutil.copy(frames_dir / name, project / "images" / name)
        K = Ks[s]
        frames.append({
            "file_path": f"images/{name}",
            "transform_matrix": (c2w[s] @ OPENCV_TO_OPENGL).tolist(),  # nerfstudio uses OpenGL axes
            "fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]),
            "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "w": W, "h": H,
        })
    (project / "transforms.json").write_text(json.dumps({
        "camera_model": "OPENCV", "ply_file_path": "points.ply", "frames": frames,
    }, indent=1))

    # OpenSplat needs a starting point cloud (it doesn't support random initialisation)
    g = init_from_recon(recon, max_points=max_points, sh_degree=0)
    rgb = np.clip(g.sh0[:, 0] * SH_C0 + 0.5, 0, 1)
    v = np.empty(len(g), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    v["x"], v["y"], v["z"] = g.means.T
    v["red"], v["green"], v["blue"] = (rgb * 255).round().astype(np.uint8).T
    PlyData([PlyElement.describe(v, "vertex")], text=False).write(str(project / "points.ply"))


def train_opensplat(recon: Recon, frames_dir: Path, work: Path, iterations: int = 7000,
                    progress: Callable[[float, str], None] | None = None,
                    targets: tuple[np.ndarray, np.ndarray] | None = None) -> Gaussians:
    binary = opensplat_binary()
    if not binary:
        raise FileNotFoundError("OpenSplat binary not found: put `opensplat` on PATH or set OPENSPLAT_BIN")
    project = work / "opensplat_project"
    out = work / "opensplat_out.ply"
    export_nerfstudio(recon, frames_dir, project, targets=targets)

    cmd = [binary, str(project), "-n", str(iterations), "-o", str(out)]
    print("[opensplat]", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    for line in proc.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-20:]
        m = re.search(r"Step\s+(\d+)", line)
        if m and progress:
            step = int(m.group(1))
            progress(min(step / iterations, 1.0), f"OpenSplat step {step}/{iterations}")
    if proc.wait() != 0 or not out.exists():
        raise RuntimeError("OpenSplat failed:\n" + "\n".join(tail))
    return load_ply(out)
