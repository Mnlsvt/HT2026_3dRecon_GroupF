"""Gaussian container + standard 3DGS .ply I/O (the format Spark / SuperSplat / gsplat viewers read)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

SH_C0 = 0.28209479177387814


def rgb_to_sh0(rgb: np.ndarray) -> np.ndarray:
    return (rgb - 0.5) / SH_C0


@dataclass
class Gaussians:
    """Raw (pre-activation) parameters, as 3DGS stores them in .ply files."""
    means: np.ndarray      # (N, 3)
    scales: np.ndarray     # (N, 3)  log scale
    quats: np.ndarray      # (N, 4)  wxyz, unnormalised
    opacities: np.ndarray  # (N,)    logit
    sh0: np.ndarray        # (N, 1, 3)
    shN: np.ndarray        # (N, K-1, 3)

    def __len__(self) -> int:
        return self.means.shape[0]

    def subset(self, mask: np.ndarray) -> "Gaussians":
        return Gaussians(self.means[mask], self.scales[mask], self.quats[mask],
                         self.opacities[mask], self.sh0[mask], self.shN[mask])

    def translated(self, offset: np.ndarray) -> "Gaussians":
        g = self.subset(np.ones(len(self), bool))
        g.means = g.means + offset[None].astype(np.float32)
        return g


def save_ply(g: Gaussians, path: Path) -> None:
    N = len(g)
    n_rest = g.shN.shape[1] * 3
    attrs = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    attrs += [f"f_rest_{i}" for i in range(n_rest)]
    attrs += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

    # INRIA layout stores f_rest channel-major: all R coefficients, then G, then B.
    f_rest = g.shN.transpose(0, 2, 1).reshape(N, -1)
    data = np.concatenate([
        g.means, np.zeros((N, 3), np.float32), g.sh0.reshape(N, 3), f_rest,
        g.opacities.reshape(N, 1), g.scales, g.quats,
    ], axis=1).astype(np.float32)

    arr = np.empty(N, dtype=[(a, "f4") for a in attrs])
    for i, a in enumerate(attrs):
        arr[a] = data[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def load_ply(path: Path) -> Gaussians:
    v = PlyData.read(str(path))["vertex"].data
    names = v.dtype.names
    N = len(v)
    col = lambda *ks: np.stack([np.asarray(v[k], np.float32) for k in ks], axis=1)
    rest_keys = sorted([k for k in names if k.startswith("f_rest_")], key=lambda k: int(k.split("_")[-1]))
    if rest_keys:
        shN = col(*rest_keys).reshape(N, 3, -1).transpose(0, 2, 1)
    else:
        shN = np.zeros((N, 0, 3), np.float32)
    return Gaussians(
        means=col("x", "y", "z"),
        scales=col("scale_0", "scale_1", "scale_2"),
        quats=col("rot_0", "rot_1", "rot_2", "rot_3"),
        opacities=np.asarray(v["opacity"], np.float32),
        sh0=col("f_dc_0", "f_dc_1", "f_dc_2").reshape(N, 1, 3),
        shN=np.ascontiguousarray(shN),
    )
