"""Common interface for the feed-forward reconstruction models (VGGT, VGGT-Omega, Depth Anything 3).

Every model is used in two steps, so the same object serves plain inference and the analysis:

    model = load_model("da3")
    batch = model.prepare(frame_paths)   # resize/normalise exactly as the network expects
    recon = model.predict(batch)         # -> Recon: upright frames, cameras, depth, confidence
    model.unload()                       # free the GPU before the next stage

`prepare` is separate so that analysis code (comparison/probe.py) knows the token grid the network sees
before it runs, and can map image points to tokens with `Batch.to_net` / `Batch.patch_of`.
`cross_view_layers()` lists the blocks in which tokens of different frames attend to each other.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pipeline.reconstruct import Recon


@dataclass
class Batch:
    """Frames prepared for one model.

    Coordinates: analysis code works in normalised *upright* image coordinates (u, v) in [0, 1],
    u to the right and v down, the same for every model whatever resolution or patch size it uses.
    """
    paths: list[Path]
    net_hw: tuple[int, int]     # (H, W) of the images the transformer sees
    patch: int                  # patch size in pixels
    rotated: bool = False       # frames were turned 90° counter-clockwise before the network (VGGT, portrait)
    data: Any = None            # model-specific prepared input
    extra: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.paths)

    @property
    def grid(self) -> tuple[int, int]:
        """(rows, cols) of patch tokens per frame."""
        return self.net_hw[0] // self.patch, self.net_hw[1] // self.patch

    def to_net(self, u, v):
        """Upright normalised coords -> normalised coords in the network's input image."""
        if self.rotated:  # L = rot90_ccw(P): u_L = v_P, v_L = 1 - u_P
            return v, 1.0 - np.asarray(u)
        return u, v

    def patch_of(self, u, v) -> tuple[np.ndarray, np.ndarray]:
        """Upright normalised coords -> (row, col) of the patch token containing them."""
        un, vn = self.to_net(np.asarray(u, float), np.asarray(v, float))
        gh, gw = self.grid
        return (np.clip((vn * gh).astype(int), 0, gh - 1), np.clip((un * gw).astype(int), 0, gw - 1))

    def patch_centers_upright(self) -> tuple[np.ndarray, np.ndarray]:
        """Upright normalised (u, v) of every patch centre, as (gh, gw) arrays in token order."""
        gh, gw = self.grid
        vn, un = np.meshgrid((np.arange(gh) + 0.5) / gh, (np.arange(gw) + 0.5) / gw, indexing="ij")
        if self.rotated:  # inverse of to_net: u_P = 1 - v_L, v_P = u_L
            return 1.0 - vn, un
        return un, vn

    def grid_to_upright(self, a: np.ndarray) -> np.ndarray:
        """A per-patch map (..., gh, gw) in network orientation -> upright orientation (for plotting)."""
        return np.ascontiguousarray(np.rot90(a, k=-1, axes=(-2, -1))) if self.rotated else a


@dataclass(eq=False)
class CrossViewLayer:
    """One block in which tokens of different frames exchange information.

    kind: "global"   - every token attends to every token of every frame
          "register" - only camera/register tokens attend across frames (VGGT-Omega); patch tokens skip it
    position: where the block sits in the whole network, counting every transformer block the
              tokens pass through (image encoder included), 0 = first block, 1 = last.
    """
    id: str
    index: int
    kind: str
    block: torch.nn.Module
    block_index: int
    total_blocks: int

    @property
    def position(self) -> float:
        return self.block_index / max(1, self.total_blocks - 1)


class ReconModel:
    name = "base"
    label = "base"
    patch = 14

    def __init__(self, device: str | None = None):
        from pipeline.device import get_device
        self.device = device or get_device()
        self.net: torch.nn.Module | None = None

    # -- to implement ------------------------------------------------------------------------
    def load(self) -> None:
        raise NotImplementedError

    def prepare(self, frame_paths: list[Path]) -> Batch:
        raise NotImplementedError

    def _forward(self, batch: Batch) -> Recon:
        raise NotImplementedError

    def cross_view_layers(self) -> list[CrossViewLayer]:
        raise NotImplementedError

    def keeps_frame_order(self, batch: Batch) -> bool:
        """False if the network permutes the frames internally for this batch (token i of the
        cross-view sequence then isn't frame i)."""
        return True

    # -- shared ------------------------------------------------------------------------------
    def predict(self, batch: Batch) -> Recon:
        if self.net is None:
            self.load()
        with torch.inference_mode():
            return self._forward(batch)

    def __call__(self, frame_paths: list[Path]) -> Recon:
        return self.predict(self.prepare(frame_paths))

    def unload(self) -> None:
        self.net = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def describe(self) -> dict:
        layers = self.cross_view_layers()
        return {"name": self.name, "label": self.label, "patch": self.patch,
                "cross_view_layers": [{"id": l.id, "kind": l.kind, "block_index": l.block_index,
                                       "total_blocks": l.total_blocks} for l in layers]}


# ----------------------------------------------------------------------------- weights on disk

# Local weights live in <repo>/checkpoints/<model>/ (git-ignored), e.g. checkpoints/vggt/vggt_1b.pt.
CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"
WEIGHT_EXTS = (".safetensors", ".pt", ".pth", ".bin")


def resolve_weights(spec: str | None, env: str, folder: str, default: str | None = None) -> str | None:
    """Where to load a model from: the argument, else $env, else checkpoints/<folder> if it holds weights,
    else `default` (a Hugging Face id). Returns a path or an id (None if there's nothing)."""
    for cand in (spec, os.environ.get(env)):
        if cand:
            return cand
    local = Path(os.environ.get("CHECKPOINTS_DIR", CHECKPOINTS)) / folder
    if local.is_dir() and any(p.suffix in WEIGHT_EXTS for p in local.iterdir()):
        return str(local)
    return default


def weight_files(path: str | Path) -> tuple[Path, Path | None]:
    """A weights file, or a folder holding one -> (weights file, its JSON config if there is one).
    The config is config.json, else the only other *.json next to the weights."""
    p = Path(path)
    if p.is_dir():
        found = [f for ext in WEIGHT_EXTS for f in sorted(p.glob(f"*{ext}"))]
        if not found:
            raise FileNotFoundError(f"no {'/'.join(WEIGHT_EXTS)} file in {p}")
        if len(found) > 1:
            raise ValueError(f"several weight files in {p}: {[f.name for f in found]}; pass the file itself")
        weights, folder = found[0], p
    elif p.is_file():
        weights, folder = p, p.parent
    else:
        raise FileNotFoundError(p)
    jsons = sorted(folder.glob("*.json"))
    cfg = folder / "config.json" if (folder / "config.json").exists() else jsons[0] if len(jsons) == 1 else None
    return weights, cfg


def load_state_dict_file(path: Path) -> dict:
    """State dict from a .safetensors or torch checkpoint (unwrapping {"model": ...} style wrappers)."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "module"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    return sd


# ----------------------------------------------------------------------------- shared helpers

def to_shw(t: torch.Tensor) -> np.ndarray:
    """Squeeze a depth/conf tensor of shape (B,S,H,W[,1]) or (S,H,W[,1]) down to (S,H,W)."""
    t = t.float().cpu()
    if t.ndim == 5:          # B, S, H, W, 1
        t = t[0, ..., 0]
    elif t.ndim == 4 and t.shape[-1] == 1:  # S, H, W, 1
        t = t[..., 0]
    elif t.ndim == 4:        # B, S, H, W
        t = t[0]
    return t.numpy()


def images_to_uint8(t: torch.Tensor) -> np.ndarray:
    """(B,S,3,H,W) or (S,3,H,W) floats in [0, 1] -> (S,H,W,3) uint8."""
    t = t.float().cpu()
    if t.ndim == 5:
        t = t[0]
    t = t.clamp(0, 1).permute(0, 2, 3, 1)
    return (t.numpy() * 255).round().astype(np.uint8)


def strip_batch(t: torch.Tensor) -> np.ndarray:
    t = t.float().cpu()
    if t.ndim == 4 and t.shape[0] == 1:
        t = t[0]
    return t.numpy()


def cameras_3x4(extr: np.ndarray) -> np.ndarray:
    """(S,3,4) or (S,4,4) world-to-camera -> (S,3,4) float32."""
    return np.ascontiguousarray(extr[:, :3, :4]).astype(np.float32)
