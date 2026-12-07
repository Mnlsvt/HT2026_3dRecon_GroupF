"""Feed-forward reconstruction with VGGT-Omega (default) or VGGT (fallback).

Output (saved as recon.npz and the processed frames as JPEGs):
    images      (S, H, W, 3) uint8   - frames exactly as the model saw them
    extrinsics  (S, 3, 4)   float32  - world-to-camera, OpenCV convention (x right, y down, z forward)
    intrinsics  (S, 3, 3)   float32  - in pixels of `images`
    depth       (S, H, W)   float32
    conf        (S, H, W)   float32  - depth confidence

Every later stage (splat training, SAM, lifting masks to 3D) uses the processed frames,
so pixels, masks and cameras always line up.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .device import autocast_bf16, get_device


@dataclass
class Recon:
    images: np.ndarray
    extrinsics: np.ndarray
    intrinsics: np.ndarray
    depth: np.ndarray
    conf: np.ndarray

    def save(self, path: Path) -> None:
        np.savez_compressed(path, images=self.images, extrinsics=self.extrinsics,
                            intrinsics=self.intrinsics, depth=self.depth, conf=self.conf)

    @staticmethod
    def load(path: Path) -> "Recon":
        d = np.load(path)
        return Recon(d["images"], d["extrinsics"], d["intrinsics"], d["depth"], d["conf"])

    @property
    def num_frames(self) -> int:
        return self.images.shape[0]

    def cam_to_world(self) -> np.ndarray:
        """(S, 4, 4) camera-to-world matrices (OpenCV camera axes)."""
        S = self.num_frames
        w2c = np.tile(np.eye(4, dtype=np.float32), (S, 1, 1))
        w2c[:, :3, :4] = self.extrinsics
        return np.linalg.inv(w2c).astype(np.float32)

    def world_points(self) -> np.ndarray:
        """Unproject every pixel's depth into world space -> (S, H, W, 3)."""
        S, H, W = self.depth.shape
        u, v = np.meshgrid(np.arange(W, dtype=np.float32) + 0.5, np.arange(H, dtype=np.float32) + 0.5)
        pix = np.stack([u, v, np.ones_like(u)], -1)  # H, W, 3
        out = np.empty((S, H, W, 3), dtype=np.float32)
        c2w = self.cam_to_world()
        for s in range(S):
            rays = pix @ np.linalg.inv(self.intrinsics[s]).T  # H, W, 3  (z = 1)
            pts_cam = rays * self.depth[s][..., None]
            out[s] = pts_cam @ c2w[s, :3, :3].T + c2w[s, :3, 3]
        return out


def _to_shw(t: torch.Tensor) -> np.ndarray:
    """Squeeze a depth/conf tensor of shape (B,S,H,W[,1]) or (S,H,W) down to (S,H,W)."""
    t = t.float().cpu()
    if t.ndim == 5:          # B, S, H, W, 1
        t = t[0, ..., 0]
    elif t.ndim == 4 and t.shape[-1] == 1:  # S, H, W, 1
        t = t[..., 0]
    elif t.ndim == 4:        # B, S, H, W
        t = t[0]
    return t.numpy()


def _images_to_uint8(t: torch.Tensor) -> np.ndarray:
    t = t.float().cpu()
    if t.ndim == 5:
        t = t[0]
    t = t.clamp(0, 1).permute(0, 2, 3, 1)  # S, H, W, 3
    return (t.numpy() * 255).round().astype(np.uint8)


def _strip_batch(t: torch.Tensor) -> np.ndarray:
    t = t.float().cpu()
    if t.ndim == 4:
        t = t[0]
    return t.numpy()


def _load_state_dict(path: str) -> dict:
    sd = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "module"):
        if isinstance(sd, dict) and key in sd and isinstance(sd[key], dict):
            sd = sd[key]
    return sd


@torch.no_grad()
def run_vggt_omega(frame_paths: list[Path], checkpoint: str, resolution: int = 512,
                   bf16_backbone: bool = True) -> Recon:
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    model = VGGTOmega()
    model.load_state_dict(_load_state_dict(checkpoint))
    model.eval()
    device = get_device()
    bf16 = bf16_backbone and device == "cuda"
    if bf16:
        # The aggregator holds most of the 1.1B params. Casting it on the CPU *before* moving
        # to the GPU keeps peak VRAM at about 2.3 GB of weights instead of 4.6 GB. Needed on 8 GB cards.
        # On Apple Silicon (MPS) we keep fp32: unified memory is larger and bf16 support is patchier.
        model.aggregator.to(torch.bfloat16)
    model.to(device)

    images = load_and_preprocess_images([str(p) for p in frame_paths],
                                        image_resolution=resolution).to(device)
    with torch.inference_mode(), autocast_bf16(device, bf16):
        preds = model(images)

    extr, intr = encoding_to_camera(preds["pose_enc"].float(), preds["images"].shape[-2:])
    recon = Recon(
        images=_images_to_uint8(preds["images"]),
        extrinsics=_strip_batch(extr).astype(np.float32),
        intrinsics=_strip_batch(intr).astype(np.float32),
        depth=_to_shw(preds["depth"]).astype(np.float32),
        conf=_to_shw(preds["depth_conf"]).astype(np.float32),
    )
    del model, preds, images
    _free_gpu()
    return recon


def _load_images_long_side(frame_paths: list[Path], long_side: int = 518, patch: int = 14) -> torch.Tensor:
    """Resize so the longer side is `long_side`, with both sides multiples of the patch size. No cropping.

    VGGT's own loader fixes the *width* at 518 and center-crops the height to 518, which cuts off
    ~40% of a portrait phone frame. This gives 518x294 for landscape (same as VGGT's loader) and
    294x518 for portrait. All frames of one video share an aspect ratio, so they still batch together.
    """
    imgs = []
    for p in frame_paths:
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = long_side / max(w, h)
        nw = max(patch, round(w * s / patch) * patch)
        nh = max(patch, round(h * s / patch) * patch)
        im = im.resize((nw, nh), Image.Resampling.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1))
    shapes = {tuple(t.shape) for t in imgs}
    if len(shapes) > 1:
        raise ValueError(f"frames have different sizes after resizing: {shapes}")
    return torch.stack(imgs)


def unrotate_recon(r: Recon) -> Recon:
    """Map a reconstruction of frames rotated 90° counter-clockwise (portrait -> landscape) back to the
    upright portrait frames.

    VGGT was trained on landscape images. Given portrait input it predicts the same field of view
    for both axes, so fx/fy comes out as W/H (~0.57) and the scene is stretched ~1.76x horizontally.
    So we run it on sideways frames and convert the result exactly. With L = rot90_ccw(P):
        x_L = y_P,  y_L = W_P - x_P
    =>  fx_P = fy_L,  fy_P = fx_L,  cx_P = W_P - cy_L,  cy_P = cx_L
        camera axes: X_P = -Y_L, Y_P = X_L, Z_P = Z_L   (R_P = M R_L, t_P = M t_L)
    """
    M = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], np.float32)
    S, H_l, W_l = r.depth.shape
    W_p = H_l
    K = np.zeros_like(r.intrinsics)
    K[:, 0, 0] = r.intrinsics[:, 1, 1]
    K[:, 1, 1] = r.intrinsics[:, 0, 0]
    K[:, 0, 2] = W_p - r.intrinsics[:, 1, 2]
    K[:, 1, 2] = r.intrinsics[:, 0, 2]
    K[:, 2, 2] = 1
    E = np.einsum("ij,sjk->sik", M, r.extrinsics).astype(np.float32)
    rot = lambda a: np.ascontiguousarray(np.rot90(a, k=-1, axes=(1, 2)))  # undo the CCW turn
    return Recon(images=rot(r.images), extrinsics=E, intrinsics=K.astype(np.float32),
                 depth=rot(r.depth), conf=rot(r.conf))


@torch.no_grad()
def run_vggt(frame_paths: list[Path], bf16_backbone: bool = True) -> Recon:
    from vggt.models.vggt import VGGT
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT.from_pretrained("facebook/VGGT-1B").eval()
    # We only need cameras and depth, so drop the point and track heads to save VRAM.
    model.point_head = None
    model.track_head = None
    device = get_device()
    bf16 = bf16_backbone and device == "cuda"
    if bf16:
        model.aggregator.to(torch.bfloat16)
    model.to(device)

    images = _load_images_long_side(frame_paths)
    portrait = images.shape[-2] > images.shape[-1]
    if portrait:  # VGGT only handles landscape well: run on sideways frames, convert back afterwards
        images = torch.rot90(images, k=1, dims=(-2, -1))
    images = images.to(device)
    with torch.inference_mode(), autocast_bf16(device, bf16):
        preds = model(images)
    extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float(), images.shape[-2:])
    recon = Recon(
        images=_images_to_uint8(images),
        extrinsics=_strip_batch(extr).astype(np.float32),
        intrinsics=_strip_batch(intr).astype(np.float32),
        depth=_to_shw(preds["depth"]).astype(np.float32),
        conf=_to_shw(preds["depth_conf"]).astype(np.float32),
    )
    if portrait:
        recon = unrotate_recon(recon)
    del model, preds, images
    _free_gpu()
    return recon


def reconstruct(frame_paths: list[Path], out_dir: Path, backend: str = "omega",
                checkpoint: str | None = None, resolution: int = 512) -> Recon:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "omega":
        checkpoint = checkpoint or os.environ.get("VGGT_OMEGA_CKPT")
        if not checkpoint or not Path(checkpoint).exists():
            print("[reconstruct] VGGT-Omega checkpoint not found (set VGGT_OMEGA_CKPT); "
                  "falling back to the open facebook/VGGT-1B model.", flush=True)
            backend = "vggt"
        else:
            recon = run_vggt_omega(frame_paths, checkpoint, resolution)
    if backend == "vggt":
        recon = run_vggt(frame_paths)
    elif backend != "omega":
        raise ValueError(f"unknown backend {backend}")

    recon.save(out_dir / "recon.npz")
    # Save the processed frames for SAM2 (it wants a folder of JPEGs named 00000.jpg, 00001.jpg, ...)
    proc = out_dir / "frames_proc"
    proc.mkdir(exist_ok=True)
    for i, img in enumerate(recon.images):
        Image.fromarray(img).save(proc / f"{i:05d}.jpg", quality=95)
    return recon


def hires_targets(recon: Recon, frames: list[Path], max_side: int = 1024,
                  aspect_tol: float = 0.02) -> tuple[np.ndarray, np.ndarray] | None:
    """Full-resolution training images, plus intrinsics scaled to match them.

    VGGT works at ~518 px, but splats trained at that size look blurry in a full-screen viewer.
    The key frames were saved at up to 1024 px, and our loader only *resizes* (no crop or pad),
    so scaling fx and cx by the width ratio and fy and cy by the height ratio maps the cameras exactly.
    Returns None (stay at model resolution) when the aspect ratios disagree, which means the
    model's loader cropped or padded and a plain rescale would misalign the cameras.
    """
    S, h, w = recon.depth.shape
    if len(frames) != S:
        return None
    imgs = []
    for p in frames:
        im = Image.open(p).convert("RGB")
        W, H = im.size
        s = min(1.0, max_side / max(W, H))
        if s < 1:
            im = im.resize((round(W * s), round(H * s)), Image.Resampling.LANCZOS)
        imgs.append(np.asarray(im))
    H, W = imgs[0].shape[:2]
    if any(i.shape[:2] != (H, W) for i in imgs):
        return None
    if abs((W / H) / (w / h) - 1) > aspect_tol:
        print(f"[hires] aspect mismatch {W}x{H} vs model {w}x{h}: training at model resolution", flush=True)
        return None
    if W <= w:
        return None  # nothing to gain
    Ks = recon.intrinsics.copy()
    Ks[:, 0, :] *= W / w   # fx, skew, cx
    Ks[:, 1, :] *= H / h   # fy, cy
    return np.stack(imgs), Ks.astype(np.float32)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
