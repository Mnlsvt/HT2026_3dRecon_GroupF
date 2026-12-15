"""Feed-forward reconstruction: cameras + depth for every key frame, from one of three models.

    vggt   VGGT-1B           pip install git+https://github.com/facebookresearch/vggt.git (weights download)
    omega  VGGT-Omega        code bundled in backend/third_party/, plus the gated .pt (see find_omega_checkpoint)
    da3    Depth Anything 3  code bundled in backend/third_party/; weights download, or checkpoints/da3/

available_backends() says which of them this machine can run, and why not.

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
import importlib.util
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .device import autocast_bf16, get_device

REPO = Path(__file__).resolve().parents[2]
CHECKPOINTS = Path(os.environ.get("CHECKPOINTS_DIR", REPO / "checkpoints"))
LABELS = {"omega": "VGGT-Omega", "vggt": "VGGT-1B", "da3": "Depth Anything 3"}
DA3_DEFAULT = "depth-anything/DA3-LARGE-1.1"  # Hugging Face id, downloaded on first use


def find_omega_checkpoint(checkpoint: str | None = None) -> str | None:
    """The VGGT-Omega .pt to use: the argument, else $VGGT_OMEGA_CKPT, else the only .pt in
    checkpoints/vggt-omega/, else a vggt_omega*.pt in the repo root. None if there's none."""
    for cand in (checkpoint, os.environ.get("VGGT_OMEGA_CKPT")):
        if cand:
            return cand if Path(cand).is_file() else None
    found = sorted((CHECKPOINTS / "vggt-omega").glob("*.pt")) or sorted(REPO.glob("vggt_omega*.pt"))
    return str(found[0]) if found else None


def omega_resolution(checkpoint: str) -> int:
    """Input resolution the checkpoint was trained at: 416 for vggt_omega_1b_416_reproduce.pt, 512 for
    vggt_omega_1b_512.pt (also the default). $VGGT_OMEGA_RES overrides."""
    if os.environ.get("VGGT_OMEGA_RES"):
        return int(os.environ["VGGT_OMEGA_RES"])
    m = re.search(r"_(416|512)(?:_|\.|$)", Path(checkpoint).name)
    return int(m.group(1)) if m else 512


def da3_weights() -> str:
    """$DA3_MODEL (a folder or a Hugging Face id), else checkpoints/da3/ if it holds weights, else DA3_DEFAULT."""
    if os.environ.get("DA3_MODEL"):
        return os.environ["DA3_MODEL"]
    local = CHECKPOINTS / "da3"
    if local.is_dir() and any(local.glob("*.safetensors")):
        return str(local)
    return DA3_DEFAULT


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_backends() -> dict[str, dict]:
    """{name: {"label", "available", "reason"}} for every backend, in the order the UI lists them."""
    out = {}
    ok = _has_module("vggt")
    out["vggt"] = {"label": LABELS["vggt"], "available": ok,
                   "reason": None if ok else "vggt package not installed"}
    ckpt = find_omega_checkpoint()
    if not _has_module("vggt_omega"):
        reason = "vggt_omega package not installed"
    elif not ckpt:
        reason = "checkpoint not found (set VGGT_OMEGA_CKPT or put the .pt in checkpoints/vggt-omega/)"
    else:
        reason = None
    label = LABELS["omega"] + (f" ({omega_resolution(ckpt)})" if ckpt else "")
    out["omega"] = {"label": label, "available": reason is None, "reason": reason}
    ok = _has_module("depth_anything_3")
    w = da3_weights()
    name = w.rsplit("/", 1)[-1] if not Path(w).exists() else Path(w).name
    out["da3"] = {"label": f"{LABELS['da3']} ({name})", "available": ok,
                  "reason": None if ok else "depth_anything_3 package not installed"}
    return out


def default_backend() -> str:
    """$RECON_BACKEND if it can run here, else the first available of omega, vggt, da3."""
    avail = available_backends()
    pref = os.environ.get("RECON_BACKEND")
    for b in ([pref] if pref else []) + ["omega", "vggt", "da3"]:
        if avail.get(b, {}).get("available"):
            return b
    return pref or "vggt"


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


def crop_padded_recon(r: Recon, pad: int, width: int) -> Recon:
    """Undo horizontal padding: keep columns [pad, pad + width) and shift the principal point.
    Focal lengths and camera poses are unaffected by padding."""
    K = r.intrinsics.copy()
    K[:, 0, 2] -= pad
    sl = (slice(None), slice(None), slice(pad, pad + width))
    c = lambda a: np.ascontiguousarray(a[sl])
    return Recon(images=c(r.images), extrinsics=r.extrinsics, intrinsics=K, depth=c(r.depth), conf=c(r.conf))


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
    S, _, H, W = images.shape
    pad = (H - W) // 2 if H > W else 0
    if pad:
        # Portrait: VGGT predicts a wrong (equal-FoV) focal length for tall images, so pad them to a square
        # with white, as VGGT's own "pad" loader does, and crop the outputs back afterwards.
        # We compared upright, rotated-to-landscape and padded on real portrait videos. Padding gave the
        # correct fx/fy, the best agreement between neighbouring frames, and an upright world frame.
        square = torch.ones(S, 3, H, H)
        square[:, :, :, pad:pad + W] = images
        images = square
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
    if pad:
        recon = crop_padded_recon(recon, pad, W)
    del model, preds, images
    _free_gpu()
    return recon


_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@torch.no_grad()
def run_da3(frame_paths: list[Path], weights: str | None = None, process_res: int = 504,
            ref_view_strategy: str = "saddle_balanced") -> Recon:
    """Depth Anything 3 (https://github.com/ByteDance-Seed/Depth-Anything-3), same as
    comparison/models/da3.py. The code is bundled in backend/third_party/ (see the README there for the
    few extra pip packages it needs).

    Weights: $DA3_MODEL, else checkpoints/da3/ (config.json + one .safetensors; "model_name" in the
    config picks the network, e.g. da3-giant), else depth-anything/DA3-LARGE-1.1 from Hugging Face.
    With 3+ frames DA3 picks its own reference view internally; outputs come back in input order.
    """
    from depth_anything_3.api import DepthAnything3

    weights = weights or da3_weights()
    if Path(weights).is_dir():
        # Like from_pretrained, but any file name: build the network named in config.json, then load the
        # safetensors strictly. Tied weights are stored once; the file's metadata maps each dropped name
        # to the stored one, so put those back first.
        from safetensors import safe_open
        from safetensors.torch import load_file
        files = sorted(Path(weights).glob("*.safetensors"))
        cfg = Path(weights) / "config.json"
        if len(files) != 1 or not cfg.exists():
            raise FileNotFoundError(f"{weights}: need config.json and exactly one .safetensors file")
        api = DepthAnything3(model_name=json.loads(cfg.read_text())["model_name"])
        sd = load_file(str(files[0]))
        with safe_open(str(files[0]), "pt") as f:
            aliases = f.metadata() or {}
        sd.update({a: sd[o] for a, o in aliases.items() if a not in sd and o in sd})
        api.load_state_dict(sd, strict=True)
    else:
        api = DepthAnything3.from_pretrained(weights)
    device = get_device()
    api = api.to(device).eval()

    # DA3's own preprocessing: longest side -> process_res, sides multiples of 14, ImageNet normalisation
    imgs, _, _ = api.input_processor([str(p) for p in frame_paths], None, None, process_res, "upper_bound_resize")
    with torch.inference_mode():
        raw = api.forward(imgs.to(device)[None].float(), None, None, [], False, False, ref_view_strategy)
        pred = api.output_processor(raw)
    rgb = imgs.permute(0, 2, 3, 1).cpu().numpy() * _STD + _MEAN
    extr = np.asarray(pred.extrinsics)
    recon = Recon(
        images=(np.clip(rgb, 0, 1) * 255).round().astype(np.uint8),
        extrinsics=np.ascontiguousarray(extr[:, :3, :4]).astype(np.float32),
        intrinsics=np.asarray(pred.intrinsics, np.float32),
        depth=np.asarray(pred.depth, np.float32),
        conf=np.asarray(pred.conf if pred.conf is not None else np.ones_like(pred.depth), np.float32),
    )
    del api, raw, pred, imgs
    _free_gpu()
    return recon


def reconstruct(frame_paths: list[Path], out_dir: Path, backend: str = "omega",
                checkpoint: str | None = None, resolution: int | None = None) -> Recon:
    out_dir.mkdir(parents=True, exist_ok=True)
    if backend == "omega":
        ckpt = find_omega_checkpoint(checkpoint)
        if not ckpt:
            raise FileNotFoundError("VGGT-Omega checkpoint not found: set VGGT_OMEGA_CKPT or put the .pt "
                                    "in checkpoints/vggt-omega/")
        recon = run_vggt_omega(frame_paths, ckpt, resolution or omega_resolution(ckpt))
    elif backend == "vggt":
        recon = run_vggt(frame_paths)
    elif backend == "da3":
        recon = run_da3(frame_paths)
    else:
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
