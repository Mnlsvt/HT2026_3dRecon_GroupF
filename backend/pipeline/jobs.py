"""High-level stages that operate on one job folder.

data/jobs/<id>/
    input/              uploaded files
    frames/             extracted key frames
    frames_proc/        frames at model resolution (shared by splats, SAM and lifting)
    recon.npz           VGGT(-Omega) output
    full.ply            all trained Gaussians (never modified after training)
    labels.npy          (N,) int: 0 = scene, k = object k
    scene.ply           Gaussians with label 0  (what the viewer shows as the room)
    objects/<k>.ply     object k, centred at its pivot
    cameras.json        cameras + object pivots for the viewer
    status.json
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import segment
from .frames import IMAGE_EXTS, VIDEO_EXTS, collect_images, extract_video_frames
from .gaussians import load_ply, save_ply
from .lift import select_gaussians
from .reconstruct import Recon, hires_targets, reconstruct
from .device import get_device, pick_trainer
from .train_splat import feed_forward_splats, train

Progress = Callable[[str, float, str], None]


def build_scene(job: Path, num_frames: int = 20, backend: str = "omega", checkpoint: str | None = None,
                iterations: int = 7000, trainer: str | None = None,
                progress: Progress = lambda *a: None) -> None:
    segment.free()  # make room on the GPU for VGGT

    progress("frames", 0.0, "extracting key frames")
    inputs = sorted((job / "input").iterdir())
    videos = [p for p in inputs if p.suffix.lower() in VIDEO_EXTS]
    images = [p for p in inputs if p.suffix.lower() in IMAGE_EXTS]
    if videos:
        frames = extract_video_frames(videos[0], job / "frames", num_frames)
    else:
        frames = collect_images(images[:num_frames], job / "frames")

    if backend == "omega" and not Path(checkpoint or os.environ.get("VGGT_OMEGA_CKPT") or "/nonexistent").exists():
        backend = "vggt"  # same fallback reconstruct() applies; keep the status message truthful
    label = {"omega": "VGGT-Omega", "vggt": "VGGT-1B"}.get(backend, backend)
    progress("reconstruct", 0.0, f"running {label} on {len(frames)} frames ({get_device()})")
    t = time.time()
    recon = reconstruct(frames, job, backend=backend, checkpoint=checkpoint)
    progress("reconstruct", 1.0, f"done in {time.time() - t:.1f}s")

    trainer = trainer or pick_trainer()
    train_progress = lambda f, msg: progress("train", f, msg)
    progress("train", 0.0, f"optimising Gaussians with {trainer}")
    # Train on the full-resolution key frames (default 1024 px; TRAIN_MAX_SIDE=0 keeps model resolution)
    max_side = int(os.environ.get("TRAIN_MAX_SIDE", "1024"))
    targets = hires_targets(recon, frames, max_side) if max_side > 0 and trainer != "none" else None
    if trainer == "gsplat":
        g = train(recon, iterations=iterations, progress=train_progress, targets=targets)
    elif trainer == "opensplat":
        from .opensplat import train_opensplat
        g = train_opensplat(recon, job / "frames_proc", job, iterations=iterations,
                            progress=train_progress, targets=targets)
    elif trainer == "none":
        g = feed_forward_splats(recon)
    else:
        raise ValueError(f"unknown trainer {trainer}")
    save_ply(g, job / "full.ply")
    np.save(job / "labels.npy", np.zeros(len(g), np.int32))
    save_ply(g, job / "scene.ply")
    write_cameras(job, recon)
    progress("done", 1.0, f"{len(g)} Gaussians")


def segment_preview(job: Path, frame: int, points, labels) -> np.ndarray:
    return segment.preview(job / "frames_proc" / f"{frame:05d}.jpg",
                           np.asarray(points, np.float32), np.asarray(labels, np.int32))


def extract_object(job: Path, frame: int, points, labels, progress: Progress = lambda *a: None) -> dict:
    progress("segment", 0.0, "tracking object through frames")
    masks = segment.propagate(job / "frames_proc", frame,
                              np.asarray(points, np.float32), np.asarray(labels, np.int32))
    segment.free()

    progress("lift", 0.3, "selecting Gaussians")
    recon = Recon.load(job / "recon.npz")
    g = load_ply(job / "full.ply")
    lbl = np.load(job / "labels.npy")
    sel = select_gaussians(g, recon, masks, exclude=lbl > 0)
    if sel.sum() < 50:
        raise RuntimeError(f"Only {int(sel.sum())} Gaussians matched the mask; try clicking again "
                           "or adding more points.")

    obj_id = int(lbl.max()) + 1
    lbl[sel] = obj_id
    np.save(job / "labels.npy", lbl)

    obj = g.subset(sel)
    pivot = np.median(obj.means, axis=0).astype(np.float32)
    save_ply(obj.translated(-pivot), job / "objects" / f"{obj_id}.ply")
    save_ply(g.subset(lbl == 0), job / "scene.ply")

    cams = json.loads((job / "cameras.json").read_text())
    cams.setdefault("objects", []).append({
        "id": obj_id, "pivot": pivot.tolist(), "count": int(sel.sum()),
        "url": f"objects/{obj_id}.ply", "frame": frame, "points": points,
    })
    (job / "cameras.json").write_text(json.dumps(cams))
    progress("done", 1.0, f"object {obj_id}: {int(sel.sum())} Gaussians")
    return cams["objects"][-1]


def write_cameras(job: Path, recon: Recon) -> None:
    c2w = recon.cam_to_world()
    S, H, W = recon.depth.shape
    data = {
        "width": W, "height": H,
        "median_depth": float(np.median(recon.depth)),
        "frames": [{"c2w": c2w[s].tolist(), "K": recon.intrinsics[s].tolist(),
                    "image": f"frames_proc/{s:05d}.jpg"} for s in range(S)],
        "objects": [],
    }
    (job / "cameras.json").write_text(json.dumps(data))
