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
    layout.json         where the user moved/rotated/scaled/duplicated objects in the viewer
    meta.json           name, settings and timings of the run (what was used to produce the files)
    status.json

Everything except input/ and status.json is a saved result: a job folder (or an exported .zip of it)
reopens without running VGGT, training or SAM again. `build_scene(..., reuse=True)` skips VGGT when
recon.npz exists, so splats can be retrained with other settings on the same cameras and depth.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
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


def read_meta(job: Path) -> dict:
    f = job / "meta.json"
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return {}


def update_meta(job: Path, **kw) -> dict:
    m = read_meta(job)
    m.update(kw)
    tmp = job / "meta.json.tmp"
    tmp.write_text(json.dumps(m, indent=1))
    tmp.replace(job / "meta.json")
    return m


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _versions() -> dict:
    out = {}
    for mod in ("torch", "gsplat", "numpy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 (not installed on this machine, e.g. gsplat on a Mac)
            pass
    return out


def build_scene(job: Path, num_frames: int = 20, backend: str = "omega", checkpoint: str | None = None,
                iterations: int = 7000, trainer: str | None = None, reuse: bool = False,
                seed: int = 0, progress: Progress = lambda *a: None) -> None:
    """Video -> key frames -> VGGT -> trained splats.

    reuse=True keeps the saved key frames and VGGT output (recon.npz) if the job has them, so only
    splat training runs. Objects extracted earlier are cleared: their labels refer to the old splats.
    """
    segment.free()  # make room on the GPU for VGGT
    if not read_meta(job).get("created"):
        update_meta(job, created=_now())

    if reuse and (job / "recon.npz").exists():
        progress("reconstruct", 0.0, "loading saved VGGT result (recon.npz), skipping inference")
        recon = Recon.load(job / "recon.npz")
        write_proc_frames(job, recon)
        frames = sorted((job / "frames").glob("*.jpg"))
    else:
        frames = _extract_frames(job, num_frames, progress)
        if backend == "omega" and not Path(checkpoint or os.environ.get("VGGT_OMEGA_CKPT") or "/nonexistent").exists():
            backend = "vggt"  # same fallback reconstruct() applies; keep the status message truthful
        label = {"omega": "VGGT-Omega", "vggt": "VGGT-1B"}.get(backend, backend)
        progress("reconstruct", 0.0, f"running {label} on {len(frames)} frames ({get_device()})")
        t = time.time()
        shutil.rmtree(job / "frames_proc", ignore_errors=True)  # SAM2 reads every JPEG in this folder
        recon = reconstruct(frames, job, backend=backend, checkpoint=checkpoint)
        update_meta(job, recon={"backend": backend, "num_frames": recon.num_frames,
                                "seconds": round(time.time() - t, 1), "date": _now()})
        progress("reconstruct", 1.0, f"done in {time.time() - t:.1f}s")

    train_scene(job, recon, frames, iterations=iterations, trainer=trainer, seed=seed, progress=progress)


def _extract_frames(job: Path, num_frames: int, progress: Progress) -> list[Path]:
    progress("frames", 0.0, "extracting key frames")
    inputs = sorted((job / "input").iterdir())
    videos = [p for p in inputs if p.suffix.lower() in VIDEO_EXTS]
    images = [p for p in inputs if p.suffix.lower() in IMAGE_EXTS]
    if (job / "frames").exists():
        shutil.rmtree(job / "frames")  # a smaller frame count must not leave stale extra frames
    if videos:
        return extract_video_frames(videos[0], job / "frames", num_frames)
    if images:
        return collect_images(images[:num_frames], job / "frames")
    raise ValueError("no video or images in input/ (an imported scene can only be retrained with reuse)")


def train_scene(job: Path, recon: Recon, frames: list[Path], iterations: int = 7000,
                trainer: str | None = None, seed: int = 0, progress: Progress = lambda *a: None) -> None:
    trainer = trainer or pick_trainer()
    train_progress = lambda f, msg: progress("train", f, msg)
    progress("train", 0.0, f"optimising Gaussians with {trainer}")
    # Train on the full-resolution key frames (default 1024 px; TRAIN_MAX_SIDE=0 keeps model resolution)
    max_side = int(os.environ.get("TRAIN_MAX_SIDE", "1024"))
    targets = hires_targets(recon, frames, max_side) if max_side > 0 and trainer != "none" else None
    t = time.time()
    if trainer == "gsplat":
        g = train(recon, iterations=iterations, progress=train_progress, targets=targets, seed=seed)
    elif trainer == "opensplat":
        from .opensplat import train_opensplat
        g = train_opensplat(recon, job / "frames_proc", job, iterations=iterations,
                            progress=train_progress, targets=targets)
    elif trainer == "none":
        g = feed_forward_splats(recon)
    else:
        raise ValueError(f"unknown trainer {trainer}")
    save_ply(g, job / "full.ply")
    write_cameras(job, recon)
    reset_objects(job)
    update_meta(job, train={"trainer": trainer, "iterations": iterations, "seed": seed,
                            "max_side": max_side if targets is not None else 0, "gaussians": len(g),
                            "seconds": round(time.time() - t, 1), "date": _now()},
                versions=_versions())
    progress("done", 1.0, f"{len(g)} Gaussians")


def write_proc_frames(job: Path, recon: Recon) -> None:
    """frames_proc/ (what SAM2 and the viewer use) is derived from recon.npz; recreate it if missing."""
    from PIL import Image
    proc = job / "frames_proc"
    proc.mkdir(exist_ok=True)
    for i, img in enumerate(recon.images):
        f = proc / f"{i:05d}.jpg"
        if not f.exists():
            Image.fromarray(img).save(f, quality=95)


def reset_objects(job: Path) -> None:
    """Undo every extraction: all Gaussians belong to the room again and the layout is cleared."""
    n = len(load_ply(job / "full.ply"))
    np.save(job / "labels.npy", np.zeros(n, np.int32))
    shutil.copyfile(job / "full.ply", job / "scene.ply")
    shutil.rmtree(job / "objects", ignore_errors=True)
    (job / "layout.json").unlink(missing_ok=True)
    cams = json.loads((job / "cameras.json").read_text())
    cams["objects"] = []
    (job / "cameras.json").write_text(json.dumps(cams))


def read_layout(job: Path) -> dict | None:
    try:
        return json.loads((job / "layout.json").read_text())
    except (OSError, ValueError):
        return None


def save_layout(job: Path, layout: dict) -> None:
    """layout = {"known": [object ids the viewer had seen], "instances": [{"object": id, "name": str,
    "position": [3], "quaternion": [x, y, z, w], "scale": [3]}]}, all relative to the scene's root.
    Objects missing from "known" (extracted later) are placed at their pivot on load."""
    tmp = job / "layout.json.tmp"
    tmp.write_text(json.dumps(layout))
    tmp.replace(job / "layout.json")


# ----------------------------------------------------------------------------- export / import

# Saved results that make up a scene. input/ (the video) is optional: it's only needed to re-extract
# frames, and recon.npz + frames/ already allow retraining splats without it.
_EXPORT = ["recon.npz", "frames", "frames_proc", "full.ply", "labels.npy", "scene.ply", "objects",
           "cameras.json", "layout.json", "meta.json"]


def export_job(job: Path, include_input: bool = False) -> Path:
    """Write the job's saved results to a temporary .zip and return its path (caller deletes it)."""
    fd, name = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    entries = _EXPORT + (["input"] if include_input else [])
    with zipfile.ZipFile(name, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for e in entries:
            p = job / e
            files = sorted(p.rglob("*")) if p.is_dir() else [p] if p.exists() else []
            for f in files:
                if f.is_file():
                    z.write(f, f.relative_to(job).as_posix())
    return Path(name)


def import_job(archive: Path, job: Path) -> None:
    """Unpack an exported scene into a new (empty) job folder and rebuild any derived file it lacks."""
    allowed = set(_EXPORT) | {"input"}
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        # An archive made by zipping the job folder itself has one extra top-level folder: strip it.
        prefix = ""
        if "recon.npz" not in names:
            hits = [n for n in names if n.endswith("/recon.npz") and n.count("/") == 1]
            if len(hits) != 1:
                raise ValueError("not a saved scene: recon.npz is missing")
            prefix = hits[0][: -len("recon.npz")]
        job.mkdir(parents=True)
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(prefix):
                continue
            rel = Path(info.filename[len(prefix):])
            if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] not in allowed:
                continue  # ignore anything that isn't part of a scene (and any path escaping the folder)
            dest = job / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)

    recon = Recon.load(job / "recon.npz")
    write_proc_frames(job, recon)
    if not (job / "cameras.json").exists():
        write_cameras(job, recon)
    if not (job / "full.ply").exists():
        return  # VGGT result only: the caller trains splats from it
    if not (job / "labels.npy").exists() or not (job / "scene.ply").exists():
        reset_objects(job)
    update_meta(job, imported=_now())


def has_scene(job: Path) -> bool:
    return all((job / f).exists() for f in ("recon.npz", "full.ply", "cameras.json"))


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
