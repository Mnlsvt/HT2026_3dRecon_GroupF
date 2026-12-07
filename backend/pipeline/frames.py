"""Turn an uploaded video (or a set of images) into a small set of sharp key frames."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _sharpness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def extract_video_frames(video_path: Path, out_dir: Path, num_frames: int = 20,
                         max_side: int = 1024) -> list[Path]:
    """Split the video into `num_frames` equal windows and keep the sharpest frame of each.

    Frames stay in temporal order, which both VGGT and SAM2 video propagation like.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    rotate = _orientation_fix(cap)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"Could not read frames from {video_path}")

    num_frames = min(num_frames, total)
    bounds = np.linspace(0, total, num_frames + 1).astype(int)
    # Only look at a handful of candidates per window to keep this fast.
    candidates_per_window = 5

    paths: list[Path] = []
    for i in range(num_frames):
        lo, hi = bounds[i], max(bounds[i] + 1, bounds[i + 1])
        idxs = np.unique(np.linspace(lo, hi - 1, candidates_per_window).astype(int))
        best, best_score = None, -1.0
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            score = _sharpness(frame)
            if score > best_score:
                best, best_score = frame, score
        if best is None:
            continue
        if rotate is not None:
            best = cv2.rotate(best, rotate)
        best = _resize_max_side(best, max_side)
        p = out_dir / f"{len(paths):05d}.jpg"
        cv2.imwrite(str(p), best, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    cap.release()
    if len(paths) < 2:
        raise ValueError("Need at least 2 usable frames from the video")
    return paths


def _orientation_fix(cap: cv2.VideoCapture):
    """Make frames come out the way the video plays on the phone.

    Phones record portrait videos as landscape pixels plus a "rotate 90°" tag. Players read the tag,
    but OpenCV may ignore it (depends on the build), which gives sideways frames. Ask OpenCV to apply
    it. If this build can't, return a cv2.rotate code so we rotate each frame ourselves.
    """
    angle = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if angle == 0 or cap.get(cv2.CAP_PROP_ORIENTATION_AUTO) == 1:
        return None
    return {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(angle)


def collect_images(image_paths: list[Path], out_dir: Path, max_side: int = 1024) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for p in sorted(image_paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        img = _resize_max_side(img, max_side)
        q = out_dir / f"{len(paths):05d}.jpg"
        cv2.imwrite(str(q), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(q)
    if not paths:
        raise ValueError("No readable images uploaded")
    return paths


def _resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
