"""Click-to-segment with SAM 2.1 tiny (~39M params, <1 GB VRAM).

preview()   : one frame, instant feedback while the user clicks.
propagate() : track the same object through every processed frame (SAM2 video predictor),
              which gives the multi-view masks needed to pick out the right Gaussians.
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .device import autocast_bf16, get_device

MODEL_ID = "facebook/sam2.1-hiera-tiny"
_cache: dict = {}


def _image_predictor():
    if "image" not in _cache:
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        _cache["image"] = SAM2ImagePredictor.from_pretrained(MODEL_ID, device=get_device())
    return _cache["image"]


def _video_predictor():
    if "video" not in _cache:
        from sam2.sam2_video_predictor import SAM2VideoPredictor
        _cache["video"] = SAM2VideoPredictor.from_pretrained(MODEL_ID, device=get_device())
    return _cache["video"]


def free() -> None:
    """Release SAM models (call before the memory-hungry reconstruction/training stages)."""
    _cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()


@torch.inference_mode()
def preview(frame_path: Path, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """points: (P, 2) pixel xy in the processed frame; labels: (P,) 1=object, 0=background."""
    pred = _image_predictor()
    img = np.array(Image.open(frame_path).convert("RGB"))
    with autocast_bf16(get_device()):
        pred.set_image(img)
        multi = len(points) == 1  # a single click is ambiguous, so ask for 3 masks and keep the best
        masks, scores, _ = pred.predict(point_coords=points.astype(np.float32),
                                        point_labels=labels.astype(np.int32),
                                        multimask_output=multi)
    return masks[int(np.argmax(scores))].astype(bool)


@torch.inference_mode()
def propagate(frames_dir: Path, frame_idx: int, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Returns (S, H, W) bool masks for every processed frame."""
    pred = _video_predictor()
    with autocast_bf16(get_device()):
        state = pred.init_state(video_path=str(frames_dir), offload_video_to_cpu=True)
        pred.add_new_points_or_box(state, frame_idx=frame_idx, obj_id=1,
                                   points=points.astype(np.float32), labels=labels.astype(np.int32))
        S = state["num_frames"]
        H, W = state["video_height"], state["video_width"]
        masks = np.zeros((S, H, W), bool)
        for reverse in (False, True):
            for fi, _obj_ids, logits in pred.propagate_in_video(state, start_frame_idx=frame_idx,
                                                                reverse=reverse):
                masks[fi] = (logits[0, 0] > 0).cpu().numpy()
        pred.reset_state(state)
    return masks
