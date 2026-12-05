"""Pick the compute device and the splat trainer for this machine.

Device:   CUDA (NVIDIA)  >  MPS (Apple Silicon)  >  CPU
Trainer:  set SPLAT_TRAINER=gsplat|opensplat|none, or let `pick_trainer` choose:
          gsplat     - CUDA only, best quality and speed, runs in-process
          opensplat  - external binary, runs on Apple Metal (and CUDA/CPU); used on Macs
          none       - no optimisation: VGGT's per-pixel points become the splats directly
"""

from __future__ import annotations

import os
import shutil
from contextlib import nullcontext

import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def autocast_bf16(device: str, enabled: bool = True):
    """bf16 autocast on CUDA only; on MPS/CPU we stay in fp32 (safer, and Macs have the memory)."""
    if enabled and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def opensplat_binary() -> str | None:
    path = os.environ.get("OPENSPLAT_BIN") or shutil.which("opensplat")
    return path if path and os.path.exists(path) else None


def pick_trainer() -> str:
    forced = os.environ.get("SPLAT_TRAINER")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "gsplat"
    if opensplat_binary():
        return "opensplat"
    return "none"
