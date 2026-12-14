"""VGGT-Omega (gated weights, see README): https://github.com/facebookresearch/vggt-omega

Architecture, as far as cross-view analysis is concerned:
    DINOv3 ViT-L image encoder (24 blocks, each frame alone, 16 px patches)
    -> aggregator: 24 x [frame block (own frame) -> inter-frame block]
The inter-frame block is "global" (all tokens of all frames) except at register_attention_block_indices
(by default 2, 6, 9, 14, 20): there only the camera + 16 register tokens of all frames attend to each
other and patch tokens skip the block. Tokens per frame: 1 camera + 16 register + patch tokens.

Weights: checkpoints/vggt-omega/ (the .pt file), or $VGGT_OMEGA_CKPT (file or folder). The input
resolution must match the checkpoint: vggt_omega_1b_416_reproduce.pt (recommended for benchmarking) was
trained at 416, vggt_omega_1b_512.pt at 512. It's read from the file name unless set with
$VGGT_OMEGA_RES or resolution=.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np
import torch

from pipeline.device import autocast_bf16
from pipeline.reconstruct import Recon
from .base import (Batch, CrossViewLayer, ReconModel, images_to_uint8, load_state_dict_file, resolve_weights,
                   strip_batch, to_shw, weight_files)


def omega_checkpoint(checkpoint: str | None = None) -> str | None:
    """The checkpoint file to use (argument, $VGGT_OMEGA_CKPT or checkpoints/vggt-omega/), or None."""
    ckpt = resolve_weights(checkpoint, "VGGT_OMEGA_CKPT", "vggt-omega")
    if not ckpt or not Path(ckpt).exists():
        return None
    return str(weight_files(ckpt)[0])


def checkpoint_resolution(path: str) -> int:
    """416 or 512 from names like vggt_omega_1b_416_reproduce.pt; 512 (the original release) otherwise."""
    m = re.search(r"_(416|512)(?:_|\.|$)", Path(path).name)
    return int(m.group(1)) if m else 512


class VGGTOmegaModel(ReconModel):
    name = "omega"
    label = "VGGT-Omega"
    patch = 16

    def __init__(self, device: str | None = None, checkpoint: str | None = None, resolution: int | None = None,
                 bf16_backbone: bool = True):
        super().__init__(device)
        self.checkpoint = omega_checkpoint(checkpoint)
        if self.checkpoint is None:
            raise FileNotFoundError("VGGT-Omega checkpoint not found (put it in checkpoints/vggt-omega/, "
                                    "pass checkpoint= or set VGGT_OMEGA_CKPT)")
        self.resolution = int(resolution or os.environ.get("VGGT_OMEGA_RES") or checkpoint_resolution(self.checkpoint))
        self.label = f"VGGT-Omega-{self.resolution}"
        self.bf16 = bf16_backbone and self.device == "cuda"

    def load(self) -> None:
        from vggt_omega.models import VGGTOmega
        net = VGGTOmega()
        net.load_state_dict(load_state_dict_file(Path(self.checkpoint)))
        net.eval()
        if self.bf16:
            # The aggregator holds most of the 1.1B params. Casting it on the CPU *before* moving
            # to the GPU keeps peak VRAM at about 2.3 GB of weights instead of 4.6 GB. Needed on 8 GB cards.
            # On Apple Silicon (MPS) we keep fp32: unified memory is larger and bf16 support is patchier.
            net.aggregator.to(torch.bfloat16)
        self.net = net.to(self.device)

    def prepare(self, frame_paths: list[Path]) -> Batch:
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        images = load_and_preprocess_images([str(p) for p in frame_paths], image_resolution=self.resolution)
        return Batch(list(frame_paths), tuple(images.shape[-2:]), self.patch, data=images)

    def _forward(self, batch: Batch) -> Recon:
        from vggt_omega.utils.pose_enc import encoding_to_camera
        images = batch.data.to(self.device)
        with autocast_bf16(self.device, self.bf16):
            preds = self.net(images)
        extr, intr = encoding_to_camera(preds["pose_enc"].float(), preds["images"].shape[-2:])
        return Recon(
            images=images_to_uint8(preds["images"]),
            extrinsics=strip_batch(extr).astype(np.float32),
            intrinsics=strip_batch(intr).astype(np.float32),
            depth=to_shw(preds["depth"]).astype(np.float32),
            conf=to_shw(preds["depth_conf"]).astype(np.float32),
        )

    def cross_view_layers(self) -> list[CrossViewLayer]:
        if self.net is None:
            self.load()
        agg = self.net.aggregator
        n_enc = len(getattr(agg.patch_embed, "blocks", []))
        total = n_enc + 2 * agg.depth
        return [CrossViewLayer(f"{kind}.{i}", i, kind, blk, n_enc + 2 * i + 1, total)
                for i, (blk, kind) in enumerate(zip(agg.inter_frame_blocks, agg.inter_frame_attention_types))]
