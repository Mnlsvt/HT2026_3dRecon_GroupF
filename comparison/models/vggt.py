"""VGGT-1B (facebook/VGGT-1B, open weights): pip install git+https://github.com/facebookresearch/vggt.git

Weights: checkpoints/vggt/ (a .pt or .safetensors state dict, plus an optional JSON with the
constructor arguments img_size / patch_size / embed_dim), or $VGGT_WEIGHTS (file, folder or Hugging Face
id), else downloaded from facebook/VGGT-1B.

Architecture, as far as cross-view analysis is concerned:
    DINOv2 ViT-L image encoder (24 blocks, each frame alone)
    -> aggregator: 24 x [frame block (own frame) -> global block (all frames)]
Tokens per frame: 1 camera + 4 register + patch tokens (14 px patches).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pipeline.device import autocast_bf16
from pipeline.reconstruct import Recon, unrotate_recon
from .base import (Batch, CrossViewLayer, ReconModel, images_to_uint8, load_state_dict_file, resolve_weights,
                   strip_batch, to_shw, weight_files)


def load_images_long_side(frame_paths: list[Path], long_side: int = 518, patch: int = 14) -> torch.Tensor:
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


class VGGTModel(ReconModel):
    name = "vggt"
    label = "VGGT-1B"
    patch = 14

    def __init__(self, device: str | None = None, weights: str | None = None,
                 bf16_backbone: bool = True, long_side: int = 518):
        super().__init__(device)
        self.weights = resolve_weights(weights, "VGGT_WEIGHTS", "vggt", "facebook/VGGT-1B")
        self.bf16 = bf16_backbone and self.device == "cuda"
        self.long_side = long_side

    def load(self) -> None:
        import json
        from vggt.models.vggt import VGGT
        if Path(self.weights).exists():   # local state dict (+ config)
            file, cfg = weight_files(self.weights)
            args = json.loads(cfg.read_text()) if cfg else {}
            net = VGGT(**{k: args[k] for k in ("img_size", "patch_size", "embed_dim") if k in args})
            net.load_state_dict(load_state_dict_file(file))
            net.eval()
        else:
            net = VGGT.from_pretrained(self.weights).eval()
        # We only need cameras and depth, so drop the point and track heads to save VRAM.
        net.point_head = None
        net.track_head = None
        if self.bf16:
            net.aggregator.to(torch.bfloat16)
        self.net = net.to(self.device)

    def prepare(self, frame_paths: list[Path]) -> Batch:
        images = load_images_long_side(frame_paths, self.long_side, self.patch)
        rotated = images.shape[-2] > images.shape[-1]
        if rotated:  # VGGT only handles landscape well: run on sideways frames, convert back afterwards
            images = torch.rot90(images, k=1, dims=(-2, -1))
        return Batch(list(frame_paths), tuple(images.shape[-2:]), self.patch, rotated, data=images)

    def _forward(self, batch: Batch) -> Recon:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        images = batch.data.to(self.device)
        with autocast_bf16(self.device, self.bf16):
            preds = self.net(images)
        extr, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float(), images.shape[-2:])
        recon = Recon(
            images=images_to_uint8(images),
            extrinsics=strip_batch(extr).astype(np.float32),
            intrinsics=strip_batch(intr).astype(np.float32),
            depth=to_shw(preds["depth"]).astype(np.float32),
            conf=to_shw(preds["depth_conf"]).astype(np.float32),
        )
        return unrotate_recon(recon) if batch.rotated else recon

    def cross_view_layers(self) -> list[CrossViewLayer]:
        if self.net is None:
            self.load()
        agg = self.net.aggregator
        if agg.aa_block_size != 1 or list(agg.aa_order) != ["frame", "global"]:
            raise NotImplementedError(f"unexpected aggregator layout {agg.aa_order} x {agg.aa_block_size}")
        n_enc = len(getattr(agg.patch_embed, "blocks", []))
        total = n_enc + 2 * agg.depth
        return [CrossViewLayer(f"global.{i}", i, "global", blk, n_enc + 2 * i + 1, total)
                for i, blk in enumerate(agg.global_blocks)]
