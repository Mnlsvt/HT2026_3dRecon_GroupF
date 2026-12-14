"""Depth Anything 3 (https://github.com/ByteDance-Seed/Depth-Anything-3).

    pip install --no-deps git+https://github.com/ByteDance-Seed/Depth-Anything-3.git
    pip install einops omegaconf addict safetensors imageio

Weights: checkpoints/da3/ (config.json + one .safetensors file, any name), or $DA3_MODEL (a folder or
a Hugging Face id), else downloaded from depth-anything/DA3-LARGE-1.1. config.json's "model_name"
(da3-large, da3-giant, ...) says which network to build. DA3-GIANT (1.15B) is the size match for
VGGT-1B (1.2B); DA3-LARGE is 0.35B. Giant and Large are CC BY-NC 4.0; Base and Small are Apache 2.0.

Architecture, as far as cross-view analysis is concerned: ONE DINOv2 ViT (24 blocks for -Large,
14 px patches). Blocks before `alt_start` (8 for -Large) attend within each frame. From there on,
odd-numbered blocks attend across all frames ("global") and even ones within the frame.
Tokens per frame: 1 camera/cls token + register tokens (if any) + patch tokens.
With 3 or more frames DA3 may reorder the frames to put a chosen reference view first
(ref_view_strategy); outputs are returned in the original order either way.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from pipeline.reconstruct import Recon
from .base import Batch, CrossViewLayer, ReconModel, cameras_3x4, resolve_weights, weight_files

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class DA3Model(ReconModel):
    name = "da3"
    label = "DA3"
    patch = 14

    def __init__(self, device: str | None = None, weights: str | None = None, process_res: int = 504,
                 ref_view_strategy: str = "saddle_balanced", use_ray_pose: bool = False):
        super().__init__(device)
        self.weights = resolve_weights(weights, "DA3_MODEL", "da3", "depth-anything/DA3-LARGE-1.1")
        if Path(self.weights).exists():
            import json
            cfg = weight_files(self.weights)[1]
            name = json.loads(cfg.read_text()).get("model_name", "da3") if cfg else "da3"
        else:
            name = self.weights.rsplit("/", 1)[-1]
        self.label = "DA3-" + name.upper().removeprefix("DA3-").removeprefix("DA3")
        self.process_res = process_res
        self.ref_view_strategy = ref_view_strategy
        self.use_ray_pose = use_ray_pose
        self.api = None

    def load(self) -> None:
        from depth_anything_3.api import DepthAnything3
        if Path(self.weights).exists():
            # Same as from_pretrained, but any file name: build the network named in config.json, then load
            # the safetensors file strictly. Tied weights are stored once; the file's metadata maps each
            # dropped name to the stored one, so put those back first.
            import json
            from safetensors import safe_open
            from safetensors.torch import load_file
            file, cfg = weight_files(self.weights)
            if cfg is None or file.suffix != ".safetensors":
                raise FileNotFoundError(f"{self.weights}: need config.json and a .safetensors file")
            api = DepthAnything3(model_name=json.loads(cfg.read_text())["model_name"])
            sd = load_file(str(file))
            with safe_open(str(file), "pt") as f:
                aliases = f.metadata() or {}
            sd.update({alias: sd[orig] for alias, orig in aliases.items() if alias not in sd and orig in sd})
            api.load_state_dict(sd, strict=True)
        else:
            api = DepthAnything3.from_pretrained(self.weights)
        self.api = api.to(self.device).eval()
        self.net = self.api.model

    def unload(self) -> None:
        self.api = None
        super().unload()

    def prepare(self, frame_paths: list[Path]) -> Batch:
        if self.api is None:
            self.load()
        # DA3's own preprocessing: longest side -> process_res, sides rounded to multiples of 14, ImageNet norm
        imgs, _, _ = self.api.input_processor([str(p) for p in frame_paths], None, None,
                                              self.process_res, "upper_bound_resize")
        return Batch(list(frame_paths), tuple(imgs.shape[-2:]), self.patch, data=imgs)

    def _forward(self, batch: Batch) -> Recon:
        imgs = batch.data.to(self.device)[None].float()
        raw = self.api.forward(imgs, None, None, [], False, self.use_ray_pose, self.ref_view_strategy)
        pred = self.api.output_processor(raw)
        rgb = batch.data.permute(0, 2, 3, 1).cpu().numpy() * _STD + _MEAN
        conf = pred.conf if pred.conf is not None else np.ones_like(pred.depth)
        return Recon(
            images=(np.clip(rgb, 0, 1) * 255).round().astype(np.uint8),
            extrinsics=cameras_3x4(np.asarray(pred.extrinsics)),
            intrinsics=np.asarray(pred.intrinsics, np.float32),
            depth=np.asarray(pred.depth, np.float32),
            conf=np.asarray(conf, np.float32),
        )

    def keeps_frame_order(self, batch: Batch) -> bool:
        # THRESH_FOR_REF_SELECTION = 3 in depth_anything_3.utils.constants
        return batch.num_frames < 3 or self.ref_view_strategy == "first"

    def _backbone(self):
        net = getattr(self.net, "da3", self.net)  # nested models: the any-view branch holds the cross-view layers
        return net.backbone.pretrained

    def cross_view_layers(self) -> list[CrossViewLayer]:
        if self.net is None:
            self.load()
        vit = self._backbone()
        total = len(vit.blocks)
        if vit.alt_start == -1:
            return []  # monocular model (DA3MONO / DA3METRIC): no cross-view attention at all
        idx = [i for i in range(total) if i >= vit.alt_start and i % 2 == 1]
        return [CrossViewLayer(f"global.{i}", k, "global", vit.blocks[i], i, total) for k, i in enumerate(idx)]
