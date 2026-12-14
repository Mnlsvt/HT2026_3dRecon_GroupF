"""Look inside the cross-view attention of a reconstruction model, or switch it off.

    probe = AttentionProbe(model)                       # any comparison.models wrapper
    batch = model.prepare(frame_paths)
    recon, maps = probe.run(batch, capture=[(0, 10, 20)])          # attention of one patch token
    recon_ko, _ = probe.run(batch, knockout={"global.7"})          # layer 7 can't look across frames

`run` is one ordinary forward pass of the model with two optional interventions, applied only in the
model's cross-view layers (model.cross_view_layers()):

capture   query patch tokens [(frame, row, col), ...] in the network's patch grid (Batch.patch_of maps
          image points to it). In every *global* layer the attention weights of these tokens to every
          token of every frame are computed and passed to `reducer(layer, attn, layout)`, with attn a
          float32 tensor (Q, heads, frames, tokens_per_frame) on the model's device. The default reducer
          keeps it as a float16 numpy array. Pass your own to reduce it on the fly and save memory.
          Capturing doesn't change the model's output.
knockout  layer ids whose attention is restricted, according to `mode`:
            "own_frame"    every token attends only to tokens of its own frame (cross-view knockout).
            "random_keys"  control: every token attends to the same random set of keys, as many as one
                           frame has, drawn from all frames. Same reduced context size as "own_frame",
                           but information still flows between frames. If this hurts as much as
                           "own_frame", the damage comes from the intervention itself, not from losing
                           cross-view information.

How: a forward hook on each cross-view block marks it as running, and torch's
scaled_dot_product_attention is wrapped for the duration of `run`. Inside a marked block the wrapper
captures or restricts the attention; everywhere else it calls the original. Each of these models calls
SDPA exactly once per block, and `run` checks that, so a model update that changes this fails loudly
instead of silently measuring nothing. The wrapper is process-global while `run` is active: don't
probe in a process that runs other models in parallel threads (e.g. the web server).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from .models.base import Batch, CrossViewLayer, ReconModel
from pipeline.reconstruct import Recon

MODES = ("own_frame", "random_keys")


@dataclass(frozen=True)
class TokenLayout:
    """How one cross-view layer's token sequence is laid out: frame after frame, each frame being
    `special` camera/register tokens followed by grid[0] * grid[1] patch tokens (row-major)."""
    frames: int
    per_frame: int
    special: int
    grid: tuple[int, int]

    def token_index(self, frame, row, col):
        return np.asarray(frame) * self.per_frame + self.special + np.asarray(row) * self.grid[1] + np.asarray(col)


Reducer = Callable[[CrossViewLayer, torch.Tensor, TokenLayout], Any]


def keep_float16(layer: CrossViewLayer, attn: torch.Tensor, layout: TokenLayout) -> dict:
    return {"attn": attn.to(torch.float16).cpu().numpy(), "layout": layout}


class AttentionProbe:
    def __init__(self, model: ReconModel):
        self.model = model
        self.layers = model.cross_view_layers()
        self.by_id = {l.id: l for l in self.layers}

    def run(self, batch: Batch, capture: Iterable[tuple[int, int, int]] | None = None,
            knockout: Iterable[str] = (), mode: str = "own_frame", reducer: Reducer | None = None,
            seed: int = 0) -> tuple[Recon, dict[str, Any]]:
        """One forward pass with the requested interventions -> (Recon, {layer id: reducer output})."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        knockout = set(knockout)
        unknown = knockout - set(self.by_id)
        if unknown:
            raise ValueError(f"unknown layer ids {sorted(unknown)}; this model has {list(self.by_id)}")
        if not self.model.keeps_frame_order(batch):
            raise ValueError(f"{self.model.label} reorders frames internally; token positions would not "
                             "match the input order (for DA3 use ref_view_strategy='first')")
        queries = None if capture is None else np.asarray(list(capture), np.int64).reshape(-1, 3)
        if queries is not None and len(queries) == 0:
            queries = None
        reducer = reducer or keep_float16

        S = batch.num_frames
        gh, gw = batch.grid
        watched = [l for l in self.layers
                   if l.id in knockout or (queries is not None and l.kind == "global")]
        active: list[CrossViewLayer] = []
        calls: dict[str, int] = {}
        results: dict[str, Any] = {}
        original = F.scaled_dot_product_attention

        def sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
            if not active:
                return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                is_causal=is_causal, scale=scale, **kw)
            layer = active[-1]
            calls[layer.id] = calls.get(layer.id, 0) + 1
            B, H, L, D = query.shape
            if L % S:
                raise RuntimeError(f"{layer.id}: {L} tokens don't split into {S} frames")
            n = L // S
            special = n - gh * gw if layer.kind == "global" else n
            if special < 0:
                raise RuntimeError(f"{layer.id}: {n} tokens per frame, fewer than the {gh}x{gw} patch grid")
            layout = TokenLayout(S, n, special, (gh, gw))

            if queries is not None and layer.kind == "global":
                if B != 1:
                    raise NotImplementedError("capture needs batch size 1")
                tok = torch.as_tensor(layout.token_index(queries[:, 0], queries[:, 1], queries[:, 2]),
                                      device=query.device)
                s = scale if scale is not None else D ** -0.5
                logits = (query[0][:, tok].float() @ key[0].float().transpose(-1, -2)) * s   # H, Q, L
                if attn_mask is not None:
                    m = attn_mask.reshape(-1, *attn_mask.shape[-2:])[0][tok]
                    logits = logits.masked_fill(~m, float("-inf")) if m.dtype == torch.bool else logits + m.float()
                attn = logits.softmax(-1).permute(1, 0, 2).reshape(len(tok), H, S, n)
                results[layer.id] = reducer(layer, attn, layout)
                del logits, attn

            if layer.id in knockout:
                if attn_mask is not None or is_causal:
                    raise NotImplementedError(f"{layer.id}: knockout with an attention mask")
                if mode == "own_frame":
                    def per_frame(t):
                        return t.reshape(B, t.shape[1], S, n, t.shape[-1]).transpose(1, 2).reshape(B * S, t.shape[1], n, t.shape[-1])
                    out = original(per_frame(query), per_frame(key), per_frame(value), scale=scale)
                    return out.reshape(B, S, H, n, -1).transpose(1, 2).reshape(B, H, L, -1)
                g = torch.Generator().manual_seed(seed * 1000 + layer.index)
                keep = torch.randperm(L, generator=g)[:n].to(query.device)
                return original(query, key[:, :, keep], value[:, :, keep], scale=scale)

            return original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                            is_causal=is_causal, scale=scale, **kw)

        def enter(layer):
            def hook(module, args):
                active.append(layer)
            return hook

        def leave(module, args, output):
            active.pop()

        handles = []
        for layer in watched:
            handles.append(layer.block.register_forward_pre_hook(enter(layer)))
            handles.append(layer.block.register_forward_hook(leave))
        F.scaled_dot_product_attention = sdpa
        try:
            recon = self.model.predict(batch)
        finally:
            F.scaled_dot_product_attention = original
            for h in handles:
                h.remove()

        wrong = {l.id: calls.get(l.id, 0) for l in watched if calls.get(l.id, 0) != 1}
        if wrong:
            raise RuntimeError(f"expected one scaled_dot_product_attention call per probed block, got {wrong}; "
                               "the model's attention code differs from what the probe supports")
        return recon, results
