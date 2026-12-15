"""Lift multi-view 2D masks to a set of Gaussians (multi-view voting with a depth test).

For every Gaussian centre and every frame:
  * project it into the frame,
  * mark it *visible* there if its depth matches the depth rendered from the splats (not occluded),
  * count the visible frames where it lands inside the SAM mask.
A Gaussian belongs to the object if it falls inside the mask in most of the frames where it's visible.
Gaussians that are never visible (inside the object or on its far side) are added if they project
inside the mask almost everywhere and lie within the object's bounding box.
"""

from __future__ import annotations

import numpy as np
import torch

from .gaussians import Gaussians
from .reconstruct import Recon
from .train_splat import cameras_to_torch, render, to_params


@torch.no_grad()
def render_depths(g: Gaussians, recon: Recon, device="cuda") -> torch.Tensor:
    params = to_params(g, device)
    viewmats, Ks = cameras_to_torch(recon, device)
    S, H, W = recon.depth.shape
    sh_degree = int(round(np.sqrt(g.shN.shape[1] + 1))) - 1
    depths = torch.empty((S, H, W), device=device)
    for s in range(S):
        out, alpha, _ = render(params, viewmats[s], Ks[s], W, H, sh_degree, render_mode="ED")
        d = out[0, ..., 0]
        d[alpha[0, ..., 0] < 0.5] = float("inf")  # mostly empty pixel: nothing occludes there
        depths[s] = d
    return depths


@torch.no_grad()
def select_gaussians(g: Gaussians, recon: Recon, masks: np.ndarray, exclude: np.ndarray | None = None,
                     depth_tol: float | None = None, min_score: float = 0.6, min_views: int = 2,
                     device: str | None = None, rendered_depths: np.ndarray | None = None) -> np.ndarray:
    """Returns a boolean (N,) array marking the object's Gaussians.

    The occlusion test uses depth rendered from the splats: `rendered_depths` (S, H, W) if given
    (precomputed on a GPU and saved with the scene, see jobs.precompute_depths), else rendered now
    with gsplat on CUDA. Without either (Mac/CPU, no saved depth) it falls back to VGGT's depth maps
    with a looser tolerance. The voting itself is a few matrix multiplies per frame, fine on a CPU.
    """
    S, H, W = recon.depth.shape
    assert masks.shape == (S, H, W), f"mask shape {masks.shape} != frames {(S, H, W)}"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if rendered_depths is not None and rendered_depths.shape == (S, H, W):
        depths = torch.from_numpy(rendered_depths.astype(np.float32)).to(device)
        depth_tol = 0.05 if depth_tol is None else depth_tol
    elif device == "cuda":
        depths = render_depths(g, recon, device)
        depth_tol = 0.05 if depth_tol is None else depth_tol
    else:
        depths = torch.from_numpy(recon.depth).to(device)
        depth_tol = 0.10 if depth_tol is None else depth_tol
    viewmats, Ks = cameras_to_torch(recon, device)
    m = torch.from_numpy(masks).to(device)
    X = torch.from_numpy(g.means).to(device)
    N = X.shape[0]
    Xh = torch.cat([X, torch.ones(N, 1, device=device)], 1)

    vis_cnt = torch.zeros(N, device=device)
    vis_hit = torch.zeros(N, device=device)
    proj_cnt = torch.zeros(N, device=device)
    proj_hit = torch.zeros(N, device=device)

    for s in range(S):
        Xc = (Xh @ viewmats[s].T)[:, :3]
        z = Xc[:, 2]
        uv = (Xc @ Ks[s].T)[:, :2] / z.clamp(min=1e-6)[:, None]
        u, v = uv[:, 0].long(), uv[:, 1].long()
        inb = (z > 1e-4) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
        in_mask = m[s, vc, uc] & inb
        d_ref = depths[s, vc, uc]
        visible = inb & (z <= d_ref * (1 + depth_tol))
        proj_cnt += inb
        proj_hit += in_mask
        vis_cnt += visible
        vis_hit += visible & in_mask

    min_views = min(min_views, S)
    score = vis_hit / vis_cnt.clamp(min=1)
    sel = (vis_cnt >= min_views) & (score >= min_score)

    if sel.sum() > 10:
        # Add hidden Gaussians that lie within the object's bounding box
        lo = torch.quantile(X[sel], 0.02, dim=0)
        hi = torch.quantile(X[sel], 0.98, dim=0)
        pad = 0.05 * (hi - lo)
        in_box = ((X >= lo - pad) & (X <= hi + pad)).all(1)
        proj_score = proj_hit / proj_cnt.clamp(min=1)
        hidden = (vis_cnt < min_views) & (proj_cnt >= min_views) & (proj_score >= 0.9)
        sel |= hidden & in_box
        sel &= _inlier_mask(X, sel)

    sel = sel.cpu().numpy()
    if exclude is not None:
        sel &= ~exclude
    return sel


def _inlier_mask(X: torch.Tensor, sel: torch.Tensor, k: float = 4.0) -> torch.Tensor:
    """Drop selected Gaussians far from the object's median (stray floaters from mask leakage)."""
    pts = X[sel]
    centre = pts.median(0).values
    dist = (X - centre).norm(dim=1)
    d_sel = dist[sel]
    med = d_sel.median()
    mad = (d_sel - med).abs().median()
    return dist <= med + k * 1.4826 * mad + 1e-6
