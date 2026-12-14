"""Optimise 3D Gaussians with gsplat, starting from VGGT's per-pixel point cloud.

We start from VGGT's output (the poses are already good) rather than running COLMAP,
so a few thousand iterations at the processed resolution (~512 px) are enough.
That takes a few minutes on an RTX 3070 Ti and fits easily in 8 GB.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from .gaussians import Gaussians, rgb_to_sh0
from .reconstruct import Recon


# ----------------------------------------------------------------------------- init

def init_from_recon(recon: Recon, max_points: int = 300_000, conf_percentile: float = 30.0,
                    sh_degree: int = 3) -> Gaussians:
    S, H, W = recon.depth.shape
    pts = recon.world_points()
    conf_thresh = np.percentile(recon.conf, conf_percentile)

    # Use a fixed pixel stride so each Gaussian's initial size matches its pixel footprint.
    stride = max(1, int(math.ceil(math.sqrt(S * H * W / max_points))))
    ys, xs = np.mgrid[stride // 2:H:stride, stride // 2:W:stride]

    means, colors, sizes = [], [], []
    for s in range(S):
        d = recon.depth[s, ys, xs]
        keep = (recon.conf[s, ys, xs] >= conf_thresh) & (d > 0)
        means.append(pts[s, ys, xs][keep])
        colors.append(recon.images[s, ys, xs][keep] / 255.0)
        sizes.append(d[keep] * stride / recon.intrinsics[s, 0, 0])
    means = np.concatenate(means).astype(np.float32)
    colors = np.concatenate(colors).astype(np.float32)
    sizes = np.concatenate(sizes).astype(np.float32)

    N = means.shape[0]
    K = (sh_degree + 1) ** 2
    return Gaussians(
        means=means,
        scales=np.log(np.clip(sizes, 1e-6, None))[:, None].repeat(3, 1).astype(np.float32),
        quats=np.tile(np.array([1, 0, 0, 0], np.float32), (N, 1)),
        opacities=np.full(N, math.log(0.1 / 0.9), np.float32),
        sh0=rgb_to_sh0(colors)[:, None, :].astype(np.float32),
        shN=np.zeros((N, K - 1, 3), np.float32),
    )


# ----------------------------------------------------------------------------- losses

def _gaussian_window(size: int = 11, sigma: float = 1.5, device="cuda") -> torch.Tensor:
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :]).expand(3, 1, size, size).contiguous()


def ssim(a: torch.Tensor, b: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """a, b: (1, 3, H, W) in [0, 1]."""
    pad = window.shape[-1] // 2
    mu_a = F.conv2d(a, window, padding=pad, groups=3)
    mu_b = F.conv2d(b, window, padding=pad, groups=3)
    s_aa = F.conv2d(a * a, window, padding=pad, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, window, padding=pad, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, window, padding=pad, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * s_ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2))
    return m.mean()


# ----------------------------------------------------------------------------- helpers

def cameras_to_torch(recon: Recon, device="cuda"):
    S = recon.num_frames
    viewmats = torch.eye(4, device=device).repeat(S, 1, 1)
    viewmats[:, :3, :4] = torch.from_numpy(recon.extrinsics).to(device)
    Ks = torch.from_numpy(recon.intrinsics).to(device)
    return viewmats, Ks


def scene_scale(recon: Recon) -> float:
    c2w = recon.cam_to_world()
    centers = c2w[:, :3, 3]
    cam_extent = float(np.linalg.norm(centers - centers.mean(0), axis=1).max())
    # Videos taken from one spot have a tiny camera baseline, so also look at scene depth.
    return 1.1 * max(cam_extent, 0.5 * float(np.median(recon.depth)))


def to_params(g: Gaussians, device="cuda") -> torch.nn.ParameterDict:
    t = lambda x: torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(x)).float().to(device))
    return torch.nn.ParameterDict({
        "means": t(g.means), "scales": t(g.scales), "quats": t(g.quats),
        "opacities": t(g.opacities), "sh0": t(g.sh0), "shN": t(g.shN),
    })


def from_params(p: torch.nn.ParameterDict) -> Gaussians:
    n = lambda k: p[k].detach().cpu().numpy().astype(np.float32)
    return Gaussians(n("means"), n("scales"), n("quats"), n("opacities"), n("sh0"), n("shN"))


def render(params, viewmat, K, W, H, sh_degree, render_mode="RGB"):
    from gsplat import rasterization
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    return rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H,
        sh_degree=sh_degree, packed=False, render_mode=render_mode,
    )


# ----------------------------------------------------------------------------- training

def train(recon: Recon, iterations: int = 7000, sh_degree: int = 3, max_init_points: int = 300_000,
          progress: Callable[[float, str], None] | None = None, device: str = "cuda",
          targets: tuple[np.ndarray, np.ndarray] | None = None, seed: int | None = 0) -> Gaussians:
    """targets: optional (images (S,H,W,3) uint8, intrinsics (S,3,3)) at a higher resolution than the
    model's frames (see reconstruct.hires_targets). Initialisation still uses VGGT's points.

    seed fixes the order frames are visited and torch's RNG. That makes runs repeatable up to GPU
    floating-point non-determinism (gsplat's backward pass sums with atomics), not bit-exact."""
    from gsplat.strategy import DefaultStrategy

    rng = np.random.default_rng(seed)
    if seed is not None:
        torch.manual_seed(seed)

    if progress:
        progress(0.0, "loading gsplat CUDA kernels (the very first run compiles them: ~30 min, once)")
    from gsplat.cuda._backend import _C  # noqa: F401  (triggers the one-time build here, not mid-loop)
    if progress:
        progress(0.0, "kernels ready, starting optimisation")

    viewmats, Ks = cameras_to_torch(recon, device)
    images = recon.images
    if targets is not None:
        images = targets[0]
        Ks = torch.from_numpy(targets[1]).to(device)
    S, H, W = images.shape[:3]
    gt = torch.from_numpy(images).float().div(255).to(device)  # S, H, W, 3
    if progress:
        progress(0.0, f"training at {W}x{H}")
    scale = scene_scale(recon)

    params = to_params(init_from_recon(recon, max_init_points, sh_degree=sh_degree), device)
    lrs = {"means": 1.6e-4 * scale, "scales": 5e-3, "quats": 1e-3,
           "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(
        optimizers["means"], gamma=0.01 ** (1.0 / iterations))

    strategy = DefaultStrategy(
        refine_start_iter=500,
        refine_stop_iter=int(iterations * 0.7),
        reset_every=3000,
        refine_every=100,
        verbose=False,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scale)
    window = _gaussian_window(device=device)

    for step in range(iterations):
        i = int(rng.integers(S))
        sh_now = min(step // 1000, sh_degree)
        renders, alphas, info = render(params, viewmats[i], Ks[i], W, H, sh_now)
        pred = renders[0].clamp(0, 1)                              # H, W, 3
        target = gt[i]
        l1 = (pred - target).abs().mean()
        d_ssim = 1 - ssim(pred.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None], window)
        loss = 0.8 * l1 + 0.2 * d_ssim

        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)

        if progress and (step % 100 == 0 or step == iterations - 1):
            progress((step + 1) / iterations,
                     f"step {step + 1}/{iterations}  loss {loss.item():.4f}  #gs {len(params['means'])}")

    g = from_params(params)
    del params, optimizers, gt
    torch.cuda.empty_cache()
    return prune(g)


def feed_forward_splats(recon: Recon, max_points: int = 600_000) -> Gaussians:
    """No optimisation: every confident VGGT pixel becomes a Gaussian.

    Works on any machine (no gsplat or OpenSplat needed). It looks fine near the input viewpoints
    and blurrier or noisier in between. Useful on Macs without OpenSplat and for quick previews.
    """
    g = init_from_recon(recon, max_points=max_points, conf_percentile=40.0, sh_degree=0)
    g.opacities[:] = math.log(0.7 / 0.3)
    return g


def prune(g: Gaussians, min_opacity: float = 0.01) -> Gaussians:
    alpha = 1 / (1 + np.exp(-g.opacities))
    return g.subset(alpha > min_opacity)
