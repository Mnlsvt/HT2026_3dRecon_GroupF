"""Geometry metrics for comparing reconstructions (Recon objects) with each other or with ground truth.

Reconstructions from feed-forward models are only defined up to a similarity transform (scale, rotation,
translation), and different models predict at different resolutions. So:
  - pose errors are computed on *relative* poses between frame pairs (scale-free), plus ATE after a
    Sim(3) alignment of the camera centres;
  - depth is resized to the reference resolution and compared after a scale alignment, either one scale
    per frame (shape of each view) or one scale for all frames (do the views agree with each other?);
  - points are exchanged in normalised upright image coordinates (u, v) in [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from pipeline.reconstruct import Recon


# ----------------------------------------------------------------------------- cameras

def w2c_4x4(extr: np.ndarray) -> np.ndarray:
    S = extr.shape[0]
    out = np.tile(np.eye(4, dtype=np.float64), (S, 1, 1))
    out[:, :3, :4] = extr[:, :3, :4]
    return out


def camera_centers(extr: np.ndarray) -> np.ndarray:
    R, t = extr[:, :3, :3].astype(np.float64), extr[:, :3, 3].astype(np.float64)
    return -np.einsum("sji,sj->si", R, t)  # -R^T t


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Similarity (s, R, t) minimising |dst - (s R src + t)|^2. Returns None for degenerate input."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    var_s = (xs ** 2).sum() / len(src)
    if var_s < 1e-12:
        return None
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    s = float(np.trace(np.diag(D) @ E) / var_s) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between vectors (..., 3), in degrees; nan where either is ~zero."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-12)
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return np.where((na < 1e-9) | (nb < 1e-9), np.nan, ang)


def pose_errors(pred_extr: np.ndarray, ref_extr: np.ndarray) -> dict:
    """rre: relative rotation error, rta: relative translation-direction error (both degrees, mean over
    all frame pairs); ate: RMSE of camera centres after Sim(3) alignment, as a fraction of the reference
    trajectory's extent (nan if the predicted centres collapsed to a point)."""
    P, Q = w2c_4x4(pred_extr), w2c_4x4(ref_extr)
    S = len(P)
    i, j = np.triu_indices(S, k=1)
    rel_p = P[j] @ np.linalg.inv(P[i])   # camera i -> camera j
    rel_q = Q[j] @ np.linalg.inv(Q[i])
    # rotation angle between R1 and R2 from |R1 - R2|_F = 2 sqrt(2) sin(theta / 2): unlike
    # arccos((tr - 1) / 2), accurate for tiny angles (no fake ~0.03° floor from float32 rounding)
    fro = np.linalg.norm(rel_p[:, :3, :3] - rel_q[:, :3, :3], axis=(1, 2))
    rre = np.degrees(2 * np.arcsin(np.clip(fro / (2 * np.sqrt(2)), 0, 1)))
    rta = _angle_deg(rel_p[:, :3, 3], rel_q[:, :3, 3])
    cp, cq = camera_centers(pred_extr), camera_centers(ref_extr)
    sim = umeyama(cp, cq)
    extent = np.linalg.norm(cq - cq.mean(0), axis=1).max()
    if sim is None or extent < 1e-9:
        ate = float("nan")
    else:
        s, R, t = sim
        ate = float(np.sqrt(((s * cp @ R.T + t - cq) ** 2).sum(1).mean()) / extent)
    return {"rre": float(np.mean(rre)), "rta": float(np.nanmean(rta)) if np.isfinite(rta).any() else float("nan"),
            "ate": ate}


# ----------------------------------------------------------------------------- depth

def resize_maps(a: np.ndarray, hw: tuple[int, int], mode: str = "bilinear") -> np.ndarray:
    """(S, h, w) -> (S, H, W)."""
    if a.shape[-2:] == tuple(hw):
        return a
    t = torch.from_numpy(np.ascontiguousarray(a, np.float32))[:, None]
    kw = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(t, size=hw, mode=mode, **kw)[:, 0].numpy()


def depth_errors(pred: np.ndarray, ref: np.ndarray, valid: np.ndarray | None = None) -> dict:
    """AbsRel of predicted depth against reference depth (S, H, W) after scale alignment.

    absrel_frame: each frame gets its own median scale (is each view's shape right?)
    absrel_joint: one median scale for all frames (are the views also consistent with each other?)
    delta1_joint: fraction of pixels within a factor 1.25 after the joint alignment.
    """
    pred = resize_maps(pred, ref.shape[-2:])
    ok = np.isfinite(pred) & np.isfinite(ref) & (pred > 0) & (ref > 0)
    if valid is not None:
        ok &= valid
    if not ok.any():
        return {"absrel_frame": float("nan"), "absrel_joint": float("nan"), "delta1_joint": float("nan")}
    per_frame = []
    for s in range(len(ref)):
        m = ok[s]
        if m.sum() < 10:
            continue
        sc = np.median(ref[s][m] / pred[s][m])
        per_frame.append(np.mean(np.abs(sc * pred[s][m] - ref[s][m]) / ref[s][m]))
    sc = np.median(ref[ok] / pred[ok])
    p, r = sc * pred[ok], ref[ok]
    return {"absrel_frame": float(np.mean(per_frame)) if per_frame else float("nan"),
            "absrel_joint": float(np.mean(np.abs(p - r) / r)),
            "delta1_joint": float(np.mean(np.maximum(p / r, r / p) < 1.25))}


def confident(recon: Recon, percentile: float = 30.0) -> np.ndarray:
    return (recon.conf >= np.percentile(recon.conf, percentile)) & (recon.depth > 0)


def cross_view_consistency(recon: Recon, conf_percentile: float = 30.0, max_gap: int = 2,
                           max_points: int = 20000, seed: int = 0) -> float:
    """Do the views line up, using only the model's own output? For frame pairs up to `max_gap` apart,
    lift confident pixels of frame i to 3D with i's depth and camera, project them into frame j, and
    compare with j's depth there. Returns the median relative depth disagreement, averaged over pairs.
    Needs no ground truth; doubled walls show up as large values. Occlusions add a floor > 0."""
    S, H, W = recon.depth.shape
    pts = recon.world_points()
    ok = confident(recon, conf_percentile)
    w2c = w2c_4x4(recon.extrinsics)
    rng = np.random.default_rng(seed)
    errs = []
    for i in range(S):
        idx = np.flatnonzero(ok[i])
        if len(idx) == 0:
            continue
        idx = rng.choice(idx, min(max_points, len(idx)), replace=False)
        X = pts[i].reshape(-1, 3)[idx].astype(np.float64)
        for j in range(max(0, i - max_gap), min(S, i + max_gap + 1)):
            if j == i:
                continue
            Xc = X @ w2c[j, :3, :3].T + w2c[j, :3, 3]
            z = Xc[:, 2]
            uv = Xc @ recon.intrinsics[j].astype(np.float64).T
            x, y = uv[:, 0] / np.maximum(z, 1e-9), uv[:, 1] / np.maximum(z, 1e-9)
            inside = (z > 1e-6) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
            if inside.sum() < 50:
                continue
            d = recon.depth[j][y[inside].astype(int), x[inside].astype(int)]
            good = d > 0
            if good.sum() < 50:
                continue
            errs.append(np.median(np.abs(z[inside][good] - d[good]) / d[good]))
    return float(np.mean(errs)) if errs else float("nan")


# ----------------------------------------------------------------------------- correspondences

def unproject(recon: Recon, frame: int, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised upright points (N, 2) of a frame -> world points (N, 3) and a validity mask."""
    S, H, W = recon.depth.shape
    x, y = uv[:, 0] * W, uv[:, 1] * H
    xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
    d = recon.depth[frame][yi, xi].astype(np.float64)
    rays = np.stack([x, y, np.ones_like(x)], 1) @ np.linalg.inv(recon.intrinsics[frame].astype(np.float64)).T
    c2w = np.linalg.inv(w2c_4x4(recon.extrinsics)[frame])
    pts = (rays * d[:, None]) @ c2w[:3, :3].T + c2w[:3, 3]
    return pts, d > 0


def project(recon: Recon, frame: int, X: np.ndarray, occlusion_tol: float = 0.05):
    """World points -> normalised upright coords in `frame` and a visibility mask (in front of the
    camera, inside the image, and not hidden: its depth agrees with the depth map within the tolerance)."""
    S, H, W = recon.depth.shape
    w2c = w2c_4x4(recon.extrinsics)[frame]
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    uv = Xc @ recon.intrinsics[frame].astype(np.float64).T
    x, y = uv[:, 0] / np.maximum(z, 1e-9), uv[:, 1] / np.maximum(z, 1e-9)
    vis = (z > 1e-6) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
    d = np.zeros_like(z)
    d[vis] = recon.depth[frame][y[vis].astype(int), x[vis].astype(int)]
    vis &= (d > 0) & (np.abs(z - d) <= occlusion_tol * np.maximum(d, 1e-9))
    return np.stack([x / W, y / H], 1), vis


def correspondences(recon: Recon, a: int, b: int, uv_a: np.ndarray, occlusion_tol: float = 0.05):
    """Where points of frame a appear in frame b, according to recon's depth and cameras."""
    X, ok = unproject(recon, a, uv_a)
    uv_b, vis = project(recon, b, X, occlusion_tol)
    return uv_b, vis & ok


def sample_matches(recon: Recon, a: int, b: int, n: int, rng: np.random.Generator,
                   conf_percentile: float = 30.0, margin: float = 0.03):
    """Up to n random confident points of frame a that are visible in frame b -> (uv_a, uv_b)."""
    S, H, W = recon.depth.shape
    ok = confident(recon, conf_percentile)[a]
    ys, xs = np.nonzero(ok)
    if len(xs) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pick = rng.choice(len(xs), min(len(xs), 8 * n), replace=False)
    uv_a = np.stack([(xs[pick] + 0.5) / W, (ys[pick] + 0.5) / H], 1)
    uv_b, vis = correspondences(recon, a, b, uv_a)
    inner = lambda uv: np.all((uv > margin) & (uv < 1 - margin), axis=1)
    keep = vis & inner(uv_a) & inner(uv_b)
    return uv_a[keep][:n], uv_b[keep][:n]
