"""Turn an ETH3D high-res multi-view training scene into inputs for compare_models.py.

Needs the scene's three archives extracted under one folder (any nesting):
  <scene>_dslr_undistorted   undistorted JPGs + PINHOLE calibration (what the models see)
  <scene>_dslr_jpg           THIN_PRISM_FISHEYE calibration of the original photos
  <scene>_dslr_depth         laser-scan depth for the ORIGINAL (distorted) photos

Writes, inside the scene folder:
  frames/DSC_xxxx.jpg   undistorted photos resized to one common size (no EXIF)
  reference.npz         extrinsics (S,3,4) world->camera, intrinsics (S,3,3) in depth-map pixels,
                        depth (S,H,W) z-depth in metres (0 = no ground truth), conf (S,H,W) 1/0

ETH3D depth is z-depth (checked against the COLMAP points: ~0.3% vs ~10% for ray length), float32
little-endian, inf where the scan has no value, and sparse at full resolution. Each output pixel
therefore takes the nearest surface (minimum) over k x k samples of its footprint, which are mapped
into the original photo through the fisheye model.

  python comparison/eth3d_to_reference.py data/courtyard
  python comparison/eth3d_to_reference.py data/relief_2 --width 1024 --image-width 1600
then
  python comparison/compare_models.py attention --job data/courtyard --reference data/courtyard/reference.npz ...
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------- COLMAP text files

def qvec_to_R(w, x, y, z) -> np.ndarray:
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_cameras(path: Path) -> dict[int, dict]:
    cams = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t = line.split()
        cams[int(t[0])] = {"model": t[1], "w": int(t[2]), "h": int(t[3]),
                           "p": np.array([float(v) for v in t[4:]])}
    return cams


def read_images(path: Path) -> dict[str, dict]:
    """name -> R, t (world->camera), camera id, 2D points (x, y, point3D id)."""
    lines = [l for l in path.read_text().splitlines() if not l.startswith("#")]
    out = {}
    for a, b in zip(lines[0::2], lines[1::2]):
        t = a.split()
        pts = np.array(b.split(), float).reshape(-1, 3) if b.strip() else np.zeros((0, 3))
        out[Path(t[9]).name] = {"R": qvec_to_R(*map(float, t[1:5])), "t": np.array(list(map(float, t[5:8]))),
                                "cam": int(t[8]), "pts": pts}
    return out


def read_points3d(path: Path) -> dict[int, np.ndarray]:
    pts = {}
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            t = line.split()
            pts[int(t[0])] = np.array(list(map(float, t[1:4])))
    return pts


def thin_prism_fisheye(x: np.ndarray, y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised pinhole coordinates -> distorted pixels (COLMAP's THIN_PRISM_FISHEYE)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = p
    r = np.sqrt(x * x + y * y)
    s = np.where(r > 1e-12, np.arctan(r) / np.maximum(r, 1e-12), 1.0)
    u, v = x * s, y * s
    u2, v2, uv = u * u, v * v, u * v
    r2 = u2 + v2
    radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
    du = u * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) + sx1 * r2
    dv = v * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) + sy1 * r2
    return fx * (u + du) + cx, fy * (v + dv) + cy


# ----------------------------------------------------------------------------- conversion

def find_one(root: Path, pattern: str) -> Path:
    hits = sorted(root.rglob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"expected one {pattern} under {root}, found {len(hits)}: {hits[:3]}")
    return hits[0]


def undistorted_depth(raw: np.ndarray, cam_u: dict, cam_d: dict, W: int, H: int, k: int) -> np.ndarray:
    """Depth of the distorted photo resampled onto a (H, W) version of the undistorted pinhole image."""
    fx, fy, cx, cy = cam_u["p"][:4]
    sx, sy = W / cam_u["w"], H / cam_u["h"]
    Hd, Wd = raw.shape
    sub = (np.arange(k) + 0.5) / k                      # sample positions inside an output pixel
    out = np.full((H, W), np.inf, np.float32)
    for r0 in range(0, H, 64):                           # row chunks keep memory small
        rows = np.arange(r0, min(H, r0 + 64))
        v = ((rows[:, None] + sub[None, :]).reshape(-1)) / sy          # COLMAP: pixel centres at +0.5
        u = ((np.arange(W)[:, None] + sub[None, :]).reshape(-1)) / sx
        xn, yn = np.meshgrid((u - cx) / fx, (v - cy) / fy)            # (len(rows)*k, W*k)
        ud, vd = thin_prism_fisheye(xn, yn, cam_d["p"])
        ui, vi = np.floor(ud).astype(np.int64), np.floor(vd).astype(np.int64)
        ok = (ui >= 0) & (ui < Wd) & (vi >= 0) & (vi < Hd)
        d = np.full(ui.shape, np.inf, np.float32)
        d[ok] = raw[vi[ok], ui[ok]]
        d = d.reshape(len(rows), k, W, k).min(axis=(1, 3))           # nearest surface in the footprint
        out[rows] = d
    out[~np.isfinite(out) | (out <= 0)] = 0
    return out


def check_against_points(name, depth, K, img_u, points) -> tuple[int, float]:
    """Median relative difference between the converted depth and COLMAP's 3D points (undistorted)."""
    kp = img_u["pts"][img_u["pts"][:, 2] >= 0]
    if not len(kp):
        return 0, float("nan")
    X = np.stack([points[int(i)] for i in kp[:, 2] if int(i) in points])
    Xc = X @ img_u["R"].T + img_u["t"]
    uv = Xc @ K.T
    u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
    H, W = depth.shape
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (Xc[:, 2] > 0)
    d = depth[v[inb].astype(int), u[inb].astype(int)]
    z = Xc[inb, 2]
    ok = d > 0
    return int(ok.sum()), float(np.median(np.abs(d[ok] - z[ok]) / z[ok])) if ok.any() else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path, help="folder holding the extracted ETH3D archives of one scene")
    ap.add_argument("--width", type=int, default=1024, help="width of the reference depth maps")
    ap.add_argument("--image-width", type=int, default=1600, help="width of the written frames")
    ap.add_argument("--samples", type=int, default=0, help="k x k samples per depth pixel (0: auto)")
    args = ap.parse_args()
    root = args.scene

    calib_u = find_one(root, "dslr_calibration_undistorted")
    calib_d = find_one(root, "dslr_calibration_jpg")
    img_dir = find_one(root, "dslr_images_undistorted")
    depth_dir = find_one(root, "ground_truth_depth") / "dslr_images"
    cams_u, cams_d = read_cameras(calib_u / "cameras.txt"), read_cameras(calib_d / "cameras.txt")
    imgs_u, imgs_d = read_images(calib_u / "images.txt"), read_images(calib_d / "images.txt")
    points = read_points3d(calib_u / "points3D.txt")

    names = sorted(n for n in imgs_u if (depth_dir / n).exists() and (img_dir / n).exists())
    if not names:
        raise SystemExit("no image has both an undistorted photo and a depth map")
    first = cams_u[imgs_u[names[0]]["cam"]]
    W = args.width
    H = round(W * first["h"] / first["w"])
    Wi = args.image_width
    Hi = round(Wi * first["h"] / first["w"])
    k = args.samples or max(1, int(np.ceil(first["w"] / W)))

    frames = root / "frames"
    frames.mkdir(exist_ok=True)
    for old in frames.glob("*"):
        old.unlink()
    ext, intr, depth = [], [], []
    print(f"{root.name}: {len(names)} images -> depth {W}x{H} ({k}x{k} samples/pixel), frames {Wi}x{Hi}")
    for n in names:
        iu, idd = imgs_u[n], imgs_d[n]
        if not (np.allclose(iu["R"], idd["R"], atol=1e-6) and np.allclose(iu["t"], idd["t"], atol=1e-5)):
            raise SystemExit(f"{n}: pose differs between the undistorted and original calibration")
        cu, cd = cams_u[iu["cam"]], cams_d[idd["cam"]]
        if cu["model"] != "PINHOLE" or cd["model"] != "THIN_PRISM_FISHEYE":
            raise SystemExit(f"{n}: unexpected camera models {cu['model']}, {cd['model']}")
        raw = np.fromfile(depth_dir / n, dtype="<f4")
        if raw.size != cd["w"] * cd["h"]:
            raise SystemExit(f"{n}: depth has {raw.size} values, expected {cd['w']}x{cd['h']}")
        d = undistorted_depth(raw.reshape(cd["h"], cd["w"]), cu, cd, W, H, k)
        sx, sy = W / cu["w"], H / cu["h"]                 # each photo is rescaled as a whole
        fx, fy, cx, cy = cu["p"][:4]
        K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]], np.float32)
        n_pts, err = check_against_points(n, d, K, iu, points)
        print(f"  {n}: {100 * (d > 0).mean():4.1f}% pixels with depth, "
              f"vs COLMAP points: {n_pts} pts, median rel. diff {err:.4f}")
        Image.open(img_dir / n).convert("RGB").resize((Wi, Hi), Image.LANCZOS).save(frames / n, quality=95)
        ext.append(np.hstack([iu["R"], iu["t"][:, None]]).astype(np.float32))
        intr.append(K)
        depth.append(d)

    depth = np.stack(depth)
    out = root / "reference.npz"
    np.savez_compressed(out, extrinsics=np.stack(ext), intrinsics=np.stack(intr), depth=depth,
                        conf=(depth > 0).astype(np.float32), names=np.array(names))
    print(f"wrote {frames}/ ({len(names)} frames) and {out}")


if __name__ == "__main__":
    main()
