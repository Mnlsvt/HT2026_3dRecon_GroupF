"""Compare reconstruction models from the inside, using the model wrappers in comparison/models.

Figure 1, "Where do they look?"  (attention)
    A point in image A; where does its token attend in image B, layer by layer? The true match comes
    from a reference reconstruction (ground truth, or a model's prediction if you have nothing better).
    Also measured over many points: the share of attention within `--radius` of the true match.

Figure 2, "What matters?"  (knockout)
    Restrict cross-view layers so that tokens only see their own frame, one layer at a time and
    cumulatively, and measure how far pose and depth move from the model's normal output (and from the
    reference, if given). A control restricts the same layers to random keys of the same count.

    python comparison/compare_models.py attention --job data/jobs/abc --models vggt da3 \\
        --reference gt.npz --out results/cmp
    python comparison/compare_models.py knockout --job data/jobs/abc --models vggt da3 --out results/cmp
    python comparison/compare_models.py plot --out results/cmp          # redraw from saved numbers

Frames: --job uses the job's full-resolution key frames (frames/), --frames any folder of images.
Each model resizes them its own way; --max-frames picks evenly spaced frames to fit in GPU memory.

Reference (needed for Figure 1, optional for Figure 2): --reference FILE.npz in the app's recon.npz
format, with arrays extrinsics (S,3,4 world-to-camera, OpenCV axes), intrinsics (S,3,3), depth (S,H,W)
for the same frames in the same order (all of the job's key frames, or exactly the selected ones).
images and conf are optional. Get one from COLMAP or a dataset with ground truth (ScanNet++, 7-Scenes).
--reference-model NAME uses that model's own prediction instead. That is biased towards that model,
and the figures say so.

Everything goes to --out: the numbers (attention_<model>.npz, knockout_<model>.json, clouds_<model>.npz),
each model's normal prediction (<model>/recon_normal.npz, reused when the frames match), point clouds as
.ply, and the figures.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repo root, for `import comparison`

from comparison import metrics  # noqa: E402  (also puts backend/ on sys.path)
from comparison.models import MODELS, load_model  # noqa: E402
from pipeline.reconstruct import Recon  # noqa: E402

ORDER = ["vggt", "omega", "da3"]
COLORS = {"vggt": "#1f77b4", "omega": "#2ca02c", "da3": "#d62728"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ============================================================================= inputs

def select_frames(args) -> tuple[list[Path], np.ndarray, int]:
    folder = Path(args.job) / "frames" if args.job else Path(args.frames)
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(paths) < 2:
        raise SystemExit(f"need at least 2 images in {folder}")
    k = min(args.max_frames, len(paths)) if args.max_frames else len(paths)
    idx = np.unique(np.linspace(0, len(paths) - 1, k).round().astype(int))
    return [paths[i] for i in idx], idx, len(paths)


def make_model(name: str, args):
    kw = {"device": args.device} if args.device else {}
    if name == "vggt" and args.vggt_weights:
        kw["weights"] = args.vggt_weights
    if name == "omega":
        kw["checkpoint"] = args.omega_checkpoint
    if name == "da3":
        kw["ref_view_strategy"] = "first"  # keep frame order fixed, so token i is frame i (see probe.py)
        if args.da3_weights:
            kw["weights"] = args.da3_weights
    return load_model(name, **kw)


def normal_prediction(name: str, args, frames: list[Path], model=None) -> Recon:
    """The model's ordinary prediction for these frames, cached in out/<name>/recon_normal.npz."""
    d = Path(args.out) / name
    cache, key = d / "recon_normal.npz", d / "recon_normal.json"
    names = [str(p) for p in frames]
    if cache.exists() and key.exists() and json.loads(key.read_text()).get("frames") == names:
        return Recon.load(cache)
    own = model is None
    model = model or make_model(name, args)
    recon = model.predict(model.prepare(frames))
    if own:
        model.unload()
    d.mkdir(parents=True, exist_ok=True)
    recon.save(cache)
    key.write_text(json.dumps({"frames": names, "model": model.label}))
    return recon


def load_reference(args, frames, idx, n_all, required: bool) -> tuple[Recon | None, str]:
    if args.reference:
        d = np.load(args.reference)
        depth = d["depth"].astype(np.float32)
        S = len(depth)
        sel = idx if S == n_all and S != len(idx) else np.arange(S)
        if len(sel) != len(frames):
            raise SystemExit(f"reference has {S} frames; expected {n_all} (all key frames) or {len(frames)}")
        get = lambda k, default: d[k][sel] if k in d else default
        ref = Recon(images=get("images", np.zeros((len(sel), *depth.shape[1:], 3), np.uint8)),
                    extrinsics=d["extrinsics"][sel][:, :3, :4].astype(np.float32),
                    intrinsics=d["intrinsics"][sel].astype(np.float32),
                    depth=depth[sel], conf=get("conf", np.ones_like(depth[sel])).astype(np.float32))
        return ref, args.reference_label or Path(args.reference).stem
    if args.reference_model:
        recon = normal_prediction(args.reference_model, args, frames)
        label = MODELS_LABEL.get(args.reference_model, args.reference_model)
        return recon, f"{label} prediction (biased towards {label})"
    if required:
        raise SystemExit("this experiment needs true matches: pass --reference FILE.npz "
                         "(or --reference-model NAME, biased towards that model)")
    return None, ""


MODELS_LABEL = {"vggt": "VGGT-1B", "omega": "VGGT-Omega", "da3": "DA3"}


def save_run_info(args, frames, ref_label: str, **extra) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "run.json"
    info = json.loads(f.read_text()) if f.exists() else {}
    info.update(frames=[str(p) for p in frames], reference=ref_label, **extra)
    f.write_text(json.dumps(info, indent=1))


# ============================================================================= Figure 1: attention

def cmd_attention(args) -> None:
    import torch
    from comparison.probe import AttentionProbe

    frames, idx, n_all = select_frames(args)
    ref, ref_label = load_reference(args, frames, idx, n_all, required=True)
    S = len(frames)
    rng = np.random.default_rng(args.seed)

    # Query points and their true matches: the same for every model.
    a0, b0 = args.example if args.example else (0, min(2, S - 1))
    if not (0 <= a0 < S and 0 <= b0 < S and a0 != b0):
        raise SystemExit(f"--example frames must be two different indices in 0..{S - 1}")
    if args.point:
        from PIL import Image
        w, h = Image.open(frames[a0]).size
        uv_a = np.array([[args.point[0] / w, args.point[1] / h]])
        uv_b, vis = metrics.correspondences(ref, a0, b0, uv_a)
        if not vis[0]:
            print(f"warning: the example point is not visible in frame {b0} according to the reference")
        example = (a0, b0, uv_a[0], uv_b[0], bool(vis[0]))
    else:
        ua, ub = metrics.sample_matches(ref, a0, b0, 1, rng)
        if not len(ua):
            raise SystemExit(f"no point of frame {a0} is visible in frame {b0}; choose other --example frames")
        example = (a0, b0, ua[0], ub[0], True)

    pairs = [(a, a + g) for g in args.gaps for a in range(S - g)]
    per_pair = math.ceil(args.n_queries / max(1, len(pairs)))
    qa, qb, quv_a, quv_b = [example[0]], [example[1]], [example[2]], [example[3]]
    for a, b in pairs:
        ua, ub = metrics.sample_matches(ref, a, b, per_pair, rng)
        qa += [a] * len(ua); qb += [b] * len(ua); quv_a += list(ua); quv_b += list(ub)
    qa, qb = np.array(qa[: args.n_queries + 1]), np.array(qb[: args.n_queries + 1])
    quv_a, quv_b = np.array(quv_a[: args.n_queries + 1]), np.array(quv_b[: args.n_queries + 1])
    print(f"{len(qa) - 1} query points over {len(pairs)} frame pairs + 1 example (frame {a0} -> {b0})")

    for name in args.models:
        model = make_model(name, args)
        batch = model.prepare(frames)
        probe = AttentionProbe(model)
        gh, gw = batch.grid
        H_up, W_up = (batch.net_hw[1], batch.net_hw[0]) if batch.rotated else batch.net_hw
        long_side = max(H_up, W_up)
        cu, cv = batch.patch_centers_upright()
        cu, cv = cu.reshape(-1), cv.reshape(-1)
        # patches near each true match (always including the patch that contains it)
        dist = np.hypot((cu[None] - quv_b[:, :1]) * W_up, (cv[None] - quv_b[:, 1:]) * H_up) / long_side
        near = dist <= args.radius
        rb, cb = batch.patch_of(quv_b[:, 0], quv_b[:, 1])
        near[np.arange(len(qa)), rb * gw + cb] = True
        ra, ca = batch.patch_of(quv_a[:, 0], quv_a[:, 1])

        collected: dict[str, dict[str, list]] = {}
        example_maps: dict[str, np.ndarray] = {}
        for start in range(0, len(qa), args.query_chunk):
            sl = slice(start, start + args.query_chunk)
            t_a = torch.as_tensor(qa[sl], device=model.device)
            t_b = torch.as_tensor(qb[sl], device=model.device)
            t_near = torch.as_tensor(near[sl], device=model.device)

            def reducer(layer, attn, layout, start=start, t_a=t_a, t_b=t_b, t_near=t_near):
                ar = torch.arange(attn.shape[0], device=attn.device)
                sp = layout.special
                on_b = attn[ar, :, t_b, sp:]                      # Q, heads, patches of B
                mass_b = on_b.sum(-1)
                norm_b = on_b / mass_b.clamp_min(1e-12)[..., None]
                res = {"hit": (norm_b * t_near[:, None, :]).sum(-1),
                       "mass_b": mass_b,
                       "own": attn[ar, :, t_a, :].sum(-1),
                       "special": attn[..., :sp].sum((-1, -2)),
                       "peak": norm_b.mean(1).argmax(-1)}
                if start == 0:
                    example_maps[layer.id] = norm_b[0].reshape(-1, gh, gw).float().cpu().numpy()
                return {k: v.float().cpu().numpy() for k, v in res.items()}

            capture = np.stack([qa[sl], ra[sl], ca[sl]], 1)
            recon, out = probe.run(batch, capture=capture, reducer=reducer)
            if start == 0:
                (Path(args.out) / name).mkdir(parents=True, exist_ok=True)
                recon.save(Path(args.out) / name / "recon_normal.npz")
                (Path(args.out) / name / "recon_normal.json").write_text(
                    json.dumps({"frames": [str(p) for p in frames], "model": model.label}))
            for lid, r in out.items():
                for k, v in r.items():
                    collected.setdefault(lid, {}).setdefault(k, []).append(v)
            print(f"  {model.label}: queries {start}-{min(start + args.query_chunk, len(qa)) - 1} done", flush=True)

        layers = probe.layers
        gl = [l for l in layers if l.kind == "global"]
        cat = lambda k: np.stack([np.concatenate(collected[l.id][k]) for l in gl])  # K, Q(, heads)
        peak = cat("peak").astype(int)
        peak_err = np.hypot((cu[peak] - quv_b[None, :, 0]) * W_up, (cv[peak] - quv_b[None, :, 1]) * H_up) / long_side
        np.savez_compressed(
            Path(args.out) / f"attention_{name}.npz",
            meta=json.dumps({"model": name, "label": model.label, "reference": ref_label,
                             "frames": [str(p) for p in frames], "grid": [gh, gw], "rotated": batch.rotated,
                             "radius": args.radius, "example": [int(example[0]), int(example[1])],
                             "example_visible": example[4], "seed": args.seed}),
            layer_id=np.array([l.id for l in layers]), layer_kind=np.array([l.kind for l in layers]),
            block_index=np.array([l.block_index for l in layers]), total_blocks=layers[0].total_blocks,
            global_id=np.array([l.id for l in gl]),
            hit=cat("hit"), mass_b=cat("mass_b"), own=cat("own"), special=cat("special"), peak_err=peak_err,
            chance=near.sum(1) / near.shape[1],
            example_maps=np.stack([batch.grid_to_upright(example_maps[l.id]) for l in gl]),
            qa=qa, qb=qb, uv_a=quv_a, uv_b=quv_b)
        model.unload()
        del probe, model
    save_run_info(args, frames, ref_label)
    plot_attention(Path(args.out))


def _strip(ax, kinds_by_block: np.ndarray, selected: int | None) -> None:
    """Bar of all transformer blocks: grey = own frame only, orange = all frames, purple = registers only."""
    col = {"frame": (0.82, 0.82, 0.82), "global": (1.0, 0.65, 0.3), "register": (0.7, 0.55, 0.85)}
    img = np.array([[col[k] for k in kinds_by_block]])
    if selected is not None:
        img[0, selected] = (0.1, 0.1, 0.1)
    ax.imshow(img, aspect="auto", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _block_kinds(d) -> np.ndarray:
    kinds = np.array(["frame"] * int(d["total_blocks"]), dtype=object)
    for b, k in zip(d["block_index"], d["layer_kind"]):
        kinds[int(b)] = str(k)
    return kinds


def _load_attention(out: Path) -> list[tuple[str, dict, dict]]:
    res = []
    for name in ORDER:
        f = out / f"attention_{name}.npz"
        if f.exists():
            d = dict(np.load(f, allow_pickle=False))
            res.append((name, json.loads(str(d["meta"])), d))
    return res


def _split_heads(hit: np.ndarray):
    """Pick each layer's best head on half of the queries, report on the other half (example excluded).
    hit: (K, Q, heads) -> best head per layer, best-head score, head-mean score, eval indices."""
    q = np.arange(1, hit.shape[1])
    sel, ev = q[::2], q[1::2]
    if len(ev) == 0:
        sel = ev = q if len(q) else np.arange(hit.shape[1])
    best = hit[:, sel].mean(1).argmax(-1)
    best_score = np.take_along_axis(hit[:, ev].mean(1), best[:, None], 1)[:, 0]
    return best, best_score, hit[:, ev].mean((1, 2)), ev


def plot_attention(out: Path, n_cols: int = 4) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    runs = _load_attention(out)
    if not runs:
        return
    for which in ("mean", "best"):
        fig = plt.figure(figsize=(3.1 * (n_cols + 1), 3.6 * len(runs)))
        gs = fig.add_gridspec(2 * len(runs), n_cols + 1, height_ratios=[0.07, 1] * len(runs), hspace=0.3, wspace=0.05)
        for r, (name, meta, d) in enumerate(runs):
            frames = meta["frames"]
            a, b = meta["example"]
            img_a = Image.open(frames[a]).convert("RGB"); img_a.thumbnail((640, 640))
            img_b = Image.open(frames[b]).convert("RGB"); img_b.thumbnail((640, 640))
            Wa, Ha = img_a.size; Wb, Hb = img_b.size
            kinds = _block_kinds(d)
            K = len(d["global_id"])
            cols = np.unique(np.linspace(0, K - 1, min(n_cols, K)).round().astype(int))
            best, _, _, _ = _split_heads(d["hit"])

            ax = fig.add_subplot(gs[2 * r, 0]); _strip(ax, kinds, None)
            ax.set_title(f"image A (frame {a}) + query\nblocks: grey own frame · orange all frames · purple registers",
                         fontsize=7)
            ax = fig.add_subplot(gs[2 * r + 1, 0])
            ax.imshow(img_a); ax.plot(d["uv_a"][0, 0] * Wa, d["uv_a"][0, 1] * Ha, "o", ms=8, mfc="red", mec="white")
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_ylabel(meta["label"], fontsize=11, color=COLORS.get(name, "k"))
            for c, k in enumerate(cols, start=1):
                gid = str(d["global_id"][k])
                bi = int(d["block_index"][list(d["layer_id"]).index(gid)])
                strip = fig.add_subplot(gs[2 * r, c]); _strip(strip, kinds, bi)
                ax = fig.add_subplot(gs[2 * r + 1, c])
                maps = d["example_maps"][k]
                m = maps.mean(0) if which == "mean" else maps[best[k]]
                ax.imshow(img_b)
                ax.imshow(m, extent=(0, Wb, Hb, 0), cmap="inferno", alpha=0.65, interpolation="nearest",
                          vmin=0, vmax=max(m.max(), 1e-9))
                if meta.get("example_visible", True):
                    ax.plot(d["uv_b"][0, 0] * Wb, d["uv_b"][0, 1] * Hb, "+", ms=14, mew=2.5, color="lime")
                ax.set_xticks([]); ax.set_yticks([])
                head = "mean of heads" if which == "mean" else f"head {best[k]}"
                share = d["mass_b"][k, 0].mean()
                strip.set_title(f"{gid} (block {bi + 1}/{int(d['total_blocks'])}) · {head}\n"
                                f"{share:.0%} of its attention on B", fontsize=7)
        ref = runs[0][1]["reference"]
        fig.suptitle(f"Where does the query look in image B (frame {runs[0][1]['example'][1]})? "
                     f"Green cross: true match from {ref}", fontsize=10)
        fig.savefig(out / f"fig1_where_{which}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name, meta, d in runs:
        pos = np.array([int(d["block_index"][list(d["layer_id"]).index(str(g))]) for g in d["global_id"]])
        pos = pos / (int(d["total_blocks"]) - 1)
        best, best_score, mean_score, ev = _split_heads(d["hit"])
        c = COLORS.get(name, "k")
        axes[0].plot(pos, best_score, "-o", ms=3, color=c, label=f"{meta['label']}: best head")
        axes[0].plot(pos, mean_score, "--", color=c, label=f"{meta['label']}: mean of heads")
        axes[0].axhline(d["chance"][ev].mean(), color=c, ls=":", lw=1)
        axes[1].plot(pos, d["mass_b"][:, ev].mean((1, 2)), "-o", ms=3, color=c, label=f"{meta['label']}: on image B")
        axes[1].plot(pos, d["own"][:, ev].mean((1, 2)), "--", color=c, label=f"{meta['label']}: on own image A")
        axes[2].plot(pos, np.median(d["peak_err"][:, ev], 1), "-o", ms=3, color=c, label=meta["label"])
    r = runs[0][1]["radius"]
    axes[0].set_title(f"Attention within {r:.0%} of the true match\n(on B, renormalised; dotted = uniform)", fontsize=9)
    axes[1].set_title("Share of attention by image (mean of heads)", fontsize=9)
    axes[2].set_title("Distance of the attention peak from the true match\n(median, fraction of the long side)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("position of the layer in the whole network (0 = first block, 1 = last)")
        ax.set_xlim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle(f"Cross-view attention vs. true correspondences ({len(ev)} held-out points; reference: "
                 f"{runs[0][1]['reference']})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig1_match_by_layer.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out}/fig1_where_mean.png, fig1_where_best.png, fig1_match_by_layer.png")


# ============================================================================= Figure 2: knockout

def evaluate(recon: Recon, normal: Recon, ref: Recon | None) -> dict:
    m = {"change": {**metrics.pose_errors(recon.extrinsics, normal.extrinsics),
                    **metrics.depth_errors(recon.depth, normal.depth)},
         "consistency": metrics.cross_view_consistency(recon)}
    if ref is not None:
        m["vs_ref"] = {**metrics.pose_errors(recon.extrinsics, ref.extrinsics),
                       **metrics.depth_errors(recon.depth, ref.depth)}
    return m


def cloud(recon: Recon, max_points: int = 60000, seed: int = 0):
    """Confident points in the first camera's frame (x right, y down, z forward), scaled so that the
    first frame's median depth is 1. Independent of how the model chose its world frame and scale."""
    ok = metrics.confident(recon)
    pts = recon.world_points()[ok]
    w2c0 = metrics.w2c_4x4(recon.extrinsics)[0]
    pts = pts @ w2c0[:3, :3].T + w2c0[:3, 3]
    scale = np.median(recon.depth[0][ok[0]]) if ok[0].any() else np.median(recon.depth)
    frame = np.nonzero(ok)[0]
    rgb = recon.images[ok]
    rng = np.random.default_rng(seed)
    keep = rng.choice(len(pts), min(max_points, len(pts)), replace=False)
    return (pts[keep] / scale).astype(np.float32), rgb[keep], frame[keep].astype(np.int16)


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement
    arr = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                    ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr["x"], arr["y"], arr["z"] = xyz.T
    arr["red"], arr["green"], arr["blue"] = rgb.T
    PlyData([PlyElement.describe(arr, "vertex")], text=False).write(str(path))


def cmd_knockout(args) -> None:
    from comparison.probe import AttentionProbe

    frames, idx, n_all = select_frames(args)
    ref, ref_label = load_reference(args, frames, idx, n_all, required=False)
    fractions = [0.25, 0.5, 0.75, 1.0]
    for name in args.models:
        model = make_model(name, args)
        batch = model.prepare(frames)
        probe = AttentionProbe(model)
        layers = probe.layers
        ids = [l.id for l in layers]
        K = len(ids)
        normal, _ = probe.run(batch)
        (Path(args.out) / name).mkdir(parents=True, exist_ok=True)
        normal.save(Path(args.out) / name / "recon_normal.npz")
        (Path(args.out) / name / "recon_normal.json").write_text(
            json.dumps({"frames": [str(p) for p in frames], "model": model.label}))
        results = []

        def run(cond: str, group: str, off: list[str], mode: str = "own_frame", x: float = 0.0):
            recon, _ = probe.run(batch, knockout=off, mode=mode, seed=args.seed)
            results.append({"cond": cond, "group": group, "layers": off, "mode": mode, "x": x,
                            **evaluate(recon, normal, ref)})
            print(f"  {model.label}: {cond:28s} pose change {results[-1]['change']['rre']:7.3f}°  "
                  f"depth change {results[-1]['change']['absrel_joint']:.4f}", flush=True)
            return recon

        run("normal (repeat)", "noise", [])             # run-to-run noise floor
        results[0]["consistency_normal"] = metrics.cross_view_consistency(normal)
        if ref is not None:
            results[0]["normal_vs_ref"] = {**metrics.pose_errors(normal.extrinsics, ref.extrinsics),
                                           **metrics.depth_errors(normal.depth, ref.depth)}
        single_recons = {l.id: run(f"{l.id} off", "single", [l.id], x=l.index / max(1, K - 1)) for l in layers}
        for p in fractions:
            n = math.ceil(p * K)
            all_off = run(f"first {p:.0%} off", "first", ids[:n], x=p)
            if p < 1:
                run(f"last {p:.0%} off", "last", ids[K - n:], x=p)
            run(f"first {p:.0%} random keys", "control", ids[:n], mode="random_keys", x=p)
        singles = [r for r in results if r["group"] == "single"]
        # most important layer: largest pose change; depth change breaks ties (e.g. all ~0)
        top = max(singles, key=lambda r: (np.nan_to_num(r["change"]["rre"]), np.nan_to_num(r["change"]["absrel_joint"])))
        run(f"{top['layers'][0]} random keys", "control_top", top["layers"], mode="random_keys", x=top["x"])
        top_recon = single_recons[top["layers"][0]]

        clouds = {}
        for cond, rec in (("normal", normal), ("top", top_recon), ("all_off", all_off)):
            xyz, rgb, fr = cloud(rec, seed=args.seed)
            clouds.update({f"{cond}_xyz": xyz, f"{cond}_rgb": rgb, f"{cond}_frame": fr})
            write_ply(Path(args.out) / name / f"cloud_{cond}.ply", xyz, rgb)
        np.savez_compressed(Path(args.out) / f"clouds_{name}.npz", **clouds)
        (Path(args.out) / f"knockout_{name}.json").write_text(json.dumps({
            "model": name, "label": model.label, "reference": ref_label, "frames": [str(p) for p in frames],
            "layers": [{"id": l.id, "kind": l.kind, "index": l.index, "block_index": l.block_index,
                        "total_blocks": l.total_blocks} for l in layers],
            "top_layer": top["layers"][0], "results": results}, indent=1))
        model.unload()
        del probe, model
    save_run_info(args, frames, ref_label)
    plot_knockout(Path(args.out))


COLUMNS = [("rre", "Pose: relative rotation (°)"),
           ("absrel_frame", "Depth, each view on its own (AbsRel)"),
           ("absrel_joint", "Depth, all views with one scale (AbsRel)"),
           ("consistency", "Views disagree with each other\n(median relative depth, no reference)")]


def _value(r: dict, key: str, against: str) -> float:
    return r["consistency"] if key == "consistency" else r[against][key]


def plot_knockout(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [json.loads((out / f"knockout_{n}.json").read_text()) for n in ORDER if (out / f"knockout_{n}.json").exists()]
    if not runs:
        return
    targets = [("change", "fig2_knockout.png", "change from the model's normal output")]
    if all("vs_ref" in r["results"][0] for r in runs):
        targets.append(("vs_ref", "fig2_knockout_vs_reference.png", f"error vs. {runs[0]['reference']}"))
    for against, fname, what in targets:
        fig, axes = plt.subplots(2, len(COLUMNS), figsize=(4.6 * len(COLUMNS), 8))
        for run in runs:
            c = COLORS.get(run["model"], "k")
            res = run["results"]
            noise = res[0]
            kinds = {l["id"]: l["kind"] for l in run["layers"]}
            for j, (key, title) in enumerate(COLUMNS):
                single = [r for r in res if r["group"] == "single"]
                x = np.array([r["x"] for r in single]); y = np.array([_value(r, key, against) for r in single])
                reg = np.array([kinds[r["layers"][0]] == "register" for r in single])
                ax = axes[0, j]
                ax.plot(x, y, "-", color=c, lw=1.2, label=run["label"])
                ax.plot(x[~reg], y[~reg], "o", ms=4, color=c)
                if reg.any():
                    ax.plot(x[reg], y[reg], "o", ms=6, mfc="white", mec=c, label=f"{run['label']}: register layer")
                base = (noise["consistency_normal"] if key == "consistency"
                        else noise.get("normal_vs_ref", {}).get(key) if against == "vs_ref"
                        else _value(noise, key, against))
                if base is not None and np.isfinite(base):
                    for a in axes[:, j]:
                        a.axhline(base, color=c, ls=":", lw=1)
                ax = axes[1, j]
                for grp, style, lab in (("first", "-o", "first p% off"), ("last", "--s", "last p% off"),
                                        ("control", ":x", "first p%, random keys (control)")):
                    rr = [r for r in res if r["group"] == grp]
                    if grp == "last":
                        rr = rr + [r for r in res if r["group"] == "first" and r["x"] == 1.0]
                    if rr:
                        ax.plot([r["x"] for r in rr], [_value(r, key, against) for r in rr], style, color=c,
                                ms=4, label=f"{run['label']}: {lab}")
                axes[0, j].set_title(title, fontsize=9)
        for j in range(len(COLUMNS)):
            axes[0, j].set_xlabel("which cross-view layer is off (0 = first, 1 = last)")
            axes[1, j].set_xlabel("fraction p of the cross-view layers switched off")
            for ax in axes[:, j]:
                ax.grid(alpha=0.3)
                ys = np.concatenate([ln.get_ydata() for ln in ax.get_lines()] or [np.zeros(1)]).astype(float)
                if (COLUMNS[j][0] != "consistency" or against == "vs_ref") and (ys[np.isfinite(ys)] > 0).any():
                    ax.set_yscale("log")
        axes[0, 0].set_ylabel("one layer off at a time")
        axes[1, 0].set_ylabel("several layers off")
        axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
        fig.suptitle(f"What breaks when tokens can only see their own image? ({what}; dotted: "
                     + ("run-to-run noise / normal output)" if against == "change" else "normal output)"),
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(len(runs), 3, figsize=(13, 4.2 * len(runs)), squeeze=False)
    for r, run in enumerate(runs):
        cl = np.load(out / f"clouds_{run['model']}.npz")
        xyz = cl["normal_xyz"]
        lim_x = np.percentile(xyz[:, 0], [2, 98]); lim_z = np.percentile(xyz[:, 2], [2, 98])
        pad = 0.15 * max(np.ptp(lim_x), np.ptp(lim_z))
        titles = {"normal": "normal", "top": f"most important layer off ({run['top_layer']})",
                  "all_off": "all cross-view layers off"}
        for c, cond in enumerate(("normal", "top", "all_off")):
            ax = axes[r, c]
            p, f = cl[f"{cond}_xyz"], cl[f"{cond}_frame"]
            ax.scatter(p[:, 0], p[:, 2], c=f, s=0.15, cmap="viridis", rasterized=True)
            ax.set_xlim(lim_x[0] - pad, lim_x[1] + pad); ax.set_ylim(lim_z[0] - pad, lim_z[1] + pad)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(titles[cond], fontsize=9)
        axes[r, 0].set_ylabel(run["label"], fontsize=11, color=COLORS.get(run["model"], "k"))
    fig.suptitle("Top-down view from the first camera (x right, depth up), coloured by frame: "
                 "views that no longer line up show as doubled surfaces", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig2_clouds.png", dpi=150)
    plt.close(fig)
    print(f"wrote {out}/fig2_knockout*.png, fig2_clouds.png")


# ============================================================================= CLI

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        src = p.add_mutually_exclusive_group(required=True)
        src.add_argument("--job", help="job folder; uses its full-resolution key frames (frames/)")
        src.add_argument("--frames", help="folder of images (sorted by name)")
        p.add_argument("--models", nargs="+", default=["vggt", "da3"], choices=sorted(MODELS))
        p.add_argument("--max-frames", type=int, default=8, help="evenly spaced subset (0 = all)")
        p.add_argument("--out", required=True)
        p.add_argument("--device", default=None, help="default: cuda, mps or cpu, whichever is available")
        p.add_argument("--vggt-weights", default=None, help="file/folder/HF id; default checkpoints/vggt or $VGGT_WEIGHTS")
        p.add_argument("--omega-checkpoint", default=None, help="default checkpoints/vggt-omega or $VGGT_OMEGA_CKPT")
        p.add_argument("--da3-weights", default=None, help="folder or HF id; default checkpoints/da3 or $DA3_MODEL")
        p.add_argument("--reference", help="recon.npz-format file with true cameras + depth for these frames")
        p.add_argument("--reference-label", help="name of the reference in the figures")
        p.add_argument("--reference-model", choices=sorted(MODELS),
                       help="use this model's prediction as the reference (biased towards it)")
        p.add_argument("--seed", type=int, default=0)

    a = sub.add_parser("attention", help="Figure 1: where cross-view attention looks")
    common(a)
    a.add_argument("--example", type=int, nargs=2, metavar=("A", "B"),
                   help="frames (indices into the selected frames) for the example; default 0 and 2")
    a.add_argument("--point", type=float, nargs=2, metavar=("X", "Y"),
                   help="example query in pixels of key frame A; default: a random point visible in B")
    a.add_argument("--n-queries", type=int, default=256, help="points for the per-layer statistics")
    a.add_argument("--gaps", type=int, nargs="+", default=[1, 2], help="frame pairs (a, a+gap) to sample from")
    a.add_argument("--radius", type=float, default=0.05,
                   help="'near the true match' = within this fraction of the image's long side")
    a.add_argument("--query-chunk", type=int, default=128, help="queries per forward pass (memory)")

    k = sub.add_parser("knockout", help="Figure 2: what breaks without cross-view attention")
    common(k)

    p = sub.add_parser("plot", help="redraw the figures from saved results (no inference)")
    p.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "plot":
        plot_attention(Path(args.out))
        plot_knockout(Path(args.out))
        return
    if args.reference and args.reference_model:
        ap.error("--reference and --reference-model are exclusive")
    {"attention": cmd_attention, "knockout": cmd_knockout}[args.cmd](args)


if __name__ == "__main__":
    main()
