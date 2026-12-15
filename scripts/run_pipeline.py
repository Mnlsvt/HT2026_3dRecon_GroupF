"""Run the pipeline from the command line (no web UI). Useful for debugging and for experiments in the report.

    # build the scene from a video
    python scripts/run_pipeline.py build --input room.mp4 --job data/jobs/test --frames 20

    # retrain splats from the saved VGGT result (recon.npz), no VGGT inference
    python scripts/run_pipeline.py build --job data/jobs/test --reuse --iterations 15000

    # extract the object under pixel (210, 300) of processed frame 0
    python scripts/run_pipeline.py extract --job data/jobs/test --frame 0 --point 210 300

    # undo all extractions; save the scene as a .zip / open one (e.g. built on the cluster, viewed locally)
    python scripts/run_pipeline.py reset --job data/jobs/test
    python scripts/run_pipeline.py export --job data/jobs/test --out test.zip
    python scripts/run_pipeline.py import --zip test.zip --job data/jobs/test2
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple Silicon: CPU fallback for missing ops
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from pipeline import jobs  # noqa: E402


def log(stage, frac, msg):
    print(f"[{stage:11s} {frac * 100:5.1f}%] {msg}", flush=True)


def _mark_ready(job: Path) -> None:
    """Write status.json so the web UI lists this job under saved scenes (when it's in DATA_DIR)."""
    (job / "status.json").write_text(json.dumps(
        {"state": "ready", "stage": "done", "progress": 1.0, "message": "built from the command line"}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--input", nargs="+", help="a video file or several images (not needed with --reuse)")
    b.add_argument("--job", required=True)
    b.add_argument("--frames", type=int, default=20)
    b.add_argument("--iterations", type=int, default=7000)
    b.add_argument("--backend", choices=["omega", "vggt", "da3"], default=None,
                   help="reconstruction model (default: $RECON_BACKEND, else the first installed of omega, vggt, da3)")
    b.add_argument("--checkpoint", default=None)
    b.add_argument("--trainer", choices=["gsplat", "opensplat", "none"], default=None,
                   help="default: gsplat on CUDA, opensplat if installed, otherwise none")
    b.add_argument("--reuse", action="store_true",
                   help="reuse the job's saved frames + VGGT result (recon.npz) and only train splats")
    b.add_argument("--seed", type=int, default=0, help="training seed (frame order, torch RNG)")

    e = sub.add_parser("extract")
    e.add_argument("--job", required=True)
    e.add_argument("--frame", type=int, default=0)
    e.add_argument("--point", type=float, nargs=2, action="append", required=True,
                   help="x y of a positive click; repeat for more points")
    e.add_argument("--neg", type=float, nargs=2, action="append", default=[],
                   help="x y of a background click")

    r = sub.add_parser("reset", help="put all extracted objects back into the room")
    r.add_argument("--job", required=True)

    x = sub.add_parser("export", help="save the scene's results as a .zip")
    x.add_argument("--job", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--with-input", action="store_true", help="also include the uploaded video/images")

    i = sub.add_parser("import", help="unpack an exported .zip into a job folder")
    i.add_argument("--zip", required=True)
    i.add_argument("--job", required=True)

    a = ap.parse_args()
    job = Path(a.job)
    if a.cmd == "build":
        if a.input:
            (job / "input").mkdir(parents=True, exist_ok=True)
            for old in (job / "input").iterdir():
                old.unlink()
            for i, p in enumerate(a.input):
                shutil.copy(p, job / "input" / f"{i:04d}{Path(p).suffix.lower()}")
            jobs.update_meta(job, name=Path(a.input[0]).stem)
        elif not a.reuse:
            ap.error("build needs --input (or --reuse for a job that already has recon.npz)")
        if a.reuse and not (job / "recon.npz").exists():
            ap.error(f"--reuse: {job / 'recon.npz'} not found")
        jobs.build_scene(job, num_frames=a.frames, backend=a.backend, checkpoint=a.checkpoint,
                         iterations=a.iterations, trainer=a.trainer, reuse=a.reuse, seed=a.seed,
                         progress=log)
        _mark_ready(job)
    elif a.cmd == "reset":
        jobs.reset_objects(job)
    elif a.cmd == "export":
        tmp = jobs.export_job(job, include_input=a.with_input)
        shutil.move(tmp, a.out)
        print(f"wrote {a.out}")
    elif a.cmd == "import":
        if job.exists():
            ap.error(f"{job} already exists")
        jobs.import_job(Path(a.zip), job)
        if not jobs.has_scene(job):
            print("archive has the VGGT result but no splats: training them now")
            jobs.build_scene(job, reuse=True, progress=log)
        _mark_ready(job)
        print(f"imported into {job}")
    else:
        pts = a.point + a.neg
        labels = [1] * len(a.point) + [0] * len(a.neg)
        print(jobs.extract_object(job, a.frame, pts, labels, progress=log))


if __name__ == "__main__":
    main()
