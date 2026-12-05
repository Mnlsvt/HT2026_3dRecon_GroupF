"""Run the pipeline from the command line (no web UI). Useful for debugging and for experiments in the report.

    # build the scene from a video
    python scripts/run_pipeline.py build --input room.mp4 --job data/jobs/test --frames 20

    # extract the object under pixel (210, 300) of processed frame 0
    python scripts/run_pipeline.py extract --job data/jobs/test --frame 0 --point 210 300
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # Apple Silicon: CPU fallback for missing ops
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from pipeline import jobs  # noqa: E402


def log(stage, frac, msg):
    print(f"[{stage:11s} {frac * 100:5.1f}%] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build")
    b.add_argument("--input", nargs="+", required=True, help="a video file or several images")
    b.add_argument("--job", required=True)
    b.add_argument("--frames", type=int, default=20)
    b.add_argument("--iterations", type=int, default=7000)
    b.add_argument("--backend", choices=["omega", "vggt"], default="omega")
    b.add_argument("--checkpoint", default=None)
    b.add_argument("--trainer", choices=["gsplat", "opensplat", "none"], default=None,
                   help="default: gsplat on CUDA, opensplat if installed, otherwise none")

    e = sub.add_parser("extract")
    e.add_argument("--job", required=True)
    e.add_argument("--frame", type=int, default=0)
    e.add_argument("--point", type=float, nargs=2, action="append", required=True,
                   help="x y of a positive click; repeat for more points")
    e.add_argument("--neg", type=float, nargs=2, action="append", default=[],
                   help="x y of a background click")

    a = ap.parse_args()
    job = Path(a.job)
    if a.cmd == "build":
        (job / "input").mkdir(parents=True, exist_ok=True)
        for i, p in enumerate(a.input):
            shutil.copy(p, job / "input" / f"{i:04d}{Path(p).suffix.lower()}")
        jobs.build_scene(job, num_frames=a.frames, backend=a.backend, checkpoint=a.checkpoint,
                         iterations=a.iterations, trainer=a.trainer, progress=log)
    else:
        pts = a.point + a.neg
        labels = [1] * len(a.point) + [0] * len(a.neg)
        print(jobs.extract_object(job, a.frame, pts, labels, progress=log))


if __name__ == "__main__":
    main()
