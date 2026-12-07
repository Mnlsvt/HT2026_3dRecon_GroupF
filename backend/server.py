"""FastAPI backend.  Run from the backend/ folder:

    uvicorn server:app --host 0.0.0.0 --port 8000

then open http://localhost:8000.  GPU work runs one task at a time on a single worker thread,
so VGGT, gsplat and SAM never share the 8 GB of VRAM.
"""

from __future__ import annotations

import os

# On Apple Silicon, let PyTorch run ops that MPS lacks on the CPU (must be set before torch loads).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import base64
import io
import json
import shutil
import traceback
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from pipeline import jobs

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data" / "jobs"))
DATA.mkdir(parents=True, exist_ok=True)
BACKEND = os.environ.get("RECON_BACKEND", "omega")  # "omega" or "vggt"

gpu = ThreadPoolExecutor(max_workers=1)

# Queue bookkeeping: job id -> its pending/running Future, and ids asked to stop.
_tasks: dict[str, Future] = {}
_cancel: set[str] = set()
_lock = threading.Lock()


_warming = threading.Event()  # set while gsplat's kernels are being loaded or compiled at startup


class JobCancelled(Exception):
    pass


def _settle(f: Path, reason: str) -> None:
    """Mark a job that will never finish. Jobs that already have a scene (e.g. an object extraction
    was interrupted) go back to 'ready' so the room stays usable. The others become 'error'."""
    try:
        s = json.loads(f.read_text())
    except (OSError, ValueError):
        return
    if s.get("state") not in ("running", "queued"):
        return
    if (f.parent / "cameras.json").exists():
        s.update(state="ready", stage="done", progress=1.0, message=reason, error=None)
    else:
        s.update(state="error", error=f"{reason}; please upload again")
    f.write_text(json.dumps(s))


def _settle_all(reason: str) -> None:
    for f in DATA.glob("*/status.json"):
        _settle(f, reason)


@asynccontextmanager
async def lifespan(_app):
    # A crash or kill can't run the shutdown branch, so also clean up whatever the last run left behind.
    _settle_all("interrupted (server was stopped)")
    gpu.submit(_warm_up_gsplat)
    yield
    # Shutdown (Ctrl+C): drop everything queued and ask the running job to stop at its next checkpoint,
    # so the process exits quickly instead of waiting for a whole reconstruction or training run.
    with _lock:
        _cancel.update(_tasks.keys())
    gpu.shutdown(wait=False, cancel_futures=True)
    _settle_all("cancelled (server stopped)")


app = FastAPI(title="Room Splat Editor", lifespan=lifespan)


@app.middleware("http")
async def no_stale_frontend(request, call_next):
    """Make browsers revalidate the app's HTML/JS/CSS on every load (a cheap 304 when unchanged),
    so a code update never leaves a stale app.js running against a new page."""
    response = await call_next(request)
    if not request.url.path.startswith(("/api/", "/data/")):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _warm_up_gsplat() -> None:
    """Load (and on first run compile) gsplat's CUDA kernels on the GPU worker before any job.

    Jobs queue behind this, so there is only ever one build. Two builds in the same folder overwrite
    each other's output, because gsplat deletes torch's build lock file on import.
    """
    import torch
    if not torch.cuda.is_available():
        return
    _warming.set()
    print("[startup] loading gsplat CUDA kernels (first run compiles them, may take a while)...", flush=True)
    try:
        from gsplat.cuda._backend import _C
        print(f"[startup] gsplat ready: {_C is not None}", flush=True)
    except Exception as e:  # don't block the server; the job will report the real error
        print(f"[startup] gsplat warm-up failed: {e}", flush=True)
    finally:
        _warming.clear()



# ----------------------------------------------------------------------------- status helpers

def job_dir(job_id: str) -> Path:
    p = (DATA / job_id).resolve()
    if p.parent != DATA.resolve() or not p.exists():
        raise HTTPException(404, "job not found")
    return p


def set_status(job: Path, **kw) -> None:
    f = job / "status.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    s.update(kw)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(s))
    tmp.replace(f)


def progress_fn(job: Path):
    def progress(stage, frac, msg):
        # Every stage reports progress regularly. That's where a running job notices a cancel request.
        if job.name in _cancel:
            raise JobCancelled()
        set_status(job, stage=stage, progress=frac, message=msg)
    return progress


def run_task(job: Path, fn, *args, **kw):
    def wrapped():
        try:
            if job.name in _cancel:
                raise JobCancelled()
            set_status(job, state="running", error=None)
            fn(*args, **kw)
            set_status(job, state="ready")
        except JobCancelled:
            _settle(job / "status.json", "cancelled")
        except Exception as e:  # report to the UI instead of dying silently
            traceback.print_exc()
            set_status(job, state="error", error=str(e))
        finally:
            with _lock:
                _tasks.pop(job.name, None)
                _cancel.discard(job.name)
    with _lock:
        _cancel.discard(job.name)
        _tasks[job.name] = gpu.submit(wrapped)


def cancel_job(job: Path) -> str:
    """Queued: removed immediately. Running: stops at its next progress update (training checks
    every 100 steps; VGGT and a first-time gsplat compile can't be interrupted mid-call)."""
    with _lock:
        fut = _tasks.get(job.name)
        if fut is None:
            return "not running"
        if fut.cancel():                  # hadn't started yet
            _tasks.pop(job.name, None)
            _settle(job / "status.json", "cancelled")
            return "cancelled"
        _cancel.add(job.name)
    set_status(job, message="cancelling (stops at the next checkpoint)...")
    return "cancelling"


# ----------------------------------------------------------------------------- API

@app.post("/api/jobs")
async def create_job(files: list[UploadFile] = File(...), num_frames: int = Form(20),
                     iterations: int = Form(7000)):
    job_id = uuid.uuid4().hex[:10]
    job = DATA / job_id
    (job / "input").mkdir(parents=True)
    for i, f in enumerate(files):
        suffix = Path(f.filename or "").suffix.lower() or ".bin"
        with open(job / "input" / f"{i:04d}{suffix}", "wb") as out:
            shutil.copyfileobj(f.file, out)
    set_status(job, state="queued", stage="queued", progress=0.0, message="waiting for GPU")
    run_task(job, jobs.build_scene, job, num_frames=num_frames, backend=BACKEND,
             iterations=iterations, progress=progress_fn(job))
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = job_dir(job_id)
    status = json.loads((job / "status.json").read_text())
    if status.get("state") == "queued" and _warming.is_set():
        status["message"] = ("waiting for the one-time gsplat CUDA compile to finish "
                             "(watch the server terminal for 'gsplat ready')")
    cams = job / "cameras.json"
    if cams.exists():
        status["scene"] = json.loads(cams.read_text())
    return status


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str):
    return {"result": cancel_job(job_dir(job_id))}


@app.post("/api/queue/clear")
def clear_queue():
    """Cancel every queued and running job."""
    with _lock:
        ids = list(_tasks.keys())
    return {job_id: cancel_job(DATA / job_id) for job_id in ids}


class Clicks(BaseModel):
    frame: int
    points: list[list[float]]   # pixel xy in the processed frame
    labels: list[int]           # 1 = object, 0 = background


@app.post("/api/jobs/{job_id}/preview")
def preview(job_id: str, c: Clicks):
    job = job_dir(job_id)
    if not c.points:
        raise HTTPException(400, "no points")
    mask = gpu.submit(jobs.segment_preview, job, c.frame, c.points, c.labels).result()
    rgba = np.zeros((*mask.shape, 4), np.uint8)
    rgba[mask] = (255, 80, 40, 140)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    return {"mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}


@app.post("/api/jobs/{job_id}/extract")
def extract(job_id: str, c: Clicks):
    job = job_dir(job_id)
    if not c.points:
        raise HTTPException(400, "no points")
    set_status(job, state="queued", stage="segment", progress=0.0, message="waiting for GPU")
    run_task(job, jobs.extract_object, job, c.frame, c.points, c.labels, progress=progress_fn(job))
    return {"ok": True}


app.mount("/data", StaticFiles(directory=DATA), name="data")
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
