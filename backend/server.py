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
import tempfile
import traceback
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask
from PIL import Image
from pydantic import BaseModel

from pipeline import jobs
from pipeline.reconstruct import available_backends, default_backend

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("DATA_DIR", ROOT / "data" / "jobs"))
DATA.mkdir(parents=True, exist_ok=True)
# Saved snapshots: pipeline outputs up to training (no objects), to reopen on a machine without a GPU
SAVED = Path(os.environ.get("SAVED_DIR", ROOT / "data" / "saved"))
SAVED.mkdir(parents=True, exist_ok=True)
# Reconstruction model: chosen per upload in the UI; RECON_BACKEND (vggt | omega | da3) sets the default.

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
    if not request.url.path.startswith(("/api/", "/data/", "/saved-data/")):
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
                     iterations: int = Form(7000), backend: str | None = Form(None)):
    backend = backend or default_backend()
    info = available_backends().get(backend)
    if info is None:
        raise HTTPException(400, f"unknown model '{backend}'")
    if not info["available"]:
        raise HTTPException(400, f"{info['label']} can't run on this server: {info['reason']}")
    job_id = uuid.uuid4().hex[:10]
    job = DATA / job_id
    (job / "input").mkdir(parents=True)
    for i, f in enumerate(files):
        suffix = Path(f.filename or "").suffix.lower() or ".bin"
        with open(job / "input" / f"{i:04d}{suffix}", "wb") as out:
            shutil.copyfileobj(f.file, out)
    names = [Path(f.filename or "").stem for f in files if f.filename]
    name = names[0] if len(names) == 1 else f"{names[0]} (+{len(names) - 1})" if names else job_id
    jobs.update_meta(job, name=name, created=jobs._now())
    set_status(job, state="queued", stage="queued", progress=0.0, message="waiting for GPU")
    run_task(job, jobs.build_scene, job, num_frames=num_frames, backend=backend,
             iterations=iterations, progress=progress_fn(job))
    return {"id": job_id}


@app.get("/api/backends")
def backends():
    """Reconstruction models for the upload form: which ones can run here, and the default."""
    return {"default": default_backend(),
            "backends": [{"id": k, **v} for k, v in available_backends().items()]}


@app.get("/api/jobs")
def list_jobs():
    """Every job folder on disk, newest first, so saved scenes can be reopened from the UI."""
    out = []
    for d in DATA.iterdir():
        f = d / "status.json"
        if not f.exists():
            continue
        try:
            status = json.loads(f.read_text())
        except ValueError:
            continue
        meta = jobs.read_meta(d)
        try:
            n_obj = len(json.loads((d / "cameras.json").read_text()).get("objects", []))
        except (OSError, ValueError):
            n_obj = 0
        out.append({
            "id": d.name, "name": meta.get("name") or d.name,
            "created": meta.get("created") or "", "mtime": f.stat().st_mtime,
            "state": status.get("state"), "has_scene": jobs.has_scene(d), "objects": n_obj,
            "thumb": f"/data/{d.name}/frames_proc/00000.jpg" if (d / "frames_proc" / "00000.jpg").exists() else None,
            "train": meta.get("train"), "recon": meta.get("recon"),
        })
    out.sort(key=lambda j: j["mtime"], reverse=True)
    return out


def _require_idle(job: Path) -> None:
    with _lock:
        busy = job.name in _tasks
    if busy:
        raise HTTPException(409, "this scene is busy (a task is queued or running); wait or cancel it")


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = job_dir(job_id)
    _require_idle(job)
    shutil.rmtree(job)
    return {"ok": True}


@app.put("/api/jobs/{job_id}/layout")
def put_layout(job_id: str, layout: dict = Body(...)):
    job = job_dir(job_id)
    if not isinstance(layout.get("instances"), list):
        raise HTTPException(400, "layout needs an 'instances' list")
    jobs.save_layout(job, layout)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/reset")
def reset_objects(job_id: str):
    """Put every extracted object back into the room (keeps VGGT output and trained splats)."""
    job = job_dir(job_id)
    _require_idle(job)
    if not jobs.has_scene(job):
        raise HTTPException(400, "scene not built yet")
    set_status(job, state="queued", stage="queued", progress=0.0, message="clearing objects")
    run_task(job, lambda: (jobs.reset_objects(job), progress_fn(job)("done", 1.0, "objects cleared")))
    return {"ok": True}


class Retrain(BaseModel):
    iterations: int = 7000
    seed: int = 0


@app.post("/api/jobs/{job_id}/retrain")
def retrain(job_id: str, r: Retrain):
    """Train the splats again from the saved VGGT result (no VGGT inference). Clears objects."""
    job = job_dir(job_id)
    _require_idle(job)
    if not (job / "recon.npz").exists():
        raise HTTPException(400, "no saved VGGT result (recon.npz) in this scene")
    set_status(job, state="queued", stage="queued", progress=0.0, message="waiting for GPU")
    run_task(job, jobs.build_scene, job, iterations=r.iterations, seed=r.seed, reuse=True,
             progress=progress_fn(job))
    return {"ok": True}


@app.get("/api/jobs/{job_id}/export")
def export(job_id: str, include_input: bool = False):
    """Download the scene's saved results as a .zip that /api/import (or another machine) can reopen."""
    job = job_dir(job_id)
    _require_idle(job)
    if not jobs.has_scene(job):
        raise HTTPException(400, "scene not built yet")
    path = jobs.export_job(job, include_input=include_input)
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in jobs.read_meta(job).get("name", job_id))
    return FileResponse(path, media_type="application/zip", filename=f"{name}-{job_id}.zip",
                        background=BackgroundTask(path.unlink, missing_ok=True))


@app.post("/api/import")
def import_scene(file: UploadFile = File(...), iterations: int = Form(7000)):
    """Open a scene exported earlier. Needs no inference, unless the archive holds only recon.npz
    (VGGT output without splats): then the splats are trained from it."""
    job_id = uuid.uuid4().hex[:10]
    job = DATA / job_id
    with tempfile.NamedTemporaryFile(suffix=".zip") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp.flush()
        try:
            jobs.import_job(Path(tmp.name), job)
        except Exception as e:  # bad zip, missing recon.npz, unreadable arrays...
            shutil.rmtree(job, ignore_errors=True)
            raise HTTPException(400, f"could not import {file.filename}: {e}")
    meta = jobs.read_meta(job)
    jobs.update_meta(job, name=meta.get("name") or Path(file.filename or job_id).stem,
                     created=meta.get("created") or jobs._now())
    if jobs.has_scene(job):
        set_status(job, state="ready", stage="done", progress=1.0, message="imported")
    else:
        set_status(job, state="queued", stage="queued", progress=0.0, message="training splats from imported VGGT result")
        run_task(job, jobs.build_scene, job, iterations=iterations, reuse=True, progress=progress_fn(job))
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
        status["scene"]["layout"] = jobs.read_layout(job)
    status["meta"] = jobs.read_meta(job)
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


# ----------------------------------------------------------------------------- saved snapshots

class SaveRequest(BaseModel):
    name: str | None = None


@app.post("/api/jobs/{job_id}/save")
def save_job(job_id: str, r: SaveRequest | None = None):
    """Snapshot the job's pipeline outputs (VGGT, trained splats, rendered depth) into data/saved/.
    Extracted objects are not included: extraction is what runs live, on the CPU if need be."""
    job = job_dir(job_id)
    _require_idle(job)
    if not jobs.has_scene(job):
        raise HTTPException(400, "scene not built yet")
    sid = uuid.uuid4().hex[:10]
    name = ((r and r.name) or "").strip() or jobs.read_meta(job).get("name") or job_id
    try:
        if jobs.depth_pending(job):  # depth maps still have to be rendered: queue behind other GPU work
            manifest = gpu.submit(jobs.save_snapshot, job, SAVED / sid, name).result()
        else:
            manifest = jobs.save_snapshot(job, SAVED / sid, name)
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(500, f"could not save: {e}")
    return {"id": sid, **manifest}


def saved_dir(sid: str) -> Path:
    p = (SAVED / sid).resolve()
    if p.parent != SAVED.resolve() or jobs.read_manifest(p) is None:
        raise HTTPException(404, "saved scene not found")
    return p


@app.get("/api/saved")
def list_saved():
    out = []
    for d in SAVED.iterdir():
        m = jobs.read_manifest(d)
        if m is None:
            continue
        out.append({**m, "id": d.name,
                    "thumb": f"/saved-data/{d.name}/frames_proc/00000.jpg"
                    if (d / "frames_proc" / "00000.jpg").exists() else None})
    out.sort(key=lambda m: m.get("saved", ""), reverse=True)
    return out


@app.post("/api/saved/{sid}/open")
def open_saved(sid: str):
    """Open a fresh working copy of a snapshot (no GPU needed); the snapshot stays unchanged."""
    src = saved_dir(sid)
    job_id = uuid.uuid4().hex[:10]
    job = DATA / job_id
    try:
        jobs.open_snapshot(src, job)
    except Exception as e:
        traceback.print_exc()
        shutil.rmtree(job, ignore_errors=True)
        raise HTTPException(500, f"could not open saved scene: {e}")
    set_status(job, state="ready", stage="done", progress=1.0, message="opened from saved")
    return {"id": job_id}


@app.patch("/api/saved/{sid}")
def rename_saved(sid: str, r: SaveRequest):
    d = saved_dir(sid)
    name = (r.name or "").strip()
    if not name:
        raise HTTPException(400, "name is empty")
    m = jobs.read_manifest(d)
    m["name"] = name
    (d / "saved.json").write_text(json.dumps(m, indent=1))
    return {"ok": True}


@app.delete("/api/saved/{sid}")
def delete_saved(sid: str):
    shutil.rmtree(saved_dir(sid))
    return {"ok": True}


app.mount("/data", StaticFiles(directory=DATA), name="data")
app.mount("/saved-data", StaticFiles(directory=SAVED), name="saved-data")
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
