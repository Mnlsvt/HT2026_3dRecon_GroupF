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
import uuid
from concurrent.futures import ThreadPoolExecutor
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
app = FastAPI(title="Room Splat Editor")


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
    return lambda stage, frac, msg: set_status(job, stage=stage, progress=frac, message=msg)


def run_task(job: Path, fn, *args, **kw):
    def wrapped():
        try:
            set_status(job, state="running", error=None)
            fn(*args, **kw)
            set_status(job, state="ready")
        except Exception as e:  # report to the UI instead of dying silently
            traceback.print_exc()
            set_status(job, state="error", error=str(e))
    gpu.submit(wrapped)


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
    cams = job / "cameras.json"
    if cams.exists():
        status["scene"] = json.loads(cams.read_text())
    return status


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
