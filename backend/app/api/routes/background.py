"""Background editing routes — Stable Diffusion prompt-based background generation."""

import json
import logging
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import APIRouter, HTTPException

from app.core.config import settings
from app.database.models import ProcessingHistory
from app.database.session import SessionLocal
from app.services.background_service import background_service, generation_lock
from app.schemas.image import (
    BackgroundGenerationRequest,
    JobResponse,
    JobStatusResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/background", tags=["background"])

# In-memory job store for async SD processing (oldest finished jobs are evicted)
_MAX_JOBS = 50
_jobs: "OrderedDict[str, dict]" = OrderedDict()
_jobs_lock = threading.Lock()


def _update(job_id: str, **fields) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(fields)


def _evict_old_jobs() -> None:
    with _jobs_lock:
        while len(_jobs) > _MAX_JOBS:
            oldest = next((k for k, j in _jobs.items() if j["status"] in ("completed", "failed")), None)
            if oldest is None:
                break
            _jobs.pop(oldest)


@router.post("/generate", response_model=JobResponse)
def generate_background(req: BackgroundGenerationRequest):
    """Start a Stable Diffusion background generation job.

    Diffusion is slow (especially on CPU), so this returns a job_id immediately.
    Poll /api/v1/background/status/{job_id} for progress, a stage description and the result.
    """
    if not settings.sd_enable:
        raise HTTPException(
            status_code=503,
            detail="Stable Diffusion is disabled. Set SD_ENABLE=True in .env to enable.",
        )
    try:
        background_service._resolve_uploaded(req.filename)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    job_id = uuid.uuid4().hex[:16]
    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "pending",
            "progress": 0.0,
            "stage": "Waiting for the previous generation to finish..."
            if generation_lock.locked() else "Starting...",
            "started": time.time(),
            "result": None,
            "error": None,
        }
    _evict_old_jobs()

    def run_job():
        with generation_lock:  # one diffusion run at a time
            _update(job_id, status="running", stage="Starting...")
            try:
                result = background_service.generate_background(
                    filename=req.filename,
                    prompt=req.prompt,
                    negative_prompt=req.negative_prompt,
                    num_inference_steps=req.num_inference_steps,
                    guidance_scale=req.guidance_scale,
                    seed=req.seed,
                    on_stage=lambda frac, text: _update(job_id, progress=round(frac, 3), stage=text),
                )
                _update(job_id, status="completed", progress=1.0, stage="Done", result=result)

                db = SessionLocal()
                try:
                    db.add(ProcessingHistory(
                        original_filename=req.filename,
                        safe_filename=req.filename,
                        operation="background_generation",
                        model_used=result["model_used"],
                        parameters=json.dumps({
                            "prompt": req.prompt,
                            "steps": result.get("steps"),
                            "guidance_scale": result.get("guidance_scale"),
                            "seed": req.seed,
                        }),
                        duration_seconds=result["duration_seconds"],
                        output_filename=result["output_filename"],
                        output_path=result["output_url"],
                        status="completed",
                    ))
                    db.commit()
                finally:
                    db.close()
            except Exception as e:
                logger.error(f"Background generation job {job_id} failed: {e}", exc_info=True)
                _update(job_id, status="failed", stage="Failed", error=str(e))

    threading.Thread(target=run_job, daemon=True).start()
    return JobResponse(job_id=job_id, status="pending", message="Background generation job started.")


@router.get("/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str):
    """Poll the status of a background generation job."""
    with _jobs_lock:
        job = dict(_jobs[job_id]) if job_id in _jobs else None
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    return JobStatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        stage=job["stage"],
        elapsed_seconds=round(time.time() - job["started"], 1),
        result=job["result"],
        error=job["error"],
    )
