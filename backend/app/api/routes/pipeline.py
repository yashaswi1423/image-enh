"""Unified pipeline route — chains enhancement, segmentation, and background editing."""

import json
import logging

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import ProcessingHistory
from app.database.session import get_db
from app.services.pipeline_service import pipeline_service
from app.schemas.image import PipelineRequest, ProcessingResponse

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/pipeline", tags=["pipeline"])


@router.post("/process", response_model=ProcessingResponse)
def process_pipeline(
    req: PipelineRequest,
    db: Session = Depends(get_db),
):
    """Run the complete image processing pipeline."""
    if not (req.do_enhance or req.do_segment or req.do_background_edit):
        raise HTTPException(status_code=400, detail="Select at least one pipeline step.")
    if req.do_background_edit:
        if not settings.sd_enable:
            raise HTTPException(
                status_code=503,
                detail="Stable Diffusion is disabled. Set SD_ENABLE=True in .env to enable background editing.",
            )
        if not req.bg_prompt.strip():
            raise HTTPException(status_code=400, detail="A background prompt is required for background editing.")
    try:
        result = pipeline_service.process(
            filename=req.filename,
            do_enhance=req.do_enhance,
            do_segment=req.do_segment,
            do_background_edit=req.do_background_edit,
            enhance_scale=req.enhance_scale,
            threshold=req.threshold,
            bg_prompt=req.bg_prompt,
            bg_negative_prompt=req.bg_negative_prompt,
            bg_steps=req.bg_steps,
            bg_guidance_scale=req.bg_guidance_scale,
        )

        # Record in DB
        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="pipeline",
            model_used=result["model_used"],
            parameters=json.dumps(result.get("parameters", {})),
            duration_seconds=result["duration_seconds"],
            output_filename=result.get("final_filename"),
            output_path=result.get("final_url"),
            status="completed",
            original_width=result["original_width"],
            original_height=result["original_height"],
            output_width=result.get("output_width"),
            output_height=result.get("output_height"),
        )
        db.add(record)
        db.commit()

        # Adapt result to ProcessingResponse
        return ProcessingResponse(
            success=result["success"],
            operation=result["operation"],
            output_filename=result.get("final_filename", ""),
            output_url=result.get("final_url", ""),
            duration_seconds=result["duration_seconds"],
            original_width=result["original_width"],
            original_height=result["original_height"],
            output_width=result.get("output_width", 0),
            output_height=result.get("output_height", 0),
            model_used=result["model_used"],
            parameters=result.get("parameters", {}),
            message=result.get("message", ""),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline failed: {str(e)}")
