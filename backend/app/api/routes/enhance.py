"""Image enhancement routes — super-resolution, denoising, restoration."""

import json
import logging

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.database.models import ProcessingHistory
from app.database.session import get_db
from app.services.enhancement_service import enhancement_service
from app.schemas.image import (
    SuperResolutionRequest,
    DenoiseRequest,
    RestoreRequest,
    ProcessingResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/enhance", tags=["enhancement"])


@router.post("/super-resolution", response_model=ProcessingResponse)
def super_resolution(
    req: SuperResolutionRequest,
    db: Session = Depends(get_db),
):
    """Run SwinIR super-resolution on the uploaded image."""
    try:
        result = enhancement_service.super_resolution(
            filename=req.filename,
            scale=req.scale,
            tile_size=req.tile_size,
            target_long_side=req.target_long_side,
            model=req.model,
        )

        # Record in DB
        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="super_resolution",
            model_used=result["model_used"],
            parameters=json.dumps(result["parameters"]),
            duration_seconds=result["duration_seconds"],
            output_filename=result["output_filename"],
            output_path=result["output_url"],
            status="completed",
            original_width=result["original_width"],
            original_height=result["original_height"],
            output_width=result["output_width"],
            output_height=result["output_height"],
        )
        db.add(record)
        db.commit()

        return ProcessingResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Super-resolution failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Enhancement failed: {str(e)}")


@router.post("/denoise", response_model=ProcessingResponse)
def denoise(
    req: DenoiseRequest,
    db: Session = Depends(get_db),
):
    """Run SwinIR denoising on the uploaded image."""
    try:
        result = enhancement_service.denoise(
            filename=req.filename,
            noise_level=req.noise_level,
        )

        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="denoise",
            model_used=result["model_used"],
            parameters=json.dumps({"noise_level": req.noise_level}),
            duration_seconds=result["duration_seconds"],
            output_filename=result["output_filename"],
            output_path=result["output_url"],
            status="completed",
            original_width=result["original_width"],
            original_height=result["original_height"],
            output_width=result["output_width"],
            output_height=result["output_height"],
        )
        db.add(record)
        db.commit()

        return ProcessingResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Denoise failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Denoising failed: {str(e)}")


@router.post("/restore", response_model=ProcessingResponse)
def restore(
    req: RestoreRequest,
    db: Session = Depends(get_db),
):
    """Run SwinIR image restoration on the uploaded image."""
    try:
        result = enhancement_service.restore(filename=req.filename)

        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="restore",
            model_used=result["model_used"],
            parameters=json.dumps({"task": "jpeg"}),
            duration_seconds=result["duration_seconds"],
            output_filename=result["output_filename"],
            output_path=result["output_url"],
            status="completed",
            original_width=result["original_width"],
            original_height=result["original_height"],
            output_width=result["output_width"],
            output_height=result["output_height"],
        )
        db.add(record)
        db.commit()

        return ProcessingResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Restore failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Restoration failed: {str(e)}")
