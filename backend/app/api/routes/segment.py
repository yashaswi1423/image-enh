"""Segmentation routes — U-Net segmentation and background removal."""

import json
import logging

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from app.database.models import ProcessingHistory
from app.database.session import get_db
from app.services.segmentation_service import segmentation_service
from app.schemas.image import SegmentationRequest, SegmentationResponse, BackgroundRemovalRequest

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["segmentation"])


@router.post("/segment", response_model=SegmentationResponse)
def segment(
    req: SegmentationRequest,
    db: Session = Depends(get_db),
):
    """Run U-Net segmentation on the uploaded image."""
    try:
        result = segmentation_service.segment(
            filename=req.filename,
            threshold=req.threshold,
        )

        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="segmentation",
            model_used=result["model_used"],
            parameters=json.dumps({"threshold": req.threshold}),
            duration_seconds=result["duration_seconds"],
            output_filename=result["transparent_filename"],
            output_path=result["transparent_url"],
            status="completed",
        )
        db.add(record)
        db.commit()

        return SegmentationResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Segmentation failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {str(e)}")


@router.post("/background/remove", response_model=SegmentationResponse)
def remove_background(
    req: BackgroundRemovalRequest,
    db: Session = Depends(get_db),
):
    """Remove image background using U-Net segmentation."""
    try:
        result = segmentation_service.remove_background(
            filename=req.filename,
            threshold=req.threshold,
            edge_refinement=req.edge_refinement,
        )

        record = ProcessingHistory(
            original_filename=req.filename,
            safe_filename=req.filename,
            operation="background_removal",
            model_used=result["model_used"],
            parameters=json.dumps({"threshold": req.threshold, "edge_refinement": req.edge_refinement}),
            duration_seconds=result["duration_seconds"],
            output_filename=result["transparent_filename"],
            output_path=result["transparent_url"],
            status="completed",
        )
        db.add(record)
        db.commit()

        return SegmentationResponse(**result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Background removal failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Background removal failed: {str(e)}")
