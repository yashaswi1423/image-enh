"""Processing history routes."""

from typing import List

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
from sqlalchemy import desc

import os

from app.core.config import settings
from app.database.models import ProcessingHistory
from app.database.session import get_db
from app.schemas.image import HistoryItem, HistoryListResponse

router = APIRouter(prefix="/api/v1/history", tags=["history"])


@router.get("", response_model=HistoryListResponse)
def list_history(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    """List processing history records."""
    items = db.query(ProcessingHistory).order_by(desc(ProcessingHistory.id)).offset(skip).limit(limit).all()
    total = db.query(ProcessingHistory).count()
    return HistoryListResponse(
        items=[HistoryItem(**item.to_dict()) for item in items],
        total=total,
    )


@router.get("/{record_id}", response_model=HistoryItem)
def get_history(record_id: int, db: Session = Depends(get_db)):
    """Get a specific processing history record."""
    record = db.query(ProcessingHistory).filter(ProcessingHistory.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found")
    return HistoryItem(**record.to_dict())


@router.delete("/{record_id}")
def delete_history(record_id: int, db: Session = Depends(get_db)):
    """Delete a processing history record."""
    record = db.query(ProcessingHistory).filter(ProcessingHistory.id == record_id).first()
    if not record:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found")
    output_filename = record.output_filename
    db.delete(record)
    db.commit()

    # Remove the result image too (uploads are kept: other records may use them),
    # unless another record still references the same output file.
    if output_filename:
        still_used = db.query(ProcessingHistory).filter(
            ProcessingHistory.output_filename == output_filename
        ).first()
        out_path = settings.output_path / os.path.basename(output_filename)
        if not still_used and out_path.is_file():
            try:
                out_path.unlink()
            except OSError:
                pass  # file in use; harmless to leave behind
    return {"success": True, "message": f"Record {record_id} deleted."}
