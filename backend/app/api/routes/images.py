"""Image upload route."""

from datetime import datetime, timezone
import logging
import os

from fastapi import APIRouter, File, UploadFile, HTTPException, Depends
from PIL import Image

from app.core.config import settings
from app.core.security import (
    generate_safe_filename,
    validate_file_size,
    validate_file_extension,
    verify_image_content,
)
from app.database.models import ProcessingHistory
from app.database.session import get_db
from app.schemas.image import UploadResponse
from app.utils.image_utils import get_image_dimensions, validate_image_dimensions, get_file_size

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/images", tags=["images"])


@router.post("/upload", response_model=UploadResponse)
async def upload_image(file: UploadFile = File(...), db=Depends(get_db)):
    """Upload an image file. Validates format, size, and content."""
    # Check file extension
    if not validate_file_extension(file.filename):
        raise HTTPException(status_code=400, detail=f"Unsupported file format. Allowed: {settings.allowed_extensions_list}")

    # Read file content
    content = await file.read()

    # Check file size
    if not validate_file_size(len(content)):
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.max_upload_size_mb} MB",
        )

    # Generate safe filename
    safe_filename = generate_safe_filename(file.filename)

    # Save to upload directory
    upload_dir = settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / safe_filename

    with open(file_path, "wb") as f:
        f.write(content)

    # Verify it's a genuine image
    if not verify_image_content(str(file_path)):
        os.remove(file_path)
        raise HTTPException(status_code=400, detail="File is not a valid image.")

    # Check dimensions
    if not validate_image_dimensions(str(file_path)):
        os.remove(file_path)
        raise HTTPException(
            status_code=400,
            detail=f"Image dimensions too large. Maximum: {settings.max_image_width}x{settings.max_image_height}",
        )

    # Get image info
    w, h = get_image_dimensions(str(file_path))
    size_bytes = get_file_size(str(file_path))

    # Record in database
    record = ProcessingHistory(
        original_filename=file.filename,
        safe_filename=safe_filename,
        upload_timestamp=datetime.now(timezone.utc),
        operation="upload",
        status="completed",
        original_width=w,
        original_height=h,
    )
    db.add(record)
    db.commit()

    logger.info(f"Image uploaded: {file.filename} -> {safe_filename} ({w}x{h})")

    return UploadResponse(
        filename=file.filename,
        safe_filename=safe_filename,
        width=w,
        height=h,
        size_bytes=size_bytes,
        message="Upload successful",
    )
