"""SQLAlchemy database models for processing history."""

import json
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Integer, String, Text, Float
from sqlalchemy.orm import DeclarativeBase

from app.database.session import engine


class Base(DeclarativeBase):
    pass


class ProcessingHistory(Base):
    """Represents a single image-processing operation record."""

    __tablename__ = "processing_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    original_filename = Column(String(255), nullable=False)
    safe_filename = Column(String(255), nullable=False)
    upload_timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), nullable=False)

    operation = Column(String(100), nullable=False)
    model_used = Column(String(255), nullable=True)
    parameters = Column(Text, nullable=True)  # JSON-encoded parameters
    duration_seconds = Column(Float, nullable=True)

    output_filename = Column(String(255), nullable=True)
    output_path = Column(String(512), nullable=True)

    status = Column(String(50), default="pending", nullable=False)
    error_message = Column(Text, nullable=True)

    original_width = Column(Integer, nullable=True)
    original_height = Column(Integer, nullable=True)
    output_width = Column(Integer, nullable=True)
    output_height = Column(Integer, nullable=True)

    def _parse_parameters(self):
        if not self.parameters:
            return None
        try:
            return json.loads(self.parameters)
        except (json.JSONDecodeError, ValueError):
            try:
                import ast
                return ast.literal_eval(self.parameters)
            except Exception:
                return {"raw": self.parameters}

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "original_filename": self.original_filename,
            "safe_filename": self.safe_filename,
            "upload_timestamp": self.upload_timestamp.isoformat() if self.upload_timestamp else None,
            "operation": self.operation,
            "model_used": self.model_used,
            "parameters": self._parse_parameters(),
            "duration_seconds": self.duration_seconds,
            "output_filename": self.output_filename,
            "output_path": self.output_path,
            "status": self.status,
            "error_message": self.error_message,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "output_width": self.output_width,
            "output_height": self.output_height,
        }


def init_db():
    """Create all tables."""
    Base.metadata.create_all(bind=engine)
