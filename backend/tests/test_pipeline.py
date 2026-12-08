"""Tests for the complete processing pipeline."""

import io
from PIL import Image


def test_pipeline_endpoint_exists(client):
    """Test that the pipeline endpoint is accessible."""
    response = client.post(
        "/api/v1/pipeline/process",
        json={
            "filename": "nonexistent.png",
            "do_enhance": False,
            "do_segment": True,
            "do_background_edit": False,
        },
    )
    # Should return 404 since file doesn't exist
    assert response.status_code == 404


def test_pipeline_request_schema():
    """Test that PipelineRequest validates correctly."""
    from app.schemas.image import PipelineRequest

    req = PipelineRequest(
        filename="test.png",
        do_enhance=True,
        do_segment=True,
        do_background_edit=False,
        enhance_scale=2,
    )
    assert req.do_enhance is True
    assert req.enhance_scale == 2
