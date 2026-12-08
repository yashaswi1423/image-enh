"""Tests for image upload endpoint."""

import io
from PIL import Image


def test_upload_valid_image(client, test_image):
    """Test uploading a valid PNG image."""
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.png", test_image, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["safe_filename"] is not None
    assert data["width"] == 128
    assert data["height"] == 128
    assert data["size_bytes"] > 0


def test_upload_invalid_extension(client):
    """Test uploading a file with unsupported extension."""
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert response.status_code == 400


def test_upload_corrupted_image(client):
    """Test uploading a corrupted image file."""
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("fake.png", io.BytesIO(b"not really a png"), "image/png")},
    )
    assert response.status_code == 400


def test_upload_jpg(client):
    """Test uploading a valid JPEG image."""
    img = Image.new("RGB", (64, 64), color=(200, 100, 50))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.jpg", buf, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["width"] == 64
    assert data["height"] == 64


def test_upload_webp(client):
    """Test uploading a WebP image."""
    img = Image.new("RGB", (64, 64), color=(50, 200, 100))
    buf = io.BytesIO()
    img.save(buf, format="WEBP")
    buf.seek(0)
    response = client.post(
        "/api/v1/images/upload",
        files={"file": ("test.webp", buf, "image/webp")},
    )
    assert response.status_code == 200
