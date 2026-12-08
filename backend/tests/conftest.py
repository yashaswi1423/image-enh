"""Pytest configuration and shared fixtures for backend tests."""

import os
import sys
import tempfile
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Add backend to path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

# Use an isolated test environment: temporary storage + database, so running the
# tests never touches the real uploads, outputs or processing history.
_TEST_ROOT = Path(tempfile.mkdtemp(prefix="img_enh_tests_"))
os.environ.setdefault("SD_ENABLE", "False")
os.environ["UPLOAD_DIR"] = str(_TEST_ROOT / "uploads")
os.environ["OUTPUT_DIR"] = str(_TEST_ROOT / "outputs")
os.environ["TEMP_DIR"] = str(_TEST_ROOT / "temporary")
# Empty checkpoint folder: tests exercise fallbacks and never load large model weights
os.environ["MODEL_CHECKPOINT_DIR"] = str(_TEST_ROOT / "checkpoints")
os.environ["DATABASE_URL"] = f"sqlite:///{(_TEST_ROOT / 'test.db').as_posix()}"


def pytest_sessionfinish(session, exitstatus):
    from app.database.session import engine
    engine.dispose()
    shutil.rmtree(_TEST_ROOT, ignore_errors=True)


@pytest.fixture(scope="session")
def client():
    """FastAPI test client."""
    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def test_image():
    """Create a small test image and upload it, returning the safe filename."""
    import io
    from PIL import Image

    img = Image.new("RGB", (128, 128), color=(100, 150, 200))
    # Add some variation so it's not flat
    for x in range(128):
        for y in range(128):
            img.putpixel((x, y), (x % 256, y % 256, (x + y) % 256))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf
