"""FastAPI application entry point for the Image Enhancement System."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.database.models import init_db
from app.api.routes import images, enhance, segment, background, pipeline, history, misc

logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
# Third-party libraries are extremely chatty at DEBUG (one line per HTTP/file-lock call)
for _noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "filelock", "urllib3", "huggingface_hub",
               "diffusers", "transformers", "PIL", "multipart", "python_multipart"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info(f"Device: {settings.get_device()}")

    # Ensure storage directories exist
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    settings.output_path.mkdir(parents=True, exist_ok=True)
    settings.temp_path.mkdir(parents=True, exist_ok=True)
    settings.checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Initialise database
    init_db()
    logger.info("Database initialised.")

    logger.info("Application started successfully.")
    yield

    logger.info("Shutting down...")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "AI-powered image enhancement platform combining SwinIR (super-resolution/denoising), "
        "U-Net (segmentation), and Stable Diffusion (prompt-based background editing)."
    ),
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routes
app.include_router(images.router)
app.include_router(enhance.router)
app.include_router(segment.router)
app.include_router(background.router)
app.include_router(pipeline.router)
app.include_router(history.router)
app.include_router(misc.router)

# Root endpoint
@app.get("/")
def root():
    return {
        "app": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/v1/health",
    }
