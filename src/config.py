"""Central configuration constants for the seam carving application."""

from __future__ import annotations

APP_TITLE = "Responsive Image Cropper using Seam Carving"

SUPPORTED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
EXTENSION_TO_MIME = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "bmp": "image/bmp",
    "webp": "image/webp",
}

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MIN_IMAGE_DIMENSION = 10
MAX_IMAGE_DIMENSION = 5000

MAX_VISUALIZED_SEAMS = 20
SEAM_OVERLAY_COLOR = (255, 0, 0)
JPEG_QUALITY = 95
LARGE_SEAM_WARNING_THRESHOLD = 500
PROGRESS_UPDATE_INTERVAL = 10

EPSILON = 1e-12
