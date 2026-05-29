"""Image upload validation and conversion helpers."""

from __future__ import annotations

import os
import re
from io import BytesIO
from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from src import config


class ImageValidationError(ValueError):
    """Raised when an uploaded image violates validation rules."""


def _read_bytes(file_obj: bytes | bytearray | BinaryIO) -> bytes:
    """Read bytes from Streamlit uploads, file-like objects, or raw bytes."""
    if isinstance(file_obj, bytes):
        return file_obj
    if isinstance(file_obj, bytearray):
        return bytes(file_obj)
    if hasattr(file_obj, "getvalue"):
        return bytes(file_obj.getvalue())
    data = file_obj.read()
    return bytes(data)


def _extension(filename: str | None) -> str:
    """Return a normalized extension without a leading dot."""
    if not filename:
        return ""
    return os.path.splitext(filename)[1].lower().lstrip(".")


def _validate_file_metadata(data: bytes, filename: str | None, mime_type: str | None) -> None:
    """Validate upload size, extension, and MIME type."""
    if len(data) == 0:
        raise ImageValidationError("Could not read image. The file may be corrupted.")
    if len(data) > config.MAX_UPLOAD_SIZE_BYTES:
        raise ImageValidationError("File too large. Maximum size is 10 MB.")

    ext = _extension(filename)
    if ext not in config.SUPPORTED_EXTENSIONS:
        raise ImageValidationError("Unsupported file type. Please upload JPG, PNG, BMP, or WEBP.")

    expected_mime = config.EXTENSION_TO_MIME[ext]
    if mime_type and mime_type != "application/octet-stream" and mime_type != expected_mime:
        raise ImageValidationError("File extension and MIME type do not match.")


def _flatten_alpha_on_white(image: Image.Image) -> Image.Image:
    """Convert transparent images to RGB by compositing over white."""
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def validate_and_load(
    file_obj: bytes | bytearray | BinaryIO,
    filename: str | None,
    mime_type: str | None = None,
) -> np.ndarray:
    """Validate uploaded bytes and return an RGB float32 image in [0, 1]."""
    data = _read_bytes(file_obj)
    _validate_file_metadata(data, filename, mime_type)

    try:
        with Image.open(BytesIO(data)) as image:
            image.verify()
        with Image.open(BytesIO(data)) as image:
            width, height = image.size
            if width < config.MIN_IMAGE_DIMENSION or height < config.MIN_IMAGE_DIMENSION:
                raise ImageValidationError("Image is too small to process (minimum 10x10 pixels).")
            if width > config.MAX_IMAGE_DIMENSION or height > config.MAX_IMAGE_DIMENSION:
                raise ImageValidationError(
                    "Image exceeds maximum dimension (5000px). Please resize first."
                )
            rgb = _flatten_alpha_on_white(image)
            array = np.asarray(rgb, dtype=np.float32) / 255.0
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Could not read image. The file may be corrupted.") from exc

    if array.ndim != 3 or array.shape[2] != 3:
        raise ImageValidationError("Decoded image must be an RGB image.")
    return np.clip(array, 0.0, 1.0).astype(np.float32, copy=False)


def sanitize_filename(filename: str | None) -> str:
    """Create a safe ASCII base filename for downloads."""
    base = os.path.splitext(os.path.basename(filename or "image"))[0] or "image"
    base = base.replace(" ", "_").encode("ascii", "ignore").decode("ascii")
    base = re.sub(r"[^A-Za-z0-9_.-]+", "", base)
    return base or "image"
