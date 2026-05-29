from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src import config
from src.utils.image_loader import ImageValidationError, sanitize_filename, validate_and_load


def _image_bytes(mode: str = "RGB", fmt: str = "PNG") -> bytes:
    image = Image.new(mode, (12, 10), color=128)
    buffer = BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_validate_and_load_valid_jpeg() -> None:
    array = validate_and_load(_image_bytes("RGB", "JPEG"), "photo.jpg", "image/jpeg")
    assert array.shape == (10, 12, 3)
    assert array.dtype == np.float32


def test_file_larger_than_limit_raises() -> None:
    data = b"0" * (config.MAX_UPLOAD_SIZE_BYTES + 1)
    with pytest.raises(ImageValidationError, match="File too large"):
        validate_and_load(data, "photo.png", "image/png")


def test_unsupported_extension_raises() -> None:
    with pytest.raises(ImageValidationError, match="Unsupported"):
        validate_and_load(_image_bytes(), "bad.exe", "image/png")


def test_corrupted_bytes_raise_decode_message() -> None:
    with pytest.raises(ImageValidationError, match="Could not read image"):
        validate_and_load(b"not an image", "bad.png", "image/png")


def test_values_are_float32_in_unit_range() -> None:
    array = validate_and_load(_image_bytes(), "photo.png", "image/png")
    assert array.dtype == np.float32
    assert array.min() >= 0.0
    assert array.max() <= 1.0


def test_grayscale_png_converts_to_rgb() -> None:
    array = validate_and_load(_image_bytes("L", "PNG"), "gray.png", "image/png")
    assert array.shape == (10, 12, 3)


def test_sanitize_filename_removes_extension_spaces_and_unicode() -> None:
    assert sanitize_filename("my t\u00e4st image.png") == "my_tst_image"
