"""Seam removal and complete carving orchestration."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.algorithms.energy import compute_energy
from src.algorithms.seam_finder import find_horizontal_seam, find_vertical_seam

ProgressCallback = Callable[[int, int], None]
SnapshotCallback = Callable[[int, int, np.ndarray], None]
EnergyFunction = Callable[[np.ndarray], np.ndarray]


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate an RGB image array for seam removal."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (height, width, 3).")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("Image must be at least 2x2.")
    return image


def _validate_vertical_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Validate a vertical seam and return it as int32."""
    height, width = image.shape[:2]
    seam_int = np.asarray(seam, dtype=np.int32)
    if seam_int.shape != (height,):
        raise ValueError("Vertical seam length must equal image height.")
    if np.any(seam_int < 0) or np.any(seam_int >= width):
        raise ValueError("Vertical seam contains out-of-bounds columns.")
    if np.any(np.abs(np.diff(seam_int)) > 1):
        raise ValueError("Adjacent vertical seam entries must differ by at most 1.")
    return seam_int


def remove_vertical_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Remove exactly one pixel per row from an RGB image."""
    image_array = _validate_image(image)
    seam_int = _validate_vertical_seam(image_array, seam)
    height, width, channels = image_array.shape
    if width <= 1:
        raise ValueError("Cannot remove a vertical seam from an image with width <= 1.")

    column_indices = np.arange(width)[None, :]
    mask = column_indices != seam_int[:, None]
    return image_array[mask].reshape(height, width - 1, channels)


def remove_horizontal_seam(image: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """Remove exactly one pixel per column from an RGB image."""
    image_array = _validate_image(image)
    width = image_array.shape[1]
    seam_int = np.asarray(seam, dtype=np.int32)
    if seam_int.shape != (width,):
        raise ValueError("Horizontal seam length must equal image width.")
    if np.any(seam_int < 0) or np.any(seam_int >= image_array.shape[0]):
        raise ValueError("Horizontal seam contains out-of-bounds rows.")
    if np.any(np.abs(np.diff(seam_int)) > 1):
        raise ValueError("Adjacent horizontal seam entries must differ by at most 1.")

    transposed = np.transpose(image_array, (1, 0, 2))
    carved = remove_vertical_seam(transposed, seam_int)
    return np.transpose(carved, (1, 0, 2))


def seam_carve(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    progress_callback: ProgressCallback | None = None,
    snapshot_callback: SnapshotCallback | None = None,
    energy_function: EnergyFunction = compute_energy,
) -> np.ndarray:
    """Resize an image by iteratively removing vertical then horizontal seams."""
    carved = _validate_image(image).copy()
    height, width = carved.shape[:2]
    if target_width > width or target_height > height:
        raise ValueError("Target dimensions must not exceed source dimensions.")
    if target_width < 1 or target_height < 1:
        raise ValueError("Target dimensions must be positive.")

    vertical_to_remove = width - target_width
    horizontal_to_remove = height - target_height
    total = vertical_to_remove + horizontal_to_remove
    completed = 0

    for _ in range(vertical_to_remove):
        energy = energy_function(carved)
        seam = find_vertical_seam(energy)
        carved = remove_vertical_seam(carved, seam)
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total)
        if snapshot_callback is not None:
            snapshot_callback(completed, total, carved)

    for _ in range(horizontal_to_remove):
        energy = energy_function(carved)
        seam = find_horizontal_seam(energy)
        carved = remove_horizontal_seam(carved, seam)
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total)
        if snapshot_callback is not None:
            snapshot_callback(completed, total, carved)

    return carved
