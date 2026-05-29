"""Visualization helpers for seams and energy maps."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from src import config
from src.algorithms.energy import compute_energy
from src.algorithms.seam_finder import find_horizontal_seam, find_vertical_seam
from src.algorithms.seam_remover import remove_horizontal_seam, remove_vertical_seam


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a numeric RGB image to uint8 RGB."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (height, width, 3).")
    if image.dtype == np.uint8:
        return image.copy()
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def draw_seams_on_image(
    image: np.ndarray,
    seams: list[np.ndarray] | tuple[np.ndarray, ...],
    orientation: str = "vertical",
) -> Image.Image:
    """Draw red seams on an image and return a PIL image."""
    overlay = _to_uint8_rgb(image)
    color = np.array(config.SEAM_OVERLAY_COLOR, dtype=np.uint8)

    if orientation == "vertical":
        height, width = overlay.shape[:2]
        rows = np.arange(height)
        for seam in seams:
            seam_int = np.asarray(seam, dtype=np.int32)
            if seam_int.shape != (height,):
                raise ValueError("Vertical seam length must equal image height.")
            if np.any(seam_int < 0) or np.any(seam_int >= width):
                raise ValueError("Vertical seam contains out-of-bounds columns.")
            overlay[rows, seam_int] = color
    elif orientation == "horizontal":
        height, width = overlay.shape[:2]
        cols = np.arange(width)
        for seam in seams:
            seam_int = np.asarray(seam, dtype=np.int32)
            if seam_int.shape != (width,):
                raise ValueError("Horizontal seam length must equal image width.")
            if np.any(seam_int < 0) or np.any(seam_int >= height):
                raise ValueError("Horizontal seam contains out-of-bounds rows.")
            overlay[seam_int, cols] = color
    else:
        raise ValueError("Orientation must be 'vertical' or 'horizontal'.")

    return Image.fromarray(overlay, mode="RGB")


def energy_to_heatmap(energy: np.ndarray) -> Image.Image:
    """Convert a 2D energy map to an RGB heatmap PIL image."""
    if energy.ndim != 2:
        raise ValueError("Energy map must be 2-dimensional.")
    finite = np.nan_to_num(energy.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    if finite.max(initial=0.0) > 0:
        finite = finite / finite.max()
    grayscale = np.clip(finite * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(grayscale, cv2.COLORMAP_MAGMA)
    rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def matrix_to_heatmap(matrix: np.ndarray) -> Image.Image:
    """Convert any finite 2D matrix to an RGB heatmap for algorithm demos."""
    if matrix.ndim != 2:
        raise ValueError("Matrix must be 2-dimensional.")
    finite = np.nan_to_num(matrix.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    min_value = float(finite.min(initial=0.0))
    max_value = float(finite.max(initial=0.0))
    if max_value > min_value:
        normalized = (finite - min_value) / (max_value - min_value)
    else:
        normalized = np.zeros_like(finite, dtype=np.float32)
    grayscale = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(grayscale, cv2.COLORMAP_VIRIDIS)
    rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def create_seam_visualization(
    image: np.ndarray,
    vertical_seams: int,
    horizontal_seams: int,
    max_seams: int = config.MAX_VISUALIZED_SEAMS,
) -> Image.Image:
    """Overlay a sample of seams that would be removed before carving.

    The function tracks current-to-original row and column indices so seams found
    after earlier sample removals are drawn back onto the original image.
    """
    working = image.copy()
    overlay = _to_uint8_rgb(image)
    color = np.array(config.SEAM_OVERLAY_COLOR, dtype=np.uint8)
    original_rows = np.tile(np.arange(image.shape[0], dtype=np.int32)[:, None], (1, image.shape[1]))
    original_cols = np.tile(np.arange(image.shape[1], dtype=np.int32)[None, :], (image.shape[0], 1))

    remaining = min(max_seams, max(0, vertical_seams) + max(0, horizontal_seams))
    vertical_sample = min(vertical_seams, remaining)
    horizontal_sample = min(horizontal_seams, remaining - vertical_sample)

    for _ in range(vertical_sample):
        seam = find_vertical_seam(compute_energy(working))
        rows = np.arange(working.shape[0])
        overlay[original_rows[rows, seam], original_cols[rows, seam]] = color
        keep = np.arange(working.shape[1])[None, :] != seam[:, None]
        working = remove_vertical_seam(working, seam)
        original_rows = original_rows[keep].reshape(working.shape[0], working.shape[1])
        original_cols = original_cols[keep].reshape(working.shape[0], working.shape[1])

    for _ in range(horizontal_sample):
        seam = find_horizontal_seam(compute_energy(working))
        cols = np.arange(working.shape[1])
        overlay[original_rows[seam, cols], original_cols[seam, cols]] = color
        transposed_keep = np.arange(working.shape[0])[None, :] != seam[:, None]
        working = remove_horizontal_seam(working, seam)
        rows_t = original_rows.T[transposed_keep].reshape(working.shape[1], working.shape[0])
        cols_t = original_cols.T[transposed_keep].reshape(working.shape[1], working.shape[0])
        original_rows = rows_t.T
        original_cols = cols_t.T

    return Image.fromarray(overlay, mode="RGB")
