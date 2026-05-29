"""Energy-map generation for seam carving."""

from __future__ import annotations

import cv2
import numpy as np


def _validate_image(image: np.ndarray) -> np.ndarray:
    """Validate and convert an RGB image to float32 in [0, 1]."""
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (height, width, 3).")
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError("Image must be at least 2x2 pixels for Sobel energy.")
    if not np.issubdtype(image.dtype, np.number):
        raise ValueError("Image array must contain numeric values.")

    image_float = image.astype(np.float32, copy=False)
    if image_float.max(initial=0.0) > 1.0:
        image_float = image_float / 255.0
    return np.clip(image_float, 0.0, 1.0)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert an RGB image array to grayscale float32 values in [0, 1]."""
    image_float = _validate_image(image)
    grayscale = cv2.cvtColor(image_float, cv2.COLOR_RGB2GRAY)
    return grayscale.astype(np.float32, copy=False)


def compute_energy(image: np.ndarray) -> np.ndarray:
    """Compute a normalized Sobel energy map.

    Energy is defined as ``|Sobel_x| + |Sobel_y|`` on a grayscale image. The
    result is normalized to [0, 1] to keep downstream visualization and tests
    stable across OpenCV versions.
    """
    grayscale = to_grayscale(image)
    gradient_x = cv2.Sobel(grayscale, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(grayscale, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.abs(gradient_x) + np.abs(gradient_y)
    energy = np.nan_to_num(energy, nan=0.0, posinf=1.0, neginf=0.0)

    max_energy = float(np.max(energy)) if energy.size else 0.0
    if max_energy > 0.0:
        energy = energy / max_energy
    return np.clip(energy, 0.0, 1.0).astype(np.float32, copy=False)
