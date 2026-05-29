"""Quantitative metrics for image resizing evaluation."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.algorithms.object_detector import create_object_mask, detect_objects


def _to_float_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (height, width, 3).")
    image_float = image.astype(np.float32, copy=False)
    if image_float.max(initial=0.0) > 1.0:
        image_float = image_float / 255.0
    return np.clip(image_float, 0.0, 1.0)


def resize_reference(image: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resize an image to (height, width) for like-sized metric comparison."""
    height, width = target_shape
    image_float = _to_float_rgb(image)
    resized = cv2.resize(image_float, (width, height), interpolation=cv2.INTER_AREA)
    return np.clip(resized, 0.0, 1.0).astype(np.float32)


def mean_squared_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_float = _to_float_rgb(reference)
    candidate_float = _to_float_rgb(candidate)
    if reference_float.shape != candidate_float.shape:
        raise ValueError("MSE images must have the same shape.")
    return float(np.mean((reference_float - candidate_float) ** 2))


def ssim_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_float = _to_float_rgb(reference)
    candidate_float = _to_float_rgb(candidate)
    if reference_float.shape != candidate_float.shape:
        raise ValueError("SSIM images must have the same shape.")
    min_dim = min(reference_float.shape[:2])
    if min_dim < 3:
        return 1.0 if np.allclose(reference_float, candidate_float) else 0.0
    win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
    return float(
        structural_similarity(
            reference_float,
            candidate_float,
            channel_axis=2,
            data_range=1.0,
            win_size=win_size,
        )
    )


def psnr_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_float = _to_float_rgb(reference)
    candidate_float = _to_float_rgb(candidate)
    if reference_float.shape != candidate_float.shape:
        raise ValueError("PSNR images must have the same shape.")
    value = float(peak_signal_noise_ratio(reference_float, candidate_float, data_range=1.0))
    return 100.0 if np.isinf(value) else value


def _edges(image: np.ndarray) -> np.ndarray:
    image_float = _to_float_rgb(image)
    gray = cv2.cvtColor((image_float * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return cv2.Canny(gray, 80, 160) > 0


def edge_preservation_score(reference: np.ndarray, candidate: np.ndarray) -> float:
    reference_edges = _edges(reference)
    candidate_edges = _edges(candidate)
    if reference_edges.shape != candidate_edges.shape:
        raise ValueError("Edge score images must have the same shape.")
    original_edges = int(reference_edges.sum())
    if original_edges == 0:
        return 1.0
    preserved = int(np.logical_and(reference_edges, candidate_edges).sum())
    return float(preserved / original_edges)


def object_preservation_score(original: np.ndarray, candidate: np.ndarray) -> float:
    """Estimate how much detected object area remains after resizing."""
    original_float = _to_float_rgb(original)
    candidate_float = _to_float_rgb(candidate)
    detections = detect_objects(original_float)
    if not detections:
        return 1.0

    original_mask = create_object_mask(original_float, detections=detections)
    scaled_original_mask = cv2.resize(
        original_mask.astype(np.uint8),
        (candidate_float.shape[1], candidate_float.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    candidate_mask = create_object_mask(candidate_float)
    original_pixels = int(scaled_original_mask.sum())
    if original_pixels == 0:
        return 1.0
    remaining_pixels = int(np.logical_and(scaled_original_mask, candidate_mask).sum())
    return float(min(1.0, remaining_pixels / original_pixels))


def seam_damage_score(
    seam_object_pixels: int,
    total_seam_pixels: int,
) -> float:
    """Return the percentage of removed seam pixels that crossed object masks."""
    if total_seam_pixels <= 0:
        return 0.0
    return float(seam_object_pixels / total_seam_pixels)


def evaluate_image_pair(
    original: np.ndarray,
    candidate: np.ndarray,
    seam_object_pixels: int = 0,
    total_seam_pixels: int = 0,
    object_score: float | None = None,
) -> dict[str, float]:
    """Compute all supported metrics for a candidate resized image."""
    candidate_float = _to_float_rgb(candidate)
    reference = resize_reference(original, candidate_float.shape[:2])
    return {
        "SSIM": ssim_score(reference, candidate_float),
        "PSNR": psnr_score(reference, candidate_float),
        "MSE": mean_squared_error(reference, candidate_float),
        "Edge Score": edge_preservation_score(reference, candidate_float),
        "Object Score": (
            object_preservation_score(original, candidate_float)
            if object_score is None
            else float(np.clip(object_score, 0.0, 1.0))
        ),
        "Damage Score": seam_damage_score(seam_object_pixels, total_seam_pixels),
    }
