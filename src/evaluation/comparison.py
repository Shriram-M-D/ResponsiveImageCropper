"""Research-mode generation and evaluation for resizing methods."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.algorithms.energy import compute_energy
from src.algorithms.object_detector import create_object_mask
from src.algorithms.seam_finder import find_horizontal_seam, find_vertical_seam
from src.algorithms.seam_remover import remove_horizontal_seam, remove_vertical_seam
from src.evaluation.metrics import evaluate_image_pair
from src.evaluation.ranking import rank_methods


EnergyFunction = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class ResizeResult:
    method: str
    image: np.ndarray
    elapsed_seconds: float
    seam_object_pixels: int = 0
    total_seam_pixels: int = 0
    object_score: float | None = None


def center_crop(image: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """Crop the center of an image to target dimensions."""
    height, width = image.shape[:2]
    if target_width > width or target_height > height:
        raise ValueError("Crop dimensions must not exceed source dimensions.")
    left = (width - target_width) // 2
    top = (height - target_height) // 2
    return image[top : top + target_height, left : left + target_width]


def _center_crop_mask(mask: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    height, width = mask.shape
    if target_width > width or target_height > height:
        raise ValueError("Crop dimensions must not exceed source dimensions.")
    left = (width - target_width) // 2
    top = (height - target_height) // 2
    return mask[top : top + target_height, left : left + target_width]


def _mask_preservation_score(original_mask: np.ndarray, result_mask: np.ndarray) -> float:
    original_pixels = int(original_mask.sum())
    if original_pixels == 0:
        return 1.0
    return float(min(1.0, int(result_mask.sum()) / original_pixels))


def _remove_vertical_mask_seam(mask: np.ndarray, seam: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    keep = np.arange(width)[None, :] != seam[:, None]
    return mask[keep].reshape(height, width - 1)


def _remove_horizontal_mask_seam(mask: np.ndarray, seam: np.ndarray) -> np.ndarray:
    carved = _remove_vertical_mask_seam(mask.T, seam)
    return carved.T


def _energy_with_mask(image: np.ndarray, object_mask: np.ndarray, lambda_value: float) -> np.ndarray:
    return compute_energy(image) + (float(lambda_value) * object_mask.astype(np.float32))


def _tracked_seam_carve(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    energy_function: EnergyFunction,
    initial_object_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Seam carve while counting seam pixels that cross current object masks."""
    carved = image.copy()
    object_mask = (
        create_object_mask(carved)
        if initial_object_mask is None
        else initial_object_mask.copy()
    )
    height, width = carved.shape[:2]
    vertical_to_remove = width - target_width
    horizontal_to_remove = height - target_height
    seam_object_pixels = 0
    total_seam_pixels = 0

    for _ in range(vertical_to_remove):
        seam = find_vertical_seam(energy_function(carved))
        rows = np.arange(carved.shape[0])
        seam_object_pixels += int(object_mask[rows, seam].sum())
        total_seam_pixels += int(len(seam))
        carved = remove_vertical_seam(carved, seam)
        object_mask = _remove_vertical_mask_seam(object_mask, seam)

    for _ in range(horizontal_to_remove):
        seam = find_horizontal_seam(energy_function(carved))
        cols = np.arange(carved.shape[1])
        seam_object_pixels += int(object_mask[seam, cols].sum())
        total_seam_pixels += int(len(seam))
        carved = remove_horizontal_seam(carved, seam)
        object_mask = _remove_horizontal_mask_seam(object_mask, seam)

    return carved, seam_object_pixels, total_seam_pixels, object_mask


def _tracked_object_aware_seam_carve(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    lambda_value: float,
    progress_callback: Callable[[int, int], None] | None = None,
    snapshot_callback: Callable[[int, int, np.ndarray], None] | None = None,
    initial_object_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """Object-aware seam carve with one initial detection pass and mask tracking."""
    carved = image.copy()
    object_mask = (
        create_object_mask(carved)
        if initial_object_mask is None
        else initial_object_mask.copy()
    )
    height, width = carved.shape[:2]
    vertical_to_remove = width - target_width
    horizontal_to_remove = height - target_height
    total = vertical_to_remove + horizontal_to_remove
    completed = 0
    seam_object_pixels = 0
    total_seam_pixels = 0

    for _ in range(vertical_to_remove):
        seam = find_vertical_seam(_energy_with_mask(carved, object_mask, lambda_value))
        rows = np.arange(carved.shape[0])
        seam_object_pixels += int(object_mask[rows, seam].sum())
        total_seam_pixels += int(len(seam))
        carved = remove_vertical_seam(carved, seam)
        object_mask = _remove_vertical_mask_seam(object_mask, seam)
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total)
        if snapshot_callback is not None:
            snapshot_callback(completed, total, carved)

    for _ in range(horizontal_to_remove):
        seam = find_horizontal_seam(_energy_with_mask(carved, object_mask, lambda_value))
        cols = np.arange(carved.shape[1])
        seam_object_pixels += int(object_mask[seam, cols].sum())
        total_seam_pixels += int(len(seam))
        carved = remove_horizontal_seam(carved, seam)
        object_mask = _remove_horizontal_mask_seam(object_mask, seam)
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total)
        if snapshot_callback is not None:
            snapshot_callback(completed, total, carved)

    return carved, seam_object_pixels, total_seam_pixels, object_mask


def generate_research_comparison(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    lambda_value: float = 1000.0,
) -> tuple[list[ResizeResult], object]:
    """Generate all comparison outputs and return the ranked metric table."""
    import time

    results: list[ResizeResult] = []
    original_mask = create_object_mask(image)

    start = time.perf_counter()
    crop_result = center_crop(image, target_width, target_height)
    crop_mask = _center_crop_mask(original_mask, target_width, target_height)
    results.append(
        ResizeResult(
            "Center Crop",
            crop_result,
            time.perf_counter() - start,
            object_score=_mask_preservation_score(original_mask, crop_mask),
        )
    )

    start = time.perf_counter()
    standard, standard_damage, standard_total, standard_mask = _tracked_seam_carve(
        image,
        target_width,
        target_height,
        compute_energy,
        initial_object_mask=original_mask,
    )
    results.append(
        ResizeResult(
            "Standard Seam Carving",
            standard,
            time.perf_counter() - start,
            standard_damage,
            standard_total,
            _mask_preservation_score(original_mask, standard_mask),
        )
    )

    start = time.perf_counter()
    object_aware, object_damage, object_total, object_mask = _tracked_object_aware_seam_carve(
        image,
        target_width,
        target_height,
        lambda_value,
        initial_object_mask=original_mask,
    )
    results.append(
        ResizeResult(
            "Object-Aware Seam Carving",
            object_aware,
            time.perf_counter() - start,
            object_damage,
            object_total,
            _mask_preservation_score(original_mask, object_mask),
        )
    )

    metric_rows = []
    for result in results:
        metrics = evaluate_image_pair(
            image,
            result.image,
            seam_object_pixels=result.seam_object_pixels,
            total_seam_pixels=result.total_seam_pixels,
            object_score=result.object_score,
        )
        metric_rows.append({"Method": result.method, **metrics})

    return results, rank_methods(metric_rows)


def object_aware_seam_carve(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    lambda_value: float = 1000.0,
    progress_callback: Callable[[int, int], None] | None = None,
    snapshot_callback: Callable[[int, int, np.ndarray], None] | None = None,
) -> np.ndarray:
    """Convenience wrapper for object-aware seam carving."""
    carved, _, _, _ = _tracked_object_aware_seam_carve(
        image,
        target_width,
        target_height,
        lambda_value,
        progress_callback=progress_callback,
        snapshot_callback=snapshot_callback,
    )
    return carved
