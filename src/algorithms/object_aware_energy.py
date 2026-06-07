"""Object-aware energy fusion for content-aware seam carving."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.algorithms.energy import compute_energy
from src.algorithms.object_detector import (
    DetectedObject,
    create_object_mask,
    detect_objects,
    generate_importance_map,
)


@dataclass(frozen=True)
class ObjectAwareEnergyResult:
    """Intermediate maps produced by object-aware energy fusion."""

    energy: np.ndarray
    sobel_energy: np.ndarray
    object_mask: np.ndarray
    importance_map: np.ndarray
    detections: list[DetectedObject]


def compute_object_aware_energy(
    image: np.ndarray,
    lambda_value: float = 1000.0,
    detections: list[DetectedObject] | None = None,
    detector: str = "auto",
    return_components: bool = False,
) -> np.ndarray | ObjectAwareEnergyResult:
    """Compute Sobel energy plus protected-object importance energy."""
    if lambda_value < 0:
        raise ValueError("lambda_value must be non-negative.")

    sobel_energy = compute_energy(image)
    detected = detections if detections is not None else detect_objects(image, detector=detector)
    object_mask = create_object_mask(image, detections=detected)
    importance_map = generate_importance_map(image, mask=object_mask, importance_value=1.0)
    final_energy = sobel_energy.astype(np.float32, copy=False) + (
        float(lambda_value) * importance_map
    )
    final_energy = np.nan_to_num(final_energy, nan=0.0, posinf=np.finfo(np.float32).max)
    final_energy = final_energy.astype(np.float32, copy=False)

    if return_components:
        return ObjectAwareEnergyResult(
            energy=final_energy,
            sobel_energy=sobel_energy,
            object_mask=object_mask,
            importance_map=importance_map,
            detections=detected,
        )
    return final_energy
