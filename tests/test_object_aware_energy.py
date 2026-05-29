from __future__ import annotations

import numpy as np

from src.algorithms.object_aware_energy import compute_object_aware_energy
from src.algorithms.object_detector import DetectedObject
from src.evaluation.comparison import object_aware_seam_carve


def test_object_aware_energy_boosts_detected_region() -> None:
    image = np.zeros((12, 12, 3), dtype=np.float32)
    detections = [DetectedObject((4, 3, 8, 9), 1.0)]
    result = compute_object_aware_energy(
        image,
        lambda_value=50.0,
        detections=detections,
        return_components=True,
    )
    assert result.energy.shape == (12, 12)
    assert result.object_mask[3:9, 4:8].all()
    assert result.energy[result.object_mask].mean() > result.energy[~result.object_mask].mean()


def test_object_aware_seam_carve_reaches_target_shape() -> None:
    image = np.ones((18, 20, 3), dtype=np.float32) * 0.5
    image[:, 8:12] = 0.9
    output = object_aware_seam_carve(image, target_width=17, target_height=16, lambda_value=100.0)
    assert output.shape == (16, 17, 3)
