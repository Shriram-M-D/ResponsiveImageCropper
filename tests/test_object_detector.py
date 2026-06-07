from __future__ import annotations

import numpy as np
from PIL import Image

from src.algorithms.object_detector import (
    DetectedObject,
    create_object_mask,
    detect_objects,
    generate_importance_map,
    visualize_detected_objects,
)


def test_create_object_mask_uses_detection_boxes() -> None:
    image = np.zeros((20, 30, 3), dtype=np.float32)
    detections = [DetectedObject((5, 4, 15, 12), 0.9, "box")]
    mask = create_object_mask(image, detections=detections, dilation=0)
    assert mask.shape == (20, 30)
    assert mask[4:12, 5:15].all()
    assert not mask[:2, :2].any()


def test_generate_importance_map_marks_masked_pixels() -> None:
    image = np.zeros((10, 10, 3), dtype=np.float32)
    mask = np.zeros((10, 10), dtype=bool)
    mask[2:5, 3:7] = True
    importance = generate_importance_map(image, mask=mask, importance_value=3.5)
    assert importance.dtype == np.float32
    assert np.allclose(importance[mask], 3.5)
    assert np.allclose(importance[~mask], 0.0)


def test_visualize_detected_objects_returns_pil_image() -> None:
    image = np.zeros((20, 20, 3), dtype=np.float32)
    detections = [DetectedObject((2, 2, 12, 12), 0.8)]
    visual = visualize_detected_objects(image, detections)
    assert isinstance(visual, Image.Image)
    assert visual.mode == "RGB"


def test_detect_objects_opencv_fallback_returns_list() -> None:
    image = np.zeros((40, 40, 3), dtype=np.float32)
    image[10:30, 12:28, 0] = 1.0
    detections = detect_objects(image, detector="opencv", confidence_threshold=0.0)
    assert isinstance(detections, list)
