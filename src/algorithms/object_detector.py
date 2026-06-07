"""Local object detection and object-importance mask utilities."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class DetectedObject:
    """Object detection result in image pixel coordinates."""

    bbox: tuple[int, int, int, int]
    confidence: float
    label: str = "object"
    detector: str = "opencv"


LOCAL_YOLO_CANDIDATES = (
    Path("yolov8n.pt"),
    Path("models/yolov8n.pt"),
    Path("assets/yolov8n.pt"),
    Path("assets/models/yolov8n.pt"),
)


def _to_uint8_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise ValueError("Image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Image must have shape (height, width, 3).")
    if image.dtype == np.uint8:
        return image.copy()
    image_float = image.astype(np.float32, copy=False)
    if image_float.max(initial=0.0) <= 1.0:
        image_float = image_float * 255.0
    return np.clip(image_float, 0, 255).astype(np.uint8)


def _clip_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width, int(round(x2))))
    y2 = max(0, min(height, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _find_local_yolo_weights(model_path: str | Path | None) -> Path | None:
    if model_path is not None:
        candidate = Path(model_path)
        return candidate if candidate.exists() else None
    for candidate in LOCAL_YOLO_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


@lru_cache(maxsize=2)
def _load_yolo_model(weights_path: str) -> Any:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    return YOLO(weights_path)


def _select_yolo_device() -> str | None:
    """Use CUDA for YOLO when the local PyTorch install exposes it."""
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except Exception:
        return None


def _detect_with_yolo(
    image_rgb: np.ndarray,
    confidence_threshold: float,
    model_path: str | Path | None,
) -> list[DetectedObject]:
    weights = _find_local_yolo_weights(model_path)
    if weights is None:
        return []

    try:
        model = _load_yolo_model(str(weights))
        device = _select_yolo_device()
        predict_kwargs = {
            "verbose": False,
            "conf": confidence_threshold,
        }
        if device is not None:
            predict_kwargs["device"] = device
        results = model.predict(image_rgb, **predict_kwargs)
    except Exception:
        return []

    detections: list[DetectedObject] = []
    height, width = image_rgb.shape[:2]
    names = getattr(model, "names", {}) or {}
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            confidence = float(box.conf[0])
            if confidence < confidence_threshold:
                continue
            xyxy = box.xyxy[0].detach().cpu().numpy().tolist()
            clipped = _clip_bbox(tuple(int(v) for v in xyxy), width, height)
            if clipped is None:
                continue
            class_id = int(box.cls[0]) if box.cls is not None else -1
            label = str(names.get(class_id, "object"))
            detections.append(
                DetectedObject(clipped, confidence, label=label, detector="yolov8n")
            )
    return detections


def _detect_with_opencv_saliency(
    image_rgb: np.ndarray,
    confidence_threshold: float,
) -> list[DetectedObject]:
    """Detect visually salient connected regions using only OpenCV primitives."""
    height, width = image_rgb.shape[:2]
    if height < 8 or width < 8:
        return []

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    border = max(4, min(height, width) // 80)
    edges[:border, :] = 0
    edges[-border:, :] = 0
    edges[:, :border] = 0
    edges[:, -border:] = 0

    kernel_size = max(3, min(height, width) // 100)
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    edge_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    edge_mask = cv2.dilate(edge_mask, kernel, iterations=1)
    mask = edge_mask

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(16.0, height * width * 0.003)
    max_area = height * width * 0.85
    detections: list[DetectedObject] = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if w < 4 or h < 4:
            continue
        aspect_ratio = max(w / max(h, 1), h / max(w, 1))
        if aspect_ratio > 8.0:
            continue
        confidence = min(1.0, area / max(min_area * 12.0, 1.0))
        if confidence < confidence_threshold:
            continue
        clipped = _clip_bbox((x, y, x + w, y + h), width, height)
        if clipped is None:
            continue
        detections.append(
            DetectedObject(clipped, confidence, label="salient region", detector="opencv")
        )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections[:20]


def detect_objects(
    image: np.ndarray,
    confidence_threshold: float = 0.25,
    detector: str = "auto",
    model_path: str | Path | None = None,
) -> list[DetectedObject]:
    """Detect objects using free local inference only.

    ``auto`` prefers a locally available YOLOv8n weights file and falls back to
    an OpenCV saliency detector. No API calls, cloud services, or model
    downloads are performed by this function.
    """
    image_rgb = _to_uint8_rgb(image)
    detector_name = detector.lower().strip()
    if detector_name not in {"auto", "yolo", "yolov8n", "opencv"}:
        raise ValueError("detector must be 'auto', 'yolo', 'yolov8n', or 'opencv'.")

    if detector_name in {"auto", "yolo", "yolov8n"}:
        detections = _detect_with_yolo(image_rgb, confidence_threshold, model_path)
        if detections or detector_name in {"yolo", "yolov8n"}:
            return detections

    return _detect_with_opencv_saliency(image_rgb, confidence_threshold)


def create_object_mask(
    image: np.ndarray,
    detections: list[DetectedObject] | None = None,
    dilation: int = 4,
    confidence_threshold: float = 0.25,
) -> np.ndarray:
    """Create a binary mask where detected object pixels are True."""
    image_rgb = _to_uint8_rgb(image)
    height, width = image_rgb.shape[:2]
    if detections is None:
        detections = detect_objects(image_rgb, confidence_threshold=confidence_threshold)

    mask = np.zeros((height, width), dtype=bool)
    for detection in detections:
        clipped = _clip_bbox(detection.bbox, width, height)
        if clipped is None:
            continue
        x1, y1, x2, y2 = clipped
        mask[y1:y2, x1:x2] = True

    if dilation > 0 and mask.any():
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * dilation + 1, 2 * dilation + 1),
        )
        mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    return mask


def generate_importance_map(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    detections: list[DetectedObject] | None = None,
    importance_value: float = 1.0,
) -> np.ndarray:
    """Convert an object mask into a float32 importance map."""
    image_rgb = _to_uint8_rgb(image)
    height, width = image_rgb.shape[:2]
    if mask is None:
        mask = create_object_mask(image_rgb, detections=detections)
    if mask.shape != (height, width):
        raise ValueError("Object mask shape must match image height and width.")
    importance = np.zeros((height, width), dtype=np.float32)
    importance[mask.astype(bool)] = float(importance_value)
    return importance


def visualize_detected_objects(
    image: np.ndarray,
    detections: list[DetectedObject] | None = None,
) -> Image.Image:
    """Draw detected object bounding boxes on an RGB image."""
    image_rgb = _to_uint8_rgb(image)
    if detections is None:
        detections = detect_objects(image_rgb)

    output = Image.fromarray(image_rgb, mode="RGB")
    draw = ImageDraw.Draw(output)
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        draw.rectangle((x1, y1, x2, y2), outline=(255, 64, 64), width=3)
        label = f"{detection.label} {detection.confidence:.2f}"
        draw.rectangle((x1, max(0, y1 - 14), x1 + max(42, len(label) * 6), y1), fill=(255, 64, 64))
        draw.text((x1 + 2, max(0, y1 - 13)), label, fill=(255, 255, 255))
    return output
