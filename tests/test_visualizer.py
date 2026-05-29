from __future__ import annotations

import numpy as np
from PIL import Image

from src.utils.visualizer import draw_seams_on_image, energy_to_heatmap


def test_draw_seams_on_image_returns_pil_image() -> None:
    image = np.zeros((5, 5, 3), dtype=np.float32)
    result = draw_seams_on_image(image, [np.full(5, 2)])
    assert isinstance(result, Image.Image)


def test_draw_seams_marks_red_pixels() -> None:
    image = np.zeros((4, 4, 3), dtype=np.float32)
    seam = np.array([0, 1, 2, 3])
    result = np.asarray(draw_seams_on_image(image, [seam]))
    assert np.array_equal(result[np.arange(4), seam], np.tile([255, 0, 0], (4, 1)))


def test_energy_to_heatmap_returns_rgb_pil_image() -> None:
    energy = np.linspace(0, 1, 25, dtype=np.float32).reshape(5, 5)
    result = energy_to_heatmap(energy)
    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"
