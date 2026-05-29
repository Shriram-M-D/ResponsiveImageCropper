from __future__ import annotations

import numpy as np
from PIL import Image

from src.utils.visualizer import matrix_to_heatmap


def test_matrix_to_heatmap_returns_rgb_image() -> None:
    matrix = np.arange(16, dtype=np.float32).reshape(4, 4)
    result = matrix_to_heatmap(matrix)
    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"
