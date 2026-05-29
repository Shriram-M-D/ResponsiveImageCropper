from __future__ import annotations

import numpy as np
import pytest

from src.algorithms.seam_remover import (
    remove_horizontal_seam,
    remove_vertical_seam,
    seam_carve,
)


def test_remove_vertical_seam_reduces_width_by_one() -> None:
    image = np.zeros((4, 5, 3), dtype=np.float32)
    seam = np.array([2, 2, 2, 2])
    output = remove_vertical_seam(image, seam)
    assert output.shape == (4, 4, 3)


def test_remove_vertical_seam_preserves_height_and_channels() -> None:
    image = np.zeros((6, 7, 3), dtype=np.float32)
    output = remove_vertical_seam(image, np.full(6, 1))
    assert output.shape[0] == 6
    assert output.shape[2] == 3


def test_removed_vertical_seam_pixel_is_absent() -> None:
    image = np.arange(3 * 4 * 1, dtype=np.float32).reshape(3, 4, 1)
    image = np.repeat(image, 3, axis=2)
    seam = np.array([1, 1, 1])
    output = remove_vertical_seam(image, seam)
    assert np.array_equal(output[:, :, 0], image[:, [0, 2, 3], 0])


def test_remove_horizontal_seam_reduces_height_by_one() -> None:
    image = np.zeros((5, 4, 3), dtype=np.float32)
    seam = np.array([2, 2, 2, 2])
    output = remove_horizontal_seam(image, seam)
    assert output.shape == (4, 4, 3)


def test_invalid_vertical_seam_raises_value_error() -> None:
    image = np.zeros((4, 5, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        remove_vertical_seam(image, np.array([0, 4, 0, 4]))


def test_seam_carve_reaches_target_shape() -> None:
    image = np.ones((20, 20, 3), dtype=np.float32)
    output = seam_carve(image, target_width=17, target_height=18)
    assert output.shape == (18, 17, 3)
