from __future__ import annotations

import numpy as np
import pytest

from src.algorithms.energy import compute_energy


def test_solid_image_has_zero_energy() -> None:
    image = np.ones((5, 5, 3), dtype=np.float32)
    energy = compute_energy(image)
    assert energy.shape == (5, 5)
    assert np.allclose(energy, 0.0)


def test_vertical_black_stripe_has_high_edge_energy() -> None:
    image = np.ones((9, 9, 3), dtype=np.float32)
    image[:, 4] = 0.0
    energy = compute_energy(image)
    assert energy[:, 3].mean() > 0.5
    assert energy[:, 5].mean() > 0.5


def test_random_noise_energy_is_non_negative_and_normalized() -> None:
    rng = np.random.default_rng(42)
    image = rng.random((20, 15, 3), dtype=np.float32)
    energy = compute_energy(image)
    assert energy.min() >= 0.0
    assert energy.max() <= 1.0


def test_energy_shape_matches_image_height_width() -> None:
    image = np.zeros((12, 17, 3), dtype=np.float32)
    assert compute_energy(image).shape == (12, 17)


def test_non_rgb_input_raises_value_error() -> None:
    with pytest.raises(ValueError):
        compute_energy(np.zeros((5, 5), dtype=np.float32))
