from __future__ import annotations

import numpy as np

from src.algorithms.seam_finder import find_horizontal_seam, find_vertical_seam


def test_vertical_seam_on_uniform_energy_is_valid() -> None:
    energy = np.ones((8, 6), dtype=np.float32)
    seam = find_vertical_seam(energy)
    assert seam.shape == (8,)
    assert np.all((seam >= 0) & (seam < 6))


def test_vertical_seam_follows_zero_column() -> None:
    energy = np.ones((7, 5), dtype=np.float32)
    energy[:, 2] = 0.0
    seam = find_vertical_seam(energy)
    assert np.array_equal(seam, np.full(7, 2))


def test_vertical_seam_length_equals_height() -> None:
    energy = np.ones((11, 4), dtype=np.float32)
    assert len(find_vertical_seam(energy)) == 11


def test_adjacent_vertical_seam_entries_are_connected() -> None:
    energy = np.random.default_rng(3).random((20, 20), dtype=np.float32)
    seam = find_vertical_seam(energy)
    assert np.max(np.abs(np.diff(seam))) <= 1


def test_horizontal_seam_length_equals_width() -> None:
    energy = np.ones((6, 9), dtype=np.float32)
    seam = find_horizontal_seam(energy)
    assert seam.shape == (9,)
    assert np.all((seam >= 0) & (seam < 6))
