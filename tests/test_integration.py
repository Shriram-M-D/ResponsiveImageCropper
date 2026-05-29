from __future__ import annotations

import time

import numpy as np

from src.algorithms.energy import compute_energy
from src.algorithms.seam_finder import find_vertical_seam
from src.algorithms.seam_remover import remove_vertical_seam, seam_carve


def test_full_pipeline_reduce_both_dimensions() -> None:
    rng = np.random.default_rng(5)
    image = rng.random((40, 40, 3), dtype=np.float32)
    output = seam_carve(image, target_width=34, target_height=35)
    assert output.shape == (35, 34, 3)


def test_full_pipeline_reduce_width_only() -> None:
    image = np.ones((30, 40, 3), dtype=np.float32)
    output = seam_carve(image, target_width=32, target_height=30)
    assert output.shape == (30, 32, 3)


def test_solid_color_pipeline_completes() -> None:
    image = np.ones((25, 25, 3), dtype=np.float32) * 0.5
    output = seam_carve(image, target_width=20, target_height=20)
    assert output.shape == (20, 20, 3)


def test_two_sequential_vertical_removals_reduce_width_by_two() -> None:
    image = np.random.default_rng(8).random((15, 15, 3), dtype=np.float32)
    first = remove_vertical_seam(image, find_vertical_seam(compute_energy(image)))
    second = remove_vertical_seam(first, find_vertical_seam(compute_energy(first)))
    assert second.shape == (15, 13, 3)


def test_energy_recomputed_after_seam_removal_has_new_width() -> None:
    image = np.random.default_rng(9).random((12, 12, 3), dtype=np.float32)
    carved = remove_vertical_seam(image, find_vertical_seam(compute_energy(image)))
    assert compute_energy(carved).shape == (12, 11)


def test_small_performance_target() -> None:
    image = np.random.default_rng(10).random((80, 100, 3), dtype=np.float32)
    start = time.perf_counter()
    output = seam_carve(image, target_width=90, target_height=80)
    elapsed = time.perf_counter() - start
    assert output.shape == (80, 90, 3)
    assert elapsed < 10.0
