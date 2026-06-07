"""Dynamic Programming seam extraction."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised when numba is installed locally
    from numba import njit
except Exception:  # pragma: no cover - optional acceleration
    njit = None


if njit is not None:  # pragma: no branch

    @njit(cache=True)
    def _find_vertical_seam_jit(energy: np.ndarray) -> np.ndarray:
        height, width = energy.shape
        cost = np.empty((height, width), dtype=np.float64)
        parent = np.zeros((height, width), dtype=np.int8)

        for col in range(width):
            cost[0, col] = energy[0, col]

        for row in range(1, height):
            for col in range(width):
                best_col = col
                best_cost = cost[row - 1, col]
                if col > 0 and cost[row - 1, col - 1] < best_cost:
                    best_col = col - 1
                    best_cost = cost[row - 1, col - 1]
                if col < width - 1 and cost[row - 1, col + 1] < best_cost:
                    best_col = col + 1
                    best_cost = cost[row - 1, col + 1]
                parent[row, col] = best_col - col
                cost[row, col] = energy[row, col] + best_cost

        seam = np.empty(height, dtype=np.int32)
        best_last_col = 0
        best_last_cost = cost[height - 1, 0]
        for col in range(1, width):
            if cost[height - 1, col] < best_last_cost:
                best_last_col = col
                best_last_cost = cost[height - 1, col]
        seam[height - 1] = best_last_col

        for row in range(height - 1, 0, -1):
            seam[row - 1] = seam[row] + parent[row, seam[row]]
        return seam


def _validate_energy(energy: np.ndarray) -> np.ndarray:
    """Validate an energy map and return it as float64."""
    if not isinstance(energy, np.ndarray):
        raise ValueError("Energy map must be a NumPy array.")
    if energy.ndim != 2:
        raise ValueError("Energy map must be 2-dimensional.")
    if min(energy.shape) < 2:
        raise ValueError("Energy map must be at least 2x2.")
    if not np.all(np.isfinite(energy)):
        raise ValueError("Energy map contains NaN or infinite values.")
    return energy.astype(np.float64, copy=False)


def build_cost_matrix(energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build cumulative cost and parent-offset matrices for vertical seams."""
    energy_float = _validate_energy(energy)
    height, width = energy_float.shape
    cost = np.empty((height, width), dtype=np.float64)
    parent = np.zeros((height, width), dtype=np.int8)
    cost[0] = energy_float[0]

    for row in range(1, height):
        previous = cost[row - 1]
        left = np.empty(width, dtype=np.float64)
        middle = previous
        right = np.empty(width, dtype=np.float64)

        left[0] = np.inf
        left[1:] = previous[:-1]
        right[:-1] = previous[1:]
        right[-1] = np.inf

        candidates = np.vstack((left, middle, right))
        best_indices = np.argmin(candidates, axis=0)
        offsets = np.array([-1, 0, 1], dtype=np.int8)
        parent[row] = offsets[best_indices]
        cost[row] = energy_float[row] + candidates[best_indices, np.arange(width)]

    return cost, parent


def _backtrack_vertical(cost: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Backtrack the lowest-cost vertical seam from DP matrices."""
    height, width = cost.shape
    seam = np.empty(height, dtype=np.int32)
    seam[-1] = int(np.argmin(cost[-1]))

    for row in range(height - 1, 0, -1):
        seam[row - 1] = seam[row] + int(parent[row, seam[row]])

    if np.any(seam < 0) or np.any(seam >= width):
        raise ValueError("Backtracked seam is out of bounds.")
    return seam


def find_vertical_seam(energy: np.ndarray) -> np.ndarray:
    """Return the minimum-energy vertical seam as one column index per row."""
    energy_float = _validate_energy(energy)
    if njit is not None:
        return _find_vertical_seam_jit(np.ascontiguousarray(energy_float))
    cost, parent = build_cost_matrix(energy)
    return _backtrack_vertical(cost, parent)


def find_horizontal_seam(energy: np.ndarray) -> np.ndarray:
    """Return the minimum-energy horizontal seam as one row index per column."""
    transposed_seam = find_vertical_seam(np.asarray(energy).T)
    return transposed_seam.astype(np.int32, copy=False)
