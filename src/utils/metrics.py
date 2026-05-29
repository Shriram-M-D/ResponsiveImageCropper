"""Small metrics helpers for UI and tests."""

from __future__ import annotations


def image_dimensions(shape: tuple[int, ...]) -> tuple[int, int]:
    """Return image dimensions as (width, height) from an array shape."""
    if len(shape) < 2:
        raise ValueError("Image shape must include height and width.")
    return int(shape[1]), int(shape[0])


def seam_counts(
    source_width: int,
    source_height: int,
    target_width: int,
    target_height: int,
) -> tuple[int, int]:
    """Return vertical and horizontal seam counts for a target size."""
    if target_width > source_width or target_height > source_height:
        raise ValueError("Target dimensions must not exceed source dimensions.")
    return source_width - target_width, source_height - target_height


def format_seconds(seconds: float) -> str:
    """Format a duration for display."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    return f"{seconds:.2f} s"
