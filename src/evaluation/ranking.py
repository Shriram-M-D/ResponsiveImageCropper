"""Ranking utilities for research evaluation results."""

from __future__ import annotations

import math

import pandas as pd


WEIGHTS = {
    "Object Score": 0.35,
    "SSIM": 0.25,
    "Edge Score": 0.15,
    "PSNR": 0.15,
    "Damage Score": 0.10,
}


def _normalize_psnr(psnr: float) -> float:
    if not math.isfinite(psnr):
        return 1.0
    return max(0.0, min(1.0, psnr / 60.0))


def compute_overall_score(metrics: dict[str, float]) -> float:
    """Compute weighted score where higher is better."""
    damage_quality = 1.0 - max(0.0, min(1.0, metrics.get("Damage Score", 0.0)))
    score = (
        WEIGHTS["Object Score"] * max(0.0, min(1.0, metrics.get("Object Score", 0.0)))
        + WEIGHTS["SSIM"] * max(0.0, min(1.0, metrics.get("SSIM", 0.0)))
        + WEIGHTS["Edge Score"] * max(0.0, min(1.0, metrics.get("Edge Score", 0.0)))
        + WEIGHTS["PSNR"] * _normalize_psnr(metrics.get("PSNR", 0.0))
        + WEIGHTS["Damage Score"] * damage_quality
    )
    return float(score)


def rank_methods(rows: list[dict[str, float | str]]) -> pd.DataFrame:
    """Return a ranking table sorted by weighted overall score."""
    ranked_rows = []
    for row in rows:
        metrics = {key: float(value) for key, value in row.items() if key != "Method"}
        ranked = dict(row)
        ranked["Overall Score"] = compute_overall_score(metrics)
        ranked_rows.append(ranked)
    table = pd.DataFrame(ranked_rows)
    if table.empty:
        return table
    return table.sort_values("Overall Score", ascending=False).reset_index(drop=True)
