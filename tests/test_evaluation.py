from __future__ import annotations

import numpy as np

from src.evaluation.comparison import generate_research_comparison
from src.evaluation.metrics import (
    edge_preservation_score,
    evaluate_image_pair,
    mean_squared_error,
    psnr_score,
    seam_damage_score,
    ssim_score,
)
from src.evaluation.ranking import compute_overall_score, rank_methods


def test_identical_metric_scores_are_perfect_or_zero_error() -> None:
    image = np.random.default_rng(1).random((20, 20, 3), dtype=np.float32)
    assert mean_squared_error(image, image) == 0.0
    assert ssim_score(image, image) > 0.99
    assert psnr_score(image, image) >= 60.0
    assert edge_preservation_score(image, image) == 1.0


def test_seam_damage_score_handles_empty_and_nonempty_inputs() -> None:
    assert seam_damage_score(0, 0) == 0.0
    assert seam_damage_score(2, 10) == 0.2


def test_evaluate_image_pair_returns_required_metrics() -> None:
    original = np.random.default_rng(2).random((24, 24, 3), dtype=np.float32)
    candidate = original[:20, :20]
    metrics = evaluate_image_pair(original, candidate, seam_object_pixels=1, total_seam_pixels=10)
    assert set(metrics) == {
        "SSIM",
        "PSNR",
        "MSE",
        "Edge Score",
        "Object Score",
        "Damage Score",
    }


def test_ranking_engine_orders_by_overall_score() -> None:
    rows = [
        {
            "Method": "weak",
            "SSIM": 0.2,
            "PSNR": 10.0,
            "MSE": 0.2,
            "Edge Score": 0.2,
            "Object Score": 0.2,
            "Damage Score": 0.8,
        },
        {
            "Method": "strong",
            "SSIM": 0.9,
            "PSNR": 45.0,
            "MSE": 0.01,
            "Edge Score": 0.8,
            "Object Score": 0.95,
            "Damage Score": 0.0,
        },
    ]
    ranked = rank_methods(rows)
    assert ranked.iloc[0]["Method"] == "strong"
    assert compute_overall_score(rows[1]) > compute_overall_score(rows[0])


def test_generate_research_comparison_excludes_squeeze_resize() -> None:
    image = np.random.default_rng(3).random((16, 18, 3), dtype=np.float32)
    results, table = generate_research_comparison(image, 16, 15, lambda_value=50.0)
    assert [result.method for result in results] == [
        "Center Crop",
        "Standard Seam Carving",
        "Object-Aware Seam Carving",
    ]
    assert len(table) == 3


def test_research_object_score_penalizes_cropped_objects() -> None:
    image = np.zeros((50, 90, 3), dtype=np.float32)
    image[:] = [0.4, 0.6, 0.8]
    image[15:35, 0:18] = [1.0, 0.0, 0.0]
    image[15:35, 72:90] = [0.0, 0.0, 1.0]

    _, table = generate_research_comparison(image, 50, 50, lambda_value=1000.0)
    scores = dict(zip(table["Method"], table["Object Score"]))

    assert scores["Center Crop"] < 0.5
    assert scores["Object-Aware Seam Carving"] > scores["Center Crop"]
