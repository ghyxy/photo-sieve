from __future__ import annotations

from argparse import Namespace

import calibration_report
from photo_sieve.calibration import (
    bin_metrics,
    build_labeled_rows,
    effective_labels,
    recommend_threshold,
    target_search_config,
    threshold_metrics,
)


def test_effective_labels_respects_clear_events():
    labels = effective_labels(
        [
            {"key": "a", "label": "correct"},
            {"key": "b", "label": "wrong"},
            {"key": "a", "label": "clear"},
        ]
    )

    assert set(labels) == {"b"}
    assert labels["b"]["label"] == "wrong"


def test_threshold_metrics_and_recommendation():
    rows = [
        {"score": 0.70, "outcome": 1},
        {"score": 0.62, "outcome": 1},
        {"score": 0.55, "outcome": 0},
        {"score": 0.45, "outcome": 0},
    ]

    metrics = threshold_metrics(rows, [0.50, 0.60])
    recommendation = recommend_threshold(metrics, target_precision=1.0)

    assert metrics[0]["precision"] == 0.666667
    assert metrics[1]["precision"] == 1.0
    assert recommendation["high_precision_threshold"]["threshold"] == 0.6


def test_target_search_config_keeps_review_below_high():
    summary = {
        "labeled_count": 10,
        "recommendation": {
            "target_precision": 0.98,
            "high_precision_threshold": {"threshold": 0.70},
            "balanced_threshold": {"threshold": 0.69},
        },
    }

    config = target_search_config(summary, min_review_gap=0.04)

    assert config["target_args"]["target_high_threshold"] == 0.70
    assert config["target_args"]["target_review_threshold"] == 0.66


def test_build_labeled_rows_and_bins():
    labels = {"one.jpg": {"label": "correct"}, "two.jpg": {"label": "wrong"}}
    matches = [
        {"rel_path": "one.jpg", "match_score": "0.61", "best_similarity": "0.70", "bucket": "review"},
        {"rel_path": "two.jpg", "match_score": "0.49", "best_similarity": "0.55", "bucket": "review"},
    ]

    rows = build_labeled_rows(matches, labels)
    bins = bin_metrics(rows, bin_width=0.2)

    assert [row["outcome"] for row in rows] == [1, 0]
    assert sum(row["count"] for row in bins) == 2


def test_calibration_report_writes_outputs(tmp_path):
    target_output = tmp_path / "target"
    learning_root = tmp_path / "learning"
    output_dir = tmp_path / "calibration"
    target_output.mkdir()
    learning_root.mkdir()
    (target_output / "target_matches.csv").write_text(
        "rel_path,match_score,best_similarity,match_margin,bucket\n"
        "one.jpg,0.61,0.70,0.10,review\n"
        "two.jpg,0.49,0.55,-0.02,review\n",
        encoding="utf-8",
    )
    (learning_root / "review_labels.jsonl").write_text(
        '{"key":"one.jpg","label":"correct"}\n{"key":"two.jpg","label":"wrong"}\n',
        encoding="utf-8",
    )

    summary = calibration_report.run_report(
        Namespace(
            target_output=target_output,
            learning_root=learning_root,
            output_dir=output_dir,
            score_field="match_score",
            target_precision=1.0,
            threshold_start=0.4,
            threshold_stop=0.7,
            threshold_step=0.1,
            bin_width=0.1,
            min_review_gap=0.04,
            apply_config=True,
            config_output=learning_root / "target_search_config.json",
        )
    )

    assert summary["labeled_count"] == 2
    assert summary["applied_config_path"] == str(learning_root / "target_search_config.json")
    assert (output_dir / "calibration_summary.json").exists()
    assert (output_dir / "calibration_thresholds.csv").exists()
    assert (learning_root / "target_search_config.json").exists()
