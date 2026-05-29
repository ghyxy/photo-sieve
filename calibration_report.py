#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from photo_sieve.calibration import (
    bin_metrics,
    build_labeled_rows,
    calibration_summary,
    effective_labels,
    target_search_config,
    threshold_metrics,
)
from photo_sieve.utils import read_csv, read_jsonl, write_csv


def threshold_range(start: float, stop: float, step: float) -> list[float]:
    values: list[float] = []
    value = start
    while value <= stop + 1e-9:
        values.append(round(value, 6))
        value += step
    return values


def run_report(args: argparse.Namespace) -> dict[str, object]:
    output_dir = args.output_dir or (args.target_output / "calibration_report")
    output_dir.mkdir(parents=True, exist_ok=True)

    match_rows = read_csv(args.target_output / "target_matches.csv")
    labels = effective_labels(read_jsonl(args.learning_root / "review_labels.jsonl"))
    labeled = build_labeled_rows(match_rows, labels, args.score_field)
    thresholds = threshold_range(args.threshold_start, args.threshold_stop, args.threshold_step)
    threshold_rows = threshold_metrics(labeled, thresholds)
    bin_rows = bin_metrics(labeled, args.bin_width)
    summary = calibration_summary(labeled, threshold_rows, args.target_precision)
    config = target_search_config(summary, getattr(args, "min_review_gap", 0.04))
    if config:
        config.update(
            {
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "score_field": args.score_field,
                "target_output": str(args.target_output),
                "learning_root": str(args.learning_root),
            }
        )
    summary.update(
        {
            "target_output": str(args.target_output),
            "learning_root": str(args.learning_root),
            "score_field": args.score_field,
            "output_dir": str(output_dir),
            "target_search_config": config,
        }
    )

    write_csv(
        output_dir / "calibration_labeled.csv",
        labeled,
        ["key", "rel_path", "label", "outcome", "score", "match_score", "best_similarity", "match_margin", "bucket"],
    )
    write_csv(
        output_dir / "calibration_bins.csv",
        bin_rows,
        ["score_min", "score_max", "count", "correct", "wrong", "accuracy"],
    )
    write_csv(
        output_dir / "calibration_thresholds.csv",
        threshold_rows,
        ["threshold", "tp", "fp", "tn", "fn", "precision", "recall", "specificity", "f1", "predicted_positive"],
    )
    if config:
        (output_dir / "target_search_config.recommended.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if getattr(args, "apply_config", False):
            config_output = (
                args.config_output
                if getattr(args, "config_output", None)
                else args.learning_root / "target_search_config.json"
            )
            config_output.parent.mkdir(parents=True, exist_ok=True)
            config_output.write_text(
                json.dumps(config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            summary["applied_config_path"] = str(config_output)
    (output_dir / "calibration_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate target-search scores from reviewed labels.")
    parser.add_argument("--target-output", type=Path, required=True)
    parser.add_argument("--learning-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--score-field", default="match_score")
    parser.add_argument("--target-precision", type=float, default=0.98)
    parser.add_argument("--threshold-start", type=float, default=0.40)
    parser.add_argument("--threshold-stop", type=float, default=0.75)
    parser.add_argument("--threshold-step", type=float, default=0.01)
    parser.add_argument("--bin-width", type=float, default=0.02)
    parser.add_argument("--min-review-gap", type=float, default=0.04)
    parser.add_argument("--apply-config", action="store_true")
    parser.add_argument("--config-output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    summary = run_report(parse_args())
    recommendation = summary.get("recommendation") or {}
    high = recommendation.get("high_precision_threshold") or {}
    balanced = recommendation.get("balanced_threshold") or {}
    print(f"Labeled rows: {summary.get('labeled_count')}")
    if high:
        print(
            "High precision threshold: "
            f"{high.get('threshold')} precision={high.get('precision')} recall={high.get('recall')}"
        )
    if balanced:
        print(
            "Balanced threshold: "
            f"{balanced.get('threshold')} precision={balanced.get('precision')} recall={balanced.get('recall')} "
            f"f1={balanced.get('f1')}"
        )
    config = summary.get("target_search_config") or {}
    target_args = config.get("target_args") or {}
    if target_args:
        print(
            "Recommended target args: "
            f"high={target_args.get('target_high_threshold')} "
            f"review={target_args.get('target_review_threshold')}"
        )
    if summary.get("applied_config_path"):
        print(f"Applied config: {summary.get('applied_config_path')}")
    print(f"Report: {summary.get('output_dir')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
