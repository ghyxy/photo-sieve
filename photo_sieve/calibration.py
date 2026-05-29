from __future__ import annotations

import math
from collections import Counter
from typing import Any

from photo_sieve.utils import float_value, row_key


def effective_labels(label_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for item in label_events:
        key = str(item.get("key") or "")
        if not key:
            continue
        label = str(item.get("label") or "")
        if label == "clear":
            labels.pop(key, None)
        elif label in {"correct", "wrong"}:
            labels[key] = item
    return labels


def build_labeled_rows(
    match_rows: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    score_field: str = "match_score",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in match_rows:
        key = row_key(row)
        label = labels.get(key)
        if not label:
            continue
        outcome = 1 if label.get("label") == "correct" else 0
        score = float_value(row.get(score_field) or row.get("match_score") or row.get("best_similarity"))
        rows.append(
            {
                "key": key,
                "rel_path": row.get("rel_path") or key,
                "label": label.get("label"),
                "outcome": outcome,
                "score": score,
                "match_score": float_value(row.get("match_score")),
                "best_similarity": float_value(row.get("best_similarity")),
                "match_margin": float_value(row.get("match_margin")),
                "bucket": row.get("bucket", ""),
            }
        )
    return rows


def _safe_rate(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def threshold_metrics(labeled_rows: list[dict[str, Any]], thresholds: list[float]) -> list[dict[str, Any]]:
    total_positive = sum(1 for row in labeled_rows if int(row["outcome"]) == 1)
    total_negative = len(labeled_rows) - total_positive
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        tp = fp = tn = fn = 0
        for row in labeled_rows:
            predicted = float(row["score"]) >= threshold
            actual = int(row["outcome"]) == 1
            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1
            else:
                tn += 1
        precision = _safe_rate(tp, tp + fp)
        recall = _safe_rate(tp, total_positive)
        specificity = _safe_rate(tn, total_negative)
        f1 = _safe_rate(2 * precision * recall, precision + recall)
        rows.append(
            {
                "threshold": round(float(threshold), 6),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "specificity": round(specificity, 6),
                "f1": round(f1, 6),
                "predicted_positive": tp + fp,
            }
        )
    return rows


def bin_metrics(labeled_rows: list[dict[str, Any]], bin_width: float = 0.02) -> list[dict[str, Any]]:
    if not labeled_rows:
        return []
    width = max(1e-6, float(bin_width))
    buckets: dict[int, list[dict[str, Any]]] = {}
    for row in labeled_rows:
        idx = math.floor(float(row["score"]) / width)
        buckets.setdefault(idx, []).append(row)
    result: list[dict[str, Any]] = []
    for idx in sorted(buckets):
        rows = buckets[idx]
        correct = sum(1 for row in rows if int(row["outcome"]) == 1)
        result.append(
            {
                "score_min": round(idx * width, 6),
                "score_max": round((idx + 1) * width, 6),
                "count": len(rows),
                "correct": correct,
                "wrong": len(rows) - correct,
                "accuracy": round(_safe_rate(correct, len(rows)), 6),
            }
        )
    return result


def recommend_threshold(
    threshold_rows: list[dict[str, Any]],
    target_precision: float = 0.98,
) -> dict[str, Any]:
    if not threshold_rows:
        return {}
    target = float(target_precision)
    candidates = [
        row
        for row in threshold_rows
        if float(row["precision"]) >= target and int(row["predicted_positive"]) > 0
    ]
    if candidates:
        high = max(candidates, key=lambda row: (float(row["recall"]), -float(row["threshold"])))
    else:
        high = max(threshold_rows, key=lambda row: (float(row["precision"]), float(row["recall"])))
    balanced = max(threshold_rows, key=lambda row: (float(row["f1"]), float(row["precision"])))
    return {
        "target_precision": target,
        "high_precision_threshold": high,
        "balanced_threshold": balanced,
    }


def target_search_config(
    summary: dict[str, Any],
    min_review_gap: float = 0.04,
) -> dict[str, Any]:
    recommendation = summary.get("recommendation") or {}
    high_row = recommendation.get("high_precision_threshold") or {}
    review_row = recommendation.get("balanced_threshold") or {}
    high_value = high_row.get("threshold")
    review_value = review_row.get("threshold")
    if high_value is None or review_value is None:
        return {}

    high_threshold = round(float(high_value), 6)
    review_threshold = round(float(review_value), 6)
    max_review = max(0.0, high_threshold - max(0.0, float(min_review_gap)))
    review_threshold = round(min(review_threshold, max_review), 6)

    args = {
        "target_high_threshold": high_threshold,
        "target_review_threshold": review_threshold,
    }
    return {
        "version": 1,
        "source": "calibration_report",
        "labeled_count": summary.get("labeled_count", 0),
        "target_precision": recommendation.get("target_precision"),
        "min_review_gap": round(float(min_review_gap), 6),
        "target_args": args,
        "command_args": {
            "--target-high-threshold": high_threshold,
            "--target-review-threshold": review_threshold,
        },
        "metrics": {
            "high_precision_threshold": high_row,
            "balanced_threshold": review_row,
        },
    }


def calibration_summary(
    labeled_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    target_precision: float,
) -> dict[str, Any]:
    counts = Counter(str(row.get("label") or "") for row in labeled_rows)
    buckets = Counter(str(row.get("bucket") or "") for row in labeled_rows)
    scores = [float(row["score"]) for row in labeled_rows]
    return {
        "labeled_count": len(labeled_rows),
        "label_counts": dict(counts),
        "bucket_counts": dict(buckets),
        "score": {
            "min": min(scores) if scores else None,
            "median": sorted(scores)[len(scores) // 2] if scores else None,
            "max": max(scores) if scores else None,
        },
        "recommendation": recommend_threshold(threshold_rows, target_precision),
    }
