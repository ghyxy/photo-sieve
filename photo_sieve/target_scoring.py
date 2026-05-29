from __future__ import annotations

from typing import Any

import numpy as np


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def cosine_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "min": float(np.min(arr)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90)),
        "max": float(np.max(arr)),
    }


def weighted_topk_similarity(values: np.ndarray, top_k: int) -> float:
    sims = np.asarray(values, dtype=np.float32).reshape(-1)
    if sims.size == 0:
        return 0.0
    k = max(1, min(int(top_k), int(sims.size)))
    top = np.partition(sims, sims.size - k)[-k:]
    top = np.sort(top)[::-1]
    weights = np.arange(k, 0, -1, dtype=np.float32)
    return float(np.sum(top * weights) / np.sum(weights))


def target_face_min_prob(args: Any) -> float:
    if args.target_face_min_prob is not None:
        return float(args.target_face_min_prob)
    if args.target_engine == "insightface":
        return 0.50
    return float(args.face_min_prob)


def target_face_quality_weight(
    geom: dict[str, float],
    face_prob: float,
    args: Any,
) -> float:
    min_side = min(float(geom.get("face_width") or 0.0), float(geom.get("face_height") or 0.0))
    side_score = clamp01(min_side / max(1.0, float(args.target_min_face_side_high)))
    area_score = clamp01(
        float(geom.get("face_area_ratio") or 0.0)
        / max(1e-9, float(args.target_min_face_area_ratio_high))
    )
    prob_floor = target_face_min_prob(args)
    prob_score = clamp01((float(face_prob or 0.0) - prob_floor) / max(1e-6, 1.0 - prob_floor))
    return float((0.45 * side_score) + (0.35 * area_score) + (0.20 * prob_score))


def target_positive_match_score(
    best_similarity: float,
    topk_similarity: float,
    quality_weight: float,
    args: Any,
) -> float:
    if args.target_score_mode == "max":
        return float(best_similarity)
    blend = clamp01(float(args.target_topk_blend))
    base_score = ((1.0 - blend) * float(best_similarity)) + (blend * float(topk_similarity))
    quality_penalty = max(0.0, float(args.target_quality_penalty)) * (1.0 - clamp01(quality_weight))
    return float(base_score - quality_penalty)


def best_face_geometry(face_boxes: list[Any], best_face_index: int, width: int, height: int) -> dict[str, float]:
    if best_face_index < 0 or best_face_index >= len(face_boxes) or width <= 0 or height <= 0:
        return {"face_width": 0.0, "face_height": 0.0, "face_area_ratio": 0.0}
    box = face_boxes[best_face_index]
    face_width = float(max(0.0, float(box[2]) - float(box[0])))
    face_height = float(max(0.0, float(box[3]) - float(box[1])))
    return {
        "face_width": face_width,
        "face_height": face_height,
        "face_area_ratio": float((face_width * face_height) / max(1, width * height)),
    }


def is_screenish(rec: dict[str, Any]) -> bool:
    width = int(rec.get("width") or 0)
    height = int(rec.get("height") or 0)
    if width <= 0 or height <= 0:
        return False
    ratio = max(width, height) / max(1, min(width, height))
    return ratio >= 1.55 and max(width, height) >= 900


def target_text_heavy(rec: dict[str, Any], args: Any) -> bool:
    score = float(rec.get("screen_score") or 0.0)
    suffix = str(rec.get("original_suffix") or rec.get("suffix") or "").lower()
    if score >= args.target_max_screen_score_high:
        return True
    if score < args.target_screen_review_threshold:
        return False
    return is_screenish(rec) or suffix in {".png", ".hevc"}


def target_reject_reasons(
    rec: dict[str, Any],
    face_count: int,
    geom: dict[str, float],
    best_negative_similarity: float,
    match_margin: float,
    args: Any,
) -> list[str]:
    reasons: list[str] = []
    if target_text_heavy(rec, args):
        reasons.append("text_or_screenshot_like")
    if min(geom["face_width"], geom["face_height"]) < args.target_min_face_side_high:
        reasons.append("face_too_small")
    if geom["face_area_ratio"] < args.target_min_face_area_ratio_high:
        reasons.append("face_area_too_small")
    if face_count > args.target_max_faces_high:
        reasons.append("too_many_faces")
    if best_negative_similarity > 0 and match_margin < args.target_negative_margin:
        reasons.append("too_close_to_negative")
    return reasons


def target_low_priority_filter_reasons(
    rec: dict[str, Any],
    face_count: int,
    geom: dict[str, float],
    match_score: float,
    best_similarity: float,
    positive_topk_similarity: float,
    best_negative_similarity: float,
    match_margin: float,
    face_quality_weight: float,
    args: Any,
) -> list[str]:
    reasons: list[str] = []
    min_side = min(float(geom.get("face_width") or 0.0), float(geom.get("face_height") or 0.0))

    if match_score < args.target_low_priority_min_score:
        reasons.append("low_priority_score_too_low")
    if face_quality_weight < args.target_low_priority_min_quality:
        reasons.append("low_priority_face_quality_too_low")
    if min_side < max(48.0, args.target_min_face_side_high * 0.60):
        reasons.append("low_priority_face_too_small")
    if float(geom.get("face_area_ratio") or 0.0) < args.target_min_face_area_ratio_high * 0.45:
        reasons.append("low_priority_face_area_too_small")
    if face_count > args.target_low_priority_max_faces:
        reasons.append("low_priority_too_many_faces")
    if target_text_heavy(rec, args) and face_quality_weight < args.target_low_priority_text_min_quality:
        reasons.append("low_priority_text_or_screenshot_weak_face")
    if best_negative_similarity - match_score > args.target_low_priority_max_negative_gap:
        reasons.append("low_priority_negative_much_closer")
    if best_negative_similarity >= 0.62 and match_margin < -0.02:
        reasons.append("low_priority_strong_negative_match")
    if best_similarity < args.target_low_priority_min_score and positive_topk_similarity < args.target_review_threshold:
        reasons.append("low_priority_weak_positive_consensus")

    return reasons
