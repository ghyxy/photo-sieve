from __future__ import annotations

import json
from argparse import Namespace

import numpy as np
import pytest
from PIL import Image

from photo_sieve.target_scoring import (
    target_face_quality_weight,
    target_low_priority_filter_reasons,
    target_positive_match_score,
    weighted_topk_similarity,
)
from photo_sieve.utils import load_jsonl_cache, open_pil
from photo_workflow import apply_target_config, phash64


def target_args(**overrides: object) -> Namespace:
    values = {
        "target_engine": "insightface",
        "target_face_min_prob": None,
        "face_min_prob": 0.90,
        "target_min_face_side_high": 90.0,
        "target_min_face_area_ratio_high": 0.006,
        "target_score_mode": "topk_quality",
        "target_topk_blend": 0.35,
        "target_quality_penalty": 0.03,
        "target_review_threshold": 0.48,
        "target_low_priority_min_score": 0.52,
        "target_low_priority_min_quality": 0.40,
        "target_low_priority_max_negative_gap": 0.04,
        "target_low_priority_text_min_quality": 0.70,
        "target_low_priority_max_faces": 8,
        "target_max_screen_score_high": 0.22,
        "target_screen_review_threshold": 0.16,
    }
    values.update(overrides)
    return Namespace(**values)


def test_open_pil_loads_rgb_and_releases_file(tmp_path):
    path = tmp_path / "sample.png"
    Image.new("RGB", (16, 12), (10, 20, 30)).save(path)

    img = open_pil(path)

    assert img.mode == "RGB"
    assert img.size == (16, 12)
    path.unlink()
    assert img.getpixel((0, 0)) == (10, 20, 30)


def test_load_jsonl_cache_skips_malformed_lines(tmp_path, capsys):
    path = tmp_path / "cache.jsonl"
    path.write_text(
        json.dumps({"cache_key": "ok", "value": 1}) + "\n{bad json}\n",
        encoding="utf-8",
    )

    cache = load_jsonl_cache(path, rebuild=False)

    assert cache == {"ok": {"cache_key": "ok", "value": 1}}
    assert "skipped malformed cache line" in capsys.readouterr().err


def test_phash64_returns_stable_hex_and_integer():
    img = Image.new("RGB", (32, 32), (128, 128, 128))

    hex_value, int_value = phash64(img)

    assert len(hex_value) == 16
    assert int(hex_value, 16) == int_value


def test_apply_target_config_reads_calibrated_thresholds(tmp_path):
    config_path = tmp_path / "target_search_config.json"
    config_path.write_text(
        json.dumps(
            {
                "target_args": {
                    "target_high_threshold": 0.71,
                    "target_review_threshold": 0.63,
                    "ignored": "value",
                }
            }
        ),
        encoding="utf-8",
    )
    args = Namespace(target_config=config_path, target_high_threshold=0.56, target_review_threshold=0.48)

    apply_target_config(args)

    assert args.target_high_threshold == 0.71
    assert args.target_review_threshold == 0.63
    assert args.applied_target_config == str(config_path)


def test_weighted_topk_similarity_prefers_nearest_references():
    sims = np.asarray([0.10, 0.80, 0.70, 0.20], dtype=np.float32)

    score = weighted_topk_similarity(sims, top_k=2)

    assert score == pytest.approx(((0.80 * 2) + 0.70) / 3)


def test_target_quality_weight_penalizes_small_low_confidence_faces():
    args = target_args()
    good = {"face_width": 120.0, "face_height": 110.0, "face_area_ratio": 0.012}
    weak = {"face_width": 35.0, "face_height": 30.0, "face_area_ratio": 0.001}

    assert target_face_quality_weight(good, 0.95, args) > 0.95
    assert target_face_quality_weight(weak, 0.52, args) < 0.35


def test_target_match_score_keeps_max_mode_backward_compatible():
    args = target_args(target_score_mode="max")

    assert target_positive_match_score(0.62, 0.50, 0.10, args) == 0.62


def test_target_match_score_blends_topk_and_quality():
    args = target_args(target_topk_blend=0.5, target_quality_penalty=0.04)

    score = target_positive_match_score(0.70, 0.60, 0.50, args)

    assert score == pytest.approx(0.63)


def test_low_priority_filter_rejects_weak_screenshot_candidate():
    args = target_args()
    rec = {"screen_score": 0.30, "suffix": ".png", "width": 1080, "height": 1920}
    geom = {"face_width": 42.0, "face_height": 40.0, "face_area_ratio": 0.001}

    reasons = target_low_priority_filter_reasons(
        rec,
        face_count=1,
        geom=geom,
        match_score=0.50,
        best_similarity=0.51,
        positive_topk_similarity=0.47,
        best_negative_similarity=0.58,
        match_margin=-0.08,
        face_quality_weight=0.20,
        args=args,
    )

    assert "low_priority_score_too_low" in reasons
    assert "low_priority_text_or_screenshot_weak_face" in reasons
    assert "low_priority_negative_much_closer" in reasons


def test_low_priority_filter_keeps_clear_close_candidate():
    args = target_args()
    rec = {"screen_score": 0.03, "suffix": ".jpg", "width": 1600, "height": 1200}
    geom = {"face_width": 130.0, "face_height": 120.0, "face_area_ratio": 0.01}

    reasons = target_low_priority_filter_reasons(
        rec,
        face_count=2,
        geom=geom,
        match_score=0.545,
        best_similarity=0.56,
        positive_topk_similarity=0.52,
        best_negative_similarity=0.555,
        match_margin=-0.01,
        face_quality_weight=0.82,
        args=args,
    )

    assert reasons == []
