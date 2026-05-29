from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

from PIL import Image

from photo_sieve.utils import write_csv
from review_target_matches import ReviewState


def make_review_args(target_output: Path, learning_root: Path) -> Namespace:
    return Namespace(
        target_output=target_output,
        positive_root=None,
        negative_root=None,
        learning_root=learning_root,
        cache_output=None,
        next_target_output=None,
        rebuild_active_refs=False,
        positive_min_similarity=0.56,
        positive_min_margin=0.06,
        positive_min_face_side=90.0,
        positive_min_face_area_ratio=0.006,
        positive_min_crop_side=120,
        positive_min_sharpness=0.0,
        positive_max_faces=4,
        negative_hard_min_similarity=0.46,
        negative_hard_min_face_side=70.0,
        negative_hard_min_face_area_ratio=0.003,
        negative_hard_min_crop_side=90,
        negative_hard_min_sharpness=0.0,
        negative_hard_max_screen_score=0.30,
        negative_hard_max_faces=8,
    )


def write_match(target_output: Path, image_path: Path, face_side: int, area_ratio: float) -> None:
    target_output.mkdir(parents=True)
    x1 = 40
    y1 = 40
    row = {
        "rel_path": image_path.name,
        "path": str(image_path),
        "bucket": "review",
        "best_similarity": "0.66",
        "match_score": "0.66",
        "match_margin": "0.12",
        "best_face_index": "0",
        "face_count": "1",
        "best_face_width": str(face_side),
        "best_face_height": str(face_side),
        "best_face_area_ratio": str(area_ratio),
        "screen_score": "0.0",
        "text_heavy": "False",
        "face_boxes": json.dumps([[x1, y1, x1 + face_side, y1 + face_side]]),
        "output_paths": "[]",
    }
    write_csv(
        target_output / "target_matches.csv",
        [row],
        [
            "rel_path",
            "path",
            "bucket",
            "best_similarity",
            "match_score",
            "match_margin",
            "best_face_index",
            "face_count",
            "best_face_width",
            "best_face_height",
            "best_face_area_ratio",
            "screen_score",
            "text_heavy",
            "face_boxes",
            "output_paths",
        ],
    )


def make_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise((240, 240), 80).convert("RGB").save(path)


def test_correct_feedback_with_small_face_is_weak_positive(tmp_path):
    source = tmp_path / "src" / "small.jpg"
    target_output = tmp_path / "target"
    learning_root = tmp_path / "learning"
    make_image(source)
    write_match(target_output, source, face_side=42, area_ratio=0.002)

    state = ReviewState(make_review_args(target_output, learning_root))
    event = state.apply_label("0", "correct")

    assert event["positive_ref_type"] == "weak_positive"
    assert event["positive_ref_accepted"] is False
    assert "active_ref" not in event
    assert Path(event["weak_face_crop"]).exists()
    assert state.stats()["active_positive"] == 0
    assert state.stats()["weak_positive"] == 1


def test_clear_correct_feedback_enters_active_positive_refs(tmp_path):
    source = tmp_path / "src" / "clear.jpg"
    target_output = tmp_path / "target"
    learning_root = tmp_path / "learning"
    make_image(source)
    write_match(target_output, source, face_side=130, area_ratio=0.02)

    state = ReviewState(make_review_args(target_output, learning_root))
    event = state.apply_label("0", "correct")

    assert event["positive_ref_type"] == "strong_positive"
    assert event["positive_ref_accepted"] is True
    assert Path(event["active_ref"]).exists()
    assert state.stats()["active_positive"] == 1
    assert state.stats()["weak_positive"] == 0
