from __future__ import annotations

import csv
import json
from argparse import Namespace

from PIL import Image

from export_target_results import export_matches


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), (20, 40, 60)).save(path)


def write_matches(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["rel_path", "path", "bucket"]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_export_final_matches_combines_high_confidence_and_manual_correct(tmp_path):
    target_output = tmp_path / "target"
    learning_root = tmp_path / "learning"
    output = tmp_path / "final"
    high = tmp_path / "src" / "high.jpg"
    review = tmp_path / "src" / "review.jpg"
    wrong = tmp_path / "src" / "wrong.jpg"
    for path in [high, review, wrong]:
        make_image(path)
    write_matches(
        target_output / "target_matches.csv",
        [
            {"rel_path": "a/high.jpg", "path": str(high), "bucket": "high_confidence"},
            {"rel_path": "a/review.jpg", "path": str(review), "bucket": "review"},
            {"rel_path": "a/wrong.jpg", "path": str(wrong), "bucket": "high_confidence"},
        ],
    )
    labels_path = learning_root / "review_labels.jsonl"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.write_text(
        "\n".join(
            [
                json.dumps({"key": "a/review.jpg", "label": "correct", "image_copy": str(review)}),
                json.dumps({"key": "a/wrong.jpg", "label": "wrong", "image_copy": str(wrong)}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summary = export_matches(
        Namespace(
            target_output=target_output,
            learning_root=learning_root,
            output=output,
            action="copy",
            include_review_candidates=False,
            clean_output=True,
        )
    )

    assert summary["count"] == 2
    exported = [path.name for path in output.glob("*.jpg")]
    assert len(exported) == 2
    manifest = (output / "final_matches_manifest.csv").read_text(encoding="utf-8")
    assert "algorithm_high" in manifest
    assert "manual_correct" in manifest
    assert "a/wrong.jpg" not in manifest
