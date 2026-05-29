#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import mimetypes
import os
import sys
import time
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

from PIL import Image, ImageDraw, ImageFile, ImageOps, UnidentifiedImageError

from photo_sieve.utils import (
    SUPPORTED_EXTS,
    float_value,
    image_files,
    int_value,
    materialize,
    parse_json_value,
    read_csv,
    read_json,
    row_key,
    safe_output_name as shared_safe_output_name,
)

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Local active-learning review UI for target face search results."
    )
    parser.add_argument(
        "--target-output",
        type=Path,
        default=root / "gcy_target_matches_insightface",
        help="Directory containing target_matches.csv.",
    )
    parser.add_argument("--positive-root", type=Path, default=None)
    parser.add_argument("--negative-root", type=Path, default=root / "wrong")
    parser.add_argument("--learning-root", type=Path, default=None)
    parser.add_argument("--cache-output", type=Path, default=None)
    parser.add_argument("--next-target-output", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--page-size", type=int, default=20)
    parser.add_argument(
        "--default-bucket",
        choices=["high_confidence", "review", "low_priority_review", "all"],
        default="high_confidence",
    )
    parser.add_argument("--export-only", action="store_true", help="Refresh active reference dirs and exit.")
    parser.add_argument("--rebuild-active-refs", action="store_true")
    parser.add_argument("--positive-min-similarity", type=float, default=0.56)
    parser.add_argument("--positive-min-margin", type=float, default=0.06)
    parser.add_argument("--positive-min-face-side", type=float, default=90.0)
    parser.add_argument("--positive-min-face-area-ratio", type=float, default=0.006)
    parser.add_argument("--positive-min-crop-side", type=int, default=120)
    parser.add_argument("--positive-min-sharpness", type=float, default=45.0)
    parser.add_argument("--positive-max-faces", type=int, default=4)
    parser.add_argument("--negative-hard-min-similarity", type=float, default=0.46)
    parser.add_argument("--negative-hard-min-face-side", type=float, default=70.0)
    parser.add_argument("--negative-hard-min-face-area-ratio", type=float, default=0.003)
    parser.add_argument("--negative-hard-min-crop-side", type=int, default=90)
    parser.add_argument("--negative-hard-min-sharpness", type=float, default=25.0)
    parser.add_argument("--negative-hard-max-screen-score", type=float, default=0.30)
    parser.add_argument("--negative-hard-max-faces", type=int, default=8)
    return parser.parse_args()


def safe_output_name(rel_path: str) -> str:
    return shared_safe_output_name(rel_path, max_len=160, stem_tail=100)


def unlink_if_exists(path: Path) -> None:
    try:
        if path.exists() and path.is_file():
            path.unlink()
    except OSError:
        pass


def key_stem(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    return Path(text.replace("\\", "/")).stem.lower()


def score_value(row: dict[str, Any]) -> float:
    return float_value(row.get("match_score") or row.get("best_similarity"))


def ps_quote(path: Path | str) -> str:
    text = str(path)
    if not text:
        return "''"
    if " " in text or "(" in text or ")" in text:
        return "'" + text.replace("'", "''") + "'"
    return text


def crop_quality(path: Path) -> dict[str, float]:
    result = {"crop_width": 0.0, "crop_height": 0.0, "crop_sharpness": 0.0}
    try:
        import cv2
        import numpy as np

        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img).convert("L")
            result["crop_width"] = float(img.width)
            result["crop_height"] = float(img.height)
            arr = np.asarray(img)
        result["crop_sharpness"] = float(cv2.Laplacian(arr, cv2.CV_64F).var())
    except Exception:
        pass
    return result


class ReviewState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.target_output = args.target_output.resolve()
        self.matches_path = self.target_output / "target_matches.csv"
        if not self.matches_path.exists():
            raise FileNotFoundError(f"target_matches.csv not found: {self.matches_path}")

        self.summary = read_json(self.target_output / "target_search_summary.json")
        self.learning_root = (
            args.learning_root.resolve()
            if args.learning_root
            else self.target_output / "review_learning"
        )
        self.labels_path = self.learning_root / "review_labels.jsonl"
        self.positive_faces = self.learning_root / "positive_faces"
        self.negative_faces = self.learning_root / "negative_faces"
        self.weak_positive_faces = self.learning_root / "weak_positive_faces"
        self.positive_images = self.learning_root / "positive_images"
        self.negative_images = self.learning_root / "negative_images"
        self.weak_positive_images = self.learning_root / "weak_positive_images"
        self.active_positive = self.learning_root / "active_positive_refs"
        self.active_negative = self.learning_root / "active_negative_refs"
        self.junk_faces = self.learning_root / "global_junk_faces"
        self.junk_images = self.learning_root / "global_junk_images"
        self.active_junk = self.learning_root / "global_junk_refs"
        self.target_config = self.learning_root / "target_search_config.json"

        positive_root = args.positive_root
        if positive_root is None and self.summary.get("target_face_dir"):
            positive_root = Path(str(self.summary["target_face_dir"]))
        self.positive_root = positive_root.resolve() if positive_root else None
        self.negative_root = args.negative_root.resolve() if args.negative_root else None
        self.next_target_output = (
            args.next_target_output.resolve()
            if args.next_target_output
            else self.target_output.with_name(self.target_output.name + "_learned")
        )
        if args.cache_output:
            self.cache_output = args.cache_output.resolve()
        else:
            sibling_cache = self.target_output.parent / "gcy_target_cache"
            self.cache_output = (
                sibling_cache.resolve()
                if sibling_cache.exists()
                else (Path(__file__).resolve().parent / "gcy_target_cache").resolve()
            )

        self.rows = read_csv(self.matches_path)
        for idx, row in enumerate(self.rows):
            row["_id"] = str(idx)
            row["_key"] = row_key(row)
            row["_face_boxes"] = parse_json_value(row.get("face_boxes"), [])
            row["_reject_reasons"] = parse_json_value(row.get("reject_reasons"), [])

        self.rows_by_id = {row["_id"]: row for row in self.rows}
        self.rows_by_key = {row["_key"]: row for row in self.rows}
        stem_groups: dict[str, list[dict[str, Any]]] = {}
        for row in self.rows:
            stem = key_stem(row.get("rel_path") or row.get("path"))
            if stem:
                stem_groups.setdefault(stem, []).append(row)
        self.rows_by_stem = {
            stem: matches[0] for stem, matches in stem_groups.items() if len(matches) == 1
        }
        self.labels = self.load_labels()
        self.effective_labels = self.build_effective_labels()
        self.rebuild_stats: dict[str, int] = {}
        self.ensure_dirs()
        self.sync_seed_refs()
        if args.rebuild_active_refs:
            self.rebuild_stats = self.rebuild_active_refs()

    def ensure_dirs(self) -> None:
        for path in [
            self.learning_root,
            self.positive_faces,
            self.negative_faces,
            self.weak_positive_faces,
            self.positive_images,
            self.negative_images,
            self.weak_positive_images,
            self.active_positive,
            self.active_negative,
            self.junk_faces,
            self.junk_images,
            self.active_junk,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    def load_labels(self) -> dict[str, dict[str, Any]]:
        labels: dict[str, dict[str, Any]] = {}
        if not self.labels_path.exists():
            return labels
        with self.labels_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = str(item.get("key") or "")
                label = str(item.get("label") or "")
                if key:
                    if label == "clear":
                        labels.pop(key, None)
                    else:
                        labels[key] = item
        return labels

    def resolve_label_row(self, key: str, item: dict[str, Any]) -> dict[str, Any] | None:
        row = self.rows_by_key.get(key)
        if row is not None:
            return row
        stem = key_stem(item.get("rel_path") or key)
        if stem:
            return self.rows_by_stem.get(stem)
        return None

    def build_effective_labels(self) -> dict[str, dict[str, Any]]:
        effective: dict[str, dict[str, Any]] = {}
        for key, item in self.labels.items():
            row = self.resolve_label_row(key, item)
            if row is None:
                continue
            row_key_value = row["_key"]
            if key == row_key_value or row_key_value not in effective:
                effective[row_key_value] = item
        return effective

    def sync_seed_refs(self) -> None:
        if self.positive_root and self.positive_root != self.active_positive.resolve():
            for path in image_files(self.positive_root):
                rel = path.relative_to(self.positive_root)
                dest = self.active_positive / f"seed__{safe_output_name(str(rel))}"
                materialize(path, dest)
        if self.negative_root and self.negative_root != self.active_negative.resolve():
            for path in image_files(self.negative_root):
                rel = path.relative_to(self.negative_root)
                dest = self.active_negative / f"seed__{safe_output_name(str(rel))}"
                materialize(path, dest)

    def source_path(self, row: dict[str, Any]) -> Path:
        for key in ["path", "source_path", "decoded_path"]:
            value = str(row.get(key) or "")
            if value:
                path = Path(value)
                if path.exists():
                    return path
        outputs = parse_json_value(str(row.get("output_paths") or ""), [])
        for value in outputs:
            path = Path(str(value))
            if path.exists():
                return path
        return Path(str(row.get("path") or ""))

    def artifact_base(self, row: dict[str, Any]) -> str:
        key = row["_key"]
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
        stem = Path(str(row.get("rel_path") or row.get("path") or row["_id"])).stem
        face_idx = int_value(row.get("best_face_index"))
        return f"{digest}__{safe_output_name(stem)}__face{face_idx}"

    def artifact_paths(self, row: dict[str, Any], label: str) -> dict[str, Path]:
        base = self.artifact_base(row)
        if label == "correct":
            return {
                "face": self.positive_faces / f"{base}.jpg",
                "image": self.positive_images / f"{base}{self.source_path(row).suffix.lower() or '.jpg'}",
                "active": self.active_positive / f"review__{base}.jpg",
                "weak_face": self.weak_positive_faces / f"weak__{base}.jpg",
                "weak_image": self.weak_positive_images / f"weak__{base}{self.source_path(row).suffix.lower() or '.jpg'}",
            }
        return {
            "face": self.negative_faces / f"{base}.jpg",
            "image": self.negative_images / f"{base}{self.source_path(row).suffix.lower() or '.jpg'}",
            "active": self.active_negative / f"review__{base}.jpg",
            "junk_face": self.junk_faces / f"{base}.jpg",
            "junk_image": self.junk_images / f"{base}{self.source_path(row).suffix.lower() or '.jpg'}",
            "junk_active": self.active_junk / f"review__{base}.jpg",
        }

    def remove_review_artifacts(self, row: dict[str, Any]) -> None:
        for label in ["correct", "wrong"]:
            for path in self.artifact_paths(row, label).values():
                unlink_if_exists(path)

    def positive_ref_quality(
        self,
        row: dict[str, Any],
        face_path: Path,
        event: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str], dict[str, float]]:
        metrics = crop_quality(face_path)
        reasons: list[str] = []
        source = event or row
        similarity = score_value(source)
        margin = float_value(source.get("match_margin"))
        face_width = float_value(row.get("best_face_width"))
        face_height = float_value(row.get("best_face_height"))
        area_ratio = float_value(row.get("best_face_area_ratio"))
        face_count = int_value(row.get("face_count"))
        min_face_side = min(face_width, face_height)
        min_crop_side = min(metrics["crop_width"], metrics["crop_height"])

        metrics.update(
            {
                "best_similarity": similarity,
                "match_score": similarity,
                "match_margin": margin,
                "best_face_width": face_width,
                "best_face_height": face_height,
                "best_face_area_ratio": area_ratio,
                "face_count": float(face_count),
            }
        )

        if similarity < self.args.positive_min_similarity:
            reasons.append("low_similarity")
        if margin < self.args.positive_min_margin:
            reasons.append("low_margin")
        if min_face_side < self.args.positive_min_face_side:
            reasons.append("face_too_small_for_learning")
        if area_ratio < self.args.positive_min_face_area_ratio:
            reasons.append("face_area_too_small_for_learning")
        if min_crop_side < self.args.positive_min_crop_side:
            reasons.append("crop_too_small_for_learning")
        if metrics["crop_sharpness"] < self.args.positive_min_sharpness:
            reasons.append("crop_too_blurry_for_learning")
        if face_count > self.args.positive_max_faces:
            reasons.append("too_many_faces_for_learning")

        return not reasons, reasons, metrics

    def negative_ref_type(
        self,
        row: dict[str, Any],
        face_path: Path,
        event: dict[str, Any] | None = None,
    ) -> tuple[str, list[str], dict[str, float]]:
        metrics = crop_quality(face_path)
        reasons: list[str] = []
        source = event or row
        similarity = score_value(source)
        face_width = float_value(row.get("best_face_width"))
        face_height = float_value(row.get("best_face_height"))
        area_ratio = float_value(row.get("best_face_area_ratio"))
        face_count = int_value(row.get("face_count"))
        screen = float_value(row.get("screen_score"))
        text_heavy = str(row.get("text_heavy") or "").lower() == "true"
        min_face_side = min(face_width, face_height)
        min_crop_side = min(metrics["crop_width"], metrics["crop_height"])

        metrics.update(
            {
                "best_similarity": similarity,
                "match_score": similarity,
                "best_face_width": face_width,
                "best_face_height": face_height,
                "best_face_area_ratio": area_ratio,
                "face_count": float(face_count),
                "screen_score": screen,
            }
        )

        if similarity < self.args.negative_hard_min_similarity:
            reasons.append("low_similarity_for_hard_negative")
        if min_face_side < self.args.negative_hard_min_face_side:
            reasons.append("face_too_small_for_hard_negative")
        if area_ratio < self.args.negative_hard_min_face_area_ratio:
            reasons.append("face_area_too_small_for_hard_negative")
        if min_crop_side < self.args.negative_hard_min_crop_side:
            reasons.append("crop_too_small_for_hard_negative")
        if metrics["crop_sharpness"] < self.args.negative_hard_min_sharpness:
            reasons.append("crop_too_blurry_for_hard_negative")
        metrics["text_or_screenshot_like"] = float(
            screen >= self.args.negative_hard_max_screen_score or text_heavy
        )
        if face_count > self.args.negative_hard_max_faces:
            reasons.append("too_many_faces_for_hard_negative")

        if reasons:
            return "global_junk", reasons, metrics
        return "hard_negative", reasons, metrics

    def clear_review_active_refs(self) -> None:
        for directory in [self.active_positive, self.active_negative, self.active_junk]:
            if not directory.exists():
                continue
            for path in directory.glob("review__*"):
                unlink_if_exists(path)

    def active_review_names(self) -> dict[str, set[str]]:
        return {
            "positive": {
                path.name
                for path in self.active_positive.glob("review__*")
                if path.is_file()
            },
            "negative": {
                path.name
                for path in self.active_negative.glob("review__*")
                if path.is_file()
            },
            "junk": {
                path.name
                for path in self.active_junk.glob("review__*")
                if path.is_file()
            },
        }

    def restore_historical_active_ref(
        self,
        item: dict[str, Any],
        label: str,
        previous_active_names: dict[str, set[str]],
        stats: Counter[str],
    ) -> bool:
        crop_candidates = [
            Path(str(item.get("face_crop") or "")),
            Path(str(item.get("junk_face_crop") or "")),
        ]
        crop_path = next((path for path in crop_candidates if path.exists()), None)
        if crop_path is None:
            stats["historical_missing_crop"] += 1
            return False

        active_ref = Path(str(item.get("active_ref") or ""))
        possible_active_names = []
        if active_ref.name:
            possible_active_names.append(active_ref.name)
        if crop_path.name:
            possible_active_names.append(f"review__{crop_path.name}")

        target_kind = ""
        target_dir = self.active_positive
        active_name = ""
        for candidate_name in dict.fromkeys(possible_active_names):
            if label == "correct" and candidate_name in previous_active_names["positive"]:
                target_kind = "positive"
                target_dir = self.active_positive
                active_name = candidate_name
                break
            if label == "wrong" and candidate_name in previous_active_names["negative"]:
                target_kind = "negative"
                target_dir = self.active_negative
                active_name = candidate_name
                break
            if label == "wrong" and candidate_name in previous_active_names["junk"]:
                target_kind = "junk"
                target_dir = self.active_junk
                active_name = candidate_name
                break
        if not active_name:
            stats[
                "historical_missing_active_ref"
                if not possible_active_names
                else "historical_inactive"
            ] += 1
            return False

        materialize(crop_path, target_dir / active_name)
        stats[f"historical_{target_kind}_restored"] += 1
        return True

    def rebuild_active_refs(self) -> dict[str, int]:
        previous_active_names = self.active_review_names()
        self.clear_review_active_refs()
        stats: Counter[str] = Counter()
        processed_keys: set[str] = set()
        for key, item in self.effective_labels.items():
            label = str(item.get("label") or "")
            row = self.rows_by_key.get(key)
            if row is None:
                stats["missing_row"] += 1
                continue
            processed_keys.add(str(item.get("key") or key))
            if label not in {"correct", "wrong"}:
                continue
            paths = self.artifact_paths(row, label)
            crop_path = paths["face"]
            if not crop_path.exists():
                saved = self.save_face_crop(row, crop_path)
                if not saved:
                    stats[f"{label}_missing_crop"] += 1
                    continue
            if label == "wrong":
                ref_type, reasons, metrics = self.negative_ref_type(row, crop_path, item)
                if ref_type == "hard_negative":
                    materialize(crop_path, paths["active"])
                    stats["negative_hard_active"] += 1
                else:
                    src = self.source_path(row)
                    if src.exists():
                        materialize(src, paths["junk_image"])
                    materialize(crop_path, paths["junk_face"])
                    materialize(crop_path, paths["junk_active"])
                    stats["negative_global_junk"] += 1
                    for reason in reasons:
                        stats[f"junk_{reason}"] += 1
                continue
            accepted, reasons, metrics = self.positive_ref_quality(row, crop_path, item)
            if accepted:
                materialize(crop_path, paths["active"])
                stats["positive_active"] += 1
            else:
                materialize(crop_path, paths["weak_face"])
                src = self.source_path(row)
                if src.exists():
                    materialize(src, paths["weak_image"])
                stats["positive_skipped"] += 1
                for reason in reasons:
                    stats[f"skip_{reason}"] += 1
        for key, item in self.labels.items():
            if key in processed_keys:
                continue
            label = str(item.get("label") or "")
            if label not in {"correct", "wrong"}:
                continue
            self.restore_historical_active_ref(
                item, label, previous_active_names, stats
            )
        return dict(stats)

    def save_face_crop(self, row: dict[str, Any], dest: Path) -> bool:
        src = self.source_path(row)
        boxes = row.get("_face_boxes") or []
        face_idx = int_value(row.get("best_face_index"))
        if face_idx < 0 or face_idx >= len(boxes):
            return False
        box = boxes[face_idx]
        try:
            with Image.open(src) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                w, h = img.size
                x1, y1, x2, y2 = [float(v) for v in box[:4]]
                bw = max(1.0, x2 - x1)
                bh = max(1.0, y2 - y1)
                pad = max(bw, bh) * 0.35
                crop_box = (
                    max(0, int(x1 - pad)),
                    max(0, int(y1 - pad)),
                    min(w, int(x2 + pad)),
                    min(h, int(y2 + pad)),
                )
                crop = img.crop(crop_box)
                dest.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dest, "JPEG", quality=94)
                return True
        except (OSError, UnidentifiedImageError, ValueError):
            return False

    def apply_label(self, row_id: str, label: str) -> dict[str, Any]:
        if label not in {"correct", "wrong", "clear"}:
            raise ValueError(f"unsupported label: {label}")
        row = self.rows_by_id[row_id]
        key = row["_key"]
        self.remove_review_artifacts(row)

        event: dict[str, Any] = {
            "key": key,
            "row_id": row_id,
            "label": label,
            "rel_path": row.get("rel_path", ""),
            "bucket": row.get("bucket", ""),
            "best_similarity": float_value(row.get("best_similarity")),
            "match_score": score_value(row),
            "match_margin": float_value(row.get("match_margin")),
            "best_face_index": int_value(row.get("best_face_index")),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        if label in {"correct", "wrong"}:
            paths = self.artifact_paths(row, label)
            src = self.source_path(row)
            if src.exists():
                materialize(src, paths["image"])
            crop_ok = self.save_face_crop(row, paths["face"])
            if crop_ok:
                event["face_crop"] = str(paths["face"])
                if label == "wrong":
                    ref_type, reasons, metrics = self.negative_ref_type(row, paths["face"], event)
                    event["negative_ref_type"] = ref_type
                    event["negative_ref_reasons"] = reasons
                    event["negative_ref_metrics"] = metrics
                    if ref_type == "hard_negative":
                        materialize(paths["face"], paths["active"])
                        event["active_ref"] = str(paths["active"])
                    else:
                        materialize(paths["face"], paths["junk_face"])
                        materialize(paths["face"], paths["junk_active"])
                        if src.exists():
                            materialize(src, paths["junk_image"])
                        event["junk_ref"] = str(paths["junk_active"])
                else:
                    accepted, reasons, metrics = self.positive_ref_quality(row, paths["face"], event)
                    event["positive_ref_accepted"] = accepted
                    event["positive_ref_reasons"] = reasons
                    event["positive_ref_metrics"] = metrics
                    if accepted:
                        event["positive_ref_type"] = "strong_positive"
                        materialize(paths["face"], paths["active"])
                        event["active_ref"] = str(paths["active"])
                    else:
                        event["positive_ref_type"] = "weak_positive"
                        materialize(paths["face"], paths["weak_face"])
                        event["weak_face_crop"] = str(paths["weak_face"])
                        if src.exists():
                            materialize(src, paths["weak_image"])
                            event["weak_image_copy"] = str(paths["weak_image"])
            event["image_copy"] = str(paths["image"])
            event["crop_ok"] = crop_ok
            if label == "wrong" and not crop_ok:
                event["negative_ref_type"] = "global_junk"
                event["negative_ref_reasons"] = ["crop_failed"]
            if label == "correct" and not crop_ok:
                event["positive_ref_accepted"] = False
                event["positive_ref_type"] = "weak_positive"
                event["positive_ref_reasons"] = ["crop_failed"]
            self.labels[key] = event
            self.effective_labels[key] = event
        else:
            self.labels.pop(key, None)
            self.effective_labels.pop(key, None)

        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with self.labels_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        return event

    def label_for_row(self, row: dict[str, Any]) -> str:
        item = self.effective_labels.get(row["_key"])
        return str(item.get("label") or "") if item else ""

    def filtered_rows(self, bucket: str, status: str, q: str) -> list[dict[str, Any]]:
        review_buckets = {"high_confidence", "review", "low_priority_review"}
        rows = [row for row in self.rows if row.get("bucket") in review_buckets]
        if bucket != "all":
            rows = [row for row in rows if row.get("bucket") == bucket]
        if status != "all":
            if status == "pending":
                rows = [row for row in rows if not self.label_for_row(row)]
            else:
                rows = [row for row in rows if self.label_for_row(row) == status]
        q = q.strip().lower()
        if q:
            rows = [
                row
                for row in rows
                if q in str(row.get("rel_path", "")).lower()
                or q in str(row.get("reject_reasons", "")).lower()
            ]
        rows.sort(key=score_value, reverse=True)
        return rows

    def stats(self) -> dict[str, int]:
        candidate_rows = [row for row in self.rows if row.get("bucket") in {"high_confidence", "review"}]
        low_priority_rows = [row for row in self.rows if row.get("bucket") == "low_priority_review"]
        correct = sum(1 for row in candidate_rows if self.label_for_row(row) == "correct")
        wrong = sum(1 for row in candidate_rows if self.label_for_row(row) == "wrong")
        low_priority_correct = sum(1 for row in low_priority_rows if self.label_for_row(row) == "correct")
        low_priority_wrong = sum(1 for row in low_priority_rows if self.label_for_row(row) == "wrong")
        active_positive = (
            sum(1 for path in self.active_positive.glob("*") if path.is_file())
            if self.active_positive.exists()
            else 0
        )
        active_negative = (
            sum(1 for path in self.active_negative.glob("*") if path.is_file())
            if self.active_negative.exists()
            else 0
        )
        active_junk = (
            sum(1 for path in self.active_junk.glob("*") if path.is_file())
            if self.active_junk.exists()
            else 0
        )
        weak_positive = (
            sum(1 for path in self.weak_positive_faces.glob("*") if path.is_file())
            if self.weak_positive_faces.exists()
            else 0
        )
        return {
            "total": len(candidate_rows),
            "high": sum(1 for row in candidate_rows if row.get("bucket") == "high_confidence"),
            "review": sum(1 for row in candidate_rows if row.get("bucket") == "review"),
            "low_priority": len(low_priority_rows),
            "correct": correct,
            "wrong": wrong,
            "pending": len(candidate_rows) - correct - wrong,
            "low_priority_pending": len(low_priority_rows) - low_priority_correct - low_priority_wrong,
            "active_positive": active_positive,
            "active_negative": active_negative,
            "active_junk": active_junk,
            "weak_positive": weak_positive,
        }

    def infer_input_root(self) -> Path | None:
        for row in self.rows:
            rel_text = str(row.get("rel_path") or "")
            if not rel_text:
                continue
            source = self.source_path(row)
            if not source.exists():
                continue
            parts = [part for part in Path(rel_text).parts if part not in {"", ".", ".."}]
            candidate = source
            for _part in parts:
                candidate = candidate.parent
            if candidate.exists():
                return candidate.resolve()

        sibling_input = Path(__file__).resolve().parent / self.target_output.parent.name
        if sibling_input.exists():
            return sibling_input.resolve()
        return None

    def rerun_command(self) -> str:
        parts = [
            ".\\.photo_env\\Scripts\\python.exe",
            ".\\photo_workflow.py",
        ]
        input_root = self.infer_input_root()
        if input_root:
            parts.extend(["--input", ps_quote(input_root)])
        parts.extend(
            [
                "--mode target-search",
                "--target-engine insightface",
                "--target-face-dir",
                ps_quote(self.active_positive),
                "--target-negative-face-dir",
                ps_quote(self.active_negative),
                "--target-output",
                ps_quote(self.next_target_output),
                "--output",
                ps_quote(self.cache_output),
                "--scan-workers 8",
                "--batch-size 64",
            ]
        )
        if self.target_config.exists():
            parts.extend(["--target-config", ps_quote(self.target_config)])
        return " ".join(parts)


def render_thumb(state: ReviewState, row: dict[str, Any], crop_only: bool) -> bytes:
    src = state.source_path(row)
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        boxes = row.get("_face_boxes") or []
        face_idx = int_value(row.get("best_face_index"))
        if crop_only and 0 <= face_idx < len(boxes):
            x1, y1, x2, y2 = [float(v) for v in boxes[face_idx][:4]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            pad = max(bw, bh) * 0.45
            w, h = img.size
            img = img.crop(
                (
                    max(0, int(x1 - pad)),
                    max(0, int(y1 - pad)),
                    min(w, int(x2 + pad)),
                    min(h, int(y2 + pad)),
                )
            )
        else:
            draw = ImageDraw.Draw(img)
            if 0 <= face_idx < len(boxes):
                x1, y1, x2, y2 = [float(v) for v in boxes[face_idx][:4]]
                width = max(4, int(max(img.size) / 180))
                for offset in range(width):
                    draw.rectangle((x1 - offset, y1 - offset, x2 + offset, y2 + offset), outline=(235, 45, 45))
        img.thumbnail((900 if not crop_only else 320, 720 if not crop_only else 320), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, "JPEG", quality=88)
        return out.getvalue()


def render_page(state: ReviewState, query: dict[str, list[str]]) -> bytes:
    bucket = query.get("bucket", [state.args.default_bucket])[0]
    if bucket not in {"high_confidence", "review", "low_priority_review", "all"}:
        bucket = state.args.default_bucket
    status = query.get("status", ["pending"])[0]
    if status not in {"pending", "correct", "wrong", "all"}:
        status = "pending"
    q = query.get("q", [""])[0]
    page = max(1, int_value(query.get("page", ["1"])[0]))
    page_size = max(1, state.args.page_size)
    rows = state.filtered_rows(bucket, status, q)
    total_pages = max(1, (len(rows) + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    page_rows = rows[start : start + page_size]
    stats = state.stats()
    command = state.rerun_command()

    def link_for(**updates: str | int) -> str:
        values = {"bucket": bucket, "status": status, "q": q, "page": page}
        values.update({key: str(value) for key, value in updates.items()})
        return "?" + "&".join(f"{key}={quote(str(value))}" for key, value in values.items() if value != "")

    cards = []
    for row in page_rows:
        row_id = row["_id"]
        label = state.label_for_row(row) or "pending"
        rel_path = html.escape(str(row.get("rel_path") or ""))
        reasons = row.get("_reject_reasons") or []
        cards.append(
            f"""
            <article class="card {html.escape(label)}" id="card-{row_id}">
              <div class="media">
                <img class="main-img" src="/thumb?id={row_id}" loading="lazy" alt="">
                <img class="face-img" src="/face?id={row_id}" loading="lazy" alt="">
              </div>
              <div class="meta">
                <strong>{html.escape(str(row.get("bucket") or ""))}</strong>
                <span>score {html.escape(str(row.get("match_score") or row.get("best_similarity") or ""))}</span>
                <span>raw {html.escape(str(row.get("best_similarity") or ""))}</span>
                <span>neg {html.escape(str(row.get("best_negative_similarity") or ""))}</span>
                <span>margin {html.escape(str(row.get("match_margin") or ""))}</span>
                <span>faces {html.escape(str(row.get("face_count") or ""))}</span>
              </div>
              <div class="path" title="{rel_path}">{rel_path}</div>
              <div class="reasons">{html.escape(", ".join(str(item) for item in reasons))}</div>
              <div class="actions">
                <button class="ok" onclick="labelRow('{row_id}','correct')">正确</button>
                <button class="bad" onclick="labelRow('{row_id}','wrong')">错误</button>
                <button class="clear" onclick="labelRow('{row_id}','clear')">撤销</button>
              </div>
            </article>
            """
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Target Face Review</title>
  <style>
    body{{margin:0;font-family:Arial,"Microsoft YaHei",sans-serif;background:#f4f6f8;color:#202124}}
    header{{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #d9dee5;padding:14px 18px}}
    h1{{font-size:20px;margin:0 0 10px}}
    .stats,.filters{{display:flex;gap:10px;flex-wrap:wrap;align-items:center}}
    .pill{{background:#eef2f6;border:1px solid #d8dde5;border-radius:999px;padding:5px 10px;font-size:13px}}
    a.pill{{color:#202124;text-decoration:none}}
    a.active{{background:#1f6feb;color:#fff;border-color:#1f6feb}}
    form{{display:flex;gap:8px;align-items:center;margin-top:10px}}
    input{{height:32px;border:1px solid #c9d1d9;border-radius:6px;padding:0 10px;min-width:260px}}
    main{{padding:18px}}
    .grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}}
    .card{{background:#fff;border:1px solid #d9dee5;border-radius:8px;overflow:hidden;box-shadow:0 1px 2px rgba(0,0,0,.04)}}
    .card.correct{{border-color:#2da44e}}
    .card.wrong{{border-color:#cf222e}}
    .media{{position:relative;background:#e9edf2;height:230px;display:flex;align-items:center;justify-content:center}}
    .main-img{{width:100%;height:230px;object-fit:contain}}
    .face-img{{position:absolute;right:8px;bottom:8px;width:82px;height:82px;object-fit:cover;border:2px solid #fff;border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,.28)}}
    .meta{{display:flex;gap:6px;flex-wrap:wrap;padding:10px 10px 4px;font-size:12px;color:#57606a}}
    .meta strong{{color:#24292f}}
    .path{{padding:0 10px 8px;font-size:12px;line-height:1.35;height:34px;overflow:hidden;overflow-wrap:anywhere}}
    .reasons{{padding:0 10px 10px;font-size:12px;color:#6e7781;height:30px;overflow:hidden}}
    .actions{{display:grid;grid-template-columns:1fr 1fr 64px;gap:8px;padding:10px;border-top:1px solid #edf0f3}}
    button{{height:36px;border:0;border-radius:6px;color:#fff;font-weight:700;cursor:pointer}}
    .ok{{background:#2da44e}}
    .bad{{background:#cf222e}}
    .clear{{background:#6e7781}}
    .pager{{display:flex;justify-content:center;gap:10px;align-items:center;margin:18px 0;flex-wrap:wrap}}
    .jump-form{{display:flex;gap:6px;align-items:center;margin:0}}
    .jump-form input{{min-width:74px;width:86px}}
    .command{{margin:18px 0 0;background:#0d1117;color:#c9d1d9;border-radius:8px;padding:12px;overflow:auto;font-family:Consolas,monospace;font-size:12px}}
    .notice{{margin-top:10px;min-height:20px;font-size:13px;color:#57606a}}
    .notice.ok{{color:#1a7f37}}
    .notice.warn{{color:#9a6700}}
    .notice.bad{{color:#cf222e}}
  </style>
</head>
<body>
  <header>
    <h1>目标人脸审核</h1>
    <div class="stats">
      <span class="pill">候选 {stats["total"]}</span>
      <span class="pill">高置信 {stats["high"]}</span>
      <span class="pill">复核 {stats["review"]}</span>
      <span class="pill">低优先 {stats["low_priority"]}</span>
      <span class="pill">正确 {stats["correct"]}</span>
      <span class="pill">错误 {stats["wrong"]}</span>
      <span class="pill">待审 {stats["pending"]}</span>
      <span class="pill">低优先待审 {stats["low_priority_pending"]}</span>
      <span class="pill">正例库 {stats["active_positive"]}</span>
      <span class="pill">弱正例 {stats["weak_positive"]}</span>
      <span class="pill">反例库 {stats["active_negative"]}</span>
      <span class="pill">废弃库 {stats["active_junk"]}</span>
    </div>
    <div class="filters" style="margin-top:10px">
      {"".join(f'<a class="pill {"active" if bucket == item else ""}" href="{link_for(bucket=item,page=1)}">{name}</a>' for item, name in [("high_confidence","高置信"),("review","复核"),("low_priority_review","低优先"),("all","全部")])}
      {"".join(f'<a class="pill {"active" if status == item else ""}" href="{link_for(status=item,page=1)}">{name}</a>' for item, name in [("pending","待审"),("correct","正确"),("wrong","错误"),("all","所有状态")])}
    </div>
    <form method="get">
      <input type="hidden" name="bucket" value="{html.escape(bucket)}">
      <input type="hidden" name="status" value="{html.escape(status)}">
      <input name="q" value="{html.escape(q)}" placeholder="按路径或原因过滤">
      <button class="clear" type="submit">过滤</button>
    </form>
    <div id="notice" class="notice" aria-live="polite"></div>
  </header>
  <main>
    <div class="grid">
      {"".join(cards)}
    </div>
    <div class="pager">
      <a class="pill" href="{link_for(page=max(1, page - 1))}">上一页</a>
      <span class="pill">{page} / {total_pages}，当前 {len(page_rows)} / {len(rows)}</span>
      <a class="pill" href="{link_for(page=min(total_pages, page + 1))}">下一页</a>
      <form class="jump-form" method="get">
        <input type="hidden" name="bucket" value="{html.escape(bucket)}">
        <input type="hidden" name="status" value="{html.escape(status)}">
        <input type="hidden" name="q" value="{html.escape(q)}">
        <input type="number" name="page" min="1" max="{total_pages}" value="{page}">
        <button class="clear" type="submit">跳转</button>
      </form>
    </div>
    <div class="command">{html.escape(command)}</div>
  </main>
  <script>
    function reasonText(reason) {{
      const names = {{
        low_similarity: '相似度低',
        low_margin: '和反例太接近',
        face_too_small_for_learning: '脸太小',
        face_area_too_small_for_learning: '脸占比太小',
        crop_too_small_for_learning: '裁剪太小',
        crop_too_blurry_for_learning: '裁剪太糊',
        too_many_faces_for_learning: '人数太多',
        low_similarity_for_hard_negative: '相似度低',
        face_too_small_for_hard_negative: '脸太小',
        face_area_too_small_for_hard_negative: '脸占比太小',
        crop_too_small_for_hard_negative: '裁剪太小',
        crop_too_blurry_for_hard_negative: '裁剪太糊',
        text_or_screenshot_like_for_junk: '文本/截图痕迹重',
        too_many_faces_for_hard_negative: '人数太多',
        crop_failed: '裁剪失败'
      }};
      return names[reason] || reason;
    }}

    function showNotice(message, kind) {{
      const box = document.getElementById('notice');
      if (!box) return;
      box.textContent = message;
      box.className = 'notice ' + (kind || '');
    }}

    async function labelRow(id, label) {{
      const response = await fetch('/api/label', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{id, label}})
      }});
      if (!response.ok) {{
        alert(await response.text());
        return;
      }}
      const event = await response.json();
      if (label === 'correct') {{
        if (event.positive_ref_accepted) {{
          showNotice('已标正确，并加入正例学习库。', 'ok');
        }} else {{
          const reasons = (event.positive_ref_reasons || []).map(reasonText).join('、') || '未通过入库质检';
          showNotice('已标正确，但未进入正例学习库：' + reasons + '。', 'warn');
        }}
      }} else if (label === 'wrong') {{
        if (event.negative_ref_type === 'hard_negative') {{
          showNotice('已标错误，并加入 hard negative 反例库。', 'bad');
        }} else {{
          const reasons = (event.negative_ref_reasons || []).map(reasonText).join('、') || '未通过 hard negative 质检';
          showNotice('已标错误，但归入全局废弃库：' + reasons + '。', 'warn');
        }}
      }} else {{
        showNotice('已撤销该条审核结果。', '');
      }}
      const card = document.getElementById('card-' + id);
      if (card) card.remove();
    }}
  </script>
</body>
</html>
"""
    return html_text.encode("utf-8")


class ReviewHandler(BaseHTTPRequestHandler):
    server: "ReviewServer"

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    @property
    def state(self) -> ReviewState:
        return self.server.state

    def send_bytes(self, data: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_text(self, text: str, status: int = 200) -> None:
        self.send_bytes(text.encode("utf-8"), "text/plain; charset=utf-8", status)

    def row_from_query(self, query: dict[str, list[str]]) -> dict[str, Any]:
        row_id = query.get("id", [""])[0]
        if row_id not in self.state.rows_by_id:
            raise KeyError(f"unknown row id: {row_id}")
        return self.state.rows_by_id[row_id]

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == "/":
                self.send_bytes(render_page(self.state, query), "text/html; charset=utf-8")
            elif parsed.path in {"/thumb", "/face"}:
                row = self.row_from_query(query)
                data = render_thumb(self.state, row, crop_only=parsed.path == "/face")
                self.send_bytes(data, "image/jpeg")
            elif parsed.path == "/api/stats":
                payload = json.dumps(self.state.stats(), ensure_ascii=False).encode("utf-8")
                self.send_bytes(payload, "application/json; charset=utf-8")
            else:
                self.send_text("not found", HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self.send_text(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/label":
            self.send_text("not found", HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body)
            row_id = str(payload.get("id") or "")
            label = str(payload.get("label") or "")
            if row_id not in self.state.rows_by_id:
                self.send_text(f"unknown row id: {row_id}", HTTPStatus.BAD_REQUEST)
                return
            event = self.state.apply_label(row_id, label)
            self.send_bytes(json.dumps(event, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
        except Exception as exc:
            self.send_text(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], handler: type[BaseHTTPRequestHandler], state: ReviewState):
        super().__init__(server_address, handler)
        self.state = state


def main() -> int:
    args = parse_args()
    state = ReviewState(args)
    if args.export_only:
        print(f"Learning root: {state.learning_root}")
        print(f"Active positive refs: {state.active_positive}")
        print(f"Active negative refs: {state.active_negative}")
        print(f"Reviewed labels: {state.labels_path}")
        if state.rebuild_stats:
            print("Active ref rebuild:")
            print(json.dumps(state.rebuild_stats, ensure_ascii=False, indent=2, sort_keys=True))
        print("Rerun command:")
        print(state.rerun_command())
        return 0

    server = ReviewServer((args.host, args.port), ReviewHandler, state)
    url = f"http://{args.host}:{args.port}/"
    print(f"Review UI: {url}")
    print(f"Learning root: {state.learning_root}")
    print("Rerun command:")
    print(state.rerun_command())
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
