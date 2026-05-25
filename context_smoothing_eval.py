#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    default_target = root / "gcy_target_matches_insightface_cleaned"
    parser = argparse.ArgumentParser(
        description="Offline evaluation for event-level CLIP context smoothing."
    )
    parser.add_argument("--target-output", type=Path, default=default_target)
    parser.add_argument("--learning-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--candidate-scope", choices=["labeled", "all"], default="labeled")
    parser.add_argument("--anchor-source", choices=["reviewed", "high", "both"], default="both")
    parser.add_argument("--event-gap-hours", type=float, default=2.0)
    parser.add_argument(
        "--max-anchor-rank-distance",
        type=int,
        default=12,
        help="Only compare candidates with anchors this many nearby images away inside an event. Use 0 to disable.",
    )
    parser.add_argument("--context-threshold", type=float, default=0.88)
    parser.add_argument("--sweep-start", type=float, default=0.78)
    parser.add_argument("--sweep-stop", type=float, default=0.94)
    parser.add_argument("--sweep-step", type=float, default=0.02)
    parser.add_argument("--anchor-min-similarity", type=float, default=0.56)
    parser.add_argument("--anchor-min-margin", type=float, default=0.06)
    parser.add_argument("--anchor-min-face-side", type=float, default=90.0)
    parser.add_argument("--anchor-min-face-area-ratio", type=float, default=0.006)
    parser.add_argument("--anchor-max-faces", type=int, default=4)
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--rebuild-cache", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def load_jsonl_cache(path: Path, rebuild: bool) -> dict[str, dict[str, Any]]:
    if rebuild or not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(item.get("cache_key") or "")
            if key:
                cache[key] = item
    return cache


def load_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return labels
    with path.open("r", encoding="utf-8") as fh:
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
            if not key:
                continue
            if label == "clear":
                labels.pop(key, None)
            else:
                labels[key] = item
    return labels


def default_learning_root(root: Path, target_output: Path) -> Path:
    direct = target_output / "review_learning"
    if (direct / "review_labels.jsonl").exists():
        return direct
    shared = root / "gcy_target_matches_insightface" / "review_learning"
    if (shared / "review_labels.jsonl").exists():
        return shared
    return direct


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("rel_path") or row.get("path") or "")


def parse_json_value(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def float_value(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def int_value(value: Any) -> int:
    try:
        return int(float(value or 0))
    except (TypeError, ValueError):
        return 0


def source_path(row: dict[str, Any]) -> Path:
    for key in ["path", "source_path", "decoded_path"]:
        value = str(row.get(key) or "")
        if value:
            path = Path(value)
            if path.exists():
                return path
    return Path(str(row.get("path") or ""))


def stat_key(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def clip_cache_key(path: Path, args: argparse.Namespace) -> str:
    return f"{stat_key(path)}|context_clip|{args.clip_model}|{args.clip_pretrained}|v1"


def open_pil(path: Path) -> Image.Image:
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def get_device(args: argparse.Namespace) -> str:
    if args.device != "auto":
        return args.device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def image_taken_time(path: Path) -> tuple[float, str]:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            for tag in [36867, 36868, 306]:
                value = exif.get(tag)
                if not value:
                    continue
                if isinstance(value, bytes):
                    value = value.decode("utf-8", errors="ignore")
                text = str(value).strip()
                try:
                    return datetime.strptime(text, "%Y:%m:%d %H:%M:%S").timestamp(), "exif"
                except ValueError:
                    continue
    except (OSError, UnidentifiedImageError, ValueError):
        pass
    try:
        return path.stat().st_mtime, "mtime"
    except OSError:
        return 0.0, "missing"


def event_base(row: dict[str, Any]) -> str:
    rel = str(row.get("rel_path") or "")
    parts = rel.replace("\\", "/").split("/")
    if len(parts) >= 2:
        return "/".join(parts[:2])
    return "/".join(parts[:-1]) if len(parts) > 1 else "unknown"


def add_event_ids(rows: list[dict[str, Any]], gap_hours: float) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[event_base(row)].append(row)

    gap_seconds = max(0.0, gap_hours * 3600.0)
    for base, members in groups.items():
        for row in members:
            path = source_path(row)
            image_time, time_source = image_taken_time(path) if path.exists() else (0.0, "missing")
            row["_image_time"] = image_time
            row["_time_source"] = time_source
        members.sort(key=lambda item: (float_value(item.get("_image_time")), str(item.get("rel_path") or "")))
        event_idx = 1
        previous_time: float | None = None
        for rank, row in enumerate(members):
            current = float_value(row.get("_image_time"))
            if previous_time is not None and gap_seconds > 0 and current - previous_time > gap_seconds:
                event_idx += 1
            row["_event_id"] = f"{base}#{event_idx:03d}"
            row["_event_rank"] = rank
            previous_time = current


def enrich_rows(rows: list[dict[str, str]], labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        item: dict[str, Any] = dict(row)
        key = row_key(item)
        item["_id"] = str(idx)
        item["_key"] = key
        item["_label"] = str(labels.get(key, {}).get("label") or "")
        item["_reject_reasons"] = parse_json_value(str(item.get("reject_reasons") or ""), [])
        enriched.append(item)
    return enriched


def is_clean_anchor(row: dict[str, Any], args: argparse.Namespace) -> bool:
    if float_value(row.get("best_similarity")) < args.anchor_min_similarity:
        return False
    if float_value(row.get("match_margin")) < args.anchor_min_margin:
        return False
    if min(float_value(row.get("best_face_width")), float_value(row.get("best_face_height"))) < args.anchor_min_face_side:
        return False
    if float_value(row.get("best_face_area_ratio")) < args.anchor_min_face_area_ratio:
        return False
    if int_value(row.get("face_count")) > args.anchor_max_faces:
        return False
    if str(row.get("text_heavy") or "").lower() == "true":
        return False
    if row.get("_reject_reasons"):
        return False
    return True


def is_anchor(row: dict[str, Any], args: argparse.Namespace) -> bool:
    label = str(row.get("_label") or "")
    bucket = str(row.get("bucket") or "")
    reviewed = args.anchor_source in {"reviewed", "both"} and label == "correct"
    high = args.anchor_source in {"high", "both"} and bucket == "high_confidence" and label != "wrong"
    return (reviewed or high) and is_clean_anchor(row, args)


def selected_for_scope(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.candidate_scope == "all":
        return rows
    selected: list[dict[str, Any]] = []
    for row in rows:
        label = str(row.get("_label") or "")
        if label in {"correct", "wrong"} or str(row.get("bucket") or "") == "high_confidence":
            selected.append(row)
    return selected


def restrict_all_scope_to_context_window(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.candidate_scope != "all":
        return rows

    required: set[str] = set()
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        events[str(row.get("_event_id") or "")].append(row)

    for members in events.values():
        anchors = [row for row in members if is_anchor(row, args)]
        if not anchors:
            continue
        candidates = [row for row in members if str(row.get("bucket") or "") != "high_confidence"]
        for anchor in anchors:
            required.add(anchor["_key"])
            anchor_rank = int_value(anchor.get("_event_rank"))
            for candidate in candidates:
                if args.max_anchor_rank_distance <= 0:
                    required.add(candidate["_key"])
                elif abs(int_value(candidate.get("_event_rank")) - anchor_rank) <= args.max_anchor_rank_distance:
                    required.add(candidate["_key"])
    return [row for row in rows if row["_key"] in required]


def compute_clip_embeddings(rows: list[dict[str, Any]], args: argparse.Namespace, cache_path: Path) -> dict[str, np.ndarray]:
    import torch
    import open_clip

    torch.set_num_threads(max(1, int(args.threads or 1)))
    device = get_device(args)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    embeddings: dict[str, np.ndarray] = {}
    pending: list[tuple[dict[str, Any], Path, str]] = []

    for row in rows:
        path = source_path(row)
        if not path.exists():
            continue
        try:
            key = clip_cache_key(path, args)
        except OSError:
            continue
        cached = cache.get(key)
        if cached and cached.get("embedding"):
            embeddings[row["_key"]] = np.asarray(cached["embedding"], dtype=np.float32)
        else:
            pending.append((row, path, key))

    if not pending:
        return embeddings

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device=device
    )
    model.eval()

    batch_tensors: list[Any] = []
    batch_items: list[tuple[dict[str, Any], Path, str]] = []

    def flush() -> None:
        if not batch_tensors:
            return
        with torch.no_grad():
            image_tensor = torch.stack(batch_tensors, dim=0).to(device)
            image_features = model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            arr = image_features.detach().cpu().numpy().astype(np.float32)
        for (row, path, key), emb in zip(batch_items, arr):
            embeddings[row["_key"]] = emb
            append_jsonl(
                cache_path,
                {
                    "cache_key": key,
                    "path": str(path),
                    "rel_path": row.get("rel_path", ""),
                    "embedding": [round(float(value), 6) for value in emb.tolist()],
                },
            )
        batch_tensors.clear()
        batch_items.clear()

    for item in tqdm(pending, desc="context clip embeddings"):
        row, path, _key = item
        try:
            with open_pil(path) as img:
                batch_tensors.append(preprocess(img))
                batch_items.append(item)
        except (OSError, UnidentifiedImageError, ValueError):
            continue
        if len(batch_tensors) >= args.batch_size:
            flush()
    flush()
    return embeddings


def threshold_values(args: argparse.Namespace) -> list[float]:
    values: list[float] = []
    current = args.sweep_start
    while current <= args.sweep_stop + 1e-9:
        values.append(round(current, 4))
        current += args.sweep_step
    if args.context_threshold not in values:
        values.append(round(args.context_threshold, 4))
    return sorted(set(values))


def evaluate(rows: list[dict[str, Any]], embeddings: dict[str, np.ndarray], args: argparse.Namespace) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        events[str(row.get("_event_id") or "")].append(row)

    candidate_rows: list[dict[str, Any]] = []
    event_stats = Counter()

    for event_id, members in events.items():
        anchors = [row for row in members if is_anchor(row, args) and row["_key"] in embeddings]
        candidates = [
            row
            for row in members
            if row["_key"] in embeddings
            and row not in anchors
            and str(row.get("bucket") or "") != "high_confidence"
        ]
        event_stats["events_total"] += 1
        if anchors:
            event_stats["events_with_anchor"] += 1
        if not anchors or not candidates:
            continue

        for row in candidates:
            if args.max_anchor_rank_distance > 0:
                row_rank = int_value(row.get("_event_rank"))
                nearby_anchors = [
                    anchor
                    for anchor in anchors
                    if abs(int_value(anchor.get("_event_rank")) - row_rank) <= args.max_anchor_rank_distance
                ]
            else:
                nearby_anchors = anchors
            if not nearby_anchors:
                continue
            anchor_matrix = np.vstack([embeddings[anchor["_key"]] for anchor in nearby_anchors])
            emb = embeddings[row["_key"]]
            sims = anchor_matrix @ emb
            best_idx = int(np.argmax(sims))
            best_anchor = nearby_anchors[best_idx]
            candidate_rows.append(
                {
                    "event_id": event_id,
                    "rel_path": row.get("rel_path", ""),
                    "label": row.get("_label", ""),
                    "bucket": row.get("bucket", ""),
                    "best_similarity": row.get("best_similarity", ""),
                    "match_margin": row.get("match_margin", ""),
                    "face_count": row.get("face_count", ""),
                    "screen_score": row.get("screen_score", ""),
                    "text_heavy": row.get("text_heavy", ""),
                    "reject_reasons": json.dumps(row.get("_reject_reasons") or [], ensure_ascii=False),
                    "context_similarity": round(float(sims[best_idx]), 6),
                    "anchor_count": len(nearby_anchors),
                    "best_anchor_rel_path": best_anchor.get("rel_path", ""),
                    "best_anchor_label": best_anchor.get("_label", ""),
                    "best_anchor_bucket": best_anchor.get("bucket", ""),
                    "best_anchor_similarity": best_anchor.get("best_similarity", ""),
                    "proposed_at_default": float(sims[best_idx]) >= args.context_threshold,
                }
            )

    candidate_rows.sort(key=lambda item: float_value(item.get("context_similarity")), reverse=True)
    thresholds = threshold_values(args)
    reviewed_positive_total = sum(1 for row in candidate_rows if row.get("label") == "correct")
    metrics: list[dict[str, Any]] = []
    for threshold in thresholds:
        proposed = [row for row in candidate_rows if float_value(row.get("context_similarity")) >= threshold]
        reviewed = [row for row in proposed if row.get("label") in {"correct", "wrong"}]
        correct = sum(1 for row in reviewed if row.get("label") == "correct")
        wrong = sum(1 for row in reviewed if row.get("label") == "wrong")
        precision = correct / (correct + wrong) if correct + wrong else None
        recall = correct / reviewed_positive_total if reviewed_positive_total else None
        metrics.append(
            {
                "threshold": threshold,
                "proposed": len(proposed),
                "reviewed": len(reviewed),
                "reviewed_correct": correct,
                "reviewed_wrong": wrong,
                "unlabeled": len(proposed) - len(reviewed),
                "precision_on_reviewed": precision,
                "recall_on_reviewed_correct_candidates": recall,
            }
        )

    summary = {
        **dict(event_stats),
        "candidate_scope": args.candidate_scope,
        "anchor_source": args.anchor_source,
        "event_gap_hours": args.event_gap_hours,
        "max_anchor_rank_distance": args.max_anchor_rank_distance,
        "time_source_counts": dict(Counter(str(row.get("_time_source") or "") for row in rows)),
        "context_threshold": args.context_threshold,
        "candidate_rows": len(candidate_rows),
        "candidate_rows_reviewed_correct": reviewed_positive_total,
        "candidate_rows_reviewed_wrong": sum(1 for row in candidate_rows if row.get("label") == "wrong"),
        "threshold_metrics": metrics,
    }
    return candidate_rows, summary


def main() -> int:
    args = parse_args()
    root = Path(__file__).resolve().parent
    target_output = args.target_output.resolve()
    learning_root = (
        args.learning_root.resolve()
        if args.learning_root
        else default_learning_root(root, target_output).resolve()
    )
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else target_output / "context_smoothing_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = load_labels(learning_root / "review_labels.jsonl")
    rows = enrich_rows(read_csv(target_output / "target_matches.csv"), labels)
    selected = selected_for_scope(rows, args)
    add_event_ids(selected, args.event_gap_hours)
    selected = restrict_all_scope_to_context_window(selected, args)

    cache_name = f"context_clip_{args.clip_model}_{args.clip_pretrained}_v1.jsonl".replace("/", "_")
    cache_path = target_output / ".cache" / cache_name
    embeddings = compute_clip_embeddings(selected, args, cache_path)
    candidates, summary = evaluate(selected, embeddings, args)

    fields = [
        "event_id",
        "rel_path",
        "label",
        "bucket",
        "best_similarity",
        "match_margin",
        "face_count",
        "screen_score",
        "text_heavy",
        "reject_reasons",
        "context_similarity",
        "anchor_count",
        "best_anchor_rel_path",
        "best_anchor_label",
        "best_anchor_bucket",
        "best_anchor_similarity",
        "proposed_at_default",
    ]
    write_csv(output_dir / "context_candidates.csv", candidates, fields)
    summary.update(
        {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_output": str(target_output),
            "learning_root": str(learning_root),
            "rows_loaded": len(rows),
            "rows_embedded_scope": len(selected),
            "embeddings_available": len(embeddings),
            "cache_path": str(cache_path),
            "candidates_csv": str(output_dir / "context_candidates.csv"),
        }
    )
    with (output_dir / "context_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    default_metric = None
    for item in summary["threshold_metrics"]:
        if math.isclose(float(item["threshold"]), float(args.context_threshold), abs_tol=1e-9):
            default_metric = item
            break
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if default_metric:
        print("Default threshold metric:")
        print(json.dumps(default_metric, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
