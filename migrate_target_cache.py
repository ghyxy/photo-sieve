#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from photo_workflow import ensure_dirs, scan_images


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Scan a moved input tree and migrate target face cache entries by content identity."
    )
    parser.add_argument("--input", type=Path, default=root / "wechat_decoded2")
    parser.add_argument("--output-cache", type=Path, default=root / "runs" / "wechat_decoded2" / "gcy_target_cache")
    parser.add_argument("--target-output", type=Path, default=root / "runs" / "wechat_decoded2" / "gcy_target_matches_hardneg")
    parser.add_argument("--source-meta", type=Path, default=root / "gcy_target_cache" / ".cache" / "image_meta.jsonl")
    parser.add_argument(
        "--source-target-cache",
        type=Path,
        default=root / "gcy_target_matches_insightface_hardneg" / ".cache" / "target_insightface_faces_v2.jsonl",
    )
    parser.add_argument("--engine", default="insightface")
    parser.add_argument("--min-face-prob", type=float, default=0.5)
    parser.add_argument("--max-side", type=int, default=1280)
    parser.add_argument("--scan-workers", type=int, default=8)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--rebuild-scan-cache", action="store_true")
    parser.add_argument("--rebuild-target-cache", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in rows:
            fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def stem_key(value: Any) -> str:
    text = str(value or "")
    if not text:
        return ""
    return Path(text.replace("\\", "/")).stem.lower()


def target_cache_key(image_cache_key: str, args: argparse.Namespace) -> str:
    return f"{image_cache_key}|target_face|{args.engine}|{args.min_face_prob}|{args.max_side}|v2"


def scan_new_input(args: argparse.Namespace) -> list[dict[str, Any]]:
    scan_args = SimpleNamespace(
        input=args.input.resolve(),
        output=args.output_cache.resolve(),
        limit=None,
        rebuild_cache=args.rebuild_scan_cache,
        no_decode_wxgf=False,
        ffmpeg=args.ffmpeg,
        scan_workers=args.scan_workers,
        ocr="off",
        mode="target-search",
        model_cache=(Path(__file__).resolve().parent / ".model_cache").resolve(),
    )
    ensure_dirs(scan_args)
    return scan_images(scan_args)


def first_index(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = str(row.get(field) or "")
        if value and value not in index:
            index[value] = row
    return index


def first_stem_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        stem = stem_key(row.get("rel_path") or row.get("path"))
        if stem and stem not in index:
            index[stem] = row
    return index


def migrate(args: argparse.Namespace, new_meta: list[dict[str, Any]]) -> dict[str, Any]:
    old_meta = read_jsonl(args.source_meta)
    old_face_cache_rows = read_jsonl(args.source_target_cache)
    old_face_cache = {
        str(item.get("cache_key") or ""): item for item in old_face_cache_rows if item.get("cache_key")
    }
    cached_old_meta = [
        row
        for row in old_meta
        if target_cache_key(str(row.get("cache_key") or ""), args) in old_face_cache
    ]
    old_by_sha = first_index(cached_old_meta, "sha256")
    old_by_stem = first_stem_index(cached_old_meta)

    target_cache_path = args.target_output / ".cache" / f"target_{args.engine}_faces_v2.jsonl"
    existing_rows = [] if args.rebuild_target_cache else read_jsonl(target_cache_path)
    migrated_by_key = {
        str(item.get("cache_key") or ""): item for item in existing_rows if item.get("cache_key")
    }
    stats: Counter[str] = Counter()

    for rec in new_meta:
        if rec.get("status") != "ok":
            stats["skip_new_not_ok"] += 1
            continue
        match = None
        sha = str(rec.get("sha256") or "")
        if sha:
            match = old_by_sha.get(sha)
            if match is not None:
                stats["match_sha256"] += 1
        if match is None:
            stem = stem_key(rec.get("rel_path") or rec.get("path"))
            match = old_by_stem.get(stem)
            if match is not None:
                stats["match_stem"] += 1
        if match is None:
            stats["miss_identity"] += 1
            continue

        old_key = target_cache_key(str(match.get("cache_key") or ""), args)
        old_item = old_face_cache.get(old_key)
        if old_item is None:
            stats["miss_old_face_cache"] += 1
            continue

        new_key = target_cache_key(str(rec.get("cache_key") or ""), args)
        new_item = dict(old_item)
        new_item["cache_key"] = new_key
        migrated_by_key[new_key] = new_item
        stats["migrated"] += 1

    write_jsonl(target_cache_path, list(migrated_by_key.values()))
    return {
        "new_images": len(new_meta),
        "old_meta_rows": len(old_meta),
        "old_meta_rows_with_face_cache": len(cached_old_meta),
        "old_face_cache_rows": len(old_face_cache_rows),
        "target_cache_path": str(target_cache_path),
        **dict(stats),
        "target_cache_rows": len(migrated_by_key),
    }


def main() -> int:
    args = parse_args()
    args.input = args.input.resolve()
    args.output_cache = args.output_cache.resolve()
    args.target_output = args.target_output.resolve()
    args.source_meta = args.source_meta.resolve()
    args.source_target_cache = args.source_target_cache.resolve()

    new_meta = scan_new_input(args)
    summary = migrate(args, new_meta)
    summary_path = args.target_output / ".cache" / "cache_migration_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
