#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


FINAL_BUCKETS = {"high_confidence"}
REVIEW_CANDIDATE_BUCKETS = {"review", "low_priority_review"}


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


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("rel_path") or row.get("path") or "")


def effective_labels(labels_path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for item in read_jsonl(labels_path):
        key = str(item.get("key") or "")
        if not key:
            continue
        if item.get("label") == "clear":
            labels.pop(key, None)
        else:
            labels[key] = item
    return labels


def read_matches(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def source_from_row(row: dict[str, Any]) -> Path | None:
    for key in ["source_path", "path", "decoded_path"]:
        value = row.get(key)
        if value:
            path = Path(str(value))
            if path.exists():
                return path
    try:
        paths = json.loads(str(row.get("output_paths") or "[]"))
    except json.JSONDecodeError:
        paths = []
    for value in paths:
        path = Path(str(value))
        if path.exists():
            return path
    return None


def safe_output_name(rel_path: str, source: Path) -> str:
    digest = hashlib.sha1((rel_path or str(source)).encode("utf-8")).hexdigest()[:12]
    candidate = rel_path.replace("/", "__").replace("\\", "__") if rel_path else source.name
    candidate = "".join(ch if ch.isalnum() or ch in "._-+" else "_" for ch in candidate)
    suffix = source.suffix.lower() or Path(candidate).suffix or ".jpg"
    stem = Path(candidate).stem
    if len(stem) > 120:
        stem = stem[-120:]
    return f"{digest}__{stem}{suffix}"


def materialize(src: Path, dest: Path, action: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    if action == "hardlink":
        try:
            os.link(src, dest)
            return
        except OSError:
            pass
    shutil.copy2(src, dest)


def add_candidate(
    candidates: dict[str, dict[str, Any]],
    key: str,
    source: Path,
    rel_path: str,
    origin: str,
    bucket: str = "",
    label: str = "",
) -> None:
    existing = candidates.get(key)
    if existing and existing.get("origin") == "manual_correct":
        return
    candidates[key] = {
        "key": key,
        "source": source,
        "rel_path": rel_path,
        "origin": origin,
        "bucket": bucket,
        "label": label,
    }


def export_matches(args: argparse.Namespace) -> dict[str, Any]:
    target_output = args.target_output
    learning_root = args.learning_root
    labels = effective_labels(learning_root / "review_labels.jsonl")
    rows = read_matches(target_output / "target_matches.csv")
    candidates: dict[str, dict[str, Any]] = {}

    for row in rows:
        key = row_key(row)
        label = str((labels.get(key) or {}).get("label") or "")
        bucket = str(row.get("bucket") or "")
        src = source_from_row(row)
        if src is None:
            continue
        if label == "wrong":
            continue
        if label == "correct":
            add_candidate(candidates, key, src, str(row.get("rel_path") or key), "manual_correct", bucket, label)
            continue
        if bucket in FINAL_BUCKETS:
            add_candidate(candidates, key, src, str(row.get("rel_path") or key), "algorithm_high", bucket, label)
            continue
        if args.include_review_candidates and bucket in REVIEW_CANDIDATE_BUCKETS:
            add_candidate(candidates, key, src, str(row.get("rel_path") or key), "algorithm_review", bucket, label)

    for key, event in labels.items():
        if event.get("label") != "correct":
            continue
        src = Path(str(event.get("image_copy") or ""))
        if not src.exists():
            continue
        add_candidate(
            candidates,
            key,
            src,
            str(event.get("rel_path") or key),
            "manual_correct",
            str(event.get("bucket") or ""),
            "correct",
        )

    output = args.output
    if args.clean_output and output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, Any]] = []
    for item in sorted(candidates.values(), key=lambda value: str(value["rel_path"])):
        src = Path(item["source"])
        out_name = safe_output_name(str(item["rel_path"]), src)
        dest = output / out_name
        materialize(src, dest, args.action)
        manifest_rows.append(
            {
                "rel_path": item["rel_path"],
                "source": str(src),
                "output": str(dest),
                "origin": item["origin"],
                "bucket": item["bucket"],
                "label": item["label"],
            }
        )

    manifest_path = output / "final_matches_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["rel_path", "source", "output", "origin", "bucket", "label"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    summary = {
        "target_output": str(target_output),
        "learning_root": str(learning_root),
        "output": str(output),
        "count": len(manifest_rows),
        "include_review_candidates": args.include_review_candidates,
        "action": args.action,
    }
    (output / "final_matches_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export final target-person photos.")
    parser.add_argument("--target-output", type=Path, required=True)
    parser.add_argument("--learning-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action", choices=["hardlink", "copy"], default="hardlink")
    parser.add_argument("--include-review-candidates", action="store_true")
    parser.add_argument("--clean-output", action="store_true")
    return parser.parse_args()


def main() -> int:
    summary = export_matches(parse_args())
    print(f"Exported {summary['count']} final target images to {summary['output']}")
    print(f"Manifest: {Path(summary['output']) / 'final_matches_manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
