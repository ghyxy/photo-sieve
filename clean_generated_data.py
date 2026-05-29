#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONFIRM_TEXT = "DELETE_GENERATED_DATA"


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (ROOT / path).resolve()


def safe_to_delete(path: Path) -> bool:
    try:
        path.relative_to(ROOT.resolve())
    except ValueError:
        return False
    if path == ROOT.resolve():
        return False
    protected = {
        ROOT / ".git",
        ROOT / ".photo_env",
        ROOT / ".model_cache",
    }
    return path not in {item.resolve() for item in protected}


def unique_existing(paths: list[Path]) -> list[Path]:
    seen: set[Path] = set()
    result: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        result.append(resolved)
    result.sort(key=lambda item: len(item.parts), reverse=True)
    return result


def build_targets(args: argparse.Namespace) -> list[Path]:
    paths = [
        resolve_path(args.output_root),
        resolve_path(args.learning_root),
        resolve_path(args.final_output),
        resolve_path(args.broad_output),
    ]
    if args.include_legacy:
        paths.extend(
            [
                resolve_path("gcy_target_matches_insightface"),
                resolve_path("gcy_target_matches"),
                resolve_path("gcy_target_cache"),
                resolve_path("target_face_matches"),
                resolve_path("photo_workflow_output"),
            ]
        )
    return unique_existing(paths)


def clean(args: argparse.Namespace) -> int:
    targets = build_targets(args)
    if args.confirm != CONFIRM_TEXT and not args.dry_run:
        print(f"Refusing to delete. Re-run with --confirm {CONFIRM_TEXT}")
        print("Planned targets:")
        for target in targets:
            print(f"  {target}")
        return 2

    deleted = 0
    for target in targets:
        if not safe_to_delete(target):
            print(f"[skip] unsafe path: {target}")
            continue
        if args.dry_run:
            print(f"[dry-run] would delete {target}")
            continue
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
        deleted += 1
        print(f"[deleted] {target}")
    print(f"Deleted targets: {deleted}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean generated workflow data for a fresh run.")
    parser.add_argument("--output-root", type=Path, default=Path("runs/wechat_decoded2"))
    parser.add_argument("--learning-root", type=Path, default=Path("gcy_target_matches_insightface/review_learning"))
    parser.add_argument("--final-output", type=Path, default=Path("runs/wechat_decoded2/final_matches"))
    parser.add_argument("--broad-output", type=Path, default=Path("photo_workflow_output"))
    parser.add_argument("--include-legacy", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm", default="")
    return parser.parse_args()


def main() -> int:
    return clean(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
