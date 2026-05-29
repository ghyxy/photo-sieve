from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def stat_key(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe_row = dict(row)
            for key, value in list(safe_row.items()):
                if isinstance(value, (dict, list)):
                    safe_row[key] = json.dumps(value, ensure_ascii=False)
            writer.writerow(safe_row)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def parse_json_value(value: str | None, fallback: Any) -> Any:
    if not value:
        return fallback
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return fallback


def load_jsonl_cache(path: Path, rebuild: bool) -> dict[str, dict[str, Any]]:
    if rebuild or not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[warn] skipped malformed cache line {path}:{line_no}: {exc}", file=sys.stderr)
                continue
            key = item.get("cache_key")
            if key:
                cache[key] = item
    return cache


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[warn] skipped malformed jsonl line {path}:{line_no}: {exc}", file=sys.stderr)
    return rows


class JsonlWriter:
    def __init__(self, path: Path):
        self.path = path
        self._fh: Any = None

    def __enter__(self) -> "JsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def write(self, item: dict[str, Any]) -> None:
        if self._fh is None:
            raise RuntimeError("JsonlWriter is not open")
        self._fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")


def append_jsonl(path: Path, item: dict[str, Any]) -> None:
    with JsonlWriter(path) as writer:
        writer.write(item)


def reset_cache_file(path: Path, rebuild: bool) -> None:
    if rebuild and path.exists():
        path.unlink()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def open_pil(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def safe_output_name(
    rel_path: str,
    max_len: int = 180,
    digest_len: int = 12,
    digest_sep: str = "_",
    stem_tail: int = 120,
) -> str:
    candidate = rel_path.replace("/", "__").replace("\\", "__")
    candidate = "".join(ch if ch.isalnum() or ch in "._-+" else "_" for ch in candidate)
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:digest_len]
    suffix = Path(candidate).suffix
    stem = Path(candidate).stem[-stem_tail:]
    return f"{digest}{digest_sep}{stem}{suffix}"


def materialize(src: Path, dest: Path, action: str = "hardlink", replace: bool = False) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if not replace:
            return
        dest.unlink()
    if action == "hardlink":
        try:
            os.link(src, dest)
            return
        except OSError:
            pass
    shutil.copy2(src, dest)


def row_key(row: dict[str, Any]) -> str:
    return str(row.get("rel_path") or row.get("path") or "")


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


def image_files(root: Path, supported_exts: set[str] | None = None) -> list[Path]:
    exts = supported_exts or SUPPORTED_EXTS
    if not root or not root.exists():
        return []
    return [path for path in sorted(root.rglob("*")) if path.is_file() and path.suffix.lower() in exts]
