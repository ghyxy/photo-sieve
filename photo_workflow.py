#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, ImageFile, ImageOps, UnidentifiedImageError
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
WXGF_EXTS = {".hevc"}

CATEGORIES = [
    "family_photo",
    "baby_photo",
    "work_screenshot",
    "meme",
    "random_internet_image",
    "chess",
]

FINAL_CATEGORIES = CATEGORIES + ["unknown"]

PROMPTS = {
    "family_photo": [
        "a family photo",
        "a family portrait",
        "a photo of parents and children",
        "a casual photo of relatives together",
        "a real-life family snapshot",
        "a group photo of family members indoors or outdoors",
    ],
    "baby_photo": [
        "a baby photo",
        "a photo of an infant",
        "a close-up photo of a baby",
        "a photo of a baby or toddler",
        "a real-life photo of a young child or baby",
        "a parent holding a baby",
    ],
    "work_screenshot": [
        "a work screenshot",
        "a screenshot of a computer screen with text",
        "a presentation slide or work document screenshot",
        "a spreadsheet or office software screenshot",
        "a mobile screenshot of a chat, app, document, or web page",
        "a screenshot containing Chinese text or user interface elements",
    ],
    "meme": [
        "a meme image",
        "an internet meme with text",
        "a funny reaction image",
        "a humorous image macro",
        "a sticker or reaction image from a messaging app",
        "a funny Chinese meme or emoji image",
    ],
    "random_internet_image": [
        "a random internet image",
        "a downloaded image from the internet",
        "a generic web image or illustration",
        "a non-person image from the internet",
        "a product image, food photo, scenery photo, QR code, poster, or advertisement",
        "an image shared from the web that is not a family, baby, work screenshot, meme, or chess image",
    ],
    "chess": [
        "a chess board",
        "a chess game",
        "a chess puzzle screenshot",
        "chess pieces on a board",
        "a screenshot of a chess app or chess analysis board",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate, classify, and organize WeChat decoded photos."
    )
    default_root = Path(__file__).resolve().parent
    parser.add_argument("--input", default=default_root / "wechat_decoded", type=Path)
    parser.add_argument(
        "--output", default=default_root / "photo_workflow_output", type=Path
    )
    parser.add_argument("--model-cache", default=default_root / ".model_cache", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="Process first N files only.")
    parser.add_argument("--action", choices=["hardlink", "copy"], default="hardlink")
    parser.add_argument("--dry-run", action="store_true", help="Do not create file links/copies.")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--no-decode-wxgf", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--phash-threshold", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    parser.add_argument("--scan-workers", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--clip-model", default="ViT-B-32")
    parser.add_argument("--clip-pretrained", default="openai")
    parser.add_argument("--unknown-prob", type=float, default=0.28)
    parser.add_argument("--unknown-margin", type=float, default=0.015)
    parser.add_argument("--unknown-sim", type=float, default=0.16)
    parser.add_argument("--accept-strong-sim", type=float, default=0.22)
    parser.add_argument("--accept-ratio", type=float, default=1.30)
    parser.add_argument("--ocr", choices=["off", "candidates", "all"], default="off")
    parser.add_argument("--ocr-min-text-chars", type=int, default=18)
    parser.add_argument("--no-face-cluster", action="store_true")
    parser.add_argument("--face-eps", type=float, default=0.25)
    parser.add_argument("--face-min-samples", type=int, default=2)
    parser.add_argument("--face-min-prob", type=float, default=0.90)
    parser.add_argument("--face-max-side", type=int, default=1280)
    parser.add_argument("--contact-sheet-samples", type=int, default=20)
    parser.add_argument("--mode", choices=["workflow", "target-search"], default="workflow")
    parser.add_argument("--target-face-dir", default=None, type=Path)
    parser.add_argument("--target-output", default=default_root / "target_face_matches", type=Path)
    parser.add_argument("--target-name", default="target_baby")
    parser.add_argument("--target-high-threshold", type=float, default=0.56)
    parser.add_argument("--target-review-threshold", type=float, default=0.48)
    parser.add_argument("--target-reference-percentile", type=float, default=10.0)
    parser.add_argument("--target-max-side", type=int, default=1280)
    parser.add_argument("--target-engine", choices=["facenet", "insightface"], default="insightface")
    parser.add_argument("--target-face-min-prob", type=float, default=None)
    parser.add_argument("--target-insightface-det-size", type=int, default=640)
    parser.add_argument("--target-negative-face-dir", default=None, type=Path)
    parser.add_argument("--target-negative-margin", type=float, default=0.06)
    parser.add_argument("--target-negative-veto-margin", type=float, default=0.0)
    parser.add_argument("--target-negative-veto-min-similarity", type=float, default=0.50)
    parser.add_argument("--target-score-mode", choices=["max", "topk_quality"], default="topk_quality")
    parser.add_argument("--target-positive-top-k", type=int, default=5)
    parser.add_argument("--target-topk-blend", type=float, default=0.35)
    parser.add_argument("--target-quality-penalty", type=float, default=0.03)
    parser.add_argument("--target-low-priority-min-score", type=float, default=0.52)
    parser.add_argument("--target-low-priority-min-quality", type=float, default=0.40)
    parser.add_argument("--target-low-priority-max-negative-gap", type=float, default=0.04)
    parser.add_argument("--target-low-priority-text-min-quality", type=float, default=0.70)
    parser.add_argument("--target-low-priority-max-faces", type=int, default=8)
    parser.add_argument("--target-min-face-side-high", type=float, default=90.0)
    parser.add_argument("--target-min-face-area-ratio-high", type=float, default=0.006)
    parser.add_argument("--target-max-screen-score-high", type=float, default=0.22)
    parser.add_argument("--target-screen-review-threshold", type=float, default=0.16)
    parser.add_argument("--target-max-faces-high", type=int, default=4)
    return parser.parse_args()


def ensure_dirs(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / ".cache").mkdir(parents=True, exist_ok=True)
    (args.output / ".cache" / "decoded_wxgf").mkdir(parents=True, exist_ok=True)
    args.model_cache.mkdir(parents=True, exist_ok=True)


def stat_key(path: Path) -> str:
    st = path.stat()
    return f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}"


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


def merge_stage_result(rec: dict[str, Any], item: dict[str, Any]) -> None:
    rec.update({key: value for key, value in item.items() if key != "cache_key"})


def reset_cache_file(path: Path, rebuild: bool) -> None:
    if rebuild and path.exists():
        path.unlink()


def write_progress(args: argparse.Namespace, stage: str, done: int, total: int) -> None:
    progress = {
        "stage": stage,
        "done": done,
        "total": total,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path = args.output / "progress.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(progress, fh, ensure_ascii=False, indent=2)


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


def resize_for_analysis(img: Image.Image, max_side: int = 1024) -> Image.Image:
    w, h = img.size
    scale = max(w, h) / max_side
    if scale <= 1:
        return img
    return img.resize((max(1, int(w / scale)), max(1, int(h / scale))), Image.Resampling.LANCZOS)


def phash64(img: Image.Image) -> tuple[str, int]:
    gray = img.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = cv2.dct(arr)
    block = dct[:8, :8].copy()
    coeffs = block.flatten()
    median = np.median(coeffs[1:])
    bits = coeffs > median
    value = 0
    for idx, bit in enumerate(bits):
        if bool(bit):
            value |= 1 << idx
    return f"{value:016x}", value


def blur_score(img: Image.Image) -> float:
    small = resize_for_analysis(img, 1024)
    gray = np.asarray(small.convert("L"))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def screen_score(img: Image.Image) -> float:
    small = resize_for_analysis(img, 720)
    rgb = np.asarray(small)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = float(np.mean(edges > 0))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)
    text_mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 21, 12
    )
    contours, _ = cv2.findContours(text_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    small_components = 0
    area = max(1, gray.shape[0] * gray.shape[1])
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        c_area = w * h
        if 6 <= w <= 180 and 4 <= h <= 80 and 8 <= c_area <= area * 0.02:
            small_components += 1
    component_score = min(1.0, small_components / 250.0)
    return float(edge_ratio * (1.25 - min(sat_mean, 1.0)) + component_score * 0.25)


def first_bytes(path: Path, n: int = 8) -> bytes:
    with path.open("rb") as fh:
        return fh.read(n)


def decode_wxgf_to_jpeg(src: Path, dest: Path, ffmpeg: str) -> tuple[bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, ""
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-skip_initial_bytes",
        "4",
        "-i",
        str(src),
        "-frames:v",
        "1",
        "-f",
        "image2",
        str(dest),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if result.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
        return False, (result.stderr or result.stdout or f"ffmpeg exited {result.returncode}").strip()
    return True, ""


def collect_files(input_dir: Path, output_dir: Path, limit: int | None) -> list[Path]:
    output_resolved = output_dir.resolve()
    files: list[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if not path.is_file():
            continue
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if output_resolved in resolved.parents:
            continue
        suffix = path.suffix.lower()
        if suffix in SUPPORTED_EXTS or suffix in WXGF_EXTS:
            files.append(path)
            if limit is not None and len(files) >= limit:
                break
    return files


def process_single_image(
    path_text: str,
    input_text: str,
    needs_screen_score: bool,
    decode_wxgf: bool,
    decoded_dir_text: str,
    ffmpeg: str,
) -> dict[str, Any]:
    path = Path(path_text)
    input_dir = Path(input_text)
    suffix = path.suffix.lower()
    rel_path = str(path.relative_to(input_dir))
    record: dict[str, Any] = {
        "cache_key": stat_key(path),
        "path": str(path),
        "source_path": str(path),
        "rel_path": rel_path,
        "source_rel_path": rel_path,
        "suffix": suffix,
        "original_suffix": suffix,
        "decoded_path": "",
        "decoded_error": "",
        "size_bytes": path.stat().st_size,
        "mtime_ns": path.stat().st_mtime_ns,
        "status": "pending",
        "unsupported_reason": "",
        "error": "",
    }

    try:
        record["sha256"] = sha256_file(path)
    except OSError as exc:
        record["status"] = "read_error"
        record["error"] = str(exc)
        return record

    if suffix in WXGF_EXTS:
        header = first_bytes(path, 4)
        if header != b"wxgf":
            record["status"] = "unsupported"
            record["unsupported_reason"] = "unsupported_hevc"
            return record
        if not decode_wxgf:
            record["status"] = "unsupported"
            record["unsupported_reason"] = "unsupported_wxgf_hevc"
            return record
        decoded_path = Path(decoded_dir_text) / f"{record['sha256']}.jpg"
        ok, error = decode_wxgf_to_jpeg(path, decoded_path, ffmpeg)
        if not ok:
            record["status"] = "unsupported"
            record["unsupported_reason"] = "wxgf_decode_failed"
            record["decoded_error"] = error
            return record
        record["path"] = str(decoded_path)
        record["decoded_path"] = str(decoded_path)
        record["rel_path"] = str(Path(rel_path).with_suffix(".jpg"))
        record["suffix"] = ".jpg"
        path = decoded_path

    try:
        with open_pil(path) as img:
            record["width"], record["height"] = img.size
            phex, pint = phash64(img)
            record["phash"] = phex
            record["phash_int"] = pint
            record["blur_score"] = blur_score(img)
            record["screen_score"] = screen_score(img) if needs_screen_score else None
            record["status"] = "ok"
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        record["status"] = "decode_error"
        record["error"] = str(exc)
    return record


def scan_images(args: argparse.Namespace) -> list[dict[str, Any]]:
    cache_path = args.output / ".cache" / "image_meta.jsonl"
    reset_cache_file(cache_path, args.rebuild_cache)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    files = collect_files(args.input, args.output, args.limit)
    records: list[dict[str, Any]] = []
    needs_screen_score = args.ocr != "off" or args.mode == "target-search"
    pending: list[Path] = []

    for path in tqdm(files, desc="scan cache"):
        key = stat_key(path)
        cached = cache.get(key)
        if cached:
            missing_decoded = cached.get("decoded_path") and not Path(cached["decoded_path"]).exists()
            missing_screen = needs_screen_score and cached.get("screen_score") is None
            if not missing_decoded and not missing_screen:
                records.append(cached)
                continue
        pending.append(path)

    worker_count = max(1, int(args.scan_workers or 1))
    decoded_dir = args.output / ".cache" / "decoded_wxgf"
    decode_wxgf = not args.no_decode_wxgf
    if pending and worker_count > 1:
        with ProcessPoolExecutor(max_workers=worker_count) as pool, JsonlWriter(cache_path) as cache_writer:
            futures = [
                (
                    path,
                    pool.submit(
                        process_single_image,
                        str(path),
                        str(args.input),
                        needs_screen_score,
                        decode_wxgf,
                        str(decoded_dir),
                        args.ffmpeg,
                    ),
                )
                for path in pending
            ]
            for idx, (path, future) in enumerate(tqdm(futures, desc="scan/hash/phash"), start=1):
                try:
                    record = future.result()
                except Exception as exc:
                    try:
                        rel_path = str(path.relative_to(args.input))
                    except ValueError:
                        rel_path = path.name
                    record = {
                        "cache_key": stat_key(path),
                        "path": str(path),
                        "source_path": str(path),
                        "rel_path": rel_path,
                        "status": "worker_error",
                        "error": str(exc),
                    }
                    print(f"[warn] scan worker failed for {path}: {exc}", file=sys.stderr)
                cache_writer.write(record)
                records.append(record)
                if idx % 100 == 0:
                    write_progress(args, "scan", len(records), len(files))
    else:
        with JsonlWriter(cache_path) as cache_writer:
            for idx, path in enumerate(tqdm(pending, desc="scan/hash/phash"), start=1):
                record = process_single_image(
                    str(path),
                    str(args.input),
                    needs_screen_score,
                    decode_wxgf,
                    str(decoded_dir),
                    args.ffmpeg,
                )
                cache_writer.write(record)
                records.append(record)
                if idx % 100 == 0:
                    write_progress(args, "scan", len(records), len(files))

    write_progress(args, "scan", len(records), len(files))

    return records


def _process_single_image_star(item: tuple[str, str, bool, bool, str, str]) -> dict[str, Any]:
    return process_single_image(*item)


class DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


class BKNode:
    def __init__(self, value: int, index: int) -> None:
        self.value = value
        self.index = index
        self.children: dict[int, "BKNode"] = {}


class BKTree:
    def __init__(self) -> None:
        self.root: BKNode | None = None

    @staticmethod
    def dist(a: int, b: int) -> int:
        return int((a ^ b).bit_count())

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = BKNode(value, index)
            return
        node = self.root
        while True:
            d = self.dist(value, node.value)
            child = node.children.get(d)
            if child is None:
                node.children[d] = BKNode(value, index)
                return
            node = child

    def query(self, value: int, threshold: int) -> list[int]:
        if self.root is None:
            return []
        out: list[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            d = self.dist(value, node.value)
            if d <= threshold:
                out.append(node.index)
            lo, hi = d - threshold, d + threshold
            for edge_dist, child in node.children.items():
                if lo <= edge_dist <= hi:
                    stack.append(child)
        return out


def record_quality(record: dict[str, Any]) -> tuple[int, float, int]:
    area = int(record.get("width") or 0) * int(record.get("height") or 0)
    blur = float(record.get("blur_score") or 0.0)
    size = int(record.get("size_bytes") or 0)
    return area, blur, size


def dedupe(records: list[dict[str, Any]], threshold: int) -> None:
    ok_indices = [idx for idx, rec in enumerate(records) if rec.get("status") == "ok"]
    dsu = DSU(len(records))

    by_sha: dict[str, int] = {}
    for idx in ok_indices:
        sha = records[idx].get("sha256")
        if not sha:
            continue
        prev = by_sha.get(sha)
        if prev is None:
            by_sha[sha] = idx
        else:
            dsu.union(prev, idx)

    tree = BKTree()
    for idx in ok_indices:
        phash_int = records[idx].get("phash_int")
        if phash_int is None:
            continue
        for match_idx in tree.query(int(phash_int), threshold):
            dsu.union(idx, match_idx)
        tree.add(int(phash_int), idx)

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in ok_indices:
        groups[dsu.find(idx)].append(idx)

    group_num = 1
    for members in sorted(groups.values(), key=lambda m: min(records[i]["rel_path"] for i in m)):
        canonical_idx = max(members, key=lambda i: record_quality(records[i]))
        group_id = f"dup_{group_num:06d}"
        group_num += 1
        canonical_rel = records[canonical_idx]["rel_path"]
        for idx in members:
            records[idx]["duplicate_group"] = group_id
            records[idx]["is_canonical"] = idx == canonical_idx
            records[idx]["duplicate_of"] = "" if idx == canonical_idx else canonical_rel

    for rec in records:
        if rec.get("status") != "ok":
            rec["duplicate_group"] = ""
            rec["is_canonical"] = False
            rec["duplicate_of"] = ""


def build_text_features(model: Any, tokenizer: Any, device: str) -> tuple[Any, list[str]]:
    import torch

    all_prompts: list[str] = []
    prompt_counts: list[int] = []
    for category in CATEGORIES:
        prompts = PROMPTS[category]
        all_prompts.extend(prompts)
        prompt_counts.append(len(prompts))

    with torch.no_grad():
        tokens = tokenizer(all_prompts).to(device)
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        class_features = []
        offset = 0
        for count in prompt_counts:
            feat = features[offset : offset + count].mean(dim=0)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            class_features.append(feat)
            offset += count
        class_features_tensor = torch.stack(class_features, dim=0)
    return class_features_tensor, CATEGORIES


def softmax(values: np.ndarray) -> np.ndarray:
    values = values - np.max(values)
    exp = np.exp(values)
    return exp / np.sum(exp)


def get_torch_device(args: argparse.Namespace) -> str:
    import torch

    if args.device == "cpu":
        return "cpu"
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def decide_from_clip(
    scores: dict[str, float],
    probs: dict[str, float],
    args: argparse.Namespace,
) -> tuple[str, str, float, float, float]:
    ordered = sorted(CATEGORIES, key=lambda c: scores[c], reverse=True)
    top = ordered[0]
    second = ordered[1]
    top_sim = float(scores[top])
    margin = float(scores[top] - scores[second])
    prob = float(probs[top])
    second_sim = float(scores[second])
    reason = "clip"
    label = top
    strong_relative = top_sim > args.accept_strong_sim and top_sim > second_sim * args.accept_ratio
    if not strong_relative and (
        prob < args.unknown_prob or margin < args.unknown_margin or top_sim < args.unknown_sim
    ):
        label = "unknown"
        reason = "low_clip_confidence"
    return label, reason, prob, margin, top_sim


def apply_final_category(rec: dict[str, Any], args: argparse.Namespace) -> None:
    label = rec.get("clip_label") or "unknown"
    reason = rec.get("clip_reason") or "clip"
    ocr_chars = int(rec.get("ocr_chars") or 0)
    ocr_blocks = int(rec.get("ocr_blocks") or 0)
    screen = float(rec.get("screen_score") or 0.0)
    screenish = is_screenish(rec)
    clip_label = rec.get("clip_top_label") or rec.get("clip_label") or "unknown"
    clip_prob = float(rec.get("clip_confidence") or 0.0)

    if clip_label == "chess" and clip_prob >= 0.25:
        label = "chess"
        reason = "clip_chess"
    elif clip_label == "meme" and clip_prob >= 0.32:
        label = "meme"
        reason = "clip_meme"
    elif (
        ocr_chars >= args.ocr_min_text_chars
        and ocr_blocks >= 4
        and label not in {"baby_photo", "family_photo", "meme", "chess"}
        and (
            screenish
            or rec.get("suffix") == ".png"
            or (screen >= 0.35 and clip_label == "work_screenshot")
        )
    ):
        label = "work_screenshot"
        reason = "ocr_screen"
    elif (
        label == "unknown"
        and clip_label == "work_screenshot"
        and ocr_chars >= 12
        and ocr_blocks >= 3
    ):
        label = "work_screenshot"
        reason = "clip_ocr_screen"

    rec["final_category"] = label
    rec["final_reason"] = reason


def classify_with_clip(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    import torch
    import open_clip

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)

    cache_name = f"clip_{args.clip_model}_{args.clip_pretrained}_v2.jsonl".replace("/", "_")
    cache_path = args.output / ".cache" / cache_name
    reset_cache_file(cache_path, args.rebuild_cache)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    device = get_torch_device(args)
    if device == "cuda":
        torch.backends.cudnn.benchmark = True

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.clip_model)
    text_features, categories = build_text_features(model, tokenizer, device)

    targets = [
        rec
        for rec in records
        if rec.get("status") == "ok" and rec.get("is_canonical") is True
    ]

    batch_tensors: list[Any] = []
    batch_records: list[dict[str, Any]] = []

    def flush_batch() -> None:
        if not batch_tensors:
            return
        nonlocal batch_records
        with torch.no_grad():
            image_tensor = torch.stack(batch_tensors, dim=0).to(device)
            image_features = model.encode_image(image_tensor)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            sims = (image_features @ text_features.T).cpu().numpy()
        for rec, sim in zip(batch_records, sims):
            probs_arr = softmax(sim * 100.0)
            scores = {cat: float(sim[idx]) for idx, cat in enumerate(categories)}
            probs = {cat: float(probs_arr[idx]) for idx, cat in enumerate(categories)}
            top_label = max(categories, key=lambda c: scores[c])
            label, reason, prob, margin, top_sim = decide_from_clip(scores, probs, args)
            result = {
                "cache_key": clip_cache_key(rec, args),
                "clip_scores": scores,
                "clip_probs": probs,
                "clip_top_label": top_label,
                "clip_label": label,
                "clip_reason": reason,
                "clip_confidence": prob,
                "clip_margin": margin,
                "clip_top_sim": top_sim,
            }
            merge_stage_result(rec, result)
            apply_final_category(rec, args)
            cache_writer.write(result)
        batch_tensors.clear()
        batch_records = []

    with JsonlWriter(cache_path) as cache_writer:
        for rec in tqdm(targets, desc="openclip classify"):
            cached = cache.get(clip_cache_key(rec, args))
            if cached:
                merge_stage_result(rec, cached)
                apply_final_category(rec, args)
                continue
            try:
                with open_pil(Path(rec["path"])) as img:
                    batch_tensors.append(preprocess(img))
                    batch_records.append(rec)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                rec["clip_label"] = "unknown"
                rec["clip_reason"] = "clip_decode_error"
                rec["clip_error"] = str(exc)
                rec["final_category"] = "unknown"
                rec["final_reason"] = "clip_decode_error"
                continue
            if len(batch_tensors) >= args.batch_size:
                flush_batch()
        flush_batch()

    for rec in records:
        if rec.get("status") == "ok" and rec.get("is_canonical") is not True:
            rec["final_category"] = "duplicate"
            rec["final_reason"] = "duplicate"
        elif rec.get("status") != "ok":
            rec["final_category"] = "unknown"
            rec["final_reason"] = rec.get("unsupported_reason") or rec.get("status") or "unknown"


def clip_cache_key(rec: dict[str, Any], args: argparse.Namespace) -> str:
    return (
        f"{rec['cache_key']}|clip|{args.clip_model}|{args.clip_pretrained}|"
        f"{args.unknown_prob}|{args.unknown_margin}|{args.unknown_sim}|v2"
    )


def is_screenish(rec: dict[str, Any]) -> bool:
    width = int(rec.get("width") or 0)
    height = int(rec.get("height") or 0)
    if width <= 0 or height <= 0:
        return False
    ratio = max(width, height) / max(1, min(width, height))
    return ratio >= 1.55 and max(width, height) >= 900


def needs_ocr(rec: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.ocr == "off":
        return False
    if rec.get("status") != "ok" or rec.get("is_canonical") is not True:
        return False
    if args.ocr == "all":
        return True
    clip_top = rec.get("clip_top_label") or rec.get("clip_label")
    clip_label = rec.get("clip_label")
    screen = float(rec.get("screen_score") or 0.0)
    suffix = rec.get("suffix")
    screenish = is_screenish(rec)
    if suffix == ".png" and (screenish or screen >= 0.12 or clip_top in {"work_screenshot", "meme"}):
        return True
    if clip_top == "work_screenshot" and screenish and (clip_label == "unknown" or screen >= 0.25):
        return True
    if clip_top == "meme" and screenish and screen >= 0.25:
        return True
    return False


def run_ocr(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.ocr == "off":
        for rec in records:
            if rec.get("status") == "ok" and rec.get("is_canonical") is True:
                apply_final_category(rec, args)
        return

    from rapidocr_onnxruntime import RapidOCR

    cache_path = args.output / ".cache" / "ocr_rapidocr_v1.jsonl"
    reset_cache_file(cache_path, args.rebuild_cache)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    ocr = RapidOCR()

    targets = [rec for rec in records if needs_ocr(rec, args)]
    with JsonlWriter(cache_path) as cache_writer:
        for rec in tqdm(targets, desc="rapidocr"):
            key = f"{rec['cache_key']}|rapidocr|v1"
            cached = cache.get(key)
            if cached:
                merge_stage_result(rec, cached)
                apply_final_category(rec, args)
                continue
            result = {
                "cache_key": key,
                "ocr_chars": 0,
                "ocr_blocks": 0,
                "ocr_text_sample": "",
                "ocr_error": "",
            }
            try:
                data = np.fromfile(rec["path"], dtype=np.uint8)
                img = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("cv2.imdecode returned None")
                ocr_result, _ = ocr(img)
                texts = []
                if ocr_result:
                    for item in ocr_result:
                        if len(item) >= 2 and item[1]:
                            texts.append(str(item[1]))
                result["ocr_blocks"] = len(texts)
                result["ocr_chars"] = sum(len(t) for t in texts)
                result["ocr_text_sample"] = " ".join(texts[:8])[:300]
            except Exception as exc:  # OCR should not stop the workflow.
                result["ocr_error"] = str(exc)
            merge_stage_result(rec, result)
            apply_final_category(rec, args)
            cache_writer.write(result)

    for rec in records:
        if rec.get("status") == "ok" and rec.get("is_canonical") is True:
            apply_final_category(rec, args)


def downscale_for_face(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    scale = max(w, h) / max_side
    if scale <= 1:
        return img
    return img.resize((max(1, int(w / scale)), max(1, int(h / scale))), Image.Resampling.LANCZOS)


def run_face_clustering(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.no_face_cluster:
        return

    baby_records = [
        rec
        for rec in records
        if rec.get("status") == "ok"
        and rec.get("is_canonical") is True
        and rec.get("final_category") == "baby_photo"
    ]
    if not baby_records:
        return

    import torch
    from facenet_pytorch import InceptionResnetV1, MTCNN
    from sklearn.cluster import DBSCAN

    os.environ.setdefault("TORCH_HOME", str(args.model_cache / "torch"))
    torch.set_num_threads(args.threads)
    device = get_torch_device(args)
    mtcnn = MTCNN(keep_all=True, image_size=160, device=device)
    resnet = InceptionResnetV1(pretrained="vggface2", device=device).eval()

    cache_path = args.output / ".cache" / "facenet_vggface2_all_faces_v2.jsonl"
    reset_cache_file(cache_path, args.rebuild_cache)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    embeddings: list[np.ndarray] = []
    embedding_refs: list[tuple[dict[str, Any], int]] = []

    with JsonlWriter(cache_path) as cache_writer:
        for rec in tqdm(baby_records, desc="baby face embedding"):
            key = (
                f"{rec['cache_key']}|facenet_vggface2|all_faces|"
                f"{args.face_max_side}|{args.face_min_prob}|v2"
            )
            cached = cache.get(key)
            if cached:
                merge_stage_result(rec, cached)
                for face_idx, item in enumerate(cached.get("face_embeddings") or []):
                    embeddings.append(np.asarray(item, dtype=np.float32))
                    embedding_refs.append((rec, face_idx))
                continue

            result = {
                "cache_key": key,
                "face_status": "pending",
                "face_count": 0,
                "face_valid_count": 0,
                "face_prob": 0.0,
                "face_probs": [],
                "face_boxes": [],
                "face_embedding": [],
                "face_embeddings": [],
                "face_error": "",
            }
            try:
                with open_pil(Path(rec["path"])) as img:
                    face_img = downscale_for_face(img, args.face_max_side)
                    boxes, probs = mtcnn.detect(face_img)
                    if boxes is None or probs is None or len(boxes) == 0:
                        result["face_status"] = "no_face"
                    else:
                        valid = [
                            idx
                            for idx, prob in enumerate(probs)
                            if prob is not None and float(prob) >= args.face_min_prob
                        ]
                        result["face_count"] = int(len(boxes))
                        if not valid:
                            result["face_status"] = "low_confidence_face"
                        else:
                            selected_boxes = np.asarray([boxes[idx] for idx in valid])
                            faces = mtcnn.extract(face_img, selected_boxes, None)
                            if faces is None or len(faces) == 0:
                                result["face_status"] = "extract_failed"
                            else:
                                face_tensor = faces
                                if face_tensor.ndim == 3:
                                    face_tensor = face_tensor.unsqueeze(0)
                                with torch.no_grad():
                                    embs = resnet(face_tensor.to(device)).cpu().numpy().astype(np.float32)
                                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                                embs = embs / np.maximum(norms, 1e-12)
                                selected_probs = [float(probs[idx]) for idx in valid]
                                result["face_status"] = "ok"
                                result["face_valid_count"] = int(len(valid))
                                result["face_prob"] = float(max(selected_probs))
                                result["face_probs"] = selected_probs
                                result["face_boxes"] = selected_boxes.astype(float).tolist()
                                result["face_embedding"] = embs[0].tolist()
                                result["face_embeddings"] = [emb.tolist() for emb in embs]
                                for face_idx, emb in enumerate(embs):
                                    embeddings.append(emb)
                                    embedding_refs.append((rec, face_idx))
            except Exception as exc:
                result["face_status"] = "face_error"
                result["face_error"] = str(exc)

            merge_stage_result(rec, result)
            cache_writer.write(result)

    if embeddings:
        matrix = np.vstack(embeddings)
        labels = DBSCAN(
            eps=args.face_eps,
            min_samples=max(1, args.face_min_samples),
            metric="cosine",
        ).fit_predict(matrix)
        counts = Counter(int(label) for label in labels if int(label) != -1)
        ordered_labels = [label for label, _ in counts.most_common()]
        label_map = {label: f"baby_face_{idx + 1:03d}" for idx, label in enumerate(ordered_labels)}
        for (rec, face_idx), label in zip(embedding_refs, labels):
            cluster = label_map.get(int(label), "face_noise")
            rec.setdefault("_face_cluster_items", []).append(
                {"face_index": face_idx, "cluster": cluster}
            )

    for rec in baby_records:
        items = rec.get("_face_cluster_items") or []
        if items:
            clusters = sorted({item["cluster"] for item in items})
            rec["face_clusters"] = clusters
            rec["face_cluster"] = clusters[0]
        else:
            status = rec.get("face_status") or "no_face"
            rec["face_clusters"] = []
            rec["face_cluster"] = status if status != "ok" else "unclustered"


def safe_output_name(rel_path: str) -> str:
    candidate = rel_path.replace("/", "__").replace("\\", "__")
    candidate = "".join(ch if ch.isalnum() or ch in "._-+" else "_" for ch in candidate)
    if len(candidate) <= 180:
        return candidate
    digest = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()[:12]
    suffix = Path(candidate).suffix
    stem = Path(candidate).stem[-120:]
    return f"{digest}_{stem}{suffix}"


def materialize(src: Path, dest: Path, action: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    if action == "hardlink":
        try:
            os.link(src, dest)
            return
        except OSError:
            shutil.copy2(src, dest)
            return
    shutil.copy2(src, dest)


def place_outputs(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.dry_run:
        return

    classified = args.output / "classified"
    duplicates = args.output / "duplicates"
    unsupported = args.output / "unsupported"

    for rec in tqdm(records, desc="write output links"):
        src = Path(rec["path"])
        out_name = safe_output_name(rec["rel_path"])
        rec["output_paths"] = []

        if rec.get("status") == "ok" and rec.get("is_canonical") is True:
            category = rec.get("final_category") or "unknown"
            if category == "baby_photo":
                dest = classified / "baby_photo" / "all" / out_name
                materialize(src, dest, args.action)
                rec["output_paths"].append(str(dest))
                clusters = rec.get("face_clusters") or [rec.get("face_cluster") or "unclustered"]
                for cluster in sorted(set(str(item) for item in clusters if item)):
                    dest2 = classified / "baby_photo" / "by_face" / cluster / out_name
                    materialize(src, dest2, args.action)
                    rec["output_paths"].append(str(dest2))
            else:
                dest = classified / category / out_name
                materialize(src, dest, args.action)
                rec["output_paths"].append(str(dest))
        elif rec.get("status") == "ok":
            group = rec.get("duplicate_group") or "duplicate"
            dest = duplicates / group / out_name
            materialize(src, dest, args.action)
            rec["output_paths"].append(str(dest))
        else:
            reason = rec.get("unsupported_reason") or rec.get("status") or "unknown"
            dest = unsupported / reason / out_name
            materialize(src, dest, args.action)
            rec["output_paths"].append(str(dest))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            safe_row = dict(row)
            for key, value in list(safe_row.items()):
                if isinstance(value, (dict, list)):
                    safe_row[key] = json.dumps(value, ensure_ascii=False)
            writer.writerow(safe_row)


def representative_records(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return rows
    step = len(rows) / limit
    return [rows[min(len(rows) - 1, int(i * step))] for i in range(limit)]


def write_contact_sheets(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.dry_run or args.contact_sheet_samples <= 0:
        return
    review_dir = args.output / "review"
    review_dir.mkdir(parents=True, exist_ok=True)
    html_path = review_dir / "contact_sheets.html"

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("status") == "ok" and rec.get("is_canonical") is True:
            groups[str(rec.get("final_category") or "unknown")].append(rec)

    parts = [
        "<!doctype html>",
        "<meta charset='utf-8'>",
        "<title>Photo Workflow Review</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#202124}",
        "section{margin:0 0 32px}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px}",
        "figure{margin:0;background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px}",
        "img{width:100%;height:130px;object-fit:cover;background:#eee}",
        "figcaption{font-size:11px;overflow-wrap:anywhere;margin-top:6px;color:#555}",
        "</style>",
        "<h1>Photo Workflow Review</h1>",
    ]

    for category in FINAL_CATEGORIES:
        rows = sorted(groups.get(category, []), key=lambda rec: str(rec.get("rel_path", "")))
        if not rows:
            continue
        parts.append(f"<section><h2>{html.escape(category)} ({len(rows)})</h2><div class='grid'>")
        for rec in representative_records(rows, args.contact_sheet_samples):
            paths = rec.get("output_paths") or []
            src_path = Path(paths[0]) if paths else Path(rec["path"])
            src = os.path.relpath(src_path, review_dir).replace(os.sep, "/")
            caption = html.escape(str(rec.get("rel_path", "")))
            reason = html.escape(str(rec.get("final_reason", "")))
            parts.append(
                f"<figure><img src='{html.escape(src)}'><figcaption>{caption}<br>{reason}</figcaption></figure>"
            )
        parts.append("</div></section>")

    baby_clusters: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        if rec.get("final_category") == "baby_photo" and rec.get("is_canonical") is True:
            for cluster in rec.get("face_clusters") or [rec.get("face_cluster") or "unclustered"]:
                baby_clusters[str(cluster)].append(rec)
    for cluster, rows in sorted(baby_clusters.items(), key=lambda item: (-len(item[1]), item[0]))[:50]:
        parts.append(f"<section><h2>{html.escape(cluster)} ({len(rows)})</h2><div class='grid'>")
        for rec in representative_records(rows, min(args.contact_sheet_samples, 12)):
            paths = [
                Path(path)
                for path in rec.get("output_paths", [])
                if f"by_face{os.sep}{cluster}" in str(path) or f"by_face/{cluster}" in str(path)
            ]
            src_path = paths[0] if paths else Path(rec["path"])
            src = os.path.relpath(src_path, review_dir).replace(os.sep, "/")
            caption = html.escape(str(rec.get("rel_path", "")))
            parts.append(f"<figure><img src='{html.escape(src)}'><figcaption>{caption}</figcaption></figure>")
        parts.append("</div></section>")

    html_path.write_text("\n".join(parts), encoding="utf-8")


def write_reports(
    records: list[dict[str, Any]],
    args: argparse.Namespace,
    elapsed: float,
    stage_timings: dict[str, float],
) -> None:
    manifest_fields = [
        "rel_path",
        "path",
        "source_rel_path",
        "source_path",
        "decoded_path",
        "decoded_error",
        "status",
        "unsupported_reason",
        "error",
        "suffix",
        "size_bytes",
        "width",
        "height",
        "sha256",
        "phash",
        "blur_score",
        "screen_score",
        "duplicate_group",
        "is_canonical",
        "duplicate_of",
        "clip_top_label",
        "clip_label",
        "clip_confidence",
        "clip_margin",
        "clip_top_sim",
        "ocr_chars",
        "ocr_blocks",
        "ocr_text_sample",
        "final_category",
        "final_reason",
        "face_status",
        "face_count",
        "face_valid_count",
        "face_prob",
        "face_probs",
        "face_boxes",
        "face_cluster",
        "face_clusters",
        "output_paths",
    ]
    write_csv(args.output / "manifest.csv", records, manifest_fields)

    duplicate_rows = [
        {
            "duplicate_group": rec.get("duplicate_group", ""),
            "canonical_rel_path": rec.get("duplicate_of") or rec.get("rel_path"),
            "duplicate_rel_path": rec.get("rel_path"),
            "is_canonical": rec.get("is_canonical"),
            "sha256": rec.get("sha256"),
            "phash": rec.get("phash"),
        }
        for rec in records
        if rec.get("status") == "ok" and rec.get("duplicate_group")
    ]
    write_csv(
        args.output / "duplicates.csv",
        duplicate_rows,
        ["duplicate_group", "canonical_rel_path", "duplicate_rel_path", "is_canonical", "sha256", "phash"],
    )

    summary = {
        "input": str(args.input),
        "output": str(args.output),
        "action": args.action,
        "dry_run": args.dry_run,
        "limit": args.limit,
        "elapsed_seconds": round(elapsed, 3),
        "stage_timings_seconds": {key: round(value, 3) for key, value in stage_timings.items()},
        "device": args.device,
        "total_files": len(records),
        "status_counts": Counter(rec.get("status", "unknown") for rec in records),
        "final_category_counts": Counter(rec.get("final_category", "unknown") for rec in records),
        "canonical_count": sum(1 for rec in records if rec.get("is_canonical") is True),
        "duplicate_count": sum(
            1 for rec in records if rec.get("status") == "ok" and rec.get("is_canonical") is not True
        ),
        "unsupported_counts": Counter(
            rec.get("unsupported_reason") or rec.get("status")
            for rec in records
            if rec.get("status") != "ok"
        ),
        "baby_face_counts": Counter(
            cluster
            for rec in records
            if rec.get("final_category") == "baby_photo" and rec.get("is_canonical") is True
            for cluster in (rec.get("face_clusters") or [rec.get("face_cluster", "")])
        ),
    }
    with (args.output / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2, default=dict)


def target_image_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTS:
            files.append(path)
    return files


def extract_facenet_embeddings(
    path: Path,
    mtcnn: Any,
    resnet: Any,
    device: str,
    min_prob: float,
    max_side: int,
) -> list[dict[str, Any]]:
    import torch

    faces_out: list[dict[str, Any]] = []
    with open_pil(path) as img:
        original_w, original_h = img.size
        face_img = downscale_for_face(img, max_side)
        face_w, face_h = face_img.size
        scale_x = original_w / max(1, face_w)
        scale_y = original_h / max(1, face_h)
        boxes, probs = mtcnn.detect(face_img)
        if boxes is None or probs is None or len(boxes) == 0:
            return faces_out
        valid = [
            idx
            for idx, prob in enumerate(probs)
            if prob is not None and float(prob) >= min_prob
        ]
        if not valid:
            return faces_out
        selected_boxes = np.asarray([boxes[idx] for idx in valid])
        faces = mtcnn.extract(face_img, selected_boxes, None)
        if faces is None or len(faces) == 0:
            return faces_out
        if faces.ndim == 3:
            faces = faces.unsqueeze(0)
        with torch.no_grad():
            embs = resnet(faces.to(device)).cpu().numpy().astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.maximum(norms, 1e-12)
        for face_idx, emb in enumerate(embs):
            box = selected_boxes[face_idx].astype(float)
            original_box = np.asarray(
                [
                    box[0] * scale_x,
                    box[1] * scale_y,
                    box[2] * scale_x,
                    box[3] * scale_y,
                ],
                dtype=np.float32,
            )
            area = float(
                max(0.0, original_box[2] - original_box[0])
                * max(0.0, original_box[3] - original_box[1])
            )
            faces_out.append(
                {
                    "embedding": emb,
                    "box": original_box.astype(float).tolist(),
                    "prob": float(probs[valid[face_idx]]),
                    "area": area,
                }
            )
    return faces_out


def dll_on_path(name: str) -> bool:
    for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
        if raw_dir and (Path(raw_dir) / name).exists():
            return True
    return False


def get_insightface_providers(args: argparse.Namespace) -> tuple[list[str], str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if args.device == "cpu":
        return ["CPUExecutionProvider"], "cpu"

    if "CUDAExecutionProvider" in available and (os.name != "nt" or dll_on_path("cudnn64_9.dll")):
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"

    if "DmlExecutionProvider" in available:
        if args.device == "cuda":
            print(
                "[warn] InsightFace CUDA provider is unavailable in this ONNX Runtime build; "
                "using DirectMLExecutionProvider.",
                file=sys.stderr,
            )
        return ["DmlExecutionProvider", "CPUExecutionProvider"], "dml"

    if args.device == "cuda" and "CUDAExecutionProvider" in available:
        print(
            "[warn] InsightFace CUDA provider is installed, but cudnn64_9.dll is not on PATH; "
            "using CPUExecutionProvider.",
            file=sys.stderr,
        )
    return ["CPUExecutionProvider"], "cpu"


def extract_insightface_embeddings(
    path: Path,
    app: Any,
    min_prob: float,
    max_side: int,
) -> list[dict[str, Any]]:
    faces_out: list[dict[str, Any]] = []
    with open_pil(path) as img:
        original_w, original_h = img.size
        face_img = downscale_for_face(img, max_side)
        face_w, face_h = face_img.size
        scale_x = original_w / max(1, face_w)
        scale_y = original_h / max(1, face_h)
        rgb = np.asarray(face_img)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for face in app.get(bgr):
        prob = float(getattr(face, "det_score", 0.0) or 0.0)
        if prob < min_prob:
            continue
        raw_embedding = getattr(face, "normed_embedding", None)
        if raw_embedding is None:
            raw_embedding = getattr(face, "embedding", None)
        if raw_embedding is None:
            continue
        emb = np.asarray(raw_embedding, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-12:
            continue
        emb = emb / norm
        box = np.asarray(getattr(face, "bbox", []), dtype=np.float32).reshape(-1)
        if box.size < 4:
            continue
        original_box = np.asarray(
            [
                box[0] * scale_x,
                box[1] * scale_y,
                box[2] * scale_x,
                box[3] * scale_y,
            ],
            dtype=np.float32,
        )
        area = float(
            max(0.0, original_box[2] - original_box[0])
            * max(0.0, original_box[3] - original_box[1])
        )
        faces_out.append(
            {
                "embedding": emb,
                "box": original_box.astype(float).tolist(),
                "prob": prob,
                "area": area,
            }
        )
    return faces_out


def create_target_face_extractor(
    args: argparse.Namespace,
) -> tuple[Callable[[Path], list[dict[str, Any]]], dict[str, Any]]:
    min_prob = target_face_min_prob(args)
    if args.target_engine == "facenet":
        import torch
        from facenet_pytorch import InceptionResnetV1, MTCNN

        device = get_torch_device(args)
        torch.set_num_threads(args.threads)
        mtcnn = MTCNN(keep_all=True, image_size=160, device=device)
        resnet = InceptionResnetV1(pretrained="vggface2", device=device).eval()

        def extract(path: Path) -> list[dict[str, Any]]:
            return extract_facenet_embeddings(
                path, mtcnn, resnet, device, min_prob, args.target_max_side
            )

        return extract, {
            "engine": "facenet",
            "model": "vggface2",
            "device": device,
            "providers": [],
            "min_face_prob": min_prob,
        }

    if args.target_engine == "insightface":
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        os.environ.setdefault("MPLCONFIGDIR", str(args.model_cache / "matplotlib"))
        from insightface.app import FaceAnalysis

        providers, device = get_insightface_providers(args)
        model_root = args.model_cache / "insightface"
        det_size = max(320, int(args.target_insightface_det_size))
        app = FaceAnalysis(name="buffalo_l", root=str(model_root), providers=providers)
        app.prepare(ctx_id=0 if device in {"cuda", "dml"} else -1, det_size=(det_size, det_size))

        def extract(path: Path) -> list[dict[str, Any]]:
            return extract_insightface_embeddings(
                path, app, min_prob, args.target_max_side
            )

        return extract, {
            "engine": "insightface",
            "model": "buffalo_l",
            "device": device,
            "providers": providers,
            "det_size": det_size,
            "min_face_prob": min_prob,
        }

    raise ValueError(f"Unsupported target face engine: {args.target_engine}")


def choose_reference_face(faces: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not faces:
        return None
    return max(faces, key=lambda item: (float(item["prob"]), float(item["area"])))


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


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def weighted_topk_similarity(values: np.ndarray, top_k: int) -> float:
    sims = np.asarray(values, dtype=np.float32).reshape(-1)
    if sims.size == 0:
        return 0.0
    k = max(1, min(int(top_k), int(sims.size)))
    top = np.partition(sims, sims.size - k)[-k:]
    top = np.sort(top)[::-1]
    weights = np.arange(k, 0, -1, dtype=np.float32)
    return float(np.sum(top * weights) / np.sum(weights))


def target_face_quality_weight(
    geom: dict[str, float],
    face_prob: float,
    args: argparse.Namespace,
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
    args: argparse.Namespace,
) -> float:
    if args.target_score_mode == "max":
        return float(best_similarity)
    blend = clamp01(float(args.target_topk_blend))
    base_score = ((1.0 - blend) * float(best_similarity)) + (blend * float(topk_similarity))
    quality_penalty = max(0.0, float(args.target_quality_penalty)) * (1.0 - clamp01(quality_weight))
    return float(base_score - quality_penalty)


def target_face_cache_key(rec: dict[str, Any], args: argparse.Namespace) -> str:
    return (
        f"{rec['cache_key']}|target_face|{args.target_engine}|"
        f"{target_face_min_prob(args)}|{args.target_max_side}|v2"
    )


def target_face_min_prob(args: argparse.Namespace) -> float:
    if args.target_face_min_prob is not None:
        return float(args.target_face_min_prob)
    if args.target_engine == "insightface":
        return 0.50
    return float(args.face_min_prob)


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


def target_text_heavy(rec: dict[str, Any], args: argparse.Namespace) -> bool:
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
    args: argparse.Namespace,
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
    args: argparse.Namespace,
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


def write_target_review_html(rows: list[dict[str, Any]], output: Path, sample_limit: int = 80) -> None:
    review = output / "review.html"
    parts = [
        "<!doctype html>",
        "<meta charset='utf-8'>",
        "<title>Target Face Search Review</title>",
        "<style>",
        "body{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#202124}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px}",
        "figure{margin:0;background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px}",
        "img{width:100%;height:140px;object-fit:cover;background:#eee}",
        "figcaption{font-size:11px;overflow-wrap:anywhere;margin-top:6px;color:#555}",
        "</style>",
        "<h1>Target Face Search Review</h1>",
    ]
    for bucket in ["high_confidence", "review", "low_priority_review"]:
        bucket_rows = [row for row in rows if row.get("bucket") == bucket]
        bucket_rows = sorted(
            bucket_rows,
            key=lambda row: float(row.get("match_score") or row.get("best_similarity") or 0),
            reverse=True,
        )
        parts.append(f"<h2>{html.escape(bucket)} ({len(bucket_rows)})</h2><div class='grid'>")
        for row in bucket_rows[:sample_limit]:
            paths = json.loads(str(row.get("output_paths") or "[]"))
            src_path = Path(paths[0]) if paths else Path(str(row.get("path", "")))
            src = os.path.relpath(src_path, output).replace(os.sep, "/")
            caption = html.escape(
                f"score={row.get('match_score')} raw={row.get('best_similarity')} "
                f"| faces={row.get('face_count')} | {row.get('rel_path')}"
            )
            parts.append(f"<figure><img src='{html.escape(src)}'><figcaption>{caption}</figcaption></figure>")
        parts.append("</div>")
    review.write_text("\n".join(parts), encoding="utf-8")


def run_target_face_search(records: list[dict[str, Any]], args: argparse.Namespace) -> None:
    if args.target_face_dir is None:
        raise ValueError("--target-face-dir is required when --mode target-search")
    if not args.target_face_dir.exists():
        raise FileNotFoundError(f"target face directory does not exist: {args.target_face_dir}")

    output = args.target_output
    output.mkdir(parents=True, exist_ok=True)
    (output / ".cache").mkdir(parents=True, exist_ok=True)
    for name in ["high_confidence", "review", "low_priority_review"]:
        bucket_dir = output / name
        bucket_dir.mkdir(parents=True, exist_ok=True)
        if not args.dry_run:
            for old_file in bucket_dir.iterdir():
                if old_file.is_file():
                    old_file.unlink()

    extract_faces, face_runtime = create_target_face_extractor(args)

    ref_rows: list[dict[str, Any]] = []
    ref_embeddings: list[np.ndarray] = []
    for path in tqdm(target_image_files(args.target_face_dir), desc="target references"):
        try:
            faces = extract_faces(path)
            chosen = choose_reference_face(faces)
            if chosen is None:
                ref_rows.append({"path": str(path), "status": "no_face", "prob": 0.0, "area": 0.0})
                continue
            emb = np.asarray(chosen["embedding"], dtype=np.float32)
            ref_embeddings.append(emb)
            ref_rows.append(
                {
                    "path": str(path),
                    "status": "ok",
                    "prob": chosen["prob"],
                    "area": chosen["area"],
                }
            )
        except Exception as exc:
            ref_rows.append({"path": str(path), "status": "error", "error": str(exc)})

    if not ref_embeddings:
        raise RuntimeError(f"No usable target faces found in {args.target_face_dir}")

    ref_matrix = np.vstack(ref_embeddings)
    negative_rows: list[dict[str, Any]] = []
    negative_embeddings: list[np.ndarray] = []
    if args.target_negative_face_dir and args.target_negative_face_dir.exists():
        for path in tqdm(target_image_files(args.target_negative_face_dir), desc="target negatives"):
            try:
                faces = extract_faces(path)
                for face in faces:
                    negative_embeddings.append(np.asarray(face["embedding"], dtype=np.float32))
                negative_rows.append({"path": str(path), "status": "ok", "face_count": len(faces)})
            except Exception as exc:
                negative_rows.append({"path": str(path), "status": "error", "error": str(exc)})
    negative_matrix = np.vstack(negative_embeddings) if negative_embeddings else None

    pairwise: list[float] = []
    if len(ref_embeddings) > 1:
        sims = ref_matrix @ ref_matrix.T
        for i in range(sims.shape[0]):
            for j in range(i + 1, sims.shape[1]):
                pairwise.append(float(sims[i, j]))
    ref_stats = cosine_stats(pairwise)
    adaptive_high = args.target_high_threshold
    if pairwise:
        adaptive = float(np.percentile(np.asarray(pairwise), args.target_reference_percentile) - 0.04)
        adaptive_high = max(args.target_high_threshold, min(0.72, adaptive))
    review_threshold = min(args.target_review_threshold, adaptive_high - 0.04)

    cache_path = output / ".cache" / f"target_{args.target_engine}_faces_v2.jsonl"
    reset_cache_file(cache_path, args.rebuild_cache)
    cache = load_jsonl_cache(cache_path, args.rebuild_cache)
    match_rows: list[dict[str, Any]] = []

    targets = [rec for rec in records if rec.get("status") == "ok"]
    for rec in tqdm(targets, desc="target face search"):
        key = target_face_cache_key(rec, args)
        cached = cache.get(key)
        if cached:
            face_embeddings = [
                np.asarray(item, dtype=np.float32) for item in cached.get("face_embeddings", [])
            ]
            face_boxes = cached.get("face_boxes", [])
            face_probs = cached.get("face_probs", [])
            face_error = cached.get("face_error", "")
        else:
            face_embeddings = []
            face_boxes = []
            face_probs = []
            face_error = ""
            try:
                faces = extract_faces(Path(rec["path"]))
                for face in faces:
                    face_embeddings.append(np.asarray(face["embedding"], dtype=np.float32))
                    face_boxes.append(face["box"])
                    face_probs.append(face["prob"])
            except Exception as exc:
                face_error = str(exc)
            append_jsonl(
                cache_path,
                {
                    "cache_key": key,
                    "face_count": len(face_embeddings),
                    "face_boxes": face_boxes,
                    "face_probs": face_probs,
                    "face_embeddings": [emb.tolist() for emb in face_embeddings],
                    "face_error": face_error,
                },
            )

        width = int(rec.get("width") or 0)
        height = int(rec.get("height") or 0)
        best_similarity = 0.0
        positive_topk_similarity = 0.0
        match_score = 0.0
        face_quality_weight = 0.0
        best_face_index = -1
        best_ref_index = -1
        if face_embeddings:
            face_matrix = np.vstack(face_embeddings)
            sims = face_matrix @ ref_matrix.T
            scored_faces: list[tuple[float, float, float, float, int, int]] = []
            for face_idx in range(sims.shape[0]):
                face_sims = sims[face_idx]
                ref_idx = int(np.argmax(face_sims))
                raw_best = float(face_sims[ref_idx])
                topk_similarity = weighted_topk_similarity(face_sims, args.target_positive_top_k)
                geom_candidate = best_face_geometry(face_boxes, face_idx, width, height)
                face_prob = float(face_probs[face_idx]) if face_idx < len(face_probs) else 0.0
                quality_weight = target_face_quality_weight(geom_candidate, face_prob, args)
                score = target_positive_match_score(raw_best, topk_similarity, quality_weight, args)
                scored_faces.append((score, raw_best, topk_similarity, quality_weight, face_idx, ref_idx))
            (
                match_score,
                best_similarity,
                positive_topk_similarity,
                face_quality_weight,
                best_face_index,
                best_ref_index,
            ) = max(scored_faces, key=lambda item: (item[0], item[1]))
            best_face_embedding = face_matrix[best_face_index]
        else:
            best_face_embedding = None

        best_negative_similarity = 0.0
        if best_face_embedding is not None and negative_matrix is not None:
            best_negative_similarity = float(np.max(best_face_embedding @ negative_matrix.T))
        raw_match_margin = best_similarity - best_negative_similarity
        match_margin = match_score - best_negative_similarity

        geom = best_face_geometry(face_boxes, best_face_index, width, height)
        reject_reasons = target_reject_reasons(
            rec, len(face_embeddings), geom, best_negative_similarity, match_margin, args
        )
        learned_negative_veto = (
            match_score >= review_threshold
            and best_negative_similarity >= args.target_negative_veto_min_similarity
            and match_margin < args.target_negative_veto_margin
        )
        if learned_negative_veto and "learned_negative_veto" not in reject_reasons:
            reject_reasons.append("learned_negative_veto")
        low_priority_filter_reasons: list[str] = []
        if learned_negative_veto:
            low_priority_filter_reasons = target_low_priority_filter_reasons(
                rec,
                len(face_embeddings),
                geom,
                match_score,
                best_similarity,
                positive_topk_similarity,
                best_negative_similarity,
                match_margin,
                face_quality_weight,
                args,
            )

        bucket = ""
        if match_score >= adaptive_high and not reject_reasons:
            bucket = "high_confidence"
        elif match_score >= review_threshold:
            if learned_negative_veto:
                bucket = "filtered_low_priority" if low_priority_filter_reasons else "low_priority_review"
            else:
                bucket = "review"

        row = {
            "rel_path": rec.get("rel_path", ""),
            "path": rec.get("path", ""),
            "source_path": rec.get("source_path", rec.get("path", "")),
            "decoded_path": rec.get("decoded_path", ""),
            "bucket": bucket,
            "best_similarity": round(best_similarity, 6),
            "match_score": round(match_score, 6),
            "positive_topk_similarity": round(positive_topk_similarity, 6),
            "best_negative_similarity": round(best_negative_similarity, 6),
            "raw_match_margin": round(raw_match_margin, 6),
            "match_margin": round(match_margin, 6),
            "best_face_index": best_face_index,
            "best_ref_index": best_ref_index,
            "face_quality_weight": round(face_quality_weight, 6),
            "face_count": len(face_embeddings),
            "best_face_width": round(geom["face_width"], 3),
            "best_face_height": round(geom["face_height"], 3),
            "best_face_area_ratio": round(geom["face_area_ratio"], 6),
            "screen_score": round(float(rec.get("screen_score") or 0.0), 6),
            "text_heavy": target_text_heavy(rec, args),
            "reject_reasons": json.dumps(reject_reasons, ensure_ascii=False),
            "low_priority_filter_reasons": json.dumps(low_priority_filter_reasons, ensure_ascii=False),
            "face_probs": json.dumps(face_probs, ensure_ascii=False),
            "face_boxes": json.dumps(face_boxes, ensure_ascii=False),
            "face_error": face_error,
            "output_paths": "[]",
        }
        if bucket in {"high_confidence", "review", "low_priority_review"}:
            src = Path(rec["path"])
            out_name = safe_output_name(str(rec.get("rel_path", src.name)))
            dest = output / bucket / out_name
            materialize(src, dest, args.action)
            row["output_paths"] = json.dumps([str(dest)], ensure_ascii=False)
        match_rows.append(row)

    write_csv(
        output / "target_matches.csv",
        match_rows,
        [
            "rel_path",
            "path",
            "source_path",
            "decoded_path",
            "bucket",
            "best_similarity",
            "match_score",
            "positive_topk_similarity",
            "best_negative_similarity",
            "raw_match_margin",
            "match_margin",
            "best_face_index",
            "best_ref_index",
            "face_quality_weight",
            "face_count",
            "best_face_width",
            "best_face_height",
            "best_face_area_ratio",
            "screen_score",
            "text_heavy",
            "reject_reasons",
            "low_priority_filter_reasons",
            "face_probs",
            "face_boxes",
            "face_error",
            "output_paths",
        ],
    )
    write_csv(
        output / "target_references.csv",
        ref_rows,
        ["path", "status", "prob", "area", "error"],
    )
    if negative_rows:
        write_csv(
            output / "target_negatives.csv",
            negative_rows,
            ["path", "status", "face_count", "error"],
        )
    high_count = sum(1 for row in match_rows if row["bucket"] == "high_confidence")
    review_count = sum(1 for row in match_rows if row["bucket"] == "review")
    low_priority_count = sum(1 for row in match_rows if row["bucket"] == "low_priority_review")
    filtered_low_priority_count = sum(1 for row in match_rows if row["bucket"] == "filtered_low_priority")
    summary = {
        "target_name": args.target_name,
        "target_face_dir": str(args.target_face_dir),
        "target_output": str(output),
        "engine": args.target_engine,
        "face_runtime": face_runtime,
        "device": face_runtime.get("device", ""),
        "reference_images": len(ref_rows),
        "reference_faces_ok": len(ref_embeddings),
        "negative_images": len(negative_rows),
        "negative_faces_ok": len(negative_embeddings),
        "reference_pairwise_similarity": ref_stats,
        "high_threshold": round(adaptive_high, 6),
        "review_threshold": round(review_threshold, 6),
        "negative_margin": args.target_negative_margin,
        "score": {
            "mode": args.target_score_mode,
            "positive_top_k": args.target_positive_top_k,
            "topk_blend": args.target_topk_blend,
            "quality_penalty": args.target_quality_penalty,
        },
        "low_priority_filter": {
            "min_score": args.target_low_priority_min_score,
            "min_quality": args.target_low_priority_min_quality,
            "max_negative_gap": args.target_low_priority_max_negative_gap,
            "text_min_quality": args.target_low_priority_text_min_quality,
            "max_faces": args.target_low_priority_max_faces,
        },
        "high_quality_filters": {
            "min_face_prob": target_face_min_prob(args),
            "min_face_side": args.target_min_face_side_high,
            "min_face_area_ratio": args.target_min_face_area_ratio_high,
            "max_screen_score": args.target_max_screen_score_high,
            "screen_review_threshold": args.target_screen_review_threshold,
            "max_faces": args.target_max_faces_high,
        },
        "searched_images": len(targets),
        "high_confidence_matches": high_count,
        "review_matches": review_count,
        "low_priority_review_matches": low_priority_count,
        "filtered_low_priority_matches": filtered_low_priority_count,
    }
    with (output / "target_search_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    write_target_review_html(match_rows, output)


def main() -> int:
    args = parse_args()
    start = time.time()
    stage_timings: dict[str, float] = {}

    def run_stage(name: str, func: Any, *values: Any) -> Any:
        stage_start = time.time()
        print(f"[stage] {name}")
        result = func(*values)
        stage_timings[name] = time.time() - stage_start
        write_progress(args, name, 1, 1)
        return result

    if not args.input.exists():
        print(f"Input directory does not exist: {args.input}", file=sys.stderr)
        return 2
    ensure_dirs(args)
    os.environ.setdefault("TORCH_HOME", str(args.model_cache / "torch"))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("MPLCONFIGDIR", str(args.model_cache / "matplotlib"))
    (args.model_cache / "matplotlib").mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(args.threads)

    records = run_stage("scan", scan_images, args)
    if args.mode == "target-search":
        run_stage("target_face_search", run_target_face_search, records, args)
        print(f"Done. Target output: {args.target_output}")
        print(f"Matches: {args.target_output / 'target_matches.csv'}")
        print(f"Summary: {args.target_output / 'target_search_summary.json'}")
        return 0

    run_stage("dedupe", dedupe, records, args.phash_threshold)
    run_stage("classify", classify_with_clip, records, args)
    run_stage("ocr", run_ocr, records, args)
    run_stage("face_cluster", run_face_clustering, records, args)
    run_stage("write_outputs", place_outputs, records, args)
    run_stage("contact_sheets", write_contact_sheets, records, args)
    write_reports(records, args, time.time() - start, stage_timings)
    print(f"Done. Output: {args.output}")
    print(f"Manifest: {args.output / 'manifest.csv'}")
    print(f"Summary: {args.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
