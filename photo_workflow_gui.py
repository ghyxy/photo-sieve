#!/usr/bin/env python3
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse


ROOT = Path(__file__).resolve().parent
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DIRECTORY_FIELDS = {
    "input_dir",
    "initial_positive_refs",
    "seed_negative_refs",
    "learning_root",
    "output_root",
    "final_output",
}


def rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def parse_bool(value: Any) -> bool:
    return str(value or "").lower() in {"1", "true", "yes", "on"}


def form_value(form: dict[str, list[str]], key: str, default: str) -> str:
    values = form.get(key)
    return values[0].strip() if values else default


def form_int(form: dict[str, list[str]], key: str, default: int) -> int:
    try:
        return int(form_value(form, key, str(default)))
    except ValueError:
        return default


def resolve_path(value: str) -> Path:
    path = Path(value.strip().strip('"'))
    if path.is_absolute():
        return path
    return ROOT / path


def has_image_files(path: Path) -> bool:
    if not path.exists():
        return False
    return any(item.is_file() and item.suffix.lower() in SUPPORTED_EXTS for item in path.rglob("*"))


def count_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file())


def count_image_files(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for item in path.rglob("*") if item.is_file() and item.suffix.lower() in SUPPORTED_EXTS)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def python_exe() -> Path:
    local = ROOT / ".photo_env" / "Scripts" / "python.exe"
    return local if local.exists() else Path(sys.executable)


def choose_directory(initial: Path, title: str = "Choose directory") -> tuple[Path | None, str]:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        return None, f"Directory picker is unavailable: {exc}"

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    try:
        initial_dir = initial if initial.exists() else ROOT
        selected = filedialog.askdirectory(parent=root, initialdir=str(initial_dir), title=title)
    finally:
        root.destroy()
    if not selected:
        return None, "Directory selection cancelled."
    return Path(selected), "Directory selected."


@dataclass
class GuiConfig:
    input_dir: str = "wechat_decoded2"
    initial_positive_refs: str = "gcy"
    seed_negative_refs: str = "wrong"
    learning_root: str = "gcy_target_matches_insightface/review_learning"
    output_root: str = "runs/wechat_decoded2"
    final_output: str = "runs/wechat_decoded2/final_matches"
    scan_workers: int = 8
    batch_size: int = 64
    review_port: int = 7860
    broad_output: str = "photo_workflow_output"

    @classmethod
    def from_form(cls, form: dict[str, list[str]]) -> "GuiConfig":
        return cls(
            input_dir=form_value(form, "input_dir", cls.input_dir),
            initial_positive_refs=form_value(form, "initial_positive_refs", cls.initial_positive_refs),
            seed_negative_refs=form_value(form, "seed_negative_refs", cls.seed_negative_refs),
            learning_root=form_value(form, "learning_root", cls.learning_root),
            output_root=form_value(form, "output_root", cls.output_root),
            final_output=form_value(form, "final_output", cls.final_output),
            scan_workers=form_int(form, "scan_workers", cls.scan_workers),
            batch_size=form_int(form, "batch_size", cls.batch_size),
            review_port=form_int(form, "review_port", cls.review_port),
            broad_output=form_value(form, "broad_output", cls.broad_output),
        )

    @property
    def input_path(self) -> Path:
        return resolve_path(self.input_dir)

    @property
    def learning_path(self) -> Path:
        return resolve_path(self.learning_root)

    @property
    def active_positive_refs(self) -> Path:
        return self.learning_path / "active_positive_refs"

    @property
    def active_negative_refs(self) -> Path:
        return self.learning_path / "active_negative_refs"

    @property
    def output_root_path(self) -> Path:
        return resolve_path(self.output_root)

    @property
    def target_output(self) -> Path:
        return self.output_root_path / "gcy_target_matches_hardneg"

    @property
    def cache_output(self) -> Path:
        return self.output_root_path / "gcy_target_cache"

    @property
    def broad_output_path(self) -> Path:
        return resolve_path(self.broad_output)

    @property
    def final_output_path(self) -> Path:
        return resolve_path(self.final_output)

    @property
    def calibration_config_path(self) -> Path:
        return self.learning_path / "target_search_config.json"

    def effective_positive_refs(self) -> Path:
        active = self.active_positive_refs
        return active if has_image_files(active) else resolve_path(self.initial_positive_refs)

    def effective_negative_refs(self) -> Path | None:
        active = self.active_negative_refs
        if has_image_files(active):
            return active
        seed = resolve_path(self.seed_negative_refs)
        return seed if has_image_files(seed) else None


@dataclass
class Job:
    name: str
    command: list[str]
    started_at: float
    ended_at: float | None = None
    returncode: int | None = None
    lines: list[str] | None = None

    def __post_init__(self) -> None:
        if self.lines is None:
            self.lines = []

    @property
    def running(self) -> bool:
        return self.ended_at is None

    @property
    def status(self) -> str:
        if self.running:
            return "running"
        return "success" if self.returncode == 0 else "failed"


class GuiState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config = GuiConfig()
        self.current_job: Job | None = None
        self.job_history: list[Job] = []
        self.review_process: subprocess.Popen[str] | None = None
        self.review_lines: list[str] = []

    def update_config(self, config: GuiConfig) -> None:
        with self.lock:
            self.config = config

    def snapshot(self) -> tuple[GuiConfig, Job | None, list[Job], bool, list[str]]:
        with self.lock:
            review_running = self.review_process is not None and self.review_process.poll() is None
            return (
                self.config,
                self.current_job,
                list(self.job_history[-6:]),
                review_running,
                list(self.review_lines[-80:]),
            )

    def append_job_line(self, job: Job, line: str) -> None:
        with self.lock:
            assert job.lines is not None
            job.lines.append(line.rstrip())
            if len(job.lines) > 500:
                del job.lines[:-500]

    def start_job(self, name: str, command: list[str]) -> tuple[bool, str]:
        with self.lock:
            if self.current_job and self.current_job.running:
                return False, "A job is already running."
            job = Job(name=name, command=command, started_at=time.time())
            self.current_job = job
            self.job_history.append(job)
        thread = threading.Thread(target=self._run_job, args=(job,), daemon=True)
        thread.start()
        return True, f"Started {name}."

    def _run_job(self, job: Job) -> None:
        self.append_job_line(job, "$ " + subprocess.list2cmdline(job.command))
        try:
            process = subprocess.Popen(
                job.command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                self.append_job_line(job, line)
            returncode = process.wait()
        except Exception as exc:
            self.append_job_line(job, f"[gui-error] {exc}")
            returncode = 1
        with self.lock:
            job.returncode = returncode
            job.ended_at = time.time()

    def start_review(self, config: GuiConfig) -> tuple[bool, str]:
        with self.lock:
            if self.review_process and self.review_process.poll() is None:
                return False, "Review UI is already running."
            self.review_lines.clear()
        command = [
            str(python_exe()),
            str(ROOT / "review_target_matches.py"),
            "--target-output",
            str(config.target_output),
            "--learning-root",
            str(config.learning_path),
            "--port",
            str(config.review_port),
        ]
        try:
            process = subprocess.Popen(
                command,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except Exception as exc:
            return False, f"Failed to start review UI: {exc}"
        with self.lock:
            self.review_process = process
            self.review_lines.append("$ " + subprocess.list2cmdline(command))
        threading.Thread(target=self._collect_review_output, args=(process,), daemon=True).start()
        return True, f"Review UI started on port {config.review_port}."

    def _collect_review_output(self, process: subprocess.Popen[str]) -> None:
        try:
            assert process.stdout is not None
            for line in process.stdout:
                with self.lock:
                    self.review_lines.append(line.rstrip())
                    if len(self.review_lines) > 300:
                        del self.review_lines[:-300]
        finally:
            with self.lock:
                self.review_lines.append(f"[review-ui] exited with {process.poll()}")

    def stop_review(self) -> tuple[bool, str]:
        with self.lock:
            process = self.review_process
            if process is None or process.poll() is not None:
                self.review_process = None
                return False, "Review UI is not running."
            process.terminate()
        return True, "Review UI stop requested."


def build_target_search_command(config: GuiConfig) -> list[str]:
    command = [
        str(python_exe()),
        str(ROOT / "photo_workflow.py"),
        "--input",
        str(config.input_path),
        "--mode",
        "target-search",
        "--target-engine",
        "insightface",
        "--target-face-dir",
        str(config.effective_positive_refs()),
        "--target-output",
        str(config.target_output),
        "--output",
        str(config.cache_output),
        "--scan-workers",
        str(config.scan_workers),
        "--batch-size",
        str(config.batch_size),
    ]
    negative_refs = config.effective_negative_refs()
    if negative_refs is not None:
        command.extend(["--target-negative-face-dir", str(negative_refs)])
    if config.calibration_config_path.exists():
        command.extend(["--target-config", str(config.calibration_config_path)])
    return command


def build_rebuild_refs_command(config: GuiConfig) -> list[str]:
    return [
        str(python_exe()),
        str(ROOT / "review_target_matches.py"),
        "--target-output",
        str(config.target_output),
        "--learning-root",
        str(config.learning_path),
        "--rebuild-active-refs",
        "--export-only",
    ]


def build_export_final_command(config: GuiConfig) -> list[str]:
    return [
        str(python_exe()),
        str(ROOT / "export_target_results.py"),
        "--target-output",
        str(config.target_output),
        "--learning-root",
        str(config.learning_path),
        "--output",
        str(config.final_output_path),
        "--clean-output",
    ]


def build_calibration_report_command(config: GuiConfig) -> list[str]:
    return [
        str(python_exe()),
        str(ROOT / "calibration_report.py"),
        "--target-output",
        str(config.target_output),
        "--learning-root",
        str(config.learning_path),
        "--output-dir",
        str(config.target_output / "calibration_report"),
    ]


def build_apply_calibration_command(config: GuiConfig) -> list[str]:
    return [
        str(python_exe()),
        str(ROOT / "calibration_report.py"),
        "--target-output",
        str(config.target_output),
        "--learning-root",
        str(config.learning_path),
        "--output-dir",
        str(config.target_output / "calibration_report"),
        "--apply-config",
        "--config-output",
        str(config.calibration_config_path),
    ]


def build_clean_generated_command(config: GuiConfig) -> list[str]:
    return [
        str(python_exe()),
        str(ROOT / "clean_generated_data.py"),
        "--output-root",
        str(config.output_root_path),
        "--learning-root",
        str(config.learning_path),
        "--final-output",
        str(config.final_output_path),
        "--broad-output",
        str(config.broad_output_path),
        "--include-legacy",
        "--confirm",
        "DELETE_GENERATED_DATA",
    ]


def summary_for(config: GuiConfig) -> dict[str, Any]:
    summary = read_json(config.target_output / "target_search_summary.json")
    calibration_config = read_json(config.calibration_config_path)
    return {
        "input_exists": config.input_path.exists(),
        "positive_refs": count_files(config.effective_positive_refs()),
        "negative_refs": count_files(config.effective_negative_refs() or Path("__missing__")),
        "active_positive_refs": count_files(config.active_positive_refs),
        "active_negative_refs": count_files(config.active_negative_refs),
        "final_matches": count_image_files(config.final_output_path),
        "target_summary": summary,
        "calibration_config": calibration_config,
    }


def validate_target_config(config: GuiConfig) -> list[str]:
    problems: list[str] = []
    if not config.input_path.exists():
        problems.append("Input photos directory does not exist.")
    elif not has_image_files(config.input_path):
        problems.append("Input photos directory has no supported images.")
    if not has_image_files(config.effective_positive_refs()):
        problems.append("Initial positives or active positive refs must contain supported images.")
    return problems


def config_readiness(config: GuiConfig) -> list[tuple[str, str, str, str]]:
    input_count = count_image_files(config.input_path)
    positive_path = config.effective_positive_refs()
    positive_count = count_image_files(positive_path)
    negative_path = config.effective_negative_refs()
    negative_count = count_image_files(negative_path) if negative_path else 0
    return [
        (
            "Input photos",
            "ready" if input_count else "missing",
            f"{input_count} images",
            rel_or_abs(config.input_path),
        ),
        (
            "Target positives",
            "ready" if positive_count else "missing",
            f"{positive_count} images",
            rel_or_abs(positive_path),
        ),
        (
            "Seed negatives",
            "ready" if negative_count else "optional",
            f"{negative_count} images",
            rel_or_abs(negative_path) if negative_path else rel_or_abs(resolve_path(config.seed_negative_refs)),
        ),
        (
            "Run output",
            "auto",
            "created on run",
            rel_or_abs(config.output_root_path),
        ),
        (
            "Learning store",
            "auto",
            "created by review",
            rel_or_abs(config.learning_path),
        ),
        (
            "Final export",
            "auto",
            "created on export",
            rel_or_abs(config.final_output_path),
        ),
    ]


def render_status_pill(value: str) -> str:
    css = "ok" if value in {"success", "ready", "running", "auto", "optional"} else "bad"
    return f"<span class='pill {css}'>{html.escape(value)}</span>"


def render_page(state: GuiState, notice: str = "") -> str:
    config, current_job, history, review_running, review_lines = state.snapshot()
    data = summary_for(config)
    target_summary = data["target_summary"]
    calibration_config = data["calibration_config"]
    calibration_args = calibration_config.get("target_args") if isinstance(calibration_config, dict) else {}
    if not isinstance(calibration_args, dict):
        calibration_args = {}
    job_lines = current_job.lines[-160:] if current_job and current_job.lines else []
    running = bool(current_job and current_job.running)
    review_url = f"http://127.0.0.1:{config.review_port}/"
    status = "running" if running else "ready"
    review_status = "running" if review_running else "stopped"

    def input_row(name: str, label: str, value: str, kind: str = "text") -> str:
        return (
            f"<label><span>{html.escape(label)}</span>"
            f"<input type='{kind}' name='{name}' value='{html.escape(value)}'></label>"
        )

    def metric(label: str, value: Any) -> str:
        return f"<div class='metric'><span>{html.escape(label)}</span><strong>{html.escape(str(value))}</strong></div>"

    history_html = "\n".join(
        f"<tr><td>{html.escape(job.name)}</td><td>{render_status_pill(job.status)}</td>"
        f"<td>{time.strftime('%H:%M:%S', time.localtime(job.started_at))}</td>"
        f"<td>{'' if job.returncode is None else job.returncode}</td></tr>"
        for job in reversed(history)
    )
    logs_html = "\n".join(html.escape(line) for line in job_lines) or "No job output yet."
    review_logs_html = "\n".join(html.escape(line) for line in review_lines[-80:]) or "Review UI not started."
    notice_html = f"<div class='notice'>{html.escape(notice)}</div>" if notice else ""
    refresh_script = (
        """
  <script>
    setInterval(() => {
      const active = document.activeElement;
      if (!active || active.tagName !== 'INPUT') {
        window.location.reload();
      }
    }, 4000);
  </script>"""
        if running or review_running
        else ""
    )

    searched = target_summary.get("searched_images", "-")
    high = target_summary.get("high_confidence_matches", "-")
    review = target_summary.get("review_matches", "-")
    low = target_summary.get("low_priority_review_matches", "-")
    filtered_low = target_summary.get("filtered_low_priority_matches", "-")
    score_mode = (target_summary.get("score") or {}).get("mode", "-")
    calibration_label = (
        f"high {calibration_args.get('target_high_threshold')} / review {calibration_args.get('target_review_threshold')}"
        if calibration_args
        else "not applied"
    )
    readiness_rows = "\n".join(
        "<tr>"
        f"<td>{html.escape(name)}</td>"
        f"<td>{render_status_pill(state_text)}</td>"
        f"<td>{html.escape(detail)}</td>"
        f"<td class='path-cell'>{html.escape(path_text)}</td>"
        "</tr>"
        for name, state_text, detail, path_text in config_readiness(config)
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Photo Workflow GUI</title>
  <style>
    :root {{
      --bg:#f4f6f8; --panel:#ffffff; --text:#202124; --muted:#697386;
      --line:#d9dee7; --accent:#2563eb; --good:#15803d; --bad:#b91c1c;
    }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family:Segoe UI,Arial,sans-serif; background:var(--bg); color:var(--text); }}
    header {{ padding:18px 24px; background:#111827; color:white; display:flex; align-items:center; justify-content:space-between; gap:16px; }}
    h1 {{ margin:0; font-size:20px; font-weight:650; }}
    main {{ padding:20px 24px 32px; max-width:1320px; margin:0 auto; }}
    h2 {{ margin:0 0 12px; font-size:16px; }}
    .grid {{ display:grid; grid-template-columns:minmax(360px, 0.95fr) minmax(420px, 1.25fr); gap:16px; align-items:start; }}
    .panel {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }}
    .form-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }}
    .section-title {{ grid-column:1/-1; margin:4px 0 -2px; color:#111827; font-size:13px; font-weight:700; }}
    label span {{ display:block; font-size:12px; color:var(--muted); margin-bottom:5px; }}
    input {{ width:100%; height:34px; padding:6px 8px; border:1px solid var(--line); border-radius:6px; font-size:13px; }}
    .path-field {{ display:grid; grid-template-columns:1fr auto; gap:6px; align-items:end; }}
    .path-field label {{ min-width:0; }}
    .browse {{ background:#64748b; }}
    .hint {{ grid-column:1/-1; color:var(--muted); font-size:12px; line-height:1.35; margin-top:-6px; }}
    .actions {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:14px; }}
    button, a.button {{
      height:34px; border:0; border-radius:6px; padding:0 12px; background:var(--accent); color:white;
      font-size:13px; font-weight:600; cursor:pointer; text-decoration:none; display:inline-flex; align-items:center;
    }}
    button.secondary, a.secondary {{ background:#475569; }}
    button.warn {{ background:var(--bad); }}
    button:disabled {{ background:#9ca3af; cursor:not-allowed; }}
    .metrics {{ display:grid; grid-template-columns:repeat(4, minmax(120px, 1fr)); gap:10px; margin-bottom:14px; }}
    .metric {{ border:1px solid var(--line); border-radius:8px; padding:10px; background:#fbfcfe; }}
    .metric span {{ display:block; color:var(--muted); font-size:12px; }}
    .metric strong {{ font-size:18px; margin-top:4px; display:block; }}
    .pill {{ border-radius:999px; padding:4px 9px; font-size:12px; font-weight:700; background:#e5e7eb; color:#374151; }}
    .pill.ok {{ background:#dcfce7; color:var(--good); }}
    .pill.bad {{ background:#fee2e2; color:var(--bad); }}
    .notice {{ border:1px solid #bfdbfe; background:#eff6ff; padding:10px 12px; border-radius:8px; margin-bottom:14px; color:#1e40af; }}
    pre {{ margin:0; padding:12px; min-height:240px; max-height:460px; overflow:auto; background:#0b1020; color:#dbeafe; border-radius:8px; font-size:12px; line-height:1.45; white-space:pre-wrap; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; border-bottom:1px solid var(--line); padding:7px 4px; }}
    th {{ color:var(--muted); font-weight:600; }}
    .path-cell {{ font-size:12px; color:var(--muted); overflow-wrap:anywhere; }}
    .split {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:16px; }}
    .pathline {{ color:var(--muted); font-size:12px; margin-top:8px; overflow-wrap:anywhere; }}
    @media (max-width: 980px) {{
      .grid, .split, .form-grid {{ grid-template-columns:1fr; }}
      .metrics {{ grid-template-columns:1fr 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>Photo Workflow</h1>
    <div>{render_status_pill(status)} {render_status_pill('review ' + review_status)}</div>
  </header>
  <main>
    {notice_html}
    <section class="metrics">
      {metric("searched", searched)}
      {metric("high", high)}
      {metric("review", review)}
      {metric("low priority", low)}
      {metric("filtered low", filtered_low)}
    </section>
    <section class="grid">
      <form class="panel" method="post" action="/action">
        <h2>Config</h2>
        <div class="form-grid">
          <div class="section-title">Required inputs</div>
          <div class="path-field">{input_row("input_dir", "Input Photos", config.input_dir)}<button class="browse" name="action" value="browse:input_dir">Choose</button></div>
          <div class="path-field">{input_row("initial_positive_refs", "Initial Target Photos", config.initial_positive_refs)}<button class="browse" name="action" value="browse:initial_positive_refs">Choose</button></div>
          <div class="hint">Input Photos is the photo collection to search. Initial Target Photos should contain clear single-person photos for the target child. After review, active refs are used automatically.</div>
          <div class="section-title">Optional input</div>
          <div class="path-field">{input_row("seed_negative_refs", "Seed Wrong Photos", config.seed_negative_refs)}<button class="browse" name="action" value="browse:seed_negative_refs">Choose</button></div>
          <div class="hint">Seed Wrong Photos is optional. Use it for people who look similar but are not the target.</div>
          <div class="section-title">Auto-created outputs</div>
          <div class="path-field">{input_row("output_root", "Run Output Root", config.output_root)}<button class="browse" name="action" value="browse:output_root">Choose</button></div>
          <div class="path-field">{input_row("learning_root", "Learning Store", config.learning_root)}<button class="browse" name="action" value="browse:learning_root">Choose</button></div>
          <div class="path-field">{input_row("final_output", "Final Export", config.final_output)}<button class="browse" name="action" value="browse:final_output">Choose</button></div>
          <div class="hint">These folders are created by the program. Change them only when starting a separate project or moving outputs elsewhere.</div>
          <div class="section-title">Advanced</div>
          {input_row("scan_workers", "Scan Workers", str(config.scan_workers), "number")}
          {input_row("batch_size", "Batch Size", str(config.batch_size), "number")}
          {input_row("review_port", "Review Port", str(config.review_port), "number")}
          {input_row("clear_confirm", "Type DELETE to Clear Generated Data", "")}
        </div>
        <div class="pathline">Positive refs: {html.escape(rel_or_abs(config.effective_positive_refs()))}</div>
        <div class="pathline">Negative refs: {html.escape(rel_or_abs(config.effective_negative_refs() or Path('none')))}</div>
        <div class="pathline">Target output: {html.escape(rel_or_abs(config.target_output))}</div>
        <div class="pathline">Score mode: {html.escape(str(score_mode))}</div>
        <div class="pathline">Calibration: {html.escape(calibration_label)}</div>
        <div class="actions">
          <button name="action" value="run_target" {"disabled" if running else ""}>Run Target Search</button>
          <button class="secondary" name="action" value="rebuild_refs" {"disabled" if running else ""}>Rebuild Refs</button>
          <button class="secondary" name="action" value="export_final" {"disabled" if running else ""}>Export Final Matches</button>
          <button class="secondary" name="action" value="calibration_report" {"disabled" if running else ""}>Calibration Report</button>
          <button class="secondary" name="action" value="apply_calibration" {"disabled" if running else ""}>Apply Calibration</button>
          <button class="secondary" name="action" value="start_review">Start Review UI</button>
          <button class="warn" name="action" value="stop_review">Stop Review UI</button>
          <button class="warn" name="action" value="clear_generated" {"disabled" if running else ""}>Clear Generated Data</button>
          <a class="button secondary" href="{html.escape(review_url)}" target="_blank">Open Review</a>
        </div>
      </form>
      <section class="panel">
        <h2>Current Run</h2>
        <div class="metrics">
          {metric("input", "ok" if data["input_exists"] else "missing")}
          {metric("pos refs", data["positive_refs"])}
          {metric("neg refs", data["negative_refs"])}
          {metric("active pos", data["active_positive_refs"])}
          {metric("final imgs", data["final_matches"])}
          {metric("calibration", "on" if calibration_args else "off")}
        </div>
        <table>
          <thead><tr><th>Item</th><th>Status</th><th>Detail</th><th>Path</th></tr></thead>
          <tbody>{readiness_rows}</tbody>
        </table>
        <div class="hint" style="margin:10px 0 6px">Run Target Search needs ready Input Photos and Target Positives. Output folders are created automatically.</div>
        <table>
          <thead><tr><th>Job</th><th>Status</th><th>Started</th><th>Code</th></tr></thead>
          <tbody>{history_html or "<tr><td colspan='4'>No jobs yet.</td></tr>"}</tbody>
        </table>
      </section>
    </section>
    <section class="split">
      <section class="panel">
        <h2>Job Log</h2>
        <pre>{logs_html}</pre>
      </section>
      <section class="panel">
        <h2>Review UI Log</h2>
        <pre>{review_logs_html}</pre>
      </section>
    </section>
  </main>
  {refresh_script}
</body>
</html>"""


class GuiServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], state: GuiState):
        super().__init__(server_address, GuiHandler)
        self.state = state


class GuiHandler(BaseHTTPRequestHandler):
    server: GuiServer

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[gui] {self.address_string()} - {fmt % args}", file=sys.stderr)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        notice = parse_qs(parsed.query).get("notice", [""])[0]
        self.respond_html(render_page(self.server.state, notice))

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/action":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length).decode("utf-8", errors="replace")
        form = parse_qs(body)
        action = form_value(form, "action", "")
        config = GuiConfig.from_form(form)
        state = self.server.state

        if action.startswith("browse:"):
            field = action.split(":", 1)[1]
            if field not in DIRECTORY_FIELDS:
                ok, message = False, "Unknown directory field."
            else:
                selected, message = choose_directory(resolve_path(getattr(config, field)))
                if selected is not None:
                    config = replace(config, **{field: rel_or_abs(selected)})
                    ok, message = True, f"Selected {field}: {rel_or_abs(selected)}"
                else:
                    ok = False
            state.update_config(config)
            prefix = "OK: " if ok else "WARN: "
            self.redirect("/?" + urlencode({"notice": prefix + message}))
            return

        state.update_config(config)

        if action == "run_target":
            problems = validate_target_config(config)
            if problems:
                ok, message = False, " ".join(problems)
            else:
                ok, message = state.start_job("target search", build_target_search_command(config))
        elif action == "rebuild_refs":
            ok, message = state.start_job("rebuild active refs", build_rebuild_refs_command(config))
        elif action == "export_final":
            ok, message = state.start_job("export final matches", build_export_final_command(config))
        elif action == "calibration_report":
            ok, message = state.start_job("calibration report", build_calibration_report_command(config))
        elif action == "apply_calibration":
            ok, message = state.start_job("apply calibration", build_apply_calibration_command(config))
        elif action == "start_review":
            ok, message = state.start_review(config)
        elif action == "stop_review":
            ok, message = state.stop_review()
        elif action == "clear_generated":
            clear_confirm = form_value(form, "clear_confirm", "")
            _, _, _, review_running, _ = state.snapshot()
            if clear_confirm != "DELETE":
                ok, message = False, "Type DELETE before clearing generated data."
            elif review_running:
                ok, message = False, "Stop the review UI before clearing generated data."
            else:
                ok, message = state.start_job("clear generated data", build_clean_generated_command(config))
        else:
            ok, message = False, "Unknown action."

        prefix = "OK: " if ok else "WARN: "
        self.redirect("/?" + urlencode({"notice": prefix + message}))

    def respond_html(self, text: str) -> None:
        data = text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def redirect(self, target: str) -> None:
        self.send_response(HTTPStatus.SEE_OTHER)
        self.send_header("Location", target)
        self.end_headers()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local web GUI for the photo workflow.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7859)
    parser.add_argument("--open", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    state = GuiState()
    server = GuiServer((args.host, args.port), state)
    url = f"http://{args.host}:{args.port}/"
    print(f"Photo Workflow GUI: {url}")
    if parse_bool(os.environ.get("PHOTO_GUI_OPEN")) or args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.stop_review()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
