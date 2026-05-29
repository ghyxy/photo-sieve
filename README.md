# Local Photo Cleanup and Target Face Retrieval

This project is a local-first workflow for organizing exported WeChat photos and finding
photos of a specific child from a large image dump. It is designed to run on Windows without
uploading photos to cloud services.

## What It Does

- Deduplicates image files with SHA-256 and perceptual hash metadata.
- Classifies photos into broad semantic folders such as family, baby, work screenshot, meme,
  internet image, chess, and unknown.
- Runs target-person retrieval from a curated set of positive face references.
- Uses InsightFace `buffalo_l` by default for SCRFD face detection and ArcFace embeddings.
- Supports active learning: reviewed correct faces become positive refs; reviewed wrong faces
  become hard negatives when the face crop is useful.
- Splits candidates into `high_confidence`, main `review`, and `low_priority_review` so human
  review focuses on the highest-value remaining items.

## Repository Layout

```text
photo_workflow.py             Main workflow and target-search CLI.
photo_workflow_gui.py         Local web GUI that orchestrates the workflow.
review_target_matches.py      Local review UI and active-learning ref rebuild logic.
calibration_report.py         Score/threshold calibration report from reviewed labels.
export_target_results.py      Exports final target-person photos into one folder.
clean_generated_data.py       Cleans generated runs, caches, and learning data for reuse.
migrate_target_cache.py       Cache migration helper after moving/renaming input trees.
context_smoothing_eval.py     Experimental event/context smoothing evaluator.
query_tree.py                 Optional helper for parsing old tree-list exports.
photo_sieve/                  Shared utility, scoring, and calibration modules.
requirements-cpu.txt          CPU-only Python dependency set.
requirements-win-gpu.txt      Windows NVIDIA/DirectML dependency set used by this project.
requirements-dev.txt          Lightweight development/test dependencies.
scripts/
  setup_windows.ps1           Creates `.photo_env` and installs dependencies.
  start_gui.ps1               Starts the workflow GUI.
  run_target_search.ps1       Re-runs target search with the current reusable layout.
  calibration_report.ps1      Builds a score calibration report from review labels.
  export_final_matches.ps1    Exports final target-person photos.
  clean_generated_data.ps1    Cleans generated data after explicit confirmation.
  start_review_ui.ps1         Starts the local review web UI.
PHOTO_WORKFLOW.md             Detailed tuning notes and current operating procedure.
```

Private data, model caches, review outputs, and local virtual environments are ignored by
`.gitignore` and should not be committed.

## Windows Setup

Recommended prerequisites:

- Windows 10/11.
- Python 3.12.
- Microsoft C++ Build Tools. InsightFace may need them when wheels are not available.
- NVIDIA driver for the GPU profile. CPU mode also works, but is slower.
- Optional: `ffmpeg` on `PATH` if you want `.hevc`/WeChat WXGF decoding.

Create the environment:

```powershell
.\scripts\setup_windows.ps1 -Profile gpu
```

CPU-only fallback:

```powershell
.\scripts\setup_windows.ps1 -Profile cpu
```

If PowerShell blocks scripts, run this once in the current shell:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Data Layout

Use arbitrary local paths, but this project expects the following layout by default:

```text
wechat_decoded2/                         Input photo tree, not committed.
gcy/                                     Initial positive target-person single photos, not committed.
wrong/                                   Optional seed wrong-person negatives, not committed.
runs/wechat_decoded2/                    Generated cache and target-search output, not committed.
gcy_target_matches_insightface/
  review_learning/                      Active-learning refs and labels, private and not committed.
```

On a new machine, copy only the private data you need:

- Input images into `wechat_decoded2`, or pass `--input <path>`.
- A small positive reference folder into `gcy`, or pass `--target-face-dir <path>`.
- Optional wrong-person seed examples into `wrong`, or pass `--target-negative-face-dir <path>`.
- Optional existing `review_learning` if you want to continue from prior labels.

## Local GUI

Start the workflow dashboard:

```powershell
.\scripts\start_gui.ps1 -Open
```

Default URL:

```text
http://127.0.0.1:7859/
```

The GUI keeps the command-line tools as the source of truth. It can run target search, start
or stop the review UI, rebuild active positive/negative refs from labels, export final matches,
build/apply a calibration report, and clear generated data after a confirmation prompt. The
review UI still opens as its own page.

The config panel is split by responsibility:

- Required inputs: `Input Photos` and `Initial Target Photos`. Use `Choose` to select them.
- Optional input: `Seed Wrong Photos`, useful for similar-looking non-target people.
- Auto-created outputs: `Run Output Root`, `Learning Store`, and `Final Export`.
- Advanced: scan workers, batch size, and review port.

For a fresh project, only the required inputs normally need manual selection. After active
learning starts, the GUI automatically prefers `Learning Store/active_positive_refs` over the
initial target folder. If `Learning Store/target_search_config.json` exists, target search also
uses the calibrated thresholds from that file automatically.

## Target-Person Retrieval

First run with initial positive and optional negative refs:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py `
  --input .\wechat_decoded2 `
  --mode target-search `
  --target-engine insightface `
  --target-face-dir .\gcy `
  --target-negative-face-dir .\wrong `
  --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg `
  --output .\runs\wechat_decoded2\gcy_target_cache `
  --scan-workers 8 `
  --batch-size 64
```

After active-learning refs exist, re-run with:

```powershell
.\scripts\run_target_search.ps1
```

Outputs are written to:

```text
runs/wechat_decoded2/gcy_target_matches_hardneg/
  high_confidence/
  review/
  low_priority_review/
  target_matches.csv
  target_references.csv
  target_negatives.csv
  target_search_summary.json
```

`filtered_low_priority` rows in `target_matches.csv` are candidates that reached the recall
threshold but looked like obvious low-value misses after learned-negative, face-quality,
screen/text, crowding, and score-gap checks. They are not shown in the review UI.

## Final Export

Export all final target-person photos into one folder:

```powershell
.\scripts\export_final_matches.ps1
```

Default output:

```text
runs/wechat_decoded2/final_matches/
```

By default this exports the union of algorithm high-confidence matches and human-reviewed
`correct` images, while excluding rows reviewed as `wrong`. Main-review and low-priority
candidates that have not been confirmed are not included.

## Fresh Dataset Cleanup

To reuse the project with a different input photo set or a different initial target-person
reference set, clean generated data first:

```powershell
.\scripts\clean_generated_data.ps1 -DryRun
.\scripts\clean_generated_data.ps1 -Confirm DELETE_GENERATED_DATA
```

The cleanup removes generated runs, target-search outputs, review learning data, final exports,
and legacy generated target directories. It does not remove input images, `gcy`, `wrong`,
`.photo_env`, or `.model_cache`.

## Calibration

Use reviewed labels to understand which score thresholds are actually reliable:

```powershell
.\scripts\calibration_report.ps1
.\scripts\calibration_report.ps1 -ApplyConfig
```

The report is written by default to:

```text
runs/wechat_decoded2/gcy_target_matches_hardneg/calibration_report/
```

It includes labeled rows, score bins, threshold precision/recall, and a JSON summary with a
high-precision threshold recommendation. The GUI's `Apply Calibration` button writes the
recommended target-search thresholds to:

```text
gcy_target_matches_insightface/review_learning/target_search_config.json
```

The next `Run Target Search` uses that config automatically. The current reviewed labels suggest
`target_high_threshold=0.73` and `target_review_threshold=0.67`, which favors fewer manual review
items while keeping the high-confidence bucket very precise.

## Learning Store Layers

Human review is split into learning layers:

- Strong positives: clear enough correct face crops; these enter `active_positive_refs`.
- Weak positives: true matches that are blurry, tiny, side/back views, crowded, or low-margin;
  they stay reviewed-correct for final export but do not train the next search.
- Hard negatives: clear wrong-person crops similar enough to the target; these enter
  `active_negative_refs`.
- Global junk: wrong labels with tiny/blurry/crowded unusable crops; these enter
  `global_junk_refs`.

## Review UI

Start the local review page:

```powershell
.\scripts\start_review_ui.ps1
```

Open:

```text
http://127.0.0.1:7860/
```

Review guidance:

- Judge the red-boxed face, not only the whole image.
- `correct` adds the face to the positive learning pool only if it passes quality gates.
- `wrong` adds a clear wrong-person face to the hard-negative pool.
- Tiny, blurry, or crowded wrong samples go to the global junk pool.
- `low_priority_review` contains candidates that passed the recall threshold but are closer
  to learned negatives than positives and still have enough rescue signal to be worth seeing.

After review, rebuild active refs from labels:

```powershell
.\.photo_env\Scripts\python.exe .\review_target_matches.py `
  --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg `
  --learning-root .\gcy_target_matches_insightface\review_learning `
  --rebuild-active-refs `
  --export-only
```

Then rerun target search.

## Full Semantic Photo Workflow

The original broad classifier is still available:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py `
  --input .\wechat_decoded2 `
  --output .\photo_workflow_output `
  --ocr off `
  --device auto
```

It creates classified folders, duplicate reports, a manifest, and contact sheets. For the
target-child retrieval use case, the InsightFace target-search path is the recommended path.

## Cache Migration

If you reorganize the input tree but many files are the same, migrate cached face embeddings:

```powershell
.\.photo_env\Scripts\python.exe .\migrate_target_cache.py `
  --input .\wechat_decoded2 `
  --output-cache .\runs\wechat_decoded2\gcy_target_cache `
  --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg `
  --scan-workers 8 `
  --rebuild-target-cache
```

## GitHub Notes

Before committing, check that only code and docs are staged. Do not commit:

- `wechat_decoded*`
- `gcy`, `wrong`, or any personal reference folders
- `runs`
- `gcy_target_matches_insightface`
- `.photo_env`
- `.model_cache`

The `.gitignore` file already excludes these paths.

## Development Checks

Install the lightweight test tools when changing code:

```powershell
.\.photo_env\Scripts\python.exe -m pip install -r .\requirements-dev.txt
```

Run the fast unit tests:

```powershell
.\.photo_env\Scripts\python.exe -m pytest
```
