# Photo Workflow

## Feasibility

The proposed CPU-only plan is workable, with two caveats:

- OpenCLIP can classify these broad semantic buckets on CPU, but full processing of about 27k files will still take time. ViT-B-32 is the default because it was more stable on the local smoke test; RN50 is available via `--clip-model RN50` if speed matters more than accuracy.
- FaceNet via `facenet-pytorch` works for the broad baby-photo clustering pass. For target-person retrieval, the script can also use InsightFace `buffalo_l` (SCRFD + ArcFace), which is more discriminative for lookalike children and relatives.
- OCR is handled by `rapidocr-onnxruntime`, so it does not need system `tesseract` or GPU. It is slow on long images, so the default run leaves OCR off; use `--ocr candidates` when you want slower screenshot/PPT validation.
- `pHash` and SHA-256 dedupe are local CPU operations.
- Laplacian blur scoring is included in the manifest and used to select the best canonical image among duplicate groups.
- Files ending in `.hevc` with a `wxgf` header are WeChat WXGF/HEVC containers. This machine has no ffmpeg/ImageMagick/Vcodec2 decoder, so they are routed to `unsupported/unsupported_wxgf_hevc`.

## Environment

On this Windows machine, use Python 3.12 rather than the system Python 3.14 because the
PyTorch/OpenCV/FaceNet/InsightFace wheel set is much healthier on 3.12.

For a reusable checkout, prefer the standard setup script:

```powershell
.\scripts\setup_windows.ps1 -Profile gpu
```

Manual Windows GPU environment:

```powershell
C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m venv .photo_env
.\.photo_env\Scripts\python.exe -m pip install -r .\requirements-win-gpu.txt
```

CPU-only fallback:

```powershell
C:\Users\admin\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe -m venv .photo_env
.\.photo_env\Scripts\python.exe -m pip install -r .\requirements-cpu.txt
```

The script now defaults to project-local paths:

```text
input:  .\wechat_decoded
output: .\photo_workflow_output
cache:  .\.model_cache
```

## Run

Smoke test:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --limit 200 --output .\photo_workflow_smoke
```

Full run, RTX 3060 Ti / CUDA mode:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --ocr off --device auto --output .\photo_workflow_output
```

Full run with OCR validation for likely screenshots:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --ocr candidates --device auto --output .\photo_workflow_output_ocr
```

Target baby retrieval with the curated `gcy` positive reference set and `wrong` negative set:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --mode target-search --target-engine insightface --target-face-dir .\gcy --target-negative-face-dir .\wrong --target-output .\gcy_target_matches_insightface --output .\gcy_target_cache --scan-workers 8 --batch-size 64
```

FaceNet is kept only as a legacy baseline. The reviewed results show that the old
FaceNet/MTCNN target-search path is no longer the recommended path:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --mode target-search --target-engine facenet --target-face-dir .\gcy --target-negative-face-dir .\wrong --target-output .\gcy_target_matches --output .\gcy_target_cache --scan-workers 8 --batch-size 64
```

The default output action is `hardlink`, so classified directories do not duplicate the 30GB source data when source and output are on the same filesystem.

The workflow also decodes WeChat `wxgf`/`.hevc` files through `ffmpeg` when available, saves
the decoded jpg frames under `.cache/decoded_wxgf`, and classifies those decoded frames.

## Output

```text
photo_workflow_output/
  classified/
    family_photo/
    baby_photo/
      all/
      by_face/
        baby_face_001/
        no_face/
    work_screenshot/
    meme/
    random_internet_image/
    chess/
    unknown/
  duplicates/
  unsupported/
  manifest.csv
  duplicates.csv
  summary.json
  progress.json
  review/
    contact_sheets.html
  .cache/
```

Target-search output:

```text
gcy_target_matches_insightface/
  high_confidence/
  review/
  target_matches.csv
  target_references.csv
  target_negatives.csv
  target_search_summary.json
  review.html
  .cache/
```

Human review UI:

```powershell
.\.photo_env\Scripts\python.exe .\review_target_matches.py --target-output .\gcy_target_matches_insightface --port 7860
```

Open `http://127.0.0.1:7860/`. The page shows the matched face crop and the full image with
the matched face outlined. Clicking `正确` records the image as a true match, then applies an
automatic positive-learning gate before it can enter
`review_learning/active_positive_refs`. The gate rejects low-similarity, low-margin, tiny,
blurry, or crowded crops, so weak but true review items do not poison the positive reference
pool. Those weak true matches are copied to `review_learning/weak_positive_faces` and still
count as reviewed-correct for final export. Clicking `错误` saves the matched face into
`review_learning/active_negative_refs` only when it is a useful hard negative.
The wrong-face path is also gated: clear, target-like wrong faces become hard negatives in
`active_negative_refs`; tiny, blurry, or crowded wrong samples go to
`review_learning/global_junk_refs`. Text/chat/screenshot-like context is recorded as a risk
signal but no longer blocks a clear wrong-face crop from entering the hard-negative pool.
During target search, candidates that clear the review threshold but are more similar to the
hard-negative pool than to the positive pool are moved into `low_priority_review` instead of
the main `review` bucket.
The page footer prints the rerun command that uses the active positive and hard-negative
directories.

To rebuild the active reference directories from all prior labels after changing the gate:

```powershell
.\.photo_env\Scripts\python.exe .\review_target_matches.py --target-output .\gcy_target_matches_insightface_learned --learning-root .\gcy_target_matches_insightface\review_learning --rebuild-active-refs --export-only
```

## Key Improvements Applied

- Windows defaults: paths are project-local, and `--device auto` uses CUDA when PyTorch sees the RTX 3060 Ti.
- Lower unknown rate: broader prompts plus relaxed confidence thresholds from `claude.txt`.
- Faster scan: SHA/pHash/blur metadata is processed in parallel with `--scan-workers`.
- Better baby clustering: all valid faces in each baby photo are embedded and clustered; one photo can appear in multiple `by_face/<cluster>` folders.
- Target-person retrieval: `--target-engine facenet|insightface`, positive references from `gcy`, negative examples from `wrong`, plus filters for text-heavy images, tiny faces, and crowded group photos.
- InsightFace on Windows: the local environment uses `onnxruntime-directml`, so `--target-engine insightface` can run through DirectML without installing a separate CUDA/cuDNN runtime.
- Active learning review: `review_target_matches.py` provides a local thumbnail review page, records human labels, and only turns high-quality correct labels into positive face reference crops for the next target search run. Wrong labels are split into hard negatives and global junk.
- Calibration apply: `calibration_report.py --apply-config` writes reviewed-label threshold recommendations to `review_learning/target_search_config.json`; GUI and rerun commands use it automatically on the next target search.
- Context smoothing evaluation: `context_smoothing_eval.py` tests event/window-based CLIP image similarity before any context propagation is enabled in the production target-search flow.

## Review Learnings

The first InsightFace review pass produced 288/288 correct high-confidence matches. Among
reviewed `review` items, 1168 were correct and 77 were wrong at the time of analysis.
After adding the positive-learning gate, rebuilding the existing review labels kept 864
reviewed-correct crops as active positive refs and skipped 645 weak correct labels from the
learning pool. The skipped labels remain reviewed-correct; they just no longer affect the
next retrieval run. With original seed refs included, the current active positive pool is
929 refs.
The cleaned rerun (`gcy_target_matches_insightface_cleaned`) produced 320 high-confidence
matches and 2818 review matches. Reusing the existing labels leaves 11 new high-confidence
items and 1478 new review items pending; the reviewed high-confidence bucket still has zero
known wrong matches.
After wrong-label stratification, 39 reviewed wrong labels stayed as hard negatives and 134
reviewed wrong labels moved to the global junk pool. The active negative pool is now 501
refs: 462 seed negatives plus 39 reviewed hard negatives. The hard-negative rerun
(`gcy_target_matches_insightface_hardneg`) produced 339 high-confidence matches and 2844
review matches; among already-reviewed high-confidence items it still has 311 correct and
0 known wrong.

Context smoothing evaluation:

```powershell
.\.photo_env\Scripts\python.exe .\context_smoothing_eval.py --target-output .\gcy_target_matches_insightface_cleaned --learning-root .\gcy_target_matches_insightface\review_learning --candidate-scope all --context-threshold 0.94 --max-anchor-rank-distance 12 --output-dir .\gcy_target_matches_insightface_cleaned\context_smoothing_eval_all
```

Only 5 of 1693 labeled-scope images and 1 of 4632 all-scope images had EXIF time, so event
grouping falls back mostly to export mtime and must be treated as a nearby-order heuristic,
not real capture time. With the conservative window and threshold, full-image CLIP context
found 9 all-scope suggestions at threshold 0.94; 3 reviewed suggestions were all correct
and 6 were unlabeled. Lower thresholds recall more true matches but introduce known wrong
items, so context smoothing should create a `context_review` priority bucket, not automatic
high-confidence matches.

Practical rules:

- Treat `high_confidence` as the precision bucket: keep `high_threshold=0.56` and require no hard reject reasons.
- Keep `review_threshold=0.48` for recall. Most reviewed items above this threshold were still correct.
- Treat `text_or_screenshot_like` as a risk signal, not a standalone reject signal. Most wrong review items are text/chat/collage/screenshot-like, but many true matches have the same surface form.
- The high-risk review zone is the combination of text/chat/collage/screenshot-like content plus low similarity or a nearby negative: `best_similarity < 0.52`, `match_margin < 0.06`, or `too_close_to_negative`.
- Use small-face, many-face, and text-heavy signals to keep items out of `high_confidence`; split or prioritize them in review instead of mixing them with clean photo-like candidates.
- Negative examples are most useful for repeated lookalikes. `too_close_to_negative` should suppress high confidence, but not automatically discard review items because some true matches are also close to negative examples.
- Keep clear wrong-person crops as hard negatives even when the full image is text/chat/screenshot-like. Tiny-avatar, blurry, or crowded wrong samples are better treated as global junk; otherwise they suppress true matches and pollute target-specific negative space.
- Use learned negatives to reduce review load, not to delete candidates. If `match_margin < 0` against a strong negative, put the item into `low_priority_review`; inspect that bucket later only when you need maximum recall.
- Full-image CLIP context is useful for ranking near-duplicate scenes, but the current WeChat export lacks reliable capture time. It is not strong enough to auto-promote broad review items without a stricter window or body/clothing crop.
- The reviewer must judge the red-boxed face, not only the whole image. This avoids poisoning the positive/negative pools in group photos.
- The old CLIP baby-photo filtering plus FaceNet clustering path is useful only for coarse organization. Target-person retrieval should use InsightFace + active positive/negative reference directories.
- Safer cache handling: stage cache keys no longer overwrite the source image cache key.
- Review support: `review/contact_sheets.html` samples each category and top baby face clusters for quick manual QA.
- Target-person scoring now keeps the old raw `best_similarity`, but uses `match_score` for
  bucketing by default. `match_score` blends the best positive ref with a weighted Top-K
  positive-ref score and a small face-quality penalty. Use `--target-score-mode max` to compare
  against the old max-similarity decision rule.
- Low-priority review is now filtered more aggressively. Learned-negative-veto candidates with
  weak score, poor face quality, tiny face geometry, strong text/screenshot signals, crowded
  scenes, or a much closer negative match are marked as `filtered_low_priority` in CSV and hidden
  from the review UI.

## Current `wechat_decoded2` Run

The current organized input is `wechat_decoded2`. Generated results for this input now live
under `runs/wechat_decoded2`:

- Scan/image cache: `runs/wechat_decoded2/gcy_target_cache`
- Target search result: `runs/wechat_decoded2/gcy_target_matches_hardneg`
- Shared review learning root: `gcy_target_matches_insightface/review_learning`

To migrate face-cache rows after moving the input tree:

```powershell
.\.photo_env\Scripts\python.exe .\migrate_target_cache.py --input .\wechat_decoded2 --output-cache .\runs\wechat_decoded2\gcy_target_cache --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg --scan-workers 8 --rebuild-target-cache
```

To rerun the current target search:

```powershell
.\.photo_env\Scripts\python.exe .\photo_workflow.py --input .\wechat_decoded2 --mode target-search --target-engine insightface --target-face-dir .\gcy_target_matches_insightface\review_learning\active_positive_refs --target-negative-face-dir .\gcy_target_matches_insightface\review_learning\active_negative_refs --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg --output .\runs\wechat_decoded2\gcy_target_cache --scan-workers 8 --batch-size 64 --target-config .\gcy_target_matches_insightface\review_learning\target_search_config.json
```

To use the local workflow GUI:

```powershell
.\scripts\start_gui.ps1 -Open
```

In the GUI, choose only the required input folders for a fresh project:

- `Input Photos`: the exported photo tree to search.
- `Initial Target Photos`: clear single-person photos of the target child.

`Seed Wrong Photos` is optional. `Run Output Root`, `Learning Store`, and `Final Export` are
created automatically unless you choose different locations.

To export final target-person photos:

```powershell
.\scripts\export_final_matches.ps1
```

This writes the final union of algorithm high-confidence matches and human-reviewed `correct`
images to `runs/wechat_decoded2/final_matches`.

To build a calibration report from reviewed labels:

```powershell
.\scripts\calibration_report.ps1
.\scripts\calibration_report.ps1 -ApplyConfig
```

The report helps tune `target-high-threshold`, `target-review-threshold`, and low-priority
filter settings with precision/recall measured from your own labels. In the GUI, use
`Apply Calibration` to write the recommendation to
`gcy_target_matches_insightface/review_learning/target_search_config.json`; the next
`Run Target Search` uses it automatically. The current reviewed labels recommend
`target_high_threshold=0.73` and `target_review_threshold=0.67`.

To reset generated data before using a different input set or target-person reference set:

```powershell
.\scripts\clean_generated_data.ps1 -DryRun
.\scripts\clean_generated_data.ps1 -Confirm DELETE_GENERATED_DATA
```

To open the review UI for only the new/pending items by default:

```powershell
.\.photo_env\Scripts\python.exe .\review_target_matches.py --target-output .\runs\wechat_decoded2\gcy_target_matches_hardneg --learning-root .\gcy_target_matches_insightface\review_learning --port 7860
```

As of the latest run, `wechat_decoded2` has 6059 scanned images. Target search produced
84 high-confidence candidates, 404 main-review candidates, 15 low-priority-review candidates,
and 1010 filtered-low-priority rows hidden from review. Existing labels leave 0 primary pending
items and 0 low-priority pending items. The active learning pool has 963 positive refs,
1043 hard-negative refs, 265 global-junk refs, and 289 weak-positive reviewed crops that are
kept out of the positive learning pool. Text/chat/screenshot-like context is no longer a
hard-negative veto; face crop quality, size, crowding, and target similarity decide whether a
wrong label joins `active_negative_refs`.
