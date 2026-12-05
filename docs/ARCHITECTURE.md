# Architecture

Subject Frame Extractor turns raw video, image folders, and RAW photo libraries into curated, quality-scored frames. A Gradio application and a headless CLI share the same core pipelines. This document is the architecture source of truth. Update it when structure, contracts, or invariants change.

## System Overview

```text
Video / image folder / YouTube URL
  → Extraction       thumbs/, scenes.json, frame_map.json, video_lowres.mp4
  → Pre-Analysis     scene_seeds.json
  → Propagation      masks/, mask_metadata.json
  → Analysis         metadata.db
  → Filtering        kept and rejected frames
  → Export           crops, metadata.json/csv, XMP sidecars
```

- `app.py` builds the Gradio UI: Source, Subject, Scenes, Metrics, and Export tabs.
- `cli.py` exposes `extract`, `analyze`, `full`, `status`, and `filter`.
- `core/` is headless.

## Stack

| Layer | Technology |
|---|---|
| Runtime | Python 3.10–3.12, PyTorch with CUDA |
| UI | Gradio 6.x |
| Config | Pydantic v2 and pydantic-settings; `.env` and `APP_*` environment variables |
| Segmentation and tracking | SAM 3.1, vendored in `sam3_vendored/` |
| Subject detection | YOLO12l-Seg (default) and YOLO26 ONNX (80 COCO classes), onnxruntime-gpu |
| Face analysis | InsightFace `buffalo_l`, MediaPipe landmarks |
| Quality | NIQE, Laplacian sharpness, entropy, pHash, LPIPS |
| Media | FFmpeg, OpenCV, yt-dlp, ExifTool |
| Data | SQLite in WAL mode, JSON artifacts |
| Tooling | uv, pytest, Playwright, Ruff, Pyright |

## Repository Map

```text
app.py, cli.py                  UI and CLI entry points
core/
  pipelines.py                  stage orchestration; yields typed results
  managers/                     ModelRegistry, SAM3Wrapper, extraction, analysis,
                                subject detector, face, media session, thumbnails
  operators/                    auto-discovered quality metric plugins
  scene_utils/                  seeding, mask propagation, scene detection, FFmpeg
  config.py                     Pydantic settings
  events.py, models.py          UI events and data contracts
  database.py, db_schema.py     SQLite metadata and migrations
  filtering.py, export.py       vectorized selection, cropping, sidecars
  application_state.py          serializable UI state
  photo_utils.py, xmp_writer.py RAW preview ingest and XMP sidecars
ui/
  app_ui.py                     layout, event handlers, _run_pipeline
  tabs/, handlers/, components/ feature tabs, event logic, LogViewer
  decorators.py                 safe_ui_callback
tests/                          unit, integration, ui, regression
sam3_vendored/                  vendored SAM 3.1; treat as read-only
```

## Pipeline Stages

| Stage | Entry point | Work | Writes |
|---|---|---|---|
| Extraction | `execute_extraction` | FFmpeg extraction with scene detection, or folder/RAW ingest | `thumbs/`, `scenes.json`, `frame_map.json`, `video_lowres.mp4`, `run_fingerprint.json`; folder ingest also writes `source_map.json` |
| Pre-Analysis | `execute_pre_analysis` | Selects a seed frame per scene by face, text, YOLO, or automatic strategy | `scene_seeds.json`, `run_config.json` |
| Propagation | `execute_propagation` | Propagates masks from seeds with SAM 3.1; skipped for image folders | `masks/`, `mask_metadata.json` |
| Analysis | `execute_analysis` | Runs operators per frame in a thread pool | `metadata.db` |
| Filter and Export | `filtering.py`, `export.py` | Applies thresholds and deduplication, renders crops, writes sidecars | `exported_<timestamp>/`, `metadata.json`, `metadata.csv`, XMP |

`execute_analysis_orchestrator` chains pre-analysis, propagation, and analysis. `execute_full_pipeline` chains extraction into that flow. Pipelines stream progress and finish with a typed result; `_run_pipeline` stops at the first one.

## Data Contracts

| Artifact | Purpose |
|---|---|
| `AnalysisParameters` | Normalized run configuration. `from_ui` resolves COCO class names to IDs. |
| `PreAnalysisResult` | Typed pre-analysis hand-off: scenes plus UI update payloads. |
| `frame_map.json` | Lists extracted source-frame indices; sorted order maps them to filenames. |
| `scenes.json` | Shot boundaries as `[start, end]` pairs. |
| `scene_seeds.json` | Seed frame, prompt, metrics, and status per scene. |
| `mask_metadata.json` | Per-frame mask path and mask metrics. |
| `metadata.db` | Per-frame quality metrics, indexed for filtering. |
| `run_config.json` | Exact run parameters for reload and resume. |
| `run_fingerprint.json` | Input and settings hash for skip-if-unchanged logic. |
| `video_lowres.mp4` | Low-resolution proxy used during propagation. |

## Concurrency and Resources

- `_run_pipeline` wraps pipelines as generators, streams typed results to Gradio, and keeps the UI responsive.
- Logging is queue-first: `AppLogger` → `GradioQueueHandler` → `progress_queue`; `LogViewer` drains it on a 0.5 s timer. Do not yield transient progress directly to `unified_log`.
- `ModelRegistry` loads lazily, shares models across stages, uses a registry `RLock` plus per-model locks, clears caches on OOM, and falls back to CPU when tracker initialization fails.
- `ThumbnailManager` is an LRU cache bounded by item count and bytes.
- `AnalysisPipeline` pre-loads image and mask batches, then uses `ThreadPoolExecutor`. InsightFace calls are serialized by a processing lock; other operators run in parallel.
- SAM 3.1 keeps temporal state in VRAM. Run GPU integration tests serially; parallel workers that load models cause out-of-memory failures.

## Integrations

| Integration | Role |
|---|---|
| SAM 3.1 | Segmentation and video propagation through `SAM3Wrapper`, which resolves a local checkpoint in `models/`. |
| YOLO26 / YOLO12l-Seg | Subject detection and masks from ONNX models. |
| InsightFace | Face embeddings and similarity with `buffalo_l`. |
| MediaPipe | Face landmarks, eyes-open, and pose. |
| Hugging Face Hub | Model downloads; set `APP_HUGGINGFACE_TOKEN` when needed. |
| FFmpeg | Extraction, proxy creation, cropping, export, and `showinfo` timing. |
| yt-dlp | YouTube ingest into `downloads/`. |
| ExifTool | RAW preview extraction without demosaicing. |
| SQLite | Metadata storage. |

SAM 3.1 prompts use normalized `[0, 1]` boxes (`[x/w, y/h, bw/w, bh/h]`) with `bounding_box_labels=[1]`. The wrapper routes prompts through the PVS tracker path and sets `hotstart_delay=0` and `masklet_confirmation_enable=False` so the first seed produces a mask.

## Invariants

- `core/` must never import from `ui/`.
- Event methods in `app_ui.py` must be wrapped in `@safe_ui_callback`. Keep its generator branch (`yield from`), or streaming pipelines lose error handling.
- Reactive state that drives Gradio `.change()` listeners starts as `None`, never `[]` or `0`. An empty successful load sets `[]`, which stops the loop.
- Multi-component updates return a dict keyed by component; use `gr.update(...)` for values and visibility.
- Complex emoji constants use explicit Unicode escapes in every layer. The same bytes must appear in `config.py`, the UI, and backend comparisons.
- Pydantic events use `validate_assignment=True`, strip whitespace, and enforce cross-field rules with `model_validator`.
- Log lines carry level tags (`[INFO]`, `[ERROR]`, `[DEBUG]`, `[SUCCESS]`, `[WARNING]`); `GradioQueueHandler` adds them.
- SAM 3.1 callers pass pixel `bbox_xywh` to `SAM3Wrapper.add_bbox_prompt`, which normalizes to `[0, 1]` for raw SAM 3.1 predictor requests. Never pass pre-normalized coordinates to `SAM3Wrapper`.
- Do not use `@lru_cache` on functions that take `Config`; `Config` is unhashable.
- Operators register with `@register_operator`. Filtering discovers their `filter_definitions`; operators without them produce no filter.
- Type hints are mandatory. Docstrings are Google style.

## Extending

- **Operator**: implement `config` and `execute(ctx)` in `core/operators/`, add `@register_operator`, and expose `filter_definitions` if the metric is filterable. See `docs/examples/operators/pixel_count.py`.
- **Pipeline stage**: return a typed Pydantic result, yield progress, and update the orchestrator.
- **UI control**: update the event model, tab builder, and handler signature together. Gradio fails silently when input and output counts drift.

## Risks and Known Issues

- **VRAM**: SAM 3.1 needs roughly 8 GB for high-resolution video. Long videos and multiple objects increase pressure; CPU fallback is much slower.
- **Gradio state**: state must be returned from every handler that changes it, or the UI goes stale.
- **Mask integrity**: masks are files referenced by `metadata.db`. Deleting `masks/` manually leaves the database inconsistent.
- **SAM 3.1 session state**: high-level bbox APIs can reset the session and drop other objects. Use `SAM3Wrapper`.
- **Legacy path**: full-frame JPEG propagation remains a fallback and is I/O bound; `video_lowres.mp4` is the fast path.

## Further Reading

- `README.md`: install, quick start, CLI, configuration.
- `AGENTS.md`: agent rules and test commands.
- `tests/README.md`: testing strategy, mocks, Playwright patterns.
- `scripts/README.md`: runners and audit scripts.
- `CHANGELOG.md`: release history.
