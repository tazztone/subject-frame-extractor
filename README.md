# Subject Frame Extractor

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)](https://pytorch.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio%206.x-ff5000)](https://gradio.app/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

An AI-powered tool for extracting, analyzing, and filtering high-quality frames from video footage. Designed for dataset builders (LoRA / Dreambooth training), content creators, and researchers who need curated image sets from raw video — not just raw frame dumps.

Also includes a **Photo Culling** mode for scoring and rating RAW photo libraries.

## Tech Stack

| Layer | Technology |
|---|---|
| Runtime | Python 3.10+ (3.12 recommended) |
| UI | Gradio 6.x |
| Segmentation | SAM 3.1 (Segment Anything Model 3.1, Facebook Research) |
| Object detection | YOLO26 ONNX (80 COCO classes) |
| Face analysis | InsightFace (similarity matching, blink detection, head pose) |
| Quality scoring | NIQE (perceptual), Laplacian variance (sharpness), pHash + LPIPS (dedup) |
| Video / media | FFmpeg, yt-dlp |
| RAW processing | ExifTool (embedded preview extraction — no demosaicing) |
| Data | PyTorch, NumPy, OpenCV, SQLite, Pydantic |
| Dependency management | uv |

## Architecture

```
/
├── app.py                  # Gradio UI entry point
├── cli.py                  # Headless CLI (extract / analyze / full / status / filter)
├── core/
│   ├── pipelines.py        # Stage orchestration
│   ├── managers/           # Model registry, SAM3, extraction, analysis, face, media
│   ├── operators/          # Auto-discovered quality metric plugins
│   ├── scene_utils/        # Seeding, mask propagation, FFmpeg helpers
│   ├── config.py           # Pydantic settings
│   ├── database.py         # SQLite metadata store
│   ├── filtering.py        # Vectorized selection and deduplication
│   ├── export.py           # Cropped frame export and sidecars
│   └── photo_utils.py      # RAW preview ingest
├── ui/                     # Gradio tabs, handlers, components
├── sam3_vendored/          # Vendored SAM 3.1 package
├── tests/                  # Unit, integration, UI, regression tests
└── scripts/                # Linux/Windows runners and audits
```

**Pipeline:** Extract frames → scene segmentation → AI seeding (face ref / text / YOLO) → SAM 3.1 propagation → quality metrics → interactive filtering → AR-aware crop export.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the authoritative architecture, data contracts, and invariants.

## Key Features

- **Extraction strategies** — keyframes, fixed intervals, scene-based, every Nth frame; YouTube URL support
- **Multi-class tracking** — find and track any of 80 COCO objects via YOLO + SAM 3.1; open-vocabulary text descriptions
- **Face matching** — find every frame of a specific person using InsightFace reference photo
- **Quality filtering** — interactive sliders for sharpness, contrast, NIQE perceptual score
- **Smart deduplication** — pHash + LPIPS removes near-identical frames per scene
- **AR-aware export** — subject-centred crops in 1:1, 9:16, 16:9, or custom ratios
- **Photo culling mode** — RAW preview extraction (CR2, NEF, ARW, DNG, ORF…), AI scoring, export to Lightroom/Capture One XMP sidecar star ratings

## Quick Start

**Prerequisites:** Python 3.10+, FFmpeg in PATH, CUDA GPU recommended (~8 GB VRAM for SAM 3.1)

```bash
git clone --recursive https://github.com/tazztone/subject-frame-extractor.git
cd subject-frame-extractor
uv sync

# Launch Gradio UI
uv run python app.py
# → http://127.0.0.1:7860
```

## CLI Usage

```bash
# Extract frames
uv run python cli.py extract video.mp4 ./results --nth-frame 10

# Run AI analysis (with face reference)
uv run python cli.py analyze --session ./results --source video.mp4 --face-ref person.png --resume

# Full pipeline in one command
uv run python cli.py full --source video.mp4 --output ./results --face-ref person.png

# Filter analyzed frames
uv run python cli.py filter --session ./results --quality-min 40

# Photo culling: ingest RAW previews, then analyze and export from the Export tab
uv run python cli.py extract /path/to/raws ./photo_session
uv run python cli.py analyze --session ./photo_session --source /path/to/raws
```

## Configuration

See `core/config.py` for the full Pydantic schema. Key settings:

| Category | Key Fields | Default |
|---|---|---|
| Paths | `logs_dir`, `models_dir`, `downloads_dir` | `outputs/logs`, `models`, `downloads` |
| Models | `default_face_model_name`, `default_tracker_model_name` | `buffalo_l`, `sam3` |
| Performance | `analysis_default_workers`, `cache_size` | `4`, `200` |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for architecture details and [AGENTS.md](AGENTS.md) for critical rules and development guidelines.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

## Technical Debt & Roadmap

This project uses a semi-automated TODO tracking system to prioritize refactors and features.

- **Check Current Debt**: Run `uv run python scripts/generate_todo_report.py` to generate `TODO_REPORT.md`.
- **Top 20 Summary**:
    1.  [High] Refactor `core/pipelines.py` to use modular `core/managers`. (In Progress)
    2.  [High] Implement thread-safe model access for InsightFace.
    3.  [Medium] Add temporal consistency smoothing between frames in `MaskPropagator`.
    4.  [Medium] Add adaptive quality thresholds based on propagation distance.
    5.  [Low] Support demosaicing for RAW photo ingest (currently uses previews).
