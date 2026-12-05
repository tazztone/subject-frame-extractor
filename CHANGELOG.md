# Changelog

All notable changes to the Subject Frame Extractor project.

## [Unreleased]

### Added
- **Multi-Class Subject Architecture**: detection and tracking now support all 80 COCO classes instead of people only.
- **Subject Class selector** in the UI for targeting cars, animals, and other object types.
- **YOLO26 family support**: n, s, m, l, and x variants alongside the default YOLO12l-Seg detector.
- Gallery sorting options, pagination, virtual scrolling, and a before/after seed comparison view.

### Changed
- **Performance optimization suite**: narrowed analysis locking, batch image and mask pre-loading, parallel mask post-processing, vectorized filtering and IoU calculations.
- **Subject terminology** standardized across models, managers, events, and the UI; `PersonDetector` renamed to `SubjectDetector`.
- **Documentation consolidated** into `docs/ARCHITECTURE.md`; README architecture, CLI examples, and license corrected.
- **License** changed to Apache-2.0.

### Fixed
- SAM3 bbox prompts now use normalized coordinates with `bounding_box_labels=[1]`, fixing multiplex tracking failures.
- SAM3 propagation migrated to the `propagate_video` API.
- Thread-unsafe mock leaks and UI test timing flakes resolved.

## [4.0.0] - 2026-02-07

CLI-first release and photo culling MVP.

### Added
- **Headless CLI** with `extract`, `analyze`, `full`, `filter`, and `status` commands.
- **Photo culling MVP**: RAW preview ingest, AI scoring, and XMP sidecar export for Lightroom and Capture One.
- Extraction fingerprinting and resume support for repeatable runs.

### Changed
- **Caching and idempotency** across pipeline stages.
- **Dependency management** moved to `pyproject.toml`; `requirements.txt` removed.
- Documentation reorganized around the CLI and photo workflows.

## [3.0.0] - 2026-02-06

Extensibility release.

### Added
- **Operator plugin framework** with `@register_operator` and automatic discovery.
- NIQE, simple CV, entropy, face metric, and mask operators.
- Operator examples and documentation under `docs/examples/operators/`.

### Changed
- Analysis pipeline switched to operators only; legacy metric code deprecated.
- `ApplicationState` extended with history tracking; scene handling migrated to it.
- UI and end-to-end test suite stabilized.

## [2.1] - 2026-02-03

### Changed
- **SAM3 API alignment**: `SAM3Wrapper` and `MaskPropagator` now use the official `propagation_direction="both"` API.
- Propagation efficiency improved by removing redundant forward and backward passes.
- `SeedSelector` object detection migrated to `Sam3Processor`.

## [2025-12-27] - UI & UX Overhaul

### Changed
- Improved UI visual hierarchy, clarity, and accessibility in `app_ui.py`.
- Refactored UI architecture for maintainability.
- Migrated project configuration to `pyproject.toml`.
- Fixed the SAM3 "Unexpected error in mask generation" failure.

## [2025-12-26] - SAM3 High-Level API Integration

### Changed
- Refactored `SAM3Wrapper` to use the `Sam3VideoPredictor` high-level API.
- Fixed object detection in `SeedSelector` using `Sam3Processor`.
- Updated documentation generation scripts.

## [2025-12-25]

- Optimized SAM3 integration performance and cleanup.
- Fixed "Find People" tests and integration suite issues.
- Fixed queue drain and system log visibility bugs.

## [2025-12-23] - Comprehensive Testing Framework

### Added
- Unit and E2E coverage framework.
- Detailed testing documentation.

## [2025-12-20] - Legacy Cleanup & SAM3 Rewrite

### Changed
- Removed legacy YOLO, DAM4SAM, and Grounded-SAM-2 dependencies.
- Rewrote SAM3 integration to follow the official API patterns.
- Updated setup scripts for SAM3 and CI compatibility.

## [2025-12-16] - Modular Architecture Refactor

### Changed
- Split monolithic `app.py` into the `core/` package.
- Split `AppUI` into specialized handlers for extraction, analysis, and filtering.
- Refactored `scene_utils` into focused modules.
- Fixed circular imports.

## [2025-09-17] - SAM2 Integration

### Added
- SAM2 segmentation and mask propagation.
- `scenedetect` for automatic scene boundary detection.
- Real-time FFmpeg progress monitoring.

## [2025-09-15] - Face Analysis Upgrade

### Changed
- Replaced DeepFace with InsightFace.
- Added live analysis statistics and progress bars.

## [2025-06-13] - Initial Foundation

- Integrated DeepFace for face similarity (later replaced by InsightFace).
- Refactored frame extraction to use FFmpeg.
- Initial commit: YouTube screenshot extractor script (2024-09-07).
