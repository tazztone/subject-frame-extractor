# Agent Rules & Test Commands

## Test Execution

- All tests: `bash scripts/linux_test_all.sh`
- Unit tests: `bash scripts/linux_test_unit.sh`
- UI/Playwright tests: `bash scripts/linux_test_ui.sh`
- Integration tests: `bash scripts/linux_test_integration.sh`
- SAM3 tests: `bash scripts/linux_test_sam3.sh`
- Regression tests: `uv run --no-sync pytest tests/regression/ --no-cov -v`
- Update visual baselines (serial only): `uv run pytest -n 0 --no-cov --update-baselines tests/ui/test_visual_regression.py`
- Full testing strategy and mocking rules: `tests/README.md`

## Active Rules

- **SAM3.1 Multiplex**: The project's default tracker model and baseline for all integration tests.
- **Architectural Isolation**: NEVER import from `ui/` inside `core/`.
- **Code Discovery**: Use the `codebase-memory-mcp` graph tools (`search_graph`, `trace_path`, `get_code_snippet`, `query_graph`). Static code reference files are no longer generated.
- **UI Safety Contract**: Event methods in `app_ui.py` MUST be wrapped in `@safe_ui_callback("Context")` from `ui.decorators`.
- **Unhashable Config**: NEVER use `@lru_cache` on functions taking `Config`.
- **Test Coverage Constraint**: Running individual tests directly with pytest will fail the global coverage threshold check (`fail-under=80`). Run the full unit/integration suite, or append `--no-cov` (e.g. `pytest tests/unit/test_signatures.py --no-cov`) during isolated test runs.
- **SAM3 BBox Prompts**: Call `add_bbox_prompt(frame_idx, obj_id, bbox_xywh, img_size)` with pixel `bbox_xywh`. The wrapper normalizes to `[0.0, 1.0]` (`[x/w, y/h, bw/w, bh/h]`) and sets `bounding_box_labels=[1]`. Never pass pre-normalized coordinates.
- **Thread-Safe Mocking**: NEVER invoke `unittest.mock.patch` inside spawned/background threads. Doing so is thread-unsafe, leaks mocks globally (e.g. `PIL.Image.open`), and causes flaky failures in parallel test suites (`pytest-xdist`). Apply patches in the main test thread instead.
