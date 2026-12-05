# Testing Strategy & Patterns

This is the developer-facing source of truth for running and writing tests. Agent-oriented quick rules live in `AGENTS.md`.

**Last reviewed:** 2026-12-05

## Tiered Testing Strategy

| Layer | Directory | Description | Runner |
|-------|-----------|-------------|--------|
| **Unit** | `tests/unit/` | Fast tests for core logic. Function-level, heavily mocked. | `pytest` |
| **Integration** | `tests/integration/` | Real backend pipeline tests with real PyTorch models. | `pytest` |
| **UI (E2E)** | `tests/ui/` | Playwright automation against a mock-backed Gradio app. | `pytest + playwright` |
| **UX Audit** | `tests/ui/test_component_verification.py` + `tests/ui/test_visual_regression.py` + `tests/ui/test_app_flow.py` | Accessibility (Axe), layout, and responsiveness checks. | `pytest` |
| **GPU E2E** | `tests/integration/test_gpu_e2e.py` | Real inference on real hardware. | `pytest` (serial) |
| **Accuracy** | `tests/integration/test_accuracy.py` | IoU and mask-stability checks for propagation. | `pytest` (`gpu_e2e`) |

### Specialized Test Files

| File | Purpose |
|------|---------|
| `tests/integration/test_accuracy.py` | **Precision baseline.** Checks mask IoU against the seed box (IoU > 0.75) and per-frame mask area (> 0.5%). It expects `SAM3_repo/assets/videos/bedroom.mp4`; that asset is not checked in, so the test skips unless you supply it. |
| `tests/integration/test_gpu_e2e.py` | Real inference smoke tests: model loading, bbox prompts, propagation, face analysis, extraction, analysis, and export. |
| `tests/unit/test_stability.py` | `BatchManager` resource-aware scheduling, `MemoryWatchdog`, and propagation-event validation. |
| `tests/unit/test_concurrency.py` | Verifies that threaded work actually runs in parallel by comparing wall-clock time against a serial baseline. |
| `tests/unit/test_cli_commands.py` | CLI orchestration with mocked pipelines and `_setup_runtime`. |

## Setup & Execution

Run everything through `uv` so the correct environment is used.

### Test Runners

| Script | Purpose | Usage |
| :--- | :--- | :--- |
| `scripts/linux_test_all.sh` | Full suite: unit, integration, UI, regression. Logs timings. | `bash scripts/linux_test_all.sh` |
| `scripts/linux_test_unit.sh` | Fast unit tests. | `bash scripts/linux_test_unit.sh` |
| `scripts/linux_test_integration.sh` | Serial GPU/backend tests. | `bash scripts/linux_test_integration.sh` |
| `scripts/linux_test_ui.sh` | Playwright UI tests with `xdist`. | `bash scripts/linux_test_ui.sh` |
| `scripts/linux_test_sam3.sh` | Heavy SAM3 integration/E2E tests. | `bash scripts/linux_test_sam3.sh` |
| `pytest --cov=core --cov=ui --cov-report=html:htmlcov tests/unit/` | Unit tests plus an HTML coverage report. | `uv run --no-sync pytest --cov=core --cov=ui --cov-report=html:htmlcov tests/unit/` |

Regression tests have no dedicated runner:

```bash
uv run --no-sync pytest tests/regression/ --no-cov -v
```

> [!CAUTION]
> **Never run GPU-heavy integration tests with `pytest -n auto`.**
> Loading multiple 3 GB+ models (SAM3, InsightFace) in parallel workers exhausts VRAM and system RAM. Run `tests/integration/test_gpu_e2e.py` serially or with `-n 1`.

## CI/CD

`.github/workflows/ci.yml` runs three jobs:

1. **`test-and-lint`** — Ruff, unit tests with coverage, and `tests/integration/test_integration_smoke.py --no-cov`.
2. **`ui-tests`** — runs after `test-and-lint`; 15-minute timeout, `PYTEST_WORKERS=4`, and uploads failure screenshots from `tests/results/failures/`.
3. **`gpu-tests` (dry run)** — runs `pytest tests/integration/test_gpu_e2e.py -m gpu_e2e --no-cov` on a standard runner to confirm collection, imports, and skip logic without a GPU.

`.github/workflows/ux-testing.yml` runs the UX audit pytest files (`tests/ui/test_component_verification.py`, `tests/ui/test_visual_regression.py`, `tests/ui/test_app_flow.py`) and `tests/ui/test_accessibility.py` when `core/`, `ui/`, `tests/`, or `scripts/` change. It can refresh and upload visual baselines on manual dispatch.

Pyright is configured in `pyproject.toml` for local use; CI currently runs Ruff, not Pyright.

## Mock-First Philosophy

Unit tests must run without a GPU or model downloads.

- **ML models**: mock `ModelRegistry.get_tracker`, `ModelRegistry.get_face_analyzer`, and the manager loaders. Do not instantiate SAM3 or InsightFace.
- **SAM3**: globally mocked in unit mode through `sys.modules` (see `tests/helpers/mock_env.py`). Set `PYTEST_INTEGRATION_MODE=true` to use the real editable SAM3 install.
- **GPU/Torch**: `tests/helpers/mock_env.py` promotes `torch.cuda` to a real `ModuleType`, so `is_available`, `OutOfMemoryError`, and `empty_cache` behave consistently across workers.
- **OOM testing**: import `OutOfMemoryError` from `tests.conftest` or `tests.helpers.mock_env`. The global torch mock maps `torch.cuda.OutOfMemoryError` to this class.
- **No-op context managers**: `TransparentContext` (from `tests/helpers/mock_env.py`, re-exported by `conftest.py`) replaces `torch.no_grad()` and `torch.inference_mode()`.
- **Tensor setup**: use local numpy-based helpers or `_create_mock_tensor`; avoid `torch.zeros()`/`torch.ones()` in test bodies because they resolve to global mock state.
- **NIQE/PyIQA**: fully mock `torch.hub`, including `download_url_to_file`, `get_dir`, and `load_state_dict_from_url`, to prevent collection-time crashes.
- **High-fidelity I/O mocks**: mirror every method the production code calls. For example, a `urllib.request.urlopen` mock may need `.getheader()`.
- **Patch the consumer, not the provider**: patch the module-level reference the code actually uses, such as `patch("core.system_health.torch.cuda.is_available", ...)`. Bulk runs can otherwise hold stale references.
- **Requirement**: include `create=True` when patching attributes that may not exist on the base mock.
- **Threading**: never call `unittest.mock.patch` inside spawned or background threads. Apply patches in the main test thread.

### Deep Module Mock Wiring

Third-party packages with nested imports (`mediapipe.tasks.python.vision`, `yt_dlp.utils`, `matplotlib.pyplot`) need a correct parent-child module hierarchy.

1. `types.ModuleType` does not auto-create attributes. Define every attribute the code reads explicitly.
2. `from X import Y` expects `X.Y` in `sys.modules` to be the same object attached to `X`. If they differ, `patch("X.Y.target")` patches the wrong object.
3. Define children first, then attach them to the parent:

```python
_mp_vision_mod = _create_mock_module("mediapipe.tasks.python.vision", {"FaceLandmarker": MagicMock()})
_mp_tasks_python_mod = _create_mock_module("mediapipe.tasks.python", {"vision": _mp_vision_mod})
```

### Mock Mode Priority

`_should_skip_mocks()` in `tests/conftest.py` is true when either condition holds:

1. `PYTEST_INTEGRATION_MODE=true`
2. `tests/ui` appears in `sys.argv` (the Playwright process skips global mocks; `tests/mock_app.py` installs them in the server process)

With `xdist`, set the environment variable in the parent shell so workers inherit it.

**Mock source of truth:** all `sys.modules` mocks live in `tests/helpers/mock_env.py`. Both `tests/conftest.py` and `tests/mock_app.py` call `install_mocks()`. Do not define new mock modules elsewhere.

## Gradio 6 & UI Testing

- **SAM3 baseline**: `sam3` (SAM3.1 Multiplex FP16) is the default tracker. `tests/integration/test_gpu_e2e.py` verifies its logic.
- **SAM3 checkpoint**: `SAM3Wrapper` prefers `models/sam3.1_multiplex_fp16.safetensors` and raises a clear `RuntimeError` if loading fails.
- **Hugging Face access**: pass `checkpoint_path` explicitly or point registries at a directory containing the real checkpoint to avoid `401 GatedRepoError` in tests.
- **Type hints**: use `Any` or `dict[str, Any]` for Gradio event-handler return types. `gr.update` causes unnecessary Pyright noise.
- **Accessibility**: give every interactive component a `label`, even when `show_label=False`. Tab audits exclude Gradio-internal `aria-hidden-focus` and `color-contrast` violations; a separate check still fails on critical contrast issues.

### AppDriver

Drive the UI through `tests/ui/app_driver.py::AppDriver`, not raw locators. The `app_driver` fixture returns an instance with the app loaded.

- **Verbs**: `extract`, `pre_analyze`, `propagate`, `analyze`, `export`, `dry_run`, `navigate`, `open_accordion`, `select_strategy`, `load_session`.
- **Assertions**: `expect_status`, `expect_log`, `expect_log_equals`, `expect_visible`, `expect_disabled`, `expect_no_error_toast`.
- Each verb returns `self`, so calls chain: `driver.navigate(Labels.TAB_SUBJECT).pre_analyze().expect_status(...)`.
- Raw `page.locator(...)` is an escape hatch for cases the driver does not model, such as slider keyboard input or gallery `img` counts. Reach it through `driver.page`.
- **Log assertions**: use `driver.expect_log(...)`, which polls and auto-opens the System Logs accordion while tolerating the LogViewer's 0.5 s `gr.Timer`. Do not use `to_have_value(re.compile(...))` snapshot reads. `driver.expect_log_equals("")` is the one snapshot exception, for the clear-logs assertion.
- **Port isolation**: mock servers use `8765 + worker_id`; the helpers live in `app_driver.py` as `PORT` and `BASE_URL`.
- **Locators**: use `tests/ui/ui_locators.py` (`Labels` and `Selectors`); never hardcode UI strings in tests. Emoji must match exactly.
- **Accordions**: `driver.open_accordion(label)` resolves known `elem_id`s and checks `<details open>` / `aria-expanded`, so re-clicking does not collapse an open accordion.
- **Waiting**: use `page.wait_for_timeout(ms)` for animations and `expect(locator).to_be_visible()` or `driver.expect_visible` for backend state changes.
- **Fixtures**: `app_driver`, `app_instance`, `app_server`, `shared_page`, and `shared_analysis_session` are defined in `tests/ui/conftest.py`.

### Visual Regression

`tests/ui/test_visual_regression.py` compares UI states against baseline screenshots using perceptual hashing.

```bash
# Update baselines serially
uv run pytest -n 0 --no-cov --update-baselines tests/ui/test_visual_regression.py
```

Always use `-n 0` for updates; parallel writes race.

## Advanced Testing Patterns

### Property-Based Testing (Hypothesis)

Use Hypothesis for coordinate math, aspect ratios, and boundary conditions (`core/export.py`, `core/operators/crop.py`). See `tests/unit/test_export.py` and `tests/unit/test_seed_selector_strategies.py` for `@given` usage with `st.floats` and `st.integers`.

### CLI Orchestration

To test CLI commands without the ML backend:

1. Mock `_setup_runtime` so no registries or models initialize.
2. Patch pipeline entry points such as `execute_extraction` and `execute_analysis_orchestrator` to return dummy generators.
3. Assert that the correct events are built and Click output is formatted as expected.

See `tests/unit/test_cli_commands.py`.

### Concurrency Regression

To prove code actually runs in parallel:

1. Patch worker functions with a deterministic delay (`time.sleep(0.1)`).
2. Measure wall-clock time for a batch.
3. Assert the elapsed time is close to one task, not the serial sum.

See `tests/unit/test_concurrency.py`.

## Coverage & Performance

- **Enforced coverage**: `--cov-fail-under=80` in `pyproject.toml`. Running a single test file directly usually fails this threshold; append `--no-cov` for isolated runs.
- **Manual report**: `uv run --no-sync pytest --cov=core --cov=ui --cov-report=html:htmlcov tests/unit/` writes `htmlcov/index.html`.
- **Performance log**: `scripts/linux_test_all.sh` writes `tests/results/logs/test_performance.log` in `[duration]s [test_name]` format. Use the slowest-durations section to find tests that need better mocking or optimization.

## Common Gotchas

### Tests Are Deselected

`pyproject.toml` sets `-m 'not integration and not gpu_e2e and not audit and not slow'` by default. Include the marker explicitly:

```bash
uv run pytest tests/integration/test_gpu_e2e.py -m "gpu_e2e" --no-cov
```

### Mocks Stay Enabled in Integration Runs

The global mock system disables only when `PYTEST_INTEGRATION_MODE=true` is exported in the parent shell:

```bash
export PYTEST_INTEGRATION_MODE=true
uv run pytest tests/integration/ -m "integration" --no-cov
```

### Bulk-Run Mock Pollution

**Symptom:** tests pass alone but fail with `TypeError: '>' not supported between instances of 'MagicMock' and 'int'` or `AttributeError` in a full run.

**Cause:** a test changed a global mock attribute (`torch.cuda.is_available`) or a production module holds a stale reference.

**Fixes:**

1. Patch the consumer: `patch("core.managers.sam3.torch", _torch_mod)`.
2. Use the `_restore_mock_modules` autouse fixture in `conftest.py`.
3. Use `_torch_mod.cuda.OutOfMemoryError` for mocked failures so the consumer's `except` clause matches.

### Gradio 6 UI Patterns

- **Lazy accordions**: elements inside a collapsed `gr.Accordion` may not exist in the DOM. Open it first with `driver.open_accordion(...)`.
- **Sliders**: `gr.Slider` renders both a range input and a numeric input. Target `input[data-testid='number-input']` to avoid a strict-mode violation.
- **Dropdowns**: use `get_by_role("listitem")` and `force=True`; the custom list can sit under a transparent overlay.
- **Status timing**: allow ~50–200 ms for reactive updates. Prefer `expect(...).to_contain_text(..., timeout=10000)` over equality checks. "System Reset Ready." is the standard idle indicator.
