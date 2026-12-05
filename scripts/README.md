# Developer Utility Scripts

This directory contains scripts for setting up the environment, running tests, launching the application, and auditing quality metrics.

## Primary Entry Points & Test Runners

| Script | Platform | Purpose | Usage |
| :--- | :--- | :--- | :--- |
| [linux_run_app.sh](linux_run_app.sh) | Linux | Launches the Gradio web UI application. | `bash scripts/linux_run_app.sh` |
| [linux_test_all.sh](linux_test_all.sh) | Linux | Runs the complete test suite (Unit, Integration, UI, Regression) and logs timings to `tests/results/logs/test_performance.log`. | `bash scripts/linux_test_all.sh` |
| [linux_test_unit.sh](linux_test_unit.sh) | Linux | Runs fast unit tests (fully mocked, no GPU dependency). | `bash scripts/linux_test_unit.sh` |
| [linux_test_ui.sh](linux_test_ui.sh) | Linux | Runs parallel UI/E2E browser automation tests using Playwright and `xdist`. | `bash scripts/linux_test_ui.sh` |
| [linux_test_integration.sh](linux_test_integration.sh) | Linux | Runs serial integration tests (requires real PyTorch models and GPU). | `bash scripts/linux_test_integration.sh` |
| [linux_test_sam3.sh](linux_test_sam3.sh) | Linux | Runs heavyweight integration/E2E tests targeting SAM3 tracking. | `bash scripts/linux_test_sam3.sh` |
| [linux_test_cov.sh](linux_test_cov.sh) | Linux | Runs unit tests and generates a local HTML coverage report (`htmlcov/index.html`). | `bash scripts/linux_test_cov.sh` |

Regression tests have no dedicated script; run them directly:

```bash
uv run --no-sync pytest tests/regression/ -v
```

---

## Setup & Updates

| Script | Platform | Purpose | Usage |
| :--- | :--- | :--- | :--- |
| [linux_setup_playwright.sh](linux_setup_playwright.sh) | Linux | Installs and caches the Chromium browser binaries required for Playwright tests. | `bash scripts/linux_setup_playwright.sh` |
| [windows_STANDALONE_install.bat](windows_STANDALONE_install.bat) | Windows | Installs dependencies and sets up the virtual environment. | `windows_STANDALONE_install.bat` |
| [windows_run_app.bat](windows_run_app.bat) | Windows | Launches the Gradio web UI. | `windows_run_app.bat` |
| [windows_update.bat](windows_update.bat) | Windows | Updates application dependencies and packages. | `windows_update.bat` |

---

## Auditing, Reference, & Analysis

| Script | Type | Purpose | Usage |
| :--- | :--- | :--- | :--- |
| [run_ux_audit.py](run_ux_audit.py) | Python | Runs the UX accessibility audit (Axe-core), layout diagnostics, and responsiveness checks. | `uv run python scripts/run_ux_audit.py` |
| [verify_quality.py](verify_quality.py) | Python | Evaluates pipeline outputs (mask yield rates, face similarities, average NIQE metrics) and appends results to `tests/integration/HISTORY.csv`. | `uv run python scripts/verify_quality.py <output_directory>` |
| [update_agents_md.py](update_agents_md.py) | Python | Scans codebase ASTs and generates the code reference files `docs/AGENTS_CODE_REFERENCE.md` and `docs/TESTS_CODE_REFERENCE.md`. Run on demand; these files are not tracked. | `uv run python scripts/update_agents_md.py` |
| [generate_todo_report.py](generate_todo_report.py) | Python | Scans the codebase for TODO/FIXME annotations and writes `TODO_REPORT.md`. | `uv run python scripts/generate_todo_report.py` |
| [take_screenshot.py](take_screenshot.py) | Python | Uses Playwright to take a screenshot of the running web UI at `http://localhost:7860`. | `uv run python scripts/take_screenshot.py` |
| [diff_upstream_sam3.sh](diff_upstream_sam3.sh) | Bash | Diffs the vendored SAM3 library against the upstream Facebook Research repository. | `bash scripts/diff_upstream_sam3.sh` |

> [!NOTE]
> Run Python scripts through `uv` (for example, `uv run python scripts/<script_name>`) so they use the project environment.
