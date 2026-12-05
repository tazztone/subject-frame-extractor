# Developer Utility Scripts

This directory contains test runners and quality auditing.

## Test Runners

| Script | Platform | Purpose | Usage |
| :--- | :--- | :--- | :--- |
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

## Setup

Install the Chromium browser binaries required for Playwright tests:

```bash
uv run playwright install --with-deps chromium
```

---

## Auditing, Reference, & Analysis

| Script | Type | Purpose | Usage |
| :--- | :--- | :--- | :--- |
| [run_ux_audit.py](run_ux_audit.py) | Python | Runs the UX accessibility audit (Axe-core), layout diagnostics, and responsiveness checks. | `uv run python scripts/run_ux_audit.py` |
| [verify_quality.py](verify_quality.py) | Python | Evaluates pipeline outputs (mask yield rates, face similarities, average NIQE metrics) and appends results to `tests/integration/HISTORY.csv`. | `uv run python scripts/verify_quality.py <output_directory>` |

> [!NOTE]
> Run Python scripts through `uv` (for example, `uv run python scripts/<script_name>`) so they use the project environment.
