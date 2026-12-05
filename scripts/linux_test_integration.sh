#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "Error: 'uv' not found." >&2; exit 1; }

NVIDIA_LIBS=$(find "$PWD/.venv/lib/python3.12/site-packages/nvidia" -type d -name "lib" | paste -sd : -)
export LD_LIBRARY_PATH="${NVIDIA_LIBS}:${LD_LIBRARY_PATH:-}"
export PYTEST_INTEGRATION_MODE=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

uv run --no-sync pytest tests/integration/ -o "addopts=-v --tb=short" -m "integration or gpu_e2e" --no-cov "$@"
