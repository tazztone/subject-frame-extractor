#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "Error: 'uv' not found." >&2; exit 1; }

PYTEST_INTEGRATION_MODE=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    uv run --no-sync pytest -m sam3 --no-cov "$@"
