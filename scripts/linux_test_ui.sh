#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "Error: 'uv' not found." >&2; exit 1; }

WORKERS=${PYTEST_WORKERS:-auto}
mkdir -p tests/results/failures tests/results/logs

if [ $# -eq 0 ]; then
    uv run --no-sync pytest tests/ui/ -n "$WORKERS" -o "addopts=-v --tb=short"
else
    uv run --no-sync pytest tests/ui/ -n "$WORKERS" -o "addopts=-v --tb=short" -m "not integration and not gpu_e2e" "$@"
fi
