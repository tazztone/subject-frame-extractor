#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
command -v uv >/dev/null || { echo "Error: 'uv' not found." >&2; exit 1; }

uv run --no-sync pytest -n auto --cov-report=html:htmlcov tests/unit/ "$@"
