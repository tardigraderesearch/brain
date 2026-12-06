#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ ! -x .venv/bin/python ]] || ! cmp -s uv.lock .venv/.brain-uv.lock; then
    uv sync --locked
    cp uv.lock .venv/.brain-uv.lock
fi
exec .venv/bin/python native/brain_native.py "$@"
