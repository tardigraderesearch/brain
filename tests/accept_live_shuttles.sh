#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export NODE_PATH="${NODE_PATH:-}"
PYGLET_HEADLESS=1 uv run --with pyglet --with moderngl --with numpy --with pytest python -m pytest -q tests native/tests
node tests/test_brain3d.js
node tests/test_brain_frontend.js
systemctl --user restart brain-server brain-viewer
for attempt in {1..30}; do
  if curl --fail --silent http://127.0.0.1:8791/api/brain -o /dev/null; then break; fi
  sleep 1
done
systemctl --user is-active brain-server brain-viewer
uv run --with numpy python native/tests/verify_live_shuttles.py
node tests/live_shuttles_browser.cjs
echo 'Live shuttle acceptance: passed'
