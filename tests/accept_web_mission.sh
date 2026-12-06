#!/usr/bin/env bash
# Executable replacement for the prose acceptance instruction.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYGLET_HEADLESS=1
export NODE_PATH="${NODE_PATH:-}"
uv run --with pyglet --with moderngl --with numpy --with pytest python -m pytest -q
node tests/test_brain3d.js
node tests/test_brain_frontend.js
systemctl --user restart brain-server
for attempt in {1..30}; do
  if curl --fail --silent http://127.0.0.1:8791/ -o /dev/null; then break; fi
  sleep 1
done
node tests/web_mission_browser.cjs
curl --fail --silent --output /dev/null --write-out 'brain-server HTTP %{http_code}\n' http://127.0.0.1:8791/
echo 'Web Mission acceptance: passed'
