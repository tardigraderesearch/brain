#!/usr/bin/env bash
# Read-only native AGY quota command; never send keys to a worker.
set -euo pipefail
[[ $# == 0 ]] || { echo 'usage: agy_usage_capture.sh (no pane argument)' >&2; exit 2; }
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$script_dir/agy_usage_refresh.py"
