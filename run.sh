#!/usr/bin/env bash
set -euo pipefail
# Retain the old Brain selector as an alias.
if [[ ${1:-} == brain || ${1:-} == --brain ]]; then shift; fi
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/launcher/brain" "$@"
