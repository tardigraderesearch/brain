#!/usr/bin/env bash
set -euo pipefail
session="${BRAIN_AGY_TMUX_SESSION:-antigravity}"
pane=$(tmux capture-pane -p -t "$session")
if printf '%s\n' "$pane" | tail -n 3 | grep -qi 'esc to cancel'; then
    exit 0
fi
# Always close the usage overlay, including when capture or parsing fails.
trap 'tmux send-keys -t "$session" Escape' EXIT
tmux send-keys -t "$session" '/usage' Enter
sleep 5
pane=$(tmux capture-pane -p -t "$session")
# The overlay may be taller than the terminal; scroll one line at a time so
# headings and their quota values are preserved even in a short pane.
for ((i=0; i<40; i++)); do
    tmux send-keys -t "$session" Down
    page=$(tmux capture-pane -p -t "$session")
    pane+=$'\f'"$page"
done
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
output=$(printf '%s\n' "$pane" | python3 "$script_dir/agy_usage_parse.py")
state_dir="$HOME/.hermes/state"
mkdir -p "$state_dir"
tmp=$(mktemp "$state_dir/.agy-usage.XXXXXX")
printf '%s\n' "$output" > "$tmp"
mv -f "$tmp" "$state_dir/agy-usage.json"
