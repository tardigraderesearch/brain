#!/usr/bin/env bash
set -euo pipefail
launcher=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
mkdir -p "$HOME/.local/bin" "$HOME/.local/share/applications" "$HOME/.config/systemd/user"
ln -sfn "$launcher/brain" "$HOME/.local/bin/brain"
printf 'Linked %s -> %s\n' "$HOME/.local/bin/brain" "$launcher/brain"
# Desktop launchers do not necessarily inherit ~/.local/bin in PATH.
exec_path=$HOME/.local/bin/brain
exec_path=${exec_path//\\/\\\\}
exec_path=${exec_path//\"/\\\"}
exec_path=${exec_path//\`/\\\`}
exec_path=${exec_path//\$/\\\$}
exec_path=${exec_path//%/%%}
while IFS= read -r line; do
    if [[ $line == Exec=* ]]; then
        printf 'Exec="%s"\n' "$exec_path"
    else
        printf '%s\n' "$line"
    fi
done < "$launcher/brain.desktop" > "$HOME/.local/share/applications/brain.desktop"
printf 'Installed %s\n' "$HOME/.local/share/applications/brain.desktop"
cp "$launcher/brain-server.service" "$HOME/.config/systemd/user/brain-server.service"
printf 'Installed %s (not enabled or started)\n' "$HOME/.config/systemd/user/brain-server.service"
systemctl --user daemon-reload
echo 'Reloaded user systemd units. Run brain to launch.'
