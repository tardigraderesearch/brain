# Installing Brain with an AI Coding Agent

This guide is for an AI coding agent helping a user install and configure Brain. Explain commands and their effects clearly before running them.

## Ask the User Before

- **Never** modify shell profiles (`~/.bashrc`, `~/.zshrc`, `~/.profile`, etc.) without asking the user first.
- **Never** install system packages, graphics drivers, or global binaries without asking the user first.
- **Never** read private session logs, transcripts, or SQLite message contents merely to detect whether an agent tool is installed; check only for binary/directory existence with the user's consent.
- **Never** enable autostart or alter background system services without explicit confirmation from the user.

## Prerequisites

- **Python:** 3.11 or newer.
- **uv:** [uv](https://docs.astral.sh/uv/) package and environment manager.
- **Graphics:** OpenGL 3.3-capable GPU driver for the native desktop viewer, or a working EGL stack (such as Mesa EGL) for headless rendering.
- **Launcher utilities (Linux):** `inotifywait` (`inotify-tools`) and `python3`; `--web` mode additionally uses `google-chrome-stable`.
- **Platform notes:**
  - **Linux:** Primary supported platform; native process discovery uses `/proc`, and `./run.sh` targets Unix shells.
  - **macOS:** Python, `uv`, and OpenGL/browser modes can run via Unix shell, though Linux-specific `/proc` process polling is optional and degrades gracefully when unavailable. Ask before adjusting launcher scripts or installing dependencies via Homebrew.
  - **Windows:** Run inside WSL2 with a working graphics/WSLg environment, or adapt launcher scripts manually. Ask before installing WSL2 packages or modifying Windows configuration.

## Clone, Sync, and Run

1. Ask the user where the Brain checkout should live and confirm the repository URL.
2. Clone the repository into the agreed directory and `cd` into it.
3. Install dependencies and verify launcher prerequisites:

```sh
uv sync
./run.sh --check
```

4. Start Brain using the mode the user wants:

```sh
# Start local server + native OpenGL viewer (default)
./run.sh

# Start local server + web viewer in Chrome
./run.sh --web

# Start only the local HTTP server (http://127.0.0.1:8791)
./run.sh --server-only
```

## Verifying It Works

Run the test suite from the repository root:

```sh
uv run --with pytest python -m pytest -q
```

When Brain launches successfully in native mode, the user should see:
- A live 2D galaxy of project and note file clusters with pan and cursor-anchored zoom.
- Active supported AI agents around an outer agent ring with segmented think/work ripple waveforms and a smooth bell-curve wave.
- Activity-driven ring temperature and the `Agents per temp` / `Temp` controls in the top HUD bar.
- Wiggly sub-shuttle ropes with smooth bead shuttles (`Shuttles` default activity mode), plus `Galaxy: Classic | Cord` skin switching.

If the configured projects directory has no Git checkouts or no supported agents are currently active, those regions remain quiet until projects or agent activity appear.

## Detecting Tools and Creating `~/.config/brain/config.toml`

With the user's permission, check which directories and agent tools exist without reading private session contents:
- Ask which projects directory (default `~/Projects`) and notes directory (default `~/Documents/notes`) they want visualized.
- Check only directory/executable presence (`test -d ~/.claude`, `test -d ~/.codex`, `test -d ~/.gemini/antigravity-cli`, `test -d ~/.hermes`, `command -v code`, etc.).
- Create `~/.config/brain/config.toml` only after confirming the settings with the user:

```toml
[paths]
projects = "~/Projects"
vault = "~/Documents/notes"

# Optional paths
worktrees = "~/Projects/.brain-worktrees"
trunk = "~/Projects/my-project"
main_repo = "~/Projects/my-project"
command_dir = "~/Projects/command"
watch_log = "~/.local/state/brain/watch.log"
extra_roots = ["~/Workspace"]
admit_cmd = ""
live_editor_marker = ".vscode"
data_disk = "/"

[collectors]
claude = true
codex = true
agy = true
hermes = true
git = true
mission = true

# Optional Antigravity tmux integration
agy_tmux_session = "agy"
agy_tmux_label = "Antigravity"

[editor]
command = "code"

[schedules]
systemd_timers = true
```

### `BRAIN_*` Environment Variable Overrides

- `BRAIN_CONFIG` — selects an alternate config file instead of `~/.config/brain/config.toml`.
- `BRAIN_<KEY>` — overrides `[paths]` keys in uppercase (for example: `BRAIN_PROJECTS`, `BRAIN_VAULT`, `BRAIN_WORKTREES`, `BRAIN_TRUNK`, `BRAIN_MAIN_REPO`, `BRAIN_COMMAND_DIR`, `BRAIN_WATCH_LOG`, `BRAIN_EXTRA_ROOTS`, `BRAIN_ADMIT_CMD`, `BRAIN_LIVE_EDITOR_MARKER`, `BRAIN_DATA_DISK`).
- `BRAIN_<COLLECTOR>` — overrides `[collectors]` toggles (`BRAIN_CLAUDE`, `BRAIN_CODEX`, `BRAIN_AGY`, `BRAIN_HERMES`, `BRAIN_GIT`, `BRAIN_MISSION`). Values `0`, `false`, `no`, or `off` disable a collector.

## Wiring Each Collector

Every collector is optional and degrades gracefully if its tool or directory is absent. Default locations under the user's home directory (`~/`):

- **Claude Code (`claude`):** `~/.claude/projects`
- **Codex (`codex`):** `~/.codex/sessions` and `~/.codex/state_5.sqlite`
- **Antigravity (`agy`):** `~/.gemini/antigravity-cli`
- **Hermes (`hermes`):** `~/.hermes/state.db` and `~/.hermes/runtime/active_sessions.json`
- **Git & files (`git`):** Git repositories under `[paths].projects` (default `~/Projects`), notes under `[paths].vault` (default `~/Documents/notes`), and any paths listed in `extra_roots`
- **Processes & system telemetry:** Linux `/proc` (optional; omitted gracefully where unavailable)

## Optional Autostart

Only after interactive launch is confirmed working and the user asks for autostart:

- **Linux (`systemd --user`):** Create a per-user unit under `~/.config/systemd/user/` (see `launcher/brain-server.service` as a reference), set `WorkingDirectory` and `ExecStart` to absolute paths inside the user's checkout, then enable with `systemctl --user enable --now ...`.
- **macOS (`launchd`):** Create a per-user plist under `~/Library/LaunchAgents/` pointing to the checkout's absolute executable paths and load it with `launchctl`.
- **Windows (Task Scheduler):** Register a per-user scheduled task at logon invoking the checkout's launch command inside the configured environment (such as WSL2).

Ensure required environment variables (such as `DISPLAY`/`WAYLAND_DISPLAY` for GUI viewers or `BRAIN_CONFIG` if non-default) are preserved in the service definition.

## Troubleshooting

- **No GL context:** Verify GPU drivers, OpenGL 3.3 support, and an active graphical session (`DISPLAY` or `WAYLAND_DISPLAY`). For headless snapshot generation, verify EGL availability (`MESA` or vendor ICD). Ask the user before installing drivers or packages.
- **Blank galaxy:** Check `[paths].projects` and `[paths].vault` in `~/.config/brain/config.toml`, confirm at least one Git repository or note directory exists there, and verify `http://127.0.0.1:8791/api/brain` returns JSON when the server is running.
- **No agents showing:** Confirm the matching switch is `true` under `[collectors]`, the agent tool is actively running, and its default data directory (`~/.claude/projects`, `~/.codex/sessions`, `~/.gemini/antigravity-cli`, or `~/.hermes`) exists. Always respect user privacy before inspecting logs.
- **Cord mode vs Shuttles:** **Shuttles** is the default activity mode, drawing wiggly sub-shuttle ropes with smooth bead shuttles. Use the top HUD bar `Activity: Shuttles | Cord` control to switch activity modes, and `Galaxy: Classic | Cord` to toggle between the Classic and Cord galaxy skins.
