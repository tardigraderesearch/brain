# Brain

Brain renders a live galaxy of your projects and notes, with AI coding agents flying around it as ships and shuttles.

## Overview

- **Live file galaxy:** Git repositories and note trees appear as star clusters with real-time file read/write activity, confirmed-edit halos, and pan/zoom navigation.
- **Agent ring & waveforms:** Active agents dock around an outer ring featuring segmented **think/work ripple waveforms** and a smooth **bell-curve wave** driven by live agent phase and tool activity.
- **Activity-driven ring temperature:** The ring warms and cools with concurrent activity, configurable via the **Agents per temp** control and live **Temp** readout.
- **Cord galaxy skin:** Toggle between the **Classic** galaxy and the **Cord** galaxy skin for luminous curved cluster edges and matched palette styling.
- **Shuttles & cords:** **Shuttles** mode (default) animates wiggly sub-shuttle ropes with smooth bead shuttles between agents and files; switch to **Cord** mode anytime from the top bar.
- **Top HUD bar controls:** Quick toggles for camera fit (`Retrieve`), `Ring`, `Agents per temp`, live `Temp` readout, `Cords`, `Activity: Shuttles | Cord`, `Galaxy: Classic | Cord`, and side-panel visibility.

## Screenshots / Demo

> **Placeholder:** Screenshots and an animated GIF of the native galaxy viewer, agent ring waveforms, and Cord galaxy skin will be added here before release.

Installing with an AI agent? Point it at [INSTALL-FOR-AI.md](INSTALL-FOR-AI.md).

See [ROADMAP.md](ROADMAP.md) for planned features.

## Install & Run

Brain requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and a working OpenGL 3.3 (or EGL for headless snapshots) graphics stack.

```sh
# Install Python dependencies
uv sync

# Launch the local server and native OpenGL viewer
./run.sh

# Launch the web viewer in a dedicated Chrome app window
./run.sh --web

# Run only the local HTTP server (http://127.0.0.1:8791)
./run.sh --server-only

# Run the test suite
uv run --with pytest python -m pytest -q

# Generate synthetic offline test fixtures (native/tests/fixture_min.json)
python3 tools/generate_fixtures.py
```

## Supported Agent Tools

Brain discovers activity across:

- **Claude Code** (`~/.claude/projects`)
- **Codex** (`~/.codex/sessions`, `~/.codex/state_5.sqlite`)
- **Antigravity** (`~/.gemini/antigravity-cli`)
- **Hermes** (`~/.hermes/state.db`, `~/.hermes/runtime/active_sessions.json`)
- **System & repositories:** Linux processes (`/proc`) and Git/file trees

Every collector is optional and degrades gracefully when a tool or directory is absent.

## Configuration

Brain reads `~/.config/brain/config.toml` by default (override the file path with `BRAIN_CONFIG`). By default, it scans Git checkouts under `~/Projects` and notes under `~/Documents/notes`.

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

### Environment Variable Overrides

- `BRAIN_CONFIG` — path to an alternate `config.toml` file.
- `BRAIN_<KEY>` — overrides any `[paths]` key in uppercase (for example: `BRAIN_PROJECTS`, `BRAIN_VAULT`, `BRAIN_WORKTREES`, `BRAIN_TRUNK`, `BRAIN_MAIN_REPO`, `BRAIN_COMMAND_DIR`, `BRAIN_WATCH_LOG`, `BRAIN_EXTRA_ROOTS`, `BRAIN_ADMIT_CMD`, `BRAIN_LIVE_EDITOR_MARKER`, `BRAIN_DATA_DISK`).
- `BRAIN_<COLLECTOR>` — overrides `[collectors]` switches (for example: `BRAIN_CLAUDE`, `BRAIN_CODEX`, `BRAIN_AGY`, `BRAIN_HERMES`, `BRAIN_GIT`, `BRAIN_MISSION`). Values `0`, `false`, `no`, or `off` disable the collector.

## Licence

PolyForm Noncommercial License 1.0.0: free for noncommercial use; commercial use requires permission. See [LICENSE](LICENSE) for full terms.

Required Notice: Copyright (c) 2026 Tardigrade Industries
