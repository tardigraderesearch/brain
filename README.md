<p align="center"><img src="media/banner.png" width="100%" alt="Brain: a live galaxy of your code and notes, with your AI coding agents working around it (file names blurred)"></p>

**What it is.** A live map of everything your AI coding agents are doing. Your repos and notes become a galaxy of files; each agent (Claude Code, Codex, Gemini/Antigravity, Hermes) sits on a ring around it.

**What it does.** You see, at a glance, which agent is thinking, which is working and which is idle, and exactly which files each one is reading and writing right now: shuttles fly from the agent to the file and back. Run five agents at once and you can still tell who is doing what.

**Why it matters.** Agents work fast and in parallel, and a terminal scroll can't show that. Brain turns it into something you can watch from across the room, and the Brain server reads local telemetry and serves it on 127.0.0.1. It does not upload your logs; optional provider quota commands and the underlying agent CLIs may contact their providers.

<p align="center"><img src="docs/screenshot.png" width="100%" alt="Brain running with several agents active (file names blurred)"></p>

## Highlights

| | |
|---|---|
| **4** agent tools supported, each optional | **Local-only** Brain server: no telemetry upload |
| **Bars out** = thinking, **bars in** = working, **none** = idle | Ring speeds up and tightens as more agents work |
| **2** viewers: native OpenGL and web | Automated Python and JavaScript tests |

## How it works

![Architecture: local agent session logs and repos feed optional collectors, a local server, and the native and web viewers](docs/diagrams/architecture.png)

Each collector reads one source on your machine (an agent tool's session logs, running processes, or your git repos and note folders) and works out which agent is thinking, working or idle and which files it touches. A small local server merges that into one live snapshot every two seconds, and the viewers draw it: the galaxy of files, the agent ring with its think/work bars, and the shuttles between them. Missing a tool? Its collector switches itself off. Diagram source: [docs/diagrams/architecture.drawio](docs/diagrams/architecture.drawio).

Installing with an AI agent? Point it at [INSTALL-FOR-AI.md](INSTALL-FOR-AI.md). Planned features: [ROADMAP.md](ROADMAP.md).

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
- **Antigravity** (`~/.gemini/antigravity-cli` and the local desktop conversation database)
- **Hermes** (`~/.hermes/state.db`, `~/.hermes/runtime/active_sessions.json`)
- **Explicit local activity:** Dot worker lifecycle records and optional CLI request metadata (no prompt or command serialization).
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
dot = true
requests = true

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

## New in this update

- The native **Labels** switch (or **L**) hides the displayed private labels, details and file names for screen sharing. It does not remove data from the local API or stored cache, and is not an access-control boundary.
- Files age out after two hours without relevant activity; unresolved needs stay pinned. Dormant agent display decays rather than showing a stale worker as active. Compact native polls reuse the topology until it changes.
- Desktop Antigravity conversations, summary-only CLI workers, and local lifecycle records are represented separately; a PID alone is not evidence of file operations.
- Optional local quota readers validate complete results and retain the last good reading on failure. Run Antigravity's native zero-inference quota refresh explicitly: `tools/agy_usage_capture.sh` (no pane argument). The provider's own CLI can contact its account service. For Claude Code only, dedicate a separate idle tmux session to quota checks and explicitly invoke `python3 tools/claude_usage_refresh.py --session my-quota-session`. This uses the built-in Usage screen, never a worker or a model prompt. Do not point it at an active conversation.
- Explicit worker labels and CLI metadata are local in `~/.cache/brain/dot-status` and `~/.cache/brain/llm-requests`. Use short nonsensitive labels: `python3 tools/dot_status.py --id demo --status running --label "Demo worker"` and later publish its real terminal status; `python3 tools/llm_run.py --provider local --model demo --label "Demo command" -- python3 -c 'print("demo")'`. The latter runs the command you explicitly supply; Brain does not serialize the command, prompt, output, or environment. These optional collectors can be disabled with `BRAIN_DOT=0` or `BRAIN_REQUESTS=0`.
- The local dashboard can show filenames and task labels from local logs. Do not expose it externally or commit its generated caches, screenshots, or raw session exports. The tracked test fixtures are synthetic; the existing public README images are unchanged.

## Licence

PolyForm Noncommercial License 1.0.0: free for noncommercial use; commercial use requires permission. See [LICENSE](LICENSE) for full terms.

Required Notice: Copyright (c) 2026 Tardigrade Industries
