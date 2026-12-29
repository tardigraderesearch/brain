# Brain native viewer

![Native desktop viewer with synthetic data](tests/desktop.png)

A read-only Python desktop viewer using pyglet for the window/input/text,
ModernGL OpenGL 3.3 core for rendering, and NumPy for the force layout. No
browser or system-Python installation is needed. Requires `uv` and an OpenGL
3.3 driver (Mesa EGL also works for headless rendering).

From the repository root:

```sh
uv run --with pyglet --with moderngl --with numpy python native/brain_native.py
# Equivalent launcher; forwards all flags:
native/run.sh
# Offline synthetic data:
native/run.sh --fixture native/tests/fixture_min.json
# Alternate server:
native/run.sh --url http://127.0.0.1:8791/api/brain
```

The background urllib worker polls every two seconds with a 1.8-second request
timeout and a single-slot mailbox. Fixture mode rereads the file on the same
cadence. Errors appear in the readout; the last good scene stays visible.
The fixture contains 150 nodes, 303 links, a central vault and three project
clusters, four agents (including an indented subagent), 30 events, and five
built files.

| Input | Action |
| --- | --- |
| Left drag | Pan |
| Right drag | Pan |
| Wheel | Zoom toward cursor |
| Double-click cluster centre or agent | Fly to it |
| F | Fit all nodes |
| U / top-left switch | Toggle pause during Unreal tests (default OFF, saved in `~/.config/brain/ui.json`) |
| Space | Pause/resume galaxy rotation |
| + / - | Increase/decrease HUD font (saved in `~/.config/brain/ui.json`) |
| Q / Escape | Close |

The viewer and launcher render only the flat orthographic 2D galaxy.
Hover files for paths; click an agent to dim other agents' activity lines.

2D files are solid squares in cluster colours (2 px at fit, scaling with zoom
to 1–14 px); agents are family-coloured squares (5 px at fit, 4–28 px clamp)
on an evenly spaced outer ring, with readable 12–28 pt zooming labels and
one soft glow sprite each. Helpers sit next to their parent; agents fade in/out
over 0.4 seconds. A soft central sprite lights the core. No dust, fog, perspective,
or file-to-file links are drawn in 2D. The ring stays fixed while the galaxy
rotates slowly; pan and cursor-anchored zoom stay orthographic.
Each read/write adds a thin white line to a 1500-record ring VBO (one draw),
with reads dimmer than writes and a ten-minute shader fade. Confirmed writes brighten their file in its cluster colour, with a soft halo
and slight size bump fading smoothly over 25 minutes. Older files are lightly
dimmed; reads and unconfirmed attempts do not glow. Cached edit timestamps
are aged in the shader without per-frame Python node loops. Spokes run straight from the fixed agent ring to rotating files.
Parent/helper chords are omitted. Ring radius follows the actual outermost star
with a small margin; camera fit reserves additional label space.
Read/write line alpha starts at .08/.16 and fades to zero; lines stay one pixel
wide with no glow. Medium zoom shows cluster names; deeper zoom fades in up to
150 visible file basenames, prioritizing recent activity then distance to view
centre. Retained labels update on view changes or every 0.5 seconds.
Recent activity lines carry 1–3 family-coloured square beads (2–10 px with zoom) for 120 seconds,
with a slower file-to-agent read trip or agent-to-file write trip and a quick return.
GPT beads have a 3 px white centre and 1 px dark outline. The vertex shader
fetches live endpoints and animates the capped 2000-bead batch in one draw; bead
metadata changes only on polls, with no Python bead interpolation per frame. The history survives polls within the viewer session.

The galaxy renders at 10 fps; unfocused views at 5 fps. Force steps run at
most 10 Hz and sleep after settling. The HUD texture refreshes at 1 Hz and text
properties only update when changed. The sidebar retains status, elapsed time,
targets, tools, subagents and built files. The viewer never edits source files. Toggle **Labels** (or press **L**) to hide displayed labels and private text before sharing a screen. The local API/cache still contains telemetry; this is not access control. Compact polling reuses topology until it changes, and inactive file nodes decay in the shader.

`unreal_test_running` pauses simulation and rendering only when the top-left
“Pause during Unreal tests” switch is ON. It defaults OFF; a grey note shows
when Unreal tests run while rendering continues. Click the switch or press U;
the choice is saved alongside the HUD font size in `~/.config/brain/ui.json`.
When enabled, a transition frame displays the pause message. Minimization also pauses drawing;
no render callbacks are scheduled while minimized; the background poller
continues. Resuming does not try to catch up missed simulation time. Unreal
process detection belongs to the collector: the viewer obeys the contract flag.

## Headless snapshots and checks

```sh
uv run --with pyglet --with moderngl --with numpy python native/brain_native.py \
  --fixture native/tests/fixture_min.json \
  --snapshot native/tests/snapshot.png --frames 30

uv run --with pyglet --with moderngl --with numpy --with pytest python -m pytest native/tests -q \
  -o cache_dir=native/.pytest_cache

PYGLET_HEADLESS=1 uv run --with pyglet --with moderngl --with numpy \
  python native/tests/smoke_window.py
```

Snapshots use a standalone ModernGL context, selecting EGL when DISPLAY is
absent (also falling back to EGL if default context creation fails). They render
exactly N deterministic frames at a simulated 30 fps into a 1280×800 framebuffer
and write PNG with the standard library. This graph-only mode deliberately
advances simulation even if the input pause flag is set; desktop pause behavior
is checked separately. Use the default 30 frames to see the fixture's initial
event burst; particles naturally expire after 2.8 seconds. Snapshots omit the
pyglet sidebar. `smoke_window.py` exercises the real pyglet window/text path,
camera input, Unreal pause/resume and hide/show, and saves `tests/desktop.png`.

The model tests cover contract parsing, missing-path assignment, finite/bounded
force simulation, event deduplication, particle cap/expiry, exact family colours,
deleted-file fade timing, and position preservation across polls. All source,
fixtures, tests, and generated example images live under `native/`.


Profile the hidden desktop path against a running server (no server restart):

```sh
uv run --with pyglet --with moderngl --with numpy python native/profile_native.py \
  --url http://127.0.0.1:8791/api/brain --warmup 15 --seconds 30 --max-cpu 3
```

The 2D shader has no fog or perspective transform, disables depth testing, and
uses only orthographic scale/translation. Profiling runs a separate hidden viewer and leaves existing viewers and the server alone.

GL tests own and release every context and resource even on assertion failure.
Point batches validate their 36-byte vertex stride; beads validate their 32-byte
stride, capacity and texture indices. Upload errors raise before drawing.
If NVIDIA creates a context but fails a tiny VBO upload with `GL_OUT_OF_MEMORY`,
context creation is not a successful render probe. Tests report that error instead
of drawing into the failed allocation (which can segfault in the driver).
An explicit alternate GPU check on this machine is:

```sh
__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  uv run --with pyglet --with moderngl --with numpy --with pytest \
  python -m pytest native/tests -q
```

This selects the available Mesa GPU for that command only; the viewer does not
silently switch drivers or alter the running desktop.

### Zoom readability

2D marks now grow with zoom: stars 1–14 px, agents/glows 4–28 px,
beads 6–12 px with short GPU trails; activity lines stay 1 px. Agent names are 12 pt at fit-all
and grow to 28 pt. Cluster names appear at medium zoom; zoom into a cluster
to reveal up to 150 visible file basenames, with active/central files first.
Map text is retained and refreshed on view changes or every half-second.
The HUD starts at 18 pt (existing saved sizes are respected); `+`/`-` changes its font and saves the choice in
`~/.config/brain/ui.json`. HiDPI uses the window pixel ratio and logical
text coordinates.

The right panel gives its available roster space to tall agent performance tiles,
with 120×50 layout-unit activity graphs. Idle graphs are flat; dead agents are
flat and dim. CHANGED FILES starts collapsed beneath the tiles and expands to
at most eight rows. Click its heading to toggle it.
