"""HUD drawing and CPU picking. Run ``python native/hud.py --test`` for tests.

Panel order: one compact quota line, NEEDS YOU (pinned, bounded), JUST LANDED
(bounded), the roster grouped by lane (two lines per worker: lane · family ·
task, then action · time on task · last update), CHANGED FILES, and a DETAILS
box for the hovered or selected worker with every field in full.
"""
import json
import math
import time
import textwrap
from pathlib import Path, PurePosixPath

import numpy as np
import mission_hud as mh
from contract import normalize_payload

DEFAULT_RIGHT_WIDTH = 510
MIN_PANEL = 220
MIN_MAP = 320           # logical px; below this the panel becomes a full-width list
ACTIVITY_MODE_VERSION = 2
GALAXY_SKIN_VERSION = 1
AGENTS_PER_TEMP_VERSION = 1
LABELS_ENABLED_VERSION = 1
COLORS = {'hermes': (255, 212, 0), 'gpt': (255, 255, 255),
          'claude': (255, 138, 0), 'agy': (47, 139, 255)}
FAMILY = {'hermes': 'Hermes', 'gpt': 'Codex', 'claude': 'Claude', 'agy': 'Antigravity'}
LEVEL = {'ok': (120, 220, 150, 255), 'warn': (255, 200, 110, 255), 'fail': (255, 120, 110, 255)}
STATE_WORD = {'waiting': 'WAITING', 'ready': 'READY', 'quiet': 'QUIET', 'lost': 'LOST CONTACT',
              'failed': 'FAILED', 'cancelled': 'CANCELLED', 'finished': 'FINISHED'}
ROW, LANE_ROW, LINE = 66, 16, 14


def fmt_elapsed(seconds):
    seconds = max(0, int(seconds)) if math.isfinite(seconds) else 0
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02}:{minutes:02}:{seconds:02}'


def ago(seconds):
    seconds = max(0, int(seconds)) if isinstance(seconds, (int, float)) and math.isfinite(seconds) else 0
    if seconds < 60:
        return f'{seconds}s'
    if seconds < 3600:
        return f'{seconds // 60}m'
    return f'{seconds // 3600}h{seconds % 3600 // 60:02}m'


def fit(text, width, size):
    """Ellipsize to an estimated pixel width (proportional UI font ≈ .6 em per glyph)."""
    text = ' '.join(str(text).split())
    limit = max(4, int(width / (size * .6)))
    return text if len(text) <= limit else text[:limit - 1].rstrip(' ·,') + '…'


def wrap_text(text, width, size):
    """Wrap text to the available layout width, including long unbroken words."""
    columns = max(1, int(width / (size * .78)))
    return textwrap.wrap(str(text), width=columns, break_long_words=True) or ['']


def activity_values(agent, epoch):
    """Age the server's bounded history even if the connection stops updating."""
    activity = agent.get('activity') or {}
    values = activity.get('values') or []
    step = activity.get('step', 4)
    start = activity.get('start', epoch)
    current = int(epoch // step) * step
    points = []
    for i in range(30):
        index = int((current - (29 - i) * step - start) // step)
        points.append(max(0, values[index]) if 0 <= index < len(values) else 0)
    if agent.get('status') == 'idle' or agent.get('state') in ('idle', 'waiting', 'ready', 'quiet', 'lost', 'failed', 'finished', 'cancelled'):
        return [0] * 30
    return points


def sparkline_rects(agent, epoch, x, y, width, height, color):
    """Small stepped graph; cached with the HUD, no per-frame text or geometry."""
    grid = (*color[:3], min(color[3], 45))
    rects = [(x, y, width, height, (9, 17, 28, 235))]
    for i in range(5):
        rects.append((x + i * width / 4, y, 1, height, grid))
    for i in range(3):
        rects.append((x, y + i * height / 2, width, 1, grid))
    values = activity_values(agent, epoch)
    peak = max(1, max(values))
    dx = (width - 2) / 29
    ys = [y + 1 + (height - 3) * v / peak for v in values]
    for i in range(29):
        rects.append((x + 1 + i * dx, ys[i], dx + 1, 1, color))
        rects.append((x + 1 + (i + 1) * dx, min(ys[i], ys[i + 1]), 1,
                      max(1, abs(ys[i + 1] - ys[i])), color))
    return rects


def ordered_agents(agents):
    """Stable parent-first traversal, including orphans and malformed cycles."""
    by_id = {a['id']: a for a in agents}
    children = {}
    for a in by_id.values():
        children.setdefault(a.get('parent'), []).append(a)
    result, seen = [], set()
    def visit(a, depth):
        if a['id'] in seen:
            return
        seen.add(a['id'])
        result.append((a, depth))
        for child in children.get(a['id'], []):
            visit(child, depth + 1)
    for a in by_id.values():
        if a.get('parent') not in by_id:
            visit(a, 0)
    for a in by_id.values():
        visit(a, 0)
    return result


def project_points(points, matrix, width, height):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    clip = np.column_stack((points, np.ones(len(points)))) @ np.asarray(matrix).T
    valid = np.isfinite(clip).all(axis=1) & (clip[:, 3] > 0)
    ndc = np.full((len(points), 3), np.nan)
    np.divide(clip[:, :3], clip[:, 3, None], out=ndc, where=valid[:, None])
    valid &= (np.abs(ndc) <= 1).all(axis=1)
    return (ndc[:, :2] + 1) * [width / 2, height / 2], valid


def pick_point(points, matrix, width, height, x, y, radius=12):
    if not (0 <= x < width and 0 <= y < height):
        return None
    screen, valid = project_points(points, matrix, width, height)
    distance = np.sum((screen - [x, y]) ** 2, axis=1)
    distance[~valid] = np.inf
    if not len(distance):
        return None
    index = int(np.argmin(distance))
    return index if distance[index] <= radius ** 2 else None


def is_exception(agent):
    return bool(agent.get('needs_you')) or agent.get('state') in ('failed', 'lost')


class Readout:
    def __init__(self):
        self.agents, self.built = {}, {}
        self.received = None
        self.server_ts = 0
        self.clock = None       # server epoch minus local monotonic time
        self.data = {}
        self.acked = set()      # viewer-local acknowledgements of pinned items

    def update(self, data, now=None):
        data = normalize_payload(data)
        now = time.monotonic() if now is None else now
        self.data, self.received = data, now
        self.server_ts = data.get('ts', time.time())
        offset = self.server_ts - now
        # A frozen server ts must not freeze ages: keep the earliest offset unless clocks jump.
        if self.clock is None or offset > self.clock or self.clock - offset > 3600:
            self.clock = offset
        present = {a['id'] for a in data.get('agents', [])}
        initializing = any(isinstance(e, dict) and e.get('error') == 'initializing'
                           for e in (data.get('errors') or []))
        if not (initializing and not present and any(v[2] is None for v in self.agents.values())):
            for aid, (a, received, gone) in list(self.agents.items()):
                if aid not in present and gone is None:
                    self.agents[aid] = (a, received, now)
            for a in data.get('agents', []):
                self.agents[a['id']] = (dict(a), now, None)
        for b in data.get('built', []):
            old = self.built.get(b['path'])
            deleted = None if b.get('exists', True) else (old[1] if old and old[1] is not None else now)
            self.built[b['path']] = (dict(b), deleted)
        live = {b['path'] for b in data.get('built', [])}
        if 'built' in data:   # reconcile against the authoritative list, including built: []
            self.built = {p: v for p, v in self.built.items() if p in live}

    def epoch(self, now):
        return now + (self.clock if self.clock is not None else time.time() - now)

    def agent_rows(self, now):
        self.agents = {k: v for k, v in self.agents.items() if v[2] is None or now - v[2] < 4}
        rows = []
        for a, depth in ordered_agents([v[0] for v in self.agents.values()]):
            _, received, gone = self.agents[a['id']]
            alpha = 1 if gone is None else max(0, 1 - (now - gone) / 4)
            elapsed = a.get('elapsed_s', 0) + (max(0, (now if gone is None else gone) - received) if a.get('status') == 'working' else 0)
            rows.append((a, depth, alpha * (.4 if a.get('status') == 'idle' else 1), elapsed))
        return rows

    def roster(self, now):
        """[('lane', label, count) | ('agent', a, depth, alpha, elapsed)] grouped by lane."""
        rows = self.agent_rows(now)
        groups = {}
        for row in rows:
            a = row[0]
            groups.setdefault((a.get('lane') or ('Unknown lane' if 'lane' in a else None)), []).append(row)
        def order(item):
            label, members = item
            return (label is None or label == 'Unknown lane', str(label).lower())
        result = []
        for label, members in sorted(groups.items(), key=order):
            if label is not None and len(members) > 1:   # a lone worker's headline already names its lane
                result.append(('lane', label, len(members)))
            result.extend(('agent',) + row for row in members)
        return result

    def attention(self):
        return [p for p in sorted(self.data.get('needs_you', []), key=lambda p: -(p.get('t') or 0))
                if p.get('id') not in self.acked]

    def landed(self, now, horizon=1800):
        epoch = self.epoch(now)
        pinned = {p.get('id') for p in self.data.get('needs_you', [])}
        receipts = [r for r in self.data.get('receipts', []) if isinstance(r, dict)]
        jobs = {r.get('agent_id') for r in receipts if r.get('kind') == 'job'}
        out = [r for r in receipts if r.get('id') not in pinned and epoch - (r.get('t') or 0) < horizon
               and not (r.get('kind') == 'finish' and r.get('agent_id') in jobs)]
        return sorted(out, key=lambda r: -(r.get('t') or 0))

    def row_lines(self, a, epoch, elapsed=None):
        """(headline, status line) for one worker; old feed rows fall back to label/target."""
        family = FAMILY.get(a.get('family'), a.get('family') or '?')
        title = a.get('task') or a.get('label') or a['id']
        lane = a.get('lane')
        head = ' · '.join(x for x in (lane if lane and lane != 'Unknown lane' else None, family, title) if x)
        parts = []
        state = a.get('state')
        word = STATE_WORD.get(state)
        if a.get('needs_you'):
            word = 'NEEDS YOU'
        if a.get('stale'):
            word = 'NO DATA (collector error)'
        action = a.get('action') or (PurePosixPath(a['target']).name if a.get('target') else None) \
            or a.get('last_tool')
        parts.append(' · '.join(x for x in (word, action) if x) or '—')
        started = a.get('task_started')
        if isinstance(started, (int, float)):
            end = a.get('ended_at') or epoch
            parts.append(f"{ago(end - started)} {'in session' if a.get('task_clock') == 'session' else 'on task'}")
        elif elapsed is not None:
            parts.append(fmt_elapsed(elapsed))
        last = a.get('last_evidence')
        if isinstance(last, (int, float)):
            parts.append(f'last update {ago(epoch - last)} ago')
        return head, ' · '.join(parts)

    @staticmethod
    def detail_lines(a):
        lines = [a.get('task') or a.get('label') or a['id']]
        lines.append('Now: ' + (a.get('action') or '—'))
        state = a.get('state') or a.get('status') or '?'
        lines.append('State: ' + state + (f" ({a['state_reason']})" if a.get('state_reason') else ''))
        where = ' · '.join(x for x in (a.get('lane'), a.get('cwd'), a.get('branch') and 'branch ' + a['branch']) if x)
        if where:
            lines.append('Where: ' + where)
        if a.get('target'):
            lines.append('Last file: ' + a['target'])
        lines.append('Id: ' + a['id'] + (f" · job {a['job']}" if a.get('job') else ''))
        return lines

    def ring_card_lines(self, a, epoch):
        """Hover details card lines: tile summary plus full task, action/command, target, model, elapsed, tokens, state."""
        family = FAMILY.get(a.get('family'), a.get('family') or '?')
        title = a.get('label') or family
        lane = a.get('lane') or 'Unknown lane'
        lines = [f'{title} · {lane}']
        task = a.get('task') or a.get('label') or a['id']
        lines.append('Task: ' + task)
        action = a.get('action')
        command = a.get('command')
        fallback = {'read_file': 'Reading file', 'apply_patch': 'Editing files',
                    'exec': 'Running command', 'rg': 'Searching files'}.get(
                        a.get('last_tool'), (a.get('last_tool') or '—').replace('_', ' '))
        if action and command and action != command:
            lines.append('Now: ' + action)
            lines.append('Command: ' + command)
        else:
            lines.append('Now: ' + (command or action or fallback))
        if a.get('target'):
            lines.append('Target: ' + a['target'])
        tokens = mh.tokens_text(a.get('tokens'))
        model_parts = [family, a.get('model') or 'Model not reported']
        if tokens:
            model_parts.append(tokens)
        lines.append('Model: ' + ' · '.join(model_parts))
        state = a.get('state') or a.get('status') or '?'
        needs = ' · NEEDS YOU' if a.get('needs_you') else ''
        reason = f" ({a['state_reason']})" if a.get('state_reason') else ''
        lines.append(f'State: {state}{needs}{reason}')
        clocks = []
        if isinstance(a.get('task_started'), (int, float)):
            end = a.get('ended_at') or epoch
            clocks.append(f"{ago(end - a['task_started'])} {'in session' if a.get('task_clock') == 'session' else 'on task'}")
        elif isinstance(a.get('elapsed_s'), (int, float)):
            clocks.append(fmt_elapsed(a['elapsed_s']))
        if isinstance(a.get('last_evidence'), (int, float)):
            clocks.append(f"update {ago(epoch - a['last_evidence'])} ago")
        if clocks:
            lines.append('Elapsed: ' + ' · '.join(clocks))
        where = ' · '.join(x for x in (a.get('cwd'), a.get('branch') and 'branch ' + a['branch']) if x)
        if where:
            lines.append('Where: ' + where)
        lines.append('Id: ' + a['id'] + (f" · job {a['job']}" if a.get('job') else ''))
        return lines

    def full_detail_lines(self, a, epoch):
        """Agent detail on click: task, action in words, clocks, model/tokens, files, last result."""
        lines = [a.get('task') or a.get('label') or a['id']]
        lines.append('Now: ' + (a.get('action') or '—'))
        state = a.get('state') or a.get('status') or '?'
        lines.append('State: ' + state + (f" ({a['state_reason']})" if a.get('state_reason') else ''))
        clocks = []
        if isinstance(a.get('task_started'), (int, float)):
            end = a.get('ended_at') or epoch
            clocks.append(f"{ago(end - a['task_started'])} {'in session' if a.get('task_clock') == 'session' else 'on task'}"
                          f" (since {time.strftime('%H:%M', time.localtime(a['task_started']))})")
        if isinstance(a.get('last_evidence'), (int, float)):
            clocks.append(f"last update {ago(epoch - a['last_evidence'])} ago")
        if clocks:
            lines.append('Clocks: ' + ' · '.join(clocks))
        family = FAMILY.get(a.get('family'), a.get('family') or '?')
        tokens = mh.tokens_text(a.get('tokens'))
        lines.append('Model: ' + ' · '.join(x for x in (family, a.get('model'), tokens) if x))
        where = ' · '.join(x for x in (a.get('lane'), a.get('cwd'), a.get('branch') and 'branch ' + a['branch']) if x)
        if where:
            lines.append('Where: ' + where)
        files = mh.agent_files(self.data, a['id'])
        if files:
            lines.append('Files: ' + ', '.join(files))
        elif a.get('target'):
            lines.append('Last file: ' + a['target'])
        result = mh.agent_result(self.data, a['id'])
        if result:
            lines.append('Last result: ' + result)
        lines.append('Id: ' + a['id'] + (f" · job {a['job']}" if a.get('job') else ''))
        return lines

    def ring_card_lines(self, a, epoch):
        """Hover details card lines: tile summary plus full task, action/command, target, model, elapsed, tokens, state."""
        family = FAMILY.get(a.get('family'), a.get('family') or '?')
        title = a.get('label') or family
        lane = a.get('lane') or 'Unknown lane'
        lines = [f'{title} · {lane}']
        task = a.get('task') or a.get('label') or a['id']
        lines.append('Task: ' + task)
        action = a.get('action')
        command = a.get('command')
        fallback = {'read_file': 'Reading file', 'apply_patch': 'Editing files',
                    'exec': 'Running command', 'rg': 'Searching files'}.get(
                        a.get('last_tool'), (a.get('last_tool') or '—').replace('_', ' '))
        if action and command and action != command:
            lines.append('Now: ' + action)
            lines.append('Command: ' + command)
        else:
            lines.append('Now: ' + (command or action or fallback))
        if a.get('target'):
            lines.append('Target: ' + a['target'])
        tokens = mh.tokens_text(a.get('tokens'))
        model_parts = [family, a.get('model') or 'Model not reported']
        if tokens:
            model_parts.append(tokens)
        lines.append('Model: ' + ' · '.join(model_parts))
        state = a.get('state') or a.get('status') or '?'
        needs = ' · NEEDS YOU' if a.get('needs_you') else ''
        reason = f" ({a['state_reason']})" if a.get('state_reason') else ''
        lines.append(f'State: {state}{needs}{reason}')
        clocks = []
        if isinstance(a.get('task_started'), (int, float)):
            end = a.get('ended_at') or epoch
            clocks.append(f"{ago(end - a['task_started'])} {'in session' if a.get('task_clock') == 'session' else 'on task'}")
        elif isinstance(a.get('elapsed_s'), (int, float)):
            clocks.append(fmt_elapsed(a['elapsed_s']))
        if isinstance(a.get('last_evidence'), (int, float)):
            clocks.append(f"update {ago(epoch - a['last_evidence'])} ago")
        if clocks:
            lines.append('Elapsed: ' + ' · '.join(clocks))
        where = ' · '.join(x for x in (a.get('cwd'), a.get('branch') and 'branch ' + a['branch']) if x)
        if where:
            lines.append('Where: ' + where)
        lines.append('Id: ' + a['id'] + (f" · job {a['job']}" if a.get('job') else ''))
        return lines

    def built_rows(self, now):
        # Keep tombstones so repeated server snapshots cannot restart deletion.
        return [(b, deleted) for b, deleted in self.built.values()
                if deleted is None or now - deleted < 10]


class HUD(Readout):
    def __init__(self):
        super().__init__()
        self.tooltip = None
        self.mouse = (0, 0)
        self.hit_rows = []
        self.offset = 0
        self.changed_expanded = False
        self.hover = None
        self.ring_hover = None
        self.pixel_ratio = 1.
        self.font_size = 18.
        self.pause_during_unreal_tests = False
        self.panels = dict(left=True, board=True, right=False, ring=True, ring_cords=True, lane_cords=True)
        self.activity_mode = 'shuttles'
        self.galaxy_skin = 'classic'
        self.labels_enabled = True
        self.agents_per_temp = 1
        self._synced_ring_temp = None
        self._synced_active_agents = None
        self.panel_sizes = {}
        self.selected_lane = None
        self.log_offset = 0
        self.board_offsets = {}
        self.board_columns = []
        try:
            data = json.loads(self.ui_path().read_text())
            if not isinstance(data, dict):
                data = {}
            migrated = False
            self.pause_during_unreal_tests = data.get('pause_during_unreal_tests') is True
            saved = data.get('panels')
            if isinstance(saved, dict):
                allowed = set(self.panels) if 'ring' in saved else {'left', 'board', 'ring_cords', 'lane_cords'}
                self.panels.update({k: v for k, v in saved.items() if k in allowed and isinstance(v, bool)})
            mode = data.get('activity_mode')
            if data.get('activity_mode_version') == ACTIVITY_MODE_VERSION and mode in ('shuttles', 'cord'):
                self.activity_mode = mode
            skin = data.get('galaxy_skin')
            if data.get('galaxy_skin_version') == GALAXY_SKIN_VERSION and skin in ('classic', 'cord'):
                self.galaxy_skin = skin
            raw_labels = data.get('labels_enabled')
            if data.get('labels_enabled_version') == LABELS_ENABLED_VERSION and isinstance(raw_labels, bool):
                self.labels_enabled = raw_labels
            raw_apt = data.get('agents_per_temp')
            if (
                data.get('agents_per_temp_version') == AGENTS_PER_TEMP_VERSION
                and isinstance(raw_apt, (int, float))
                and not isinstance(raw_apt, bool)
                and math.isfinite(raw_apt)
            ):
                self.agents_per_temp = max(1, min(10, int(round(raw_apt))))
            if 'ring_temp' in data:
                migrated = True
            sizes = data.get('panel_sizes', {})
            if isinstance(sizes, dict):
                for name in ('left', 'right', 'board'):
                    value = sizes.get(name)
                    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= MIN_PANEL:
                        self.panel_sizes[name] = float(value)
            value = data.get('hud_font_size', 18)
            if math.isfinite(float(value)):
                self.font_size = max(9., min(24., float(value)))
            if migrated:
                self.save_preferences()
        except (OSError, ValueError, TypeError, AttributeError):
            pass

    @staticmethod
    def ui_path():
        return Path.home() / '.config' / 'brain' / 'ui.json'

    def change_font(self, delta):
        self.font_size = max(9., min(24., self.font_size + delta))
        self.save_preferences()

    def toggle_panel(self, name):
        self.panels[name] = not self.panels[name]
        self.save_preferences()

    def toggle_activity_mode(self):
        self.activity_mode = 'cord' if self.activity_mode == 'shuttles' else 'shuttles'
        self.save_preferences()

    def set_activity_mode(self, mode):
        if mode in ('shuttles', 'cord') and self.activity_mode != mode:
            self.activity_mode = mode
            self.save_preferences()

    def toggle_galaxy_skin(self):
        self.galaxy_skin = 'cord' if self.galaxy_skin == 'classic' else 'classic'
        self.save_preferences()

    def set_galaxy_skin(self, skin):
        if skin in ('classic', 'cord') and self.galaxy_skin != skin:
            self.galaxy_skin = skin
            self.save_preferences()

    def toggle_labels(self):
        self.labels_enabled = not self.labels_enabled
        if not self.labels_enabled:
            self.tooltip = None
        self.save_preferences()

    def set_labels_enabled(self, enabled):
        if isinstance(enabled, bool) and self.labels_enabled != enabled:
            self.labels_enabled = enabled
            if not self.labels_enabled:
                self.tooltip = None
            self.save_preferences()

    def set_agents_per_temp(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return self.agents_per_temp
        clamped = max(1, min(10, int(round(value))))
        if clamped != self.agents_per_temp:
            self.agents_per_temp = clamped
            self.save_preferences()
        return self.agents_per_temp

    def change_agents_per_temp(self, delta):
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
            return self.agents_per_temp
        step = int(delta)
        if step == 0:
            return self.agents_per_temp
        return self.set_agents_per_temp(self.agents_per_temp + step)

    def sync_ring_temp(self, temp, active_agents):
        """Sync live eased ring temp and active agent count from Scene; return True if readout changed."""
        if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp):
            clean_temp = 0.0
        else:
            clean_temp = max(0.0, min(10.0, float(temp)))
        if isinstance(active_agents, bool) or not isinstance(active_agents, (int, float)) or not math.isfinite(active_agents):
            clean_active = 0
        else:
            clean_active = max(0, int(active_agents))
        prev_key = (
            None if self._synced_ring_temp is None
            else (f'{self._synced_ring_temp:.1f}', self._synced_active_agents)
        )
        new_key = (f'{clean_temp:.1f}', clean_active)
        self._synced_ring_temp = clean_temp
        self._synced_active_agents = clean_active
        return new_key != prev_key

    def ring_temp_status(self):
        """Return (live_ring_temp, active_agent_count) for HUD display."""
        if self._synced_ring_temp is not None:
            return self._synced_ring_temp, self._synced_active_agents
        from agent_ring import compute_target_ring_temp, count_active_agents
        active = count_active_agents(self.data.get('agents', ()))
        return compute_target_ring_temp(active, self.agents_per_temp), active

    @property
    def ring_temp(self):
        return self.ring_temp_status()[0]

    @property
    def active_agents(self):
        return self.ring_temp_status()[1]

    def toggle_unreal_pause(self):
        self.pause_during_unreal_tests = not self.pause_during_unreal_tests
        self.save_preferences()

    def save_preferences(self):
        self._draw_at = -float('inf')
        try:
            path = self.ui_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                data = json.loads(path.read_text())
                if not isinstance(data, dict):
                    data = {}
            except (OSError, ValueError):
                data = {}
            data['hud_font_size'] = self.font_size
            data['pause_during_unreal_tests'] = self.pause_during_unreal_tests
            data['panels'] = dict(self.panels)
            data['activity_mode'] = self.activity_mode
            data['activity_mode_version'] = ACTIVITY_MODE_VERSION
            data['galaxy_skin'] = self.galaxy_skin
            data['galaxy_skin_version'] = GALAXY_SKIN_VERSION
            data['labels_enabled'] = bool(self.labels_enabled)
            data['labels_enabled_version'] = LABELS_ENABLED_VERSION
            data.pop('ring_temp', None)
            data['agents_per_temp'] = int(self.agents_per_temp)
            data['agents_per_temp_version'] = AGENTS_PER_TEMP_VERSION
            data['panel_sizes'] = dict(self.panel_sizes)
            temporary = path.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(data, indent=2) + '\n')
            temporary.replace(path)
        except OSError:
            pass

    @property
    def font_scale(self):
        # Pyglet positions are logical pixels: framebuffer scaling supplies the
        # physical DPI. Do not multiply by the monitor ratio a second time.
        physical_points = self.font_size * self.pixel_ratio
        return physical_points / self.pixel_ratio / 9.

    def top_bar_font_px(self):
        """On-screen logical px font size for the top HUD bar.

        Roughly 1.8-2.2x larger than the legacy 7*font_scale controls, with a
        large readable minimum while scaling smoothly with hud_font_size (A-/A+).
        """
        return max(19.0, 12.0 + 0.80 * self.font_size)

    @property
    def panel_width(self):
        return self.panel_sizes.get('right', DEFAULT_RIGHT_WIDTH * self.font_scale)

    def panel_left(self, width):
        """Logical px where the right panel starts; 0 = full-width list mode. One boundary
        for drawing, hit testing, map clipping and camera fit."""
        if not self.panels.get('right', False):
            return float(width)
        if width < MIN_MAP + MIN_PANEL:
            return float(width)
        return max(float(MIN_MAP), width - self.panel_width)

    def geometry(self, width, height):
        """Panel boxes in logical px: dict(left, board, right, map=(x, y, w, h)).

        The right panel runs full height; the worktree board spans under the left panel and
        the map; the left panel sits above the board. Panels that would squeeze the map
        below MIN_MAP (or the board below its minimum width) are hidden automatically."""
        scale = self.font_scale
        right = self.panel_left(width)
        if right == 0:
            return dict(left=None, board=None, right=0., map=(0, 0, 1, max(1, height)), hidden=())
        hidden = []
        left_w = self.panel_sizes.get('left', mh.LEFT_WIDTH * scale)
        left = self.panels.get('left', True) and right - left_w >= MIN_MAP
        if self.panels.get('left', True) and not left:
            hidden.append('left')
        board_h = self.panel_sizes.get('board', min(mh.BOARD_MAX, max(mh.BOARD_MIN, mh.BOARD_SHARE * height / scale)) * scale)
        board = self.panels.get('board', True) and right >= mh.BOARD_MIN_WIDTH and height - board_h >= MIN_MAP
        if self.panels.get('board', True) and not board:
            hidden.append('board')
        x0 = left_w if left else 0.
        y0 = board_h if board else 0.
        return dict(left=(0., y0, left_w, height - y0) if left else None,
                    board=(0., 0., right, board_h) if board else None, right=right,
                    map=(x0, y0, max(1., right - x0), max(1., height - y0)), hidden=tuple(hidden))

    def resize_edge_at(self, x, y, width, height, tolerance=7):
        geo = self.geometry(width, height)
        mx, my, mw, mh = geo['map']
        if geo['left'] and my <= y <= my + mh and abs(x - mx) <= tolerance:
            return 'left'
        if geo['right'] < width and my <= y <= my + mh and abs(x - (mx + mw)) <= tolerance:
            return 'right'
        if geo['board'] and mx <= x <= mx + mw and abs(y - my) <= tolerance:
            return 'board'
        return None

    def resize_panel(self, name, x, y, width, height):
        geo = self.geometry(width, height)
        if name == 'board':
            value = min(max(MIN_PANEL, y), max(MIN_PANEL, height - MIN_MAP))
        elif name == 'left':
            value = min(max(MIN_PANEL, x), max(MIN_PANEL, geo['right'] - MIN_MAP))
        elif name == 'right':
            left = geo['left'][2] if geo['left'] else 0
            value = min(max(MIN_PANEL, width - x), max(MIN_PANEL, width - left - MIN_MAP))
        else:
            return
        self.panel_sizes[name] = value
        self._draw_at = -float('inf')

    def map_rect(self, width, height):
        return self.geometry(width, height)['map']

    def in_map(self, x, y, width, height):
        mx, my, mw, mhh = self.map_rect(width, height)
        return mx <= x < mx + mw and my <= y < my + mhh

    def map_width(self, width):
        return max(1, int(self.panel_left(width)))

    def pause_at(self, x, y, height):
        if not self.labels_enabled:
            return False
        x, y, height = (v / self.font_scale for v in (x, y, height))
        return 16 <= x <= 240 and height - 98 <= y <= height - 76

    def item_at(self, x, y):
        x, y = x / self.font_scale, y / self.font_scale
        return next(((kind, ident) for left, bottom, right, top, kind, ident in self.hit_rows
                     if left <= x <= right and bottom <= y <= top), None)

    def agent_at(self, x, y):
        item = self.item_at(x, y)
        if item is None:
            return None
        kind, ident = item
        if kind == 'agent':
            return ident
        if kind in ('pin', 'landed'):
            return ident[1]
        return None

    def lane_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'lane' else None

    def toggle_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'toggle' else None

    def activity_mode_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'activity_mode' else None

    def galaxy_skin_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'galaxy_skin' else None

    def labels_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'labels' else None

    def agents_per_temp_at(self, x, y):
        item = self.item_at(x, y)
        return item[1] if item and item[0] == 'agents_per_temp' else None

    def set_hover(self, x, y):
        aid = self.agent_at(x, y)
        if aid != self.hover:
            self.hover = aid
            self._draw_at = -float('inf')
        return aid

    def draw_usage(self, width, height):
        """Compatibility no-op: quota is one compact line in the main panel batch."""

    def quota_line(self):
        usage = self.data.get('usage') or {}
        parts = []
        for key, label in (('claude', 'Claude'), ('codex', 'Codex'), ('agy', 'Antigravity')):
            plan = usage.get(key) or {}
            used = plan.get('week_used')
            parts.append(f'{label} {used:.0f}%' if isinstance(used, (int, float)) else f'{label} n/a')
        return 'Week used · ' + ' · '.join(parts)

    def draw(self, width, height, state, selected=None):
        from pyglet.math import Mat4
        window = self.window
        projection = window.projection
        scale = self.font_scale
        signature = (width, height, scale, self.pixel_ratio, selected, self.labels_enabled)
        if signature != getattr(self, '_dimensions', None):
            self._dimensions = signature
            self._draw_at = -float('inf')
        window.projection = Mat4.orthogonal_projection(0, width / scale, 0, height / scale, -1, 1)
        mouse = self.mouse
        self.mouse = tuple(v / scale for v in mouse)
        self._drawing = True
        try:
            self._draw(width / scale, height / scale, state, selected)
        finally:
            self._drawing = False
            self.mouse = mouse
            window.projection = projection

    def layout(self, width, height, now, selected=None):
        """Pure panel layout: [(kind, payload, x, y, size, color)] text rows and hit rows.

        Kept separate from pyglet so tests can verify order, capacity and hits.
        """
        scale = self.font_scale
        geo = self.geometry(width * scale, height * scale)
        self._geometry = geo
        left = geo['right'] / scale
        right = width - 12
        span = right - left - 18
        epoch = self.epoch(now)
        texts, rects, hits = [], [], []
        mission = mh.Panels(self, epoch)
        if geo['left'] is not None:
            _x, y0, _w, h0 = (v / scale for v in geo['left'])
            mh.left_panel(self, mission, 0., y0, y0 + h0, now, _w)
        if geo['board'] is not None:
            _x, _y, w0, h0 = (v / scale for v in geo['board'])
            mh.board(self, mission, 0., w0, 0., h0, now, self.selected_lane)
        self.toggles(mission, geo, width, height)
        self._append_ring_card(texts, rects, geo, height, epoch)
        if left >= width - 1:            # right panel collapsed
            return mission.texts + texts, mission.rects + rects, mission.hits + hits
        compact = geo['left'] is not None     # needs/landed/quota live in the left panel
        def text(value, x, y, color=(190, 207, 228, 255), size=9):
            if self.labels_enabled:
                texts.append((fit(value, right - x, size), x, y, size, color))
        y = height - 20
        if not compact:
            text(self.quota_line(), left + 15, y, (150, 170, 196, 255), 9)
            y -= 26
        # NEEDS YOU: explicit questions/approvals and unresolved failures, pinned above all.
        pins = [] if compact else self.attention()
        shown = 3 if height > 500 else (1 if height > 350 else 0)          # short panels keep room for the roster
        if not compact:
            text(f'NEEDS YOU · {len(pins)}' if pins else 'NEEDS YOU · nothing', left + 15, y,
                 (255, 150, 120, 255) if pins else (110, 125, 145, 255), 10)
            y -= 18
        for pin in pins[:shown]:
            color = LEVEL['fail'] if pin.get('kind') != 'ask' else LEVEL['warn']
            text(pin.get('text') or pin.get('id'), left + 22, y, color, 9)
            lane = pin.get('lane_id') and PurePosixPath(pin['lane_id']).name
            text(' · '.join(x for x in (lane, f"{ago(epoch - (pin.get('t') or epoch))} ago", 'click clear to dismiss') if x),
                 left + 22, y - LINE + 2, (150, 160, 178, 255), 8)
            text('clear', right - 30, y, (180, 200, 220, 255), 8)
            hits.append((right - 34, y - 18, right, y + 14, 'ack', pin.get('id')))
            hits.append((left, y - 18, right - 34, y + 14, 'pin', (pin.get('id'), pin.get('agent_id'))))
            y -= 30
        if len(pins) > shown:
            text(f'+{len(pins) - shown} more needing you', left + 22, y + 4, (200, 150, 140, 255), 8)
            y -= 14
        # JUST LANDED: verdicts and git landings, read once, newest first.
        landed = [] if compact else self.landed(now)
        if not compact:
            text('JUST LANDED' if landed else 'JUST LANDED · nothing in 30m', left + 15, y,
                 (150, 220, 170, 255) if landed else (110, 125, 145, 255), 10)
            y -= 17
        for receipt in landed[:shown]:
            value = f"{receipt.get('text') or receipt.get('id')} · {ago(epoch - (receipt.get('t') or epoch))} ago"
            text(value, left + 22, y, LEVEL.get(receipt.get('level'), LEVEL['ok']), 9)
            hits.append((left, y - 4, right, y + 12, 'landed', (receipt.get('id'), receipt.get('agent_id'))))
            y -= 16
        y -= 8
        details = self.hover or selected
        detail_agent = self.agents.get(details, (None,))[0] if details else None
        lane_card = mh.find_lane(self.data, self.selected_lane) if self.selected_lane and not detail_agent else None
        if not self.labels_enabled:
            detail = []
        elif detail_agent:
            detail = self.full_detail_lines(detail_agent, epoch) if compact or self.data.get('mission') else self.detail_lines(detail_agent)
        elif lane_card:
            detail = mh.lane_detail_lines(lane_card, epoch)
        else:
            detail = []
        detail = [part for line in detail for part in wrap_text(line, max(1, right - left - 30), 8)]
        rows_shown = min(len(detail), 12 if height > 700 else 6)
        cron_top = min(300, max(262, height * .36)) if self.data.get('mission', {}).get('crons') is not None else 0
        if cron_top:
            mh.crons(self, mission, left, right, cron_top)
        detail_base = max(30, cron_top + 8)
        floor = detail_base + (rows_shown * LINE + 14 if detail else 0)
        roster = [('agent',) + row for row in self.agent_rows(now)]
        workers = sum(1 for r in roster if r[0] == 'agent')
        text(f'AGENTS · {workers}', left + 15, y, (220, 232, 245, 255), 10)
        y -= 20
        top = y
        # Tiles own the available panel; changed files are a bounded disclosure.
        changed_height = min(8, len(self.built_rows(now))) * 15 if self.changed_expanded else 0
        row_height = max(86, (top - floor - 36 - changed_height) / max(1, len(roster)))
        budget = top - floor - 36 - changed_height
        visible, used = 0, 0
        self.offset = max(0, min(self.offset, max(0, len(roster) - 1)))
        for entry in roster[self.offset:]:
            cost = LANE_ROW if entry[0] == 'lane' else row_height
            if used + cost > budget:
                break
            used += cost
            visible += 1
        self.capacity = visible
        for entry in roster[self.offset:self.offset + visible]:
            if entry[0] == 'lane':
                text(f'{entry[1]} · {entry[2]}', left + 15, y, (130, 150, 175, 255), 8)
                rects.append((left + 15, y - 4, span, 1, (55, 66, 84, 255)))
                y -= LANE_ROW
                continue
            _, a, depth, alpha, elapsed = entry
            x = left + 26
            dead = a.get('state') in ('lost', 'failed', 'finished', 'cancelled')
            opacity = 100 if dead else 255
            color = (*COLORS.get(a.get('family'), COLORS['gpt']), opacity)
            selected_row = a['id'] in (selected, self.hover)
            rects.append((left + 7, y - row_height + 18, right - left - 9, row_height - 5,
                          (38, 57, 81, 235) if selected_row else (20, 30, 46, 220)))
            rects.append((left + 13, y - 7, 7, 14, color))
            graph_x, graph_w = right - 130, 120
            word_width = graph_x - x - 10
            def tile_text(value, yy, size, tint):
                if self.labels_enabled:
                    texts.append((fit(value, word_width, size * 1.45), x, yy, size, tint))
            family = FAMILY.get(a.get('family'), a.get('family') or '?')
            title = a.get('label') or family
            lane = a.get('lane') or 'Unknown lane'
            tile_text(f'{title} · {lane}', y, 9, (225, 235, 246, opacity))
            tile_text(a.get('model') or 'Model not reported', y - 14, 8, (155, 175, 198, opacity))
            tile_text(a.get('command') or a.get('action') or {'read_file': 'Reading file', 'apply_patch': 'Editing files',
                          'exec': 'Running command', 'rg': 'Searching files'}.get(a.get('last_tool'),
                          (a.get('last_tool') or 'No command yet').replace('_', ' ')),
                      y - 28, 8, (205, 218, 236, opacity))
            word = STATE_WORD.get(a.get('state'), 'WORKING' if a.get('status') == 'working' else 'IDLE')
            if a.get('collapsed_count'):
                word += f" (+{a['collapsed_count']} inactive)"
            tile_text(f'{word} · update {ago(epoch - (a.get("last_evidence") or epoch))} ago',
                      y - 41, 7, (145, 165, 188, opacity))
            rects.extend(sparkline_rects(a, epoch, graph_x, y - 48, graph_w, 50, color))
            hits.append((left + 7, y - row_height + 18, right, y + 13, 'agent', a['id']))
            y -= row_height
        if self.offset or self.offset + visible < len(roster):
            text(f'{self.offset + 1}–{self.offset + visible} of {len(roster)} rows · scroll', left + 15, y + 6,
                 (120, 135, 155, 255), 8)
            y -= 12
        # CHANGED FILES (confirmed edits, completed file changes, job verdicts), last 24 h.
        y -= 6
        built = sorted(self.built_rows(now), key=lambda row: row[0].get('last_t', 0), reverse=True)
        if y - 20 > floor:
            hits.append((left + 7, y - 7, right, y + 15, 'changed', None))
            text(f"{'[-]' if self.changed_expanded else '[+]'} CHANGED FILES · {len(built)}", left + 15, y, (220, 232, 245, 255), 10)
            y -= 17
        for b, deleted in (built[:8] if self.changed_expanded else []):
            if y < floor:
                break
            agent = self.agents.get(b.get('agent_id'))
            who = (agent[0].get('task') or agent[0].get('label')) if agent else (b.get('agent_id') or '?')
            evidence = ' (job-reported)' if b.get('evidence') == 'job-reported' else ''
            value = f"{PurePosixPath(b['path']).name} · {who}{evidence} · {ago(epoch - b.get('last_t', epoch))} ago"
            text(value, left + 22, y, (160, 170, 186, 180) if deleted is not None else (190, 207, 228, 255), 8)
            if deleted is not None and self.labels_enabled:
                rects.append((left + 22, y + 4, min(span, len(value) * 5), 1, (215, 140, 130, 230)))
            y -= 15
        if detail:
            y = detail_base + rows_shown * LINE
            rects.append((left + 6, detail_base - 8, right - left - 6, rows_shown * LINE + 12, (24, 34, 52, 235)))
            if lane_card:
                text('click the lane again to close', right - 160, detail_base - 4, (120, 135, 155, 255), 7)
            for line in detail[:rows_shown]:
                text(line, left + 15, y, (225, 235, 246, 255), 8)
                y -= LINE
        return mission.texts + texts, mission.rects + rects, mission.hits + hits

    def _append_ring_card(self, texts, rects, geo, height, epoch):
        """Floating hover details card inside the map area for the hovered ring segment."""
        if not self.labels_enabled or not self.ring_hover:
            return
        entry = self.agents.get(self.ring_hover)
        if not entry:
            return
        agent = entry[0]
        scale = self.font_scale
        mx, my, mw, mhh = (v / scale for v in geo['map'])
        card_w = min(360., max(200., mw - 24.))
        raw_lines = self.ring_card_lines(agent, epoch)
        header = raw_lines[0] if raw_lines else agent.get('id', '?')
        body = [part for line in raw_lines[1:] for part in wrap_text(line, max(60., card_w - 22.), 8)]
        spark_h = 32.
        ideal_h = 12. + 14. + 6. + spark_h + 10. + len(body) * 13. + 8.
        card_h = min(ideal_h, max(90., mhh - 44.))
        raw_mx, raw_my = self.mouse
        if not getattr(self, '_drawing', False):
            raw_mx, raw_my = raw_mx / scale, raw_my / scale
        min_x = mx + 8.
        max_x = max(min_x, mx + mw - card_w - 8.)
        min_y = my + 24.
        top_limit = getattr(self, '_top_bar_bottom', height - 34.) - 8.
        max_y = max(min_y, min(my + mhh - 34., top_limit) - card_h)
        cx = min(max_x, max(min_x, raw_mx + 18.))
        cy = min(max_y, max(min_y, raw_my - card_h * 0.5))
        color = (*COLORS.get(agent.get('family'), COLORS['gpt']), 245)
        rects.append((cx, cy, card_w, card_h, (12, 20, 34, 240)))
        rects.append((cx, cy, 4., card_h, color))
        rects.append((cx, cy + card_h - 1., card_w, 1., (60, 78, 104, 230)))
        rects.append((cx, cy, card_w, 1., (60, 78, 104, 230)))
        y_cur = cy + card_h - 18.
        texts.append((fit(header, card_w - 22., 9), cx + 12., y_cur, 9, (235, 242, 252, 255)))
        rects.extend(sparkline_rects(agent, epoch, cx + 12., y_cur - 6. - spark_h, card_w - 22., spark_h, color))
        y_cur -= 6. + spark_h + 13.
        for line in body:
            if y_cur < cy + 6.:
                break
            texts.append((fit(line, card_w - 22., 8), cx + 12., y_cur, 8, (205, 218, 236, 255)))
            y_cur -= 13.

    def toggles(self, panels, geo, width, height):
        """Clickable map controls at the top right of the map:
        Retrieve · Ring · Agents per temp · Temp readout · Cords · Lane cords · Activity · Galaxy · Labels · [ Left · B Board · ] Tiles."""
        self._top_bar_bottom = height - 34.
        if geo['right'] == 0:
            return
        scale = self.font_scale
        mx, my, mw, mhh = (v / scale for v in geo['map'])
        base_sz = self.top_bar_font_px() / scale
        margin_x = max(6.0, base_sz * 0.55)
        bar_min_x = mx + 275.0 if (geo['left'] is None and mw >= 620.0) else (mx + margin_x)
        bar_max_x = mx + mw - margin_x
        avail = max(120.0, bar_max_x - bar_min_x)
        hidden = geo.get('hidden', ())
        controls = [
            ('retrieve', None, 'Retrieve', None, 6.6),
            ('toggle', 'ring', 'Ring', True, 7.0),
            ('agents_per_temp', None, 'Agents per temp', None, 13.8),
            ('ring_temp_readout', None, 'Temp', None, 15.4),
            ('toggle', 'ring_cords', 'Cords', True, 7.6),
            ('toggle', 'lane_cords', 'Lane cords', True, 10.6),
            ('activity_mode', 'toggle', 'Activity: Shuttles | Cord', None, 17.2),
            ('galaxy_skin', 'toggle', 'Galaxy: Classic | Cord', None, 16.5),
            ('labels', 'toggle', 'Labels: On | Off', None, 13.1),
            ('toggle', 'left', '[ Left', True, 10.6 if 'left' in hidden else 8.2),
            ('toggle', 'board', 'B Board', True, 12.1 if 'board' in hidden else 8.8),
            ('toggle', 'right', '] Tiles', False, 11.4 if 'right' in hidden else 8.8),
        ]
        max_em = max(c[4] for c in controls)
        fit_scale = min(1.0, avail / max(1.0, max_em * base_sz))
        max_bar_h = max(36.0, mhh * 0.58)
        for _ in range(8):
            sz = max(5.5, base_sz * fit_scale)
            ctrl_h = sz * 2.25
            gap = sz * 0.50
            row_step = ctrl_h + sz * 0.40
            top_pad = sz * 0.55
            sized = [(kind, name, label, default, em * sz) for kind, name, label, default, em in controls]
            rows = [[]]
            row_w = 0.0
            for ctrl in sized:
                cw = ctrl[4]
                needed = cw if not rows[-1] else row_w + gap + cw
                if rows[-1] and needed > avail + 1e-6:
                    rows.append([ctrl])
                    row_w = cw
                else:
                    rows[-1].append(ctrl)
                    row_w = needed
            total_h = top_pad + len(rows) * row_step
            if total_h <= max_bar_h or sz <= 5.5 + 1e-6:
                break
            fit_scale *= 0.86
        pad_x = sz * 0.72
        inset_y = sz * 0.16
        inner_h = ctrl_h - 2.0 * inset_y
        bar_h = max(2.0, sz * 0.22)

        def bar_text(value, tx, ty, tw, color):
            panels.texts.append((fit(value, max(1.0, tw), sz), tx, ty, sz, color))

        lowest_y = height - top_pad
        for row_idx, row in enumerate(rows):
            total_w = sum(c[4] for c in row) + gap * max(0, len(row) - 1)
            bx = max(bar_min_x, bar_max_x - total_w)
            y_top = height - top_pad - row_idx * row_step
            y_bot = y_top - ctrl_h
            y_txt = y_bot + sz * 0.65
            lowest_y = min(lowest_y, y_bot)
            for kind, name, label, default, cw in row:
                if kind == 'retrieve':
                    panels.rect(bx, y_bot, cw, ctrl_h, (45, 68, 96, 220))
                    bar_text(label, bx + pad_x, y_txt, cw - 2.0 * pad_x, (220, 232, 245, 255))
                    panels.hits.append((bx, y_bot, bx + cw, y_top, 'retrieve', None))
                elif kind == 'agents_per_temp':
                    frac = max(0., min(1., self.agents_per_temp / 10.))
                    panels.rect(bx, y_bot, cw, ctrl_h, (38, 56, 80, 225))
                    panels.rect(bx, y_bot, cw * frac, bar_h, (95, 165, 230, 235))
                    bar_text(f'{label}: {self.agents_per_temp}', bx + pad_x, y_txt, cw - 2.0 * pad_x, (220, 232, 245, 255))
                    mid_x = bx + cw * 0.5
                    panels.hits.append((bx, y_bot, mid_x, y_top, 'agents_per_temp', -1))
                    panels.hits.append((mid_x, y_bot, bx + cw, y_top, 'agents_per_temp', 1))
                elif kind == 'ring_temp_readout':
                    live_temp, active_n = self.ring_temp_status()
                    frac = max(0., min(1., live_temp / 10.))
                    bar_r = int(round(70 + (235 - 70) * frac))
                    bar_g = int(round(175 + (125 - 175) * frac))
                    bar_b = int(round(225 + (65 - 225) * frac))
                    panels.rect(bx, y_bot, cw, ctrl_h, (22, 32, 46, 225))
                    if frac > 0.:
                        panels.rect(bx, y_bot, cw * frac, bar_h, (bar_r, bar_g, bar_b, 235))
                    bar_text(f'Temp: {live_temp:.1f} ({active_n} active)', bx + pad_x, y_txt, cw - 2.0 * pad_x, (205, 220, 238, 255))
                elif kind == 'activity_mode':
                    is_cord = self.activity_mode == 'cord'
                    panels.rect(bx, y_bot, cw, ctrl_h, (22, 32, 46, 225))
                    bar_text('Activity:', bx + 0.65 * sz, y_txt, 5.5 * sz, (175, 192, 214, 255))
                    panels.rect(bx + 5.70 * sz, y_bot + inset_y, 6.00 * sz, inner_h,
                                (30, 38, 50, 190) if is_cord else (52, 86, 128, 240))
                    bar_text('Shuttles', bx + 6.25 * sz, y_txt, 5.0 * sz,
                             (130, 140, 155, 255) if is_cord else (235, 244, 255, 255))
                    bar_text('|', bx + 11.95 * sz, y_txt, 1.0 * sz, (110, 125, 145, 255))
                    panels.rect(bx + 12.55 * sz, y_bot + inset_y, 4.00 * sz, inner_h,
                                (52, 86, 128, 240) if is_cord else (30, 38, 50, 190))
                    bar_text('Cord', bx + 13.10 * sz, y_txt, 3.0 * sz,
                             (235, 244, 255, 255) if is_cord else (130, 140, 155, 255))
                    panels.hits.append((bx, y_bot, bx + cw, y_top, 'activity_mode', 'toggle'))
                elif kind == 'galaxy_skin':
                    is_cord = self.galaxy_skin == 'cord'
                    panels.rect(bx, y_bot, cw, ctrl_h, (22, 32, 46, 225))
                    bar_text('Galaxy:', bx + 0.65 * sz, y_txt, 4.9 * sz, (175, 192, 214, 255))
                    panels.rect(bx + 5.55 * sz, y_bot + inset_y, 5.50 * sz, inner_h,
                                (30, 38, 50, 190) if is_cord else (52, 86, 128, 240))
                    bar_text('Classic', bx + 6.10 * sz, y_txt, 4.5 * sz,
                             (130, 140, 155, 255) if is_cord else (235, 244, 255, 255))
                    bar_text('|', bx + 11.30 * sz, y_txt, 1.0 * sz, (110, 125, 145, 255))
                    panels.rect(bx + 11.85 * sz, y_bot + inset_y, 4.00 * sz, inner_h,
                                (52, 86, 128, 240) if is_cord else (30, 38, 50, 190))
                    bar_text('Cord', bx + 12.40 * sz, y_txt, 3.0 * sz,
                             (235, 244, 255, 255) if is_cord else (130, 140, 155, 255))
                    panels.hits.append((bx, y_bot, bx + cw, y_top, 'galaxy_skin', 'toggle'))
                elif kind == 'labels':
                    on = self.labels_enabled
                    panels.rect(bx, y_bot, cw, ctrl_h, (22, 32, 46, 225))
                    bar_text('Labels:', bx + 0.65 * sz, y_txt, 4.9 * sz, (175, 192, 214, 255))
                    panels.rect(bx + 5.55 * sz, y_bot + inset_y, 2.80 * sz, inner_h,
                                (52, 86, 128, 240) if on else (30, 38, 50, 190))
                    bar_text('On', bx + 6.20 * sz, y_txt, 2.0 * sz,
                             (235, 244, 255, 255) if on else (130, 140, 155, 255))
                    bar_text('|', bx + 8.60 * sz, y_txt, 1.0 * sz, (110, 125, 145, 255))
                    panels.rect(bx + 9.15 * sz, y_bot + inset_y, 3.30 * sz, inner_h,
                                (30, 38, 50, 190) if on else (52, 86, 128, 240))
                    bar_text('Off', bx + 9.75 * sz, y_txt, 2.5 * sz,
                             (130, 140, 155, 255) if on else (235, 244, 255, 255))
                    panels.hits.append((bx, y_bot, bx + cw, y_top, 'labels', 'toggle'))
                else:
                    on = self.panels.get(name, default)
                    word = 'no room' if name in hidden else ('on' if on else 'off')
                    value = f'{label}: {word}'
                    panels.rect(bx, y_bot, cw, ctrl_h, (45, 68, 96, 220) if on else (30, 38, 50, 200))
                    bar_text(value, bx + pad_x, y_txt, cw - 2.0 * pad_x,
                             (220, 232, 245, 255) if on else (130, 140, 155, 255))
                    panels.hits.append((bx, y_bot, bx + cw, y_top, 'toggle', name))
                bx += cw + gap
        self._top_bar_bottom = lowest_y

    def _draw(self, width, height, state, selected=None):
        import pyglet
        from pyglet import shapes
        now = time.monotonic()
        if hasattr(self, '_batch') and now - self._draw_at < .5:
            self._background.draw()
            self._batch.draw()
            return
        self._draw_at = now
        if not hasattr(self, '_batch'):
            self._batch = pyglet.graphics.Batch()
            self._labels = []
        batch, keep = self._batch, []
        label_index = 0
        for obj in getattr(self, '_shapes', []):
            obj.delete()
        def rect(x, y, w, h, color):
            obj = shapes.Rectangle(x, y, w, h, color=color[:3], batch=batch)
            obj.opacity = color[3]; keep.append(obj)
        def text(value, x, y, color=(190, 207, 228, 255), size=10):
            nonlocal label_index
            value = str(value)
            edge = width - 10
            for box in (geo.get('left'), geo.get('board')):
                if box is not None:
                    bx, by, bw, bh = (v / scale for v in box)
                    if bx <= x < bx + bw and by <= y < by + bh:
                        edge = min(edge, bx + bw - 10)
            font = pyglet.font.load(None, size)
            def measured(word):
                glyphs = font.get_glyphs(word)
                if isinstance(glyphs, tuple):
                    glyphs = glyphs[0]
                return sum(g.advance for g in glyphs)
            if measured(value) > edge - x:
                while value and measured(value + '…') > edge - x:
                    value = value[:-1]
                value += '…'
            args = (value, x, y, size, color)
            if label_index == len(self._labels):
                self._labels.append((pyglet.text.Label(str(value), x=x, y=y, font_size=size, color=color, batch=batch), args))
            else:
                label, old = self._labels[label_index]
                if old != args:
                    for attr, value, previous in zip(('text', 'x', 'y', 'font_size', 'color'), args, old):
                        if value != previous:
                            setattr(label, attr, value)
                    self._labels[label_index] = (label, args)
            label_index += 1
        scale = self.font_scale
        left = self.panel_left(width * scale) / scale
        geo = self.geometry(width * scale, height * scale)
        # Backgrounds in a separate batch guarantee they stay behind text.
        for shape in getattr(self, '_background_shapes', []):
            shape.delete()
        self._background = pyglet.graphics.Batch()
        self._background_shapes = [shapes.Rectangle(left, 0, width - left, height, color=(12, 20, 34),
                                                    batch=self._background)]
        for box, tint in ((geo['left'], (10, 17, 29)), (geo['board'], (8, 14, 25))):
            if box is not None:
                bx, by, bw, bh = (v / scale for v in box)
                self._background_shapes.append(shapes.Rectangle(bx, by, bw, bh, color=tint, batch=self._background))
        if geo['board'] is not None:      # a hairline between the map and the board
            bx, by, bw, bh = (v / scale for v in geo['board'])
            self._background_shapes.append(shapes.Rectangle(bx, by + bh - 1, bw, 1, color=(50, 64, 86), batch=self._background))
        for shape in self._background_shapes:
            shape.opacity = 225
        self._background.draw()
        texts, rects, hits = self.layout(width, height, now, selected)
        for args in rects:
            rect(*args)
        for value, x, y, size, color in texts:
            text(value, x, y, color, size)
        self.hit_rows = hits
        data = self.data
        epoch = self.epoch(now)
        if left > 0 and self.labels_enabled:
            text(f"{len(data.get('nodes', []))} nodes · {len(data.get('links', []))} links · {len(data.get('agents', []))} agents", 16, height - 25)
            events = sum(0 <= epoch - e['t'] <= 60 for e in data.get('events', []))
            age = 'never' if self.received is None else f'{now - self.received:.1f}s ago'
            text(f'{events} events/min · last poll {age}', 16, height - 45)
            errors = data.get('errors', [])
            if state.get('error') or errors:
                message = state.get('error') or f"{len(errors)} errors: {errors[0].get('collector', '')}: {errors[0].get('error', '')}"
                text('! ' + message[:85], 16, height - 65, (255, 130, 110, 255))
            enabled = self.pause_during_unreal_tests
            rect(16, height - 94, 26, 12, (65, 125, 100, 255) if enabled else (65, 70, 80, 255))
            rect(30 if enabled else 18, height - 92, 10, 8, (210, 220, 230, 255))
            text(f'Pause during Unreal tests: {"ON" if enabled else "OFF"}', 48, height - 92, size=10)
            if state.get('unreal'):
                text('PAUSED: Unreal test running' if enabled else 'Unreal test running',
                     250, height - 92, (255, 212, 100, 255) if enabled else (135, 140, 150, 255), 9)
            mx, my, mw, _mh = (v / scale for v in geo['map'])
            text(fit('Drag pan · Wheel zoom · F fit · Space rotate · U Unreal pause · +/- text · [ ] B panels · click: details',
                     mw - 30, 9.6), mx + 16, my + 10, size=9)
            if self.tooltip:
                tx = min(self.mouse[0] + 14, max(10, left - min(700, len(self.tooltip) * 7)))
                ty = max(36, min(height - 115, self.mouse[1] + 18))
                text(self.tooltip, tx, ty, (255, 245, 210, 255), 10)
        for label, _ in self._labels[label_index:]:
            label.delete()
        del self._labels[label_index:]
        self._shapes = keep
        batch.draw()


def _tests():
    import unittest
    class HUDTests(unittest.TestCase):
        def test_elapsed(self):
            self.assertEqual(fmt_elapsed(-1), '00:00:00')
            self.assertEqual(fmt_elapsed(3661.9), '01:01:01')
            self.assertEqual(fmt_elapsed(360000), '100:00:00')
            self.assertEqual((ago(8), ago(720), ago(3900)), ('8s', '12m', '1h05m'))
        def test_order(self):
            agents = [dict(id='child', parent='root'), dict(id='root', parent=None), dict(id='orphan', parent='missing')]
            self.assertEqual([(a['id'], d) for a, d in ordered_agents(agents)], [('root', 0), ('child', 1), ('orphan', 0)])
            self.assertEqual(len(ordered_agents([dict(id='a', parent='b'), dict(id='b', parent='a')])), 2)
        def test_built_expiry_and_reconcile(self):
            hud = Readout(); data = {'built': [dict(path='/a', agent_id='x', exists=False)]}
            hud.update(data, 10); hud.update(data, 15)
            self.assertEqual(len(hud.built_rows(19.99)), 1)
            self.assertEqual(len(hud.built_rows(20)), 0)
            hud.update(data, 21); self.assertEqual(hud.built_rows(21), [])
            data['built'][0]['exists'] = True
            hud.update(data, 22); self.assertEqual(len(hud.built_rows(22)), 1)
            hud.update({'built': []}, 23); self.assertEqual(hud.built_rows(23), [])
        def test_agent_fade(self):
            hud = Readout(); hud.update({'agents': [dict(id='a', status='working', elapsed_s=5)]}, 10)
            self.assertEqual(hud.agent_rows(12)[0][3], 7)
            hud.update({}, 12)
            self.assertEqual(hud.agent_rows(14)[0][2], .5)
            self.assertEqual(hud.agent_rows(16), [])
        def test_row_words_and_two_clocks(self):
            hud = Readout()
            row = dict(id='claude:s', family='claude', lane='Brain', task='Brain readable rows',
                       action='Survey repo layout and doc sizes', task_started=1000., last_evidence=1712.,
                       state='working')
            hud.update({'ts': 1720., 'agents': [row]}, 50.)
            head, status = hud.row_lines(row, hud.epoch(50.))
            self.assertEqual(head, 'Brain · Claude · Brain readable rows')
            self.assertEqual(status, 'Survey repo layout and doc sizes · 12m on task · last update 8s ago')
            hud.update({'ts': 1720., 'agents': [row]}, 80.)   # frozen server ts keeps ageing
            self.assertIn('last update 38s ago', hud.row_lines(row, hud.epoch(80.))[1])
        def test_picking(self):
            points = [[0, 0, 0], [.5, .5, 0], [0, 0, 2]]
            self.assertEqual(pick_point(points, np.eye(4), 200, 100, 150, 75), 1)
            self.assertEqual(pick_point(points, np.eye(4), 200, 100, 100, 50), 0)
            self.assertIsNone(pick_point(points, np.eye(4), 200, 100, 10, 10))
            self.assertIsNone(pick_point([], np.eye(4), 200, 100, 100, 50))
            self.assertIsNone(pick_point([[0, 0, 0]], -np.eye(4), 200, 100, 100, 50))
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(HUDTests))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    import sys
    if '--test' in sys.argv:
        raise SystemExit(_tests())
