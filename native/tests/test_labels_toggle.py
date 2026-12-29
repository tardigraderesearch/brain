"""Tests for the Labels: On | Off top-bar toggle, L shortcut, full text redaction, and persistence."""
import json
import queue
import re
import threading
from types import SimpleNamespace

import numpy as np
import pyglet
import pyglet.font
import pyglet.graphics
import pyglet.shapes
import pyglet.text
from pyglet.window import key, mouse

import brain_native
from hud import HUD, LABELS_ENABLED_VERSION
from map_labels import MapLabels
from model import Scene
from render import Camera2D, Renderer


_ALLOWED_TOP_BAR_PATTERNS = (
    re.compile(r'^Retrieve$'),
    re.compile(r'^Ring: (on|off)$'),
    re.compile(r'^Agents per temp: \d+$'),
    re.compile(r'^Temp: \d+\.\d \(\d+ active\)$'),
    re.compile(r'^Cords: (on|off)$'),
    re.compile(r'^Lane cords: (on|off)$'),
    re.compile(r'^Activity:$'),
    re.compile(r'^Shuttles$'),
    re.compile(r'^\|$'),
    re.compile(r'^Cord$'),
    re.compile(r'^Galaxy:$'),
    re.compile(r'^Classic$'),
    re.compile(r'^Labels:$'),
    re.compile(r'^On$'),
    re.compile(r'^Off$'),
    re.compile(r'^\[ Left: (on|off|no room)$'),
    re.compile(r'^B Board: (on|off|no room)$'),
    re.compile(r'^\] Tiles: (on|off|no room)$'),
)


def _is_generic_top_bar_text(value):
    return any(pat.match(value) for pat in _ALLOWED_TOP_BAR_PATTERNS)


def _private_payload(ts=2000.0):
    clusters = [
        dict(id='vault', label='SECRET_CLUSTER_VAULT', kind='vault', anchor=[0.0, 0.0, 0.0]),
        dict(id='proj', label='SECRET_CLUSTER_PROJ', kind='project', anchor=[-1.8, 0.0, 1.1]),
    ]
    nodes = [
        dict(id='/workspace/sample/SECRET_VAULT/SECRET_FILE_ALPHA.md', cluster='vault', label='SECRET_FILE_ALPHA.md', deg=3),
        dict(id='/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py', cluster='proj', label='SECRET_FILE_BETA.py', deg=4),
        dict(id='/workspace/sample/SECRET_REPO/SECRET_FILE_GAMMA.py', cluster='proj', label='SECRET_FILE_GAMMA.py', deg=2),
    ]
    links = [
        dict(s='/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py', t='/workspace/sample/SECRET_REPO/SECRET_FILE_GAMMA.py'),
        dict(s='/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py', t='/workspace/sample/SECRET_VAULT/SECRET_FILE_ALPHA.md'),
    ]
    agents = [
        dict(
            id='SECRET_AGENT_ID_1',
            family='claude',
            label='SECRET_AGENT_LABEL_1',
            lane='SECRET_LANE_NAME',
            lane_id='/workspace/sample/SECRET_REPO/lanes/SECRET_LANE_NAME',
            cwd='/workspace/sample/SECRET_REPO/lanes/SECRET_LANE_NAME',
            branch='SECRET_BRANCH_NAME',
            task='SECRET_TASK_TITLE_1',
            action='SECRET_ACTION_TEXT_1',
            command='SECRET_CMD_LINE_1',
            model='SECRET_MODEL_NAME_1',
            target='/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py',
            status='working',
            state='working',
            needs_you=True,
            task_started=1500.0,
            last_evidence=1999.0,
            tokens={'in': 12000, 'out': 3400},
            activity={'start': 1880.0, 'step': 4, 'values': [3] * 30},
        ),
        dict(
            id='SECRET_AGENT_ID_2',
            family='hermes',
            label='SECRET_AGENT_LABEL_2',
            lane='SECRET_LANE_TWO',
            lane_id='/workspace/sample/SECRET_REPO/lanes/SECRET_LANE_TWO',
            cwd='/workspace/sample/SECRET_REPO/lanes/SECRET_LANE_TWO',
            task='SECRET_TASK_TITLE_2',
            action='Thinking...',
            model='SECRET_MODEL_NAME_2',
            target='/workspace/sample/SECRET_VAULT/SECRET_FILE_ALPHA.md',
            status='working',
            state='thinking',
            thinking_tokens=1500,
            task_started=1600.0,
            last_evidence=1998.0,
            activity={'start': 1880.0, 'step': 4, 'values': [2] * 30},
        ),
    ]
    events = [
        dict(id='ev_r', t=1999.2, agent_id='SECRET_AGENT_ID_1', op='read', path='/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py'),
        dict(id='ev_w', t=1999.6, agent_id='SECRET_AGENT_ID_1', op='write', path='/workspace/sample/SECRET_REPO/SECRET_FILE_GAMMA.py'),
    ]
    built = [
        dict(path='/workspace/sample/SECRET_REPO/SECRET_BUILT_FILE.py', agent_id='SECRET_AGENT_ID_1', exists=True, last_t=1990.0),
    ]
    receipts = [
        dict(id='rcpt1', kind='finish', agent_id='SECRET_AGENT_ID_1', t=1985.0, level='ok', text='SECRET_RECEIPT_TEXT'),
    ]
    needs_you = [
        dict(id='need1', kind='ask', agent_id='SECRET_AGENT_ID_1', lane_id='/workspace/sample/SECRET_LANE_NAME',
             t=1990.0, level='warn', text='SECRET_NEED_TEXT'),
    ]
    mission = dict(
        machine=dict(
            budget=dict(total=128, free_ram=64.0, reserved=16, free_vram=18.0, vram_used=6.0, vram_reserved=4),
            mem_available_gb=70,
            disk=dict(home=dict(free_gb=120), data=dict(free_gb=500)),
            error='SECRET_MACHINE_ERROR',
            rows=[dict(state='RUN', name='SECRET_GATE_JOB', kind='ue5', now_gb=12, ram_gb=24, vram_gb=4, seconds=45)],
        ),
        cost=dict(
            plans=[dict(id='claude', label='Claude', week_used=42.0, reset_in_h=30.0, per_hour=1.2, hours_left=40.0)],
            tokens=[dict(id='SECRET_AGENT_ID_1', lane='SECRET_LANE_NAME', family='claude', model='SECRET_MODEL_NAME_1',
                         tokens={'in': 12000, 'out': 3400})],
        ),
        needs=[dict(id='need1', level='warn', text='SECRET_MISSION_NEED', t=1990.0, agent_id='SECRET_AGENT_ID_1')],
        log=[dict(t=1995.0, kind='commit', level='ok', text='SECRET_LOG_ENTRY', agent_id='SECRET_AGENT_ID_1')],
        trunk=dict(ahead_main=3, last=dict(subject='SECRET_TRUNK_TIP')),
        worktrees=[
            dict(
                id='SECRET_CARD_ID',
                column='working',
                task='SECRET_CARD_BRIEF',
                brief='SECRET_BRIEF_FILE.md',
                branch='SECRET_LANE_BRANCH',
                ahead=2,
                disk_gb=1.4,
                agent=dict(family='claude', model='SECRET_MODEL_NAME_1', state='working', action='SECRET_CARD_ACTION'),
                last=dict(subject='SECRET_COMMIT_SUBJECT', t=1990.0),
                handback=dict(file='SECRET_HB.md', t=1992.0, title='SECRET_HANDBACK_LINE', line='SECRET_HANDBACK_LINE', empty=False),
            ),
        ],
        crons=dict(
            rows=[
                dict(
                    id='cron:secret',
                    owner='SECRET_CRON_OWNER',
                    name='SECRET_CRON_NAME',
                    model='SECRET_CRON_MODEL',
                    provider='SECRET_CRON_PROVIDER',
                    schedule='*/5 * * * *',
                    next=2100.0,
                    last=1900.0,
                    status='ok',
                    enabled=True,
                ),
            ],
        ),
    )
    return dict(
        ts=ts,
        clusters=clusters,
        nodes=nodes,
        links=links,
        agents=agents,
        events=events,
        built=built,
        errors=[dict(collector='SECRET_COLLECTOR', error='SECRET_COLLECTOR_ERROR')],
        receipts=receipts,
        needs_you=needs_you,
        usage=dict(claude=dict(week_used=42.0), codex=dict(week_used=12.0), agy=dict(week_used=8.0)),
        mission=mission,
    )


def test_labels_toggle_defaults_persists_versioned_and_topbar_hittest(tmp_path, monkeypatch):
    ui_file = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: ui_file))

    # Default is On everywhere.
    hud = HUD()
    assert hud.labels_enabled is True
    assert Scene().labels_enabled is True

    hud.update(_private_payload(), 100.0)
    scale = hud.font_scale
    w, h = 1920.0 / scale, 1080.0 / scale
    texts, _rects, hits = hud.layout(w, h, 100.0)
    hud.hit_rows = hits

    # Top bar contains Labels: On | Off with the exact same pill height and font size as Galaxy / Activity.
    labels_hit = next(hit for hit in hits if hit[4] == 'labels')
    galaxy_hit = next(hit for hit in hits if hit[4] == 'galaxy_skin')
    assert abs((labels_hit[3] - labels_hit[1]) - (galaxy_hit[3] - galaxy_hit[1])) < 1e-6

    labels_txt = next(t for t in texts if t[0] == 'Labels:')
    on_txt = next(t for t in texts if t[0] == 'On')
    off_txt = next(t for t in texts if t[0] == 'Off')
    galaxy_txt = next(t for t in texts if t[0] == 'Galaxy:')
    assert abs(labels_txt[3] - galaxy_txt[3]) < 1e-6
    assert on_txt[4] == (235, 244, 255, 255)
    assert off_txt[4] == (130, 140, 155, 255)

    cx = (labels_hit[0] + labels_hit[2]) * 0.5 * scale
    cy = (labels_hit[1] + labels_hit[3]) * 0.5 * scale
    assert hud.item_at(cx, cy) == ('labels', 'toggle')
    assert hud.labels_at(cx, cy) == 'toggle'

    # Toggling Off persists labels_enabled + labels_enabled_version and reloads cleanly.
    hud.toggle_labels()
    assert hud.labels_enabled is False
    saved = json.loads(ui_file.read_text())
    assert saved['labels_enabled'] is False
    assert saved['labels_enabled_version'] == LABELS_ENABLED_VERSION

    reloaded = HUD()
    assert reloaded.labels_enabled is False

    # Active highlight flips to Off when disabled.
    reloaded.update(_private_payload(), 101.0)
    texts_off, _rects_off, _hits_off = reloaded.layout(w, h, 101.0)
    on_off_state = next(t for t in texts_off if t[0] == 'On')
    off_off_state = next(t for t in texts_off if t[0] == 'Off')
    assert on_off_state[4] == (130, 140, 155, 255)
    assert off_off_state[4] == (235, 244, 255, 255)

    # Toggling back On persists True.
    reloaded.toggle_labels()
    assert reloaded.labels_enabled is True
    assert HUD().labels_enabled is True

    # Missing/stale version key or invalid value falls back cleanly to default True.
    ui_file.write_text(json.dumps({'labels_enabled': False}))
    assert HUD().labels_enabled is True
    ui_file.write_text(json.dumps({'labels_enabled': False, 'labels_enabled_version': LABELS_ENABLED_VERSION - 1}))
    assert HUD().labels_enabled is True
    ui_file.write_text(json.dumps({'labels_enabled': 'off', 'labels_enabled_version': LABELS_ENABLED_VERSION}))
    assert HUD().labels_enabled is True


def test_labels_off_suppresses_all_private_text_in_hud_layout_and_draw_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()
    hud.panels.update(left=True, board=True, right=True, ring=True)
    hud.changed_expanded = True
    hud.selected_lane = 'SECRET_CARD_ID'
    hud.ring_hover = 'SECRET_AGENT_ID_1'
    hud.tooltip = '/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py'
    hud.update(_private_payload(), 100.0)

    scale = hud.font_scale
    w, h = 2560.0 / scale, 1440.0 / scale

    # Sanity check: with Labels On, private content and hover card ARE emitted.
    texts_on, rects_on, _ = hud.layout(w, h, 100.0, selected='SECRET_AGENT_ID_1')
    joined_on = '\n'.join(t[0] for t in texts_on)
    for token in (
        'SECRET_GATE_JOB',
        'SECRET_MISSION_NEED',
        'SECRET_LOG_ENTRY',
        'SECRET_CARD_ID',
        'SECRET_CRON_NAME',
        'SECRET_AGENT_LABEL_1',
        'SECRET_BUILT_FILE.py',
    ):
        assert token in joined_on

    # With Labels Off, HUD.layout emits ONLY generic top-bar control strings and NO hover card.
    hud.set_labels_enabled(False)
    texts_off, rects_off, hits_off = hud.layout(w, h, 100.0, selected='SECRET_AGENT_ID_1')
    assert len(texts_off) > 0
    for value, *_ in texts_off:
        assert 'SECRET_' not in value, f'Private text leaked in HUD.layout: {value!r}'
        assert _is_generic_top_bar_text(value), f'Unexpected non-topbar text in HUD.layout: {value!r}'

    # Hover card rects are suppressed when Labels is Off.
    card_probe_texts, card_probe_rects = [], []
    hud._append_ring_card(card_probe_texts, card_probe_rects, hud.geometry(2560, 1440), h, hud.epoch(100.0))
    assert card_probe_texts == [] and card_probe_rects == []

    # Unreal pause switch hit-test is disabled when Labels is Off.
    assert hud.pause_at(25 * scale, 1440 - 88 * scale, 1440) is False

    # Now verify the ACTUAL HUD._draw() draw call pipeline using stubbed pyglet primitives!
    drawn_labels = []
    batch_draws = []

    class FakeBatch:
        def __init__(self):
            self.labels = []

        def draw(self):
            batch_draws.append([lbl.text for lbl in self.labels if not lbl.deleted and lbl.text])

    class FakeLabel:
        def __init__(self, text='', x=0, y=0, font_size=10, color=(255, 255, 255, 255), batch=None):
            self.text = text
            self.x = x
            self.y = y
            self.font_size = font_size
            self.color = color
            self.deleted = False
            if batch is not None:
                batch.labels.append(self)

        def delete(self):
            self.deleted = True

    class FakeRect:
        def __init__(self, *args, **kwargs):
            self.opacity = 255

        def delete(self):
            pass

    class FakeFont:
        def get_glyphs(self, word):
            return [SimpleNamespace(advance=5.0) for _ in word]

    monkeypatch.setattr(pyglet.graphics, 'Batch', FakeBatch)
    monkeypatch.setattr(pyglet.text, 'Label', FakeLabel)
    monkeypatch.setattr(pyglet.shapes, 'Rectangle', FakeRect)
    monkeypatch.setattr(pyglet.font, 'load', lambda name, size: FakeFont())

    hud.window = SimpleNamespace(projection=None)
    state = dict(error='SECRET_RUNTIME_ERROR', unreal=True)

    # First draw with Labels On to populate retained labels in the batch.
    hud.labels_enabled = True
    hud.tooltip = '/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py'
    hud._draw_at = -float('inf')
    hud.draw(2560, 1440, state, selected='SECRET_AGENT_ID_1')
    on_batch_texts = batch_draws[-1]
    assert any('SECRET_RUNTIME_ERROR' in t for t in on_batch_texts)
    assert any('SECRET_FILE_BETA.py' in t for t in on_batch_texts)
    assert any('Unreal' in t for t in on_batch_texts)

    # Now flip Labels Off and draw again: every drawn label in the batch MUST be a generic top-bar control!
    hud.labels_enabled = False
    hud.tooltip = '/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py'
    hud.draw(2560, 1440, state, selected='SECRET_AGENT_ID_1')
    off_batch_texts = batch_draws[-1]
    assert len(off_batch_texts) > 0
    for value in off_batch_texts:
        assert 'SECRET_' not in value, f'Private text leaked into HUD._draw batch: {value!r}'
        assert 'Unreal' not in value, f'Unreal text leaked into HUD._draw batch: {value!r}'
        assert _is_generic_top_bar_text(value), f'Non-topbar text rendered by HUD._draw: {value!r}'
    drawn_labels.extend(off_batch_texts)
    assert 'Labels:' in drawn_labels and 'On' in drawn_labels and 'Off' in drawn_labels


def test_labels_off_suppresses_all_map_labels_and_issues_zero_draw_calls(monkeypatch):
    scene = Scene(ring_enabled=True, labels_enabled=True)
    scene.update(_private_payload())
    scene.layout.pos[:] = [
        [0.0, 0.0, 0.0],
        [-2.2, 0.0, 1.3],
        [2.2, 0.0, -1.3],
    ]
    scene.layout.settled = True
    scene.rotation_time = 0.0

    # 1) Fitted view: ring agent labels, selected worker label, and mission NEEDS YOU appear when On.
    cam_fit = Camera2D()
    cam_fit.fit(scene.layout.pos, 1280 / 800, padding=2.25)
    rows_fit_on = MapLabels.rows(scene, cam_fit, 1280, 800, 1.0, selected='SECRET_AGENT_ID_1')
    joined_fit_on = ' '.join(r[0] for r in rows_fit_on)
    assert 'SECRET_TASK_TITLE_1' in joined_fit_on
    assert 'SECRET_LANE_NAME' in joined_fit_on
    assert 'NEEDS YOU' in joined_fit_on

    # 2) Zoomed-in view: cluster/folder labels and file/node labels appear when On.
    cam_zoom = Camera2D()
    cam_zoom.fit(scene.layout.pos, 1280 / 800, padding=2.25)
    cam_zoom.distance = cam_zoom.fit_distance / 3.0
    rows_zoom_on = MapLabels.rows(scene, cam_zoom, 1280, 800, 1.0, selected='SECRET_AGENT_ID_1')
    joined_zoom_on = ' '.join(r[0] for r in rows_zoom_on)
    assert 'SECRET_FILE_BETA.py' in joined_zoom_on
    assert 'SECRET_CLUSTER_PROJ' in joined_zoom_on

    # Stub pyglet Batch + Label to count actual draw calls and inspect every label's text.
    draw_calls = []

    class SpyBatch:
        def draw(self):
            draw_calls.append(True)

    class SpyLabel:
        def __init__(self, text='', batch=None):
            self.text = text
            self.x = self.y = self.font_size = self.rotation = 0.0
            self.color = (255, 255, 255, 255)
            self.anchor_x = 'left'
            self.anchor_y = 'baseline'

    monkeypatch.setattr(pyglet.graphics, 'Batch', SpyBatch)
    monkeypatch.setattr(pyglet.text, 'Label', SpyLabel)

    map_labels = MapLabels()
    map_labels.update(scene, cam_zoom, 1280, 800, 1.0, 10.0, enabled=True, selected='SECRET_AGENT_ID_1')
    map_labels.draw()
    assert len(draw_calls) == 1
    assert any('SECRET_' in lbl.text for lbl in map_labels.labels)

    # Turn Labels Off via scene.labels_enabled = False: rows empty in both views, retained labels cleared, ZERO draw calls.
    scene.labels_enabled = False
    assert MapLabels.rows(scene, cam_fit, 1280, 800, 1.0, selected='SECRET_AGENT_ID_1') == []
    assert MapLabels.rows(scene, cam_zoom, 1280, 800, 1.0, selected='SECRET_AGENT_ID_1') == []
    assert map_labels.update(scene, cam_zoom, 1280, 800, 1.0, 10.1, enabled=True, selected='SECRET_AGENT_ID_1') is True
    assert all(lbl.text == '' for lbl in map_labels.labels)
    draw_calls.clear()
    map_labels.draw()
    assert draw_calls == []

    # Re-enable, then disable via enabled=False directly: also clears labels and issues ZERO draw calls.
    scene.labels_enabled = True
    map_labels.update(scene, cam_fit, 1280, 800, 1.0, 10.2, enabled=True, selected='SECRET_AGENT_ID_1')
    map_labels.draw()
    assert len(draw_calls) == 1
    draw_calls.clear()
    map_labels.update(scene, cam_fit, 1280, 800, 1.0, 10.3, enabled=False, selected='SECRET_AGENT_ID_1')
    assert all(lbl.text == '' for lbl in map_labels.labels)
    map_labels.draw()
    assert draw_calls == []


def test_desktop_click_and_L_shortcut_toggle_labels_and_skip_map_label_draws(tmp_path, monkeypatch):
    ui_file = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: ui_file))
    payload = _private_payload()
    captured = dict(renderer_draws=0, map_label_updates=[], map_label_draws=0)

    class FakeWindow:
        CURSOR_SIZE_LEFT_RIGHT = 'lr'
        CURSOR_SIZE_UP_DOWN = 'ud'

        def __init__(self, width, height, **kwargs):
            self.width, self.height = 1920, 1080
            self.has_exit = False
            self.handlers = {}
            captured['window'] = self

        def event(self, fn):
            self.handlers[fn.__name__] = fn
            return fn

        def get_pixel_ratio(self): return 1.0
        def get_framebuffer_size(self): return (self.width, self.height)
        def get_system_mouse_cursor(self, cursor): return cursor
        def set_mouse_cursor(self, cursor): pass
        def switch_to(self): pass
        def flip(self): pass
        def close(self): self.has_exit = True

    class FakeCtx:
        screen = SimpleNamespace(use=lambda: None)
        viewport = (0, 0, 1920, 1080)
        blend_func = None
        scissor = None
        def clear(self, *args): pass
        def enable_only(self, *args): pass

    class FakeRenderer:
        pixel_ratio = 1.0
        def __init__(self, ctx): pass
        def draw(self, *args, **kwargs):
            captured['renderer_draws'] += 1
        def release(self): pass

    class FakeHUDCache:
        def __init__(self, ctx):
            self.updated = -float('inf')
        def draw(self, size, now, callback):
            pass

    class FakeMapLabels:
        def __init__(self):
            self.updated = -float('inf')
        def update(self, scene, camera, width, height, ratio, now, enabled=True, **kwargs):
            captured['map_label_updates'].append(enabled)
        def draw(self):
            captured['map_label_draws'] += 1

    class FakePoller:
        def __init__(self, url, fixture):
            self.messages = queue.Queue()
            self.stop = threading.Event()
            captured['poller'] = self

    scheduled = {}
    def make_scene():
        s = Scene()
        captured['scene'] = s
        return s
    def make_hud():
        h = HUD()
        captured['hud'] = h
        return h

    def fake_run(interval=None):
        window = captured['window']
        scene = captured['scene']
        hud = captured['hud']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)
        assert hud.labels_enabled is True and scene.labels_enabled is True

        # Draw frame with Labels On -> Renderer.draw and MapLabels.draw both run.
        scheduled['draw'](0.12)
        assert captured['renderer_draws'] >= 1
        assert captured['map_label_updates'][-1] is True
        assert captured['map_label_draws'] >= 1

        # Click the Labels: On | Off pill -> toggles Off, persists, and skips MapLabels.draw while keeping Renderer.draw!
        _, _, hits = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.0)
        hud.hit_rows = hits
        hud.tooltip = '/workspace/sample/SECRET_REPO/SECRET_FILE_BETA.py'
        box = next(h for h in hits if h[4] == 'labels')
        window.handlers['on_mouse_press'](
            (box[0] + box[2]) * 0.5 * hud.font_scale,
            (box[1] + box[3]) * 0.5 * hud.font_scale,
            mouse.LEFT,
            0,
        )
        assert hud.labels_enabled is False and scene.labels_enabled is False
        assert hud.tooltip is None
        assert json.loads(ui_file.read_text())['labels_enabled'] is False

        draws_before = captured['map_label_draws']
        renders_before = captured['renderer_draws']
        scheduled['draw'](0.12)
        assert captured['renderer_draws'] == renders_before + 1
        assert captured['map_label_updates'][-1] is False
        assert captured['map_label_draws'] == draws_before  # zero map label draw calls when Labels is Off

        # Hovering inside the map while Labels is Off never sets a tooltip.
        mx, my, mw, mh = hud.map_rect(window.width, window.height)
        window.handlers['on_mouse_motion'](mx + mw * 0.5, my + mh * 0.5, 0, 0)
        assert hud.tooltip is None

        # Keyboard shortcut L toggles back On, and MapLabels.draw resumes.
        window.handlers['on_key_press'](key.L, 0)
        assert hud.labels_enabled is True and scene.labels_enabled is True
        assert json.loads(ui_file.read_text())['labels_enabled'] is True
        scheduled['draw'](0.12)
        assert captured['map_label_updates'][-1] is True
        assert captured['map_label_draws'] == draws_before + 1

        # Keyboard shortcut L toggles Off again.
        window.handlers['on_key_press'](key.L, 0)
        assert hud.labels_enabled is False and scene.labels_enabled is False

    monkeypatch.setattr(pyglet.gl, 'Config', lambda **kwargs: object())
    monkeypatch.setattr(pyglet.window, 'Window', FakeWindow)
    monkeypatch.setattr(pyglet.clock, 'schedule_interval', lambda cb, iv: scheduled.__setitem__(cb.__name__, cb))
    monkeypatch.setattr(pyglet.clock, 'unschedule', lambda cb: scheduled.pop(cb.__name__, None))
    monkeypatch.setattr(pyglet.app, 'run', fake_run)
    monkeypatch.setattr(brain_native.moderngl, 'create_context', lambda **kwargs: FakeCtx())
    monkeypatch.setattr(brain_native, 'Renderer', FakeRenderer)
    monkeypatch.setattr(brain_native, 'HUDCache', FakeHUDCache)
    monkeypatch.setattr(brain_native, 'MapLabels', FakeMapLabels)
    monkeypatch.setattr(brain_native, 'Poller', FakePoller)
    monkeypatch.setattr(brain_native, 'Scene', make_scene)
    monkeypatch.setattr(brain_native, 'HUD', make_hud)

    brain_native.desktop(SimpleNamespace(url='', fixture=None))


def test_opengl_renderer_keeps_galaxy_ring_bars_shuttles_cords_beads_with_labels_off(gl):
    scene = Scene(
        ring_enabled=True,
        ring_cords_enabled=True,
        lane_cords_enabled=True,
        activity_mode='shuttles',
        galaxy_skin='cord',
        labels_enabled=True,
    )
    scene.update(_private_payload())
    scene.step(0.1)

    camera = Camera2D()
    camera.fit(scene.layout.pos, 400 / 320, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((400, 320))
    fb.use()
    try:
        scene.labels_enabled = True
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 400, 320)
        img_on = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 400, 3).copy()

        scene.labels_enabled = False
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 400, 320)
        img_off = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 400, 3).copy()

        # Galaxy, ring, waveform bars, shuttles, cords, and beads are all rendered identically.
        assert renderer._last_galaxy_cord_verts > 0
        assert renderer._last_ring_mesh_verts > 0
        assert renderer._last_lane_cord_verts > 0
        assert renderer._last_shuttles_drawn is True
        assert renderer._bead_count > 0
        assert np.array_equal(img_on, img_off)
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()
