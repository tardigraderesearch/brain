"""Tests for the clickable Retrieve button in the top HUD toggle row."""
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pyglet
from pyglet.window import key, mouse

import brain_native
from hud import HUD
from render import Camera2D
from test_mission_panels import make, mission_fixture


def test_retrieve_button_hitbox_in_top_toggle_row(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch, hud_font_size=12)
    scale = hud.font_scale
    w, h = 1920 / scale, 1080 / scale
    texts, _rects, hits = hud.layout(w, h, 100.)

    assert any(t[0] == 'Retrieve' for t in texts)
    retrieve_hits = [hit for hit in hits if hit[4] == 'retrieve']
    assert len(retrieve_hits) == 1
    toggle_hits = [hit for hit in hits if hit[4] == 'toggle']
    assert len(toggle_hits) == 6
    activity_hits = [hit for hit in hits if hit[4] == 'activity_mode']
    assert len(activity_hits) == 1

    left, bottom, right, top, kind, ident = retrieve_hits[0]
    assert kind == 'retrieve'
    # Same vertical band as the first toggle button, and same scaled height as the activity switch.
    assert (bottom, top) == (toggle_hits[0][1], toggle_hits[0][3])
    assert abs((top - bottom) - (activity_hits[0][3] - activity_hits[0][1])) < 1e-4
    assert activity_hits[0][3] <= top

    hud.hit_rows = hits
    cx = (left + right) / 2 * scale
    cy = (bottom + top) / 2 * scale
    assert hud.item_at(cx, cy) == ('retrieve', ident)


def test_retrieve_click_triggers_same_fit_as_f_key(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    payload = mission_fixture()
    payload['nodes'] = [
        dict(id='n0', cluster='vault', label='n0', deg=1),
        dict(id='n1', cluster='vault', label='n1', deg=1),
        dict(id='n2', cluster='vault', label='n2', deg=1),
    ]
    payload['clusters'] = [dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])]

    captured = {}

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

        def get_pixel_ratio(self):
            return 1.0

        def get_framebuffer_size(self):
            return (self.width, self.height)

        def get_system_mouse_cursor(self, cursor):
            return cursor

        def set_mouse_cursor(self, cursor):
            pass

        def switch_to(self):
            pass

        def flip(self):
            pass

        def close(self):
            self.has_exit = True

    class FakeCtx:
        screen = SimpleNamespace(use=lambda: None)
        viewport = (0, 0, 1920, 1080)
        blend_func = None
        scissor = None

        def clear(self, *args):
            pass

        def enable_only(self, *args):
            pass

    class FakeRenderer:
        pixel_ratio = 1.0

        def __init__(self, ctx):
            pass

        def draw(self, *args, **kwargs):
            pass

        def release(self):
            pass

    class FakeHUDCache:
        def __init__(self, ctx):
            self.updated = -float('inf')

        def draw(self, *args, **kwargs):
            pass

    class FakeMapLabels:
        def update(self, *args, **kwargs):
            pass

        def draw(self):
            pass

    class FakePoller:
        def __init__(self, url, fixture):
            self.messages = queue.Queue()
            self.stop = threading.Event()
            captured['poller'] = self

    def make_camera():
        cam = Camera2D()
        captured['camera'] = cam
        return cam

    def make_hud():
        hud = HUD()
        captured['hud'] = hud
        return hud

    scheduled = {}

    def fake_schedule(cb, interval):
        scheduled[cb.__name__] = cb

    def fake_unschedule(cb):
        scheduled.pop(cb.__name__, None)

    def fake_run(interval=None):
        window = captured['window']
        camera = captured['camera']
        hud = captured['hud']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)

        fitted_target = camera.target.copy()
        fitted_distance = camera.distance

        # Build HUD hit boxes as _draw() would and locate the Retrieve button.
        _, _, hits = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.)
        hud.hit_rows = hits
        left, bottom, right, top, _, _ = next(h for h in hits if h[4] == 'retrieve')
        cx = (left + right) / 2 * hud.font_scale
        cy = (bottom + top) / 2 * hud.font_scale

        # Pan and zoom the galaxy far out of view, then click Retrieve.
        camera.pan(2500, -1800, window.height)
        camera.zoom(window.width / 2, window.height / 2, -20, window.width, window.height)
        assert not np.allclose(camera.target, fitted_target)
        assert not np.isclose(camera.distance, fitted_distance)

        window.handlers['on_mouse_press'](cx, cy, mouse.LEFT, 0)
        np.testing.assert_allclose(camera.target, fitted_target)
        assert np.isclose(camera.distance, fitted_distance)

        # Pan and zoom away again, then press F; Retrieve and F must produce identical fit.
        camera.pan(-1900, 1400, window.height)
        camera.zoom(window.width / 2, window.height / 2, 15, window.width, window.height)
        window.handlers['on_key_press'](key.F, 0)
        np.testing.assert_allclose(camera.target, fitted_target)
        assert np.isclose(camera.distance, fitted_distance)

    monkeypatch.setattr(pyglet.gl, 'Config', lambda **kwargs: object())
    monkeypatch.setattr(pyglet.window, 'Window', FakeWindow)
    monkeypatch.setattr(pyglet.clock, 'schedule_interval', fake_schedule)
    monkeypatch.setattr(pyglet.clock, 'unschedule', fake_unschedule)
    monkeypatch.setattr(pyglet.app, 'run', fake_run)
    monkeypatch.setattr(brain_native.moderngl, 'create_context', lambda **kwargs: FakeCtx())
    monkeypatch.setattr(brain_native, 'Renderer', FakeRenderer)
    monkeypatch.setattr(brain_native, 'HUDCache', FakeHUDCache)
    monkeypatch.setattr(brain_native, 'MapLabels', FakeMapLabels)
    monkeypatch.setattr(brain_native, 'Poller', FakePoller)
    monkeypatch.setattr(brain_native, 'Camera2D', make_camera)
    monkeypatch.setattr(brain_native, 'HUD', make_hud)

    brain_native.desktop(SimpleNamespace(url='', fixture=None))
