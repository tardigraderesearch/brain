"""Tests for Agent Ring, HUD integration, OpenGL rendering, and resilience."""
import math
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pyglet
from pyglet.window import key, mouse

import brain_native
from agent_ring import (
    AgentRing,
    RingSpin,
    label_radius,
    ring_radius,
    ship_radius,
    upright_arc_rotation_deg,
    wave_height,
)
from hud import HUD, project_points
from map_labels import MapLabels
from model import Scene
from render import Camera2D, Renderer


def _agent(aid, family='claude', status='working', state='working', **extra):
    row = dict(
        id=aid,
        family=family,
        lane='Brain',
        task=f'Task {aid}',
        action=f'Editing {aid}.py',
        command=f'pytest {aid}',
        model='claude-opus-4',
        target=f'/p/{aid}.py',
        status=status,
        state=state,
        task_started=1000.0,
        last_evidence=1712.0,
        activity=dict(start=1600.0, step=4.0, values=[0, 2, 5, 1, 8] + [3] * 25),
    )
    row.update(extra)
    return row


def _payload(agents=None, nodes=None, events=None, errors=None, ts=1720.0):
    if nodes is None:
        nodes = [
            dict(id='/p/a.py', cluster='vault', deg=2),
            dict(id='/p/b.py', cluster='vault', deg=1),
        ]
    if agents is None:
        agents = [_agent('a1', 'claude'), _agent('a2', 'hermes')]
    return dict(
        ts=ts,
        clusters=[dict(id='vault', label='Vault', kind='vault', anchor=[0, 0, 0])],
        nodes=nodes,
        links=[dict(s=nodes[0]['id'], t=nodes[-1]['id'])] if len(nodes) >= 2 else [],
        agents=agents,
        events=events or [],
        built=[],
        errors=errors or [],
    )


def test_equal_arc_sharing_and_animated_resplit():
    ring = AgentRing(seed=7)
    ring.sync([_agent('a'), _agent('b'), _agent('c')])
    segs = ring.layout()
    assert [s.aid for s in segs] == ['a', 'b', 'c']
    spans = [s.span for s in segs]
    np.testing.assert_allclose(spans, [2 * math.pi / 3] * 3, atol=1e-6)
    assert all(s.alpha == 1.0 for s in segs)

    # New child agent enters smoothly from weight 0 right after its parent 'a'.
    ring.sync([_agent('a'), _agent('child', parent='a'), _agent('b'), _agent('c')])
    segs = ring.layout()
    assert [s.aid for s in segs] == ['a', 'child', 'b', 'c']
    child = next(s for s in segs if s.aid == 'child')
    assert child.span == 0.0 and child.alpha == 0.0

    for _ in range(3):
        ring.step(0.05, spin=False)
    mid_child = next(s for s in ring.layout() if s.aid == 'child')
    assert 0.1 < mid_child.weight < 0.99

    for _ in range(80):
        ring.step(0.05, spin=False)
    settled = ring.layout()
    np.testing.assert_allclose([s.span for s in settled], [2 * math.pi / 4] * 4, atol=1e-3)

    # Departing agent shrinks and fades out without popping; returning flips it back.
    ring.sync([_agent('a'), _agent('child', parent='a'), _agent('c')])
    ring.step(0.05, spin=False)
    departing = next(s for s in ring.layout() if s.aid == 'b')
    assert departing.departing and 0.0 < departing.alpha < 1.0

    ring.sync([_agent('a'), _agent('child', parent='a'), _agent('b'), _agent('c')])
    for _ in range(80):
        ring.step(0.05, spin=False)
    assert [s.aid for s in ring.layout()] == ['a', 'child', 'b', 'c']
    np.testing.assert_allclose([s.span for s in ring.layout()], [2 * math.pi / 4] * 4, atol=1e-3)

    # Remove 'b' completely.
    ring.sync([_agent('a'), _agent('child', parent='a'), _agent('c')])
    for _ in range(80):
        ring.step(0.05, spin=False)
    assert [s.aid for s in ring.layout()] == ['a', 'child', 'c']


def test_erratic_spin_cw_ccw_turns_and_pauses():
    spin = RingSpin(seed=42, temp=10)
    directions = set()
    turns = []
    phases = set()
    angles = [spin.angle]
    for _ in range(1200):
        spin.step(0.05, enabled=True)
        directions.add(spin.direction)
        phases.add(spin.phase)
        turns.append(spin.last_delta_deg)
        angles.append(spin.angle)
    assert directions == {-1, 1}
    assert phases == {'turn', 'pause'}
    assert all(5.0 <= deg <= 360.0 for deg in turns)
    assert len(set(turns)) > 5
    assert max(turns) > 180.0

    frozen = spin.angle
    assert spin.step(0.2, enabled=False) == frozen
    assert len(angles) > 100


def test_outward_radial_waveform_working_waiting_and_needs_you():
    ring = AgentRing(seed=1)
    thinking = _agent('th', family='hermes', status='working', state='thinking', action='Thinking', thinking_tokens=1200)
    working = _agent('w', family='claude', status='working', state='working', action='Editing w.py')
    waiting = _agent('idle', family='hermes', status='idle', state='waiting')
    urgent = _agent('urg', family='agy', status='idle', state='waiting', needs_you=True)
    ring.sync([thinking, working, waiting, urgent])

    g_r = 3.0
    r_ring = ring_radius(g_r)
    mesh_all = ring.build_mesh(g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02, hovered='w')
    assert mesh_all.ndim == 2 and mesh_all.shape[1] == 6 and mesh_all.dtype == np.float32
    assert len(mesh_all) % 3 == 0 and len(mesh_all) > 0

    # Thinking agent produces outward segmented bars strictly beyond the ring base.
    ring_t = AgentRing(seed=1, temp=0); ring_t.sync([thinking])
    bars_t = ring_t.waveform_bars(ring_t.layout()[0], g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02)
    assert bars_t['phase'] == 'thinking' and bars_t['direction'] == 1
    assert len(bars_t['a0']) >= 16
    assert np.all(bars_t['r_out'] > bars_t['r_in'])
    assert float(bars_t['r_out'].max()) > r_ring + wave_height(g_r) * 0.35

    # Working agent produces inward segmented bars strictly inside the ring base toward the galaxy.
    ring_w = AgentRing(seed=1, temp=0); ring_w.sync([working])
    bars_w = ring_w.waveform_bars(ring_w.layout()[0], g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02)
    assert bars_w['phase'] == 'working' and bars_w['direction'] == -1
    assert len(bars_w['a0']) >= 16
    assert np.all(bars_w['r_in'] < bars_w['r_out'])
    assert np.all(bars_w['r_out'] == bars_w['r_base'])
    assert float(bars_w['r_in'].min()) < r_ring - 0.12

    # Idle/waiting agent (without needs_you) produces NO bars at all; only the dim wiggly ring cord.
    ring_idle = AgentRing(seed=1, temp=0); ring_idle.sync([waiting])
    seg_idle = ring_idle.layout()[0]
    bars_idle = ring_idle.waveform_bars(seg_idle, g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02)
    assert bars_idle['phase'] == 'idle' and bars_idle['direction'] == 0 and len(bars_idle['a0']) == 0
    mesh_idle = ring_idle.build_mesh(g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02, show_cords=False)
    radii_idle = np.hypot(mesh_idle[:, 0], mesh_idle[:, 1])
    cord_idle_r = np.hypot(*ring_idle.ring_cord_points(seg_idle, g_r, now_time=0.5).T)
    assert radii_idle.max() < float(cord_idle_r.max()) + 0.08
    assert radii_idle.min() > float(cord_idle_r.min()) - 0.08
    assert mesh_idle[:, 5].max() <= 0.40

    # needs_you waiting agent has NO bars, yet still has a bright pulsing rim.
    ring_urg = AgentRing(seed=1); ring_urg.sync([urgent])
    bars_urg = ring_urg.waveform_bars(ring_urg.layout()[0], g_r, epoch=1716.0, now_time=0.5, world_per_px=0.02)
    assert len(bars_urg['a0']) == 0
    mesh_urg_a = ring_urg.build_mesh(g_r, epoch=1716.0, now_time=0.0, world_per_px=0.02)
    mesh_urg_b = ring_urg.build_mesh(g_r, epoch=1716.0, now_time=math.pi / 10.0, world_per_px=0.02)
    assert mesh_urg_b[:, 5].max() > mesh_urg_a[:, 5].max()


def test_parked_ships_inside_ring_and_shuttle_endpoints_follow_spin():
    scene = Scene(ring_enabled=True)
    data = _payload(
        agents=[_agent('a1', 'claude'), _agent('a2', 'hermes')],
        events=[dict(id='ev1', t=1719.0, agent_id='a1', op='write', path='/p/a.py')],
    )
    scene.update(data)
    scene.layout.pos[:] = [[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    scene.layout.settled = True
    g_r = scene.galaxy_radius()
    pos0 = {k: v.copy() for k, v in scene.flat_agent_positions().items()}
    seg0 = {s.aid: s.mid_angle for s in scene.agent_ring.layout()}
    assert set(pos0) == {'a1', 'a2'}
    for xyz in pos0.values():
        assert math.isclose(np.linalg.norm(xyz[[0, 2]]), ship_radius(g_r), rel_tol=1e-5)
        assert ship_radius(g_r) < ring_radius(g_r)

    for _ in range(10):
        scene.step(0.1, spin=True)
    pos1 = scene.flat_agent_positions()
    seg1 = {s.aid: s.mid_angle for s in scene.agent_ring.layout()}
    # Bubbles stay STILL inside the ring while the outer ring segments spin.
    for aid in ('a1', 'a2'):
        np.testing.assert_allclose(pos0[aid], pos1[aid], atol=1e-6)
        assert not math.isclose(seg0[aid], seg1[aid], abs_tol=1e-3)
    xyz_motion, alphas, shrink, _dir, _prog = scene.ring_motion(10.0)
    assert len(xyz_motion) == 2
    assert np.allclose(alphas, 1.0)
    assert np.allclose(shrink, 1.0)


def test_ring_radius_scales_through_zoom_pan_and_retrieve():
    scene = Scene(ring_enabled=True)
    scene.update(_payload(agents=[_agent('a1'), _agent('a2')]))
    scene.layout.pos[:] = [[-4.5, 0.0, 0.0], [4.5, 0.0, 0.0]]
    g_r = scene.galaxy_radius()
    assert g_r == 4.5
    camera = Camera2D()
    camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)

    segs = scene.agent_ring.layout()
    r_ring = ring_radius(g_r)
    pt = np.array([[r_ring * math.cos(segs[0].mid_angle), 0.0, r_ring * math.sin(segs[0].mid_angle)]])
    screen0, visible0 = project_points(pt, camera.matrix(1280 / 800), 1280, 800)
    assert visible0[0]
    assert scene.agent_ring.hit_test(screen0[0, 0], screen0[0, 1], 1280, 800, camera, g_r) == segs[0].aid

    camera.zoom(screen0[0, 0], screen0[0, 1], 2.0, 1280, 800)
    camera.pan(80.0, -40.0, 800)
    screen1, visible1 = project_points(pt, camera.matrix(1280 / 800), 1280, 800)
    assert visible1[0]
    assert scene.agent_ring.hit_test(screen1[0, 0], screen1[0, 1], 1280, 800, camera, g_r) == segs[0].aid

    camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)
    screen2, visible2 = project_points(pt, camera.matrix(1280 / 800), 1280, 800)
    assert visible2[0]
    np.testing.assert_allclose(screen2, screen0, atol=1e-4)


def test_upright_arc_labels_and_map_labels_rotation():
    for deg_in in range(0, 360, 15):
        rot = upright_arc_rotation_deg(math.radians(deg_in))
        assert -90.0 <= rot <= 90.0

    scene = Scene(ring_enabled=True)
    scene.update(_payload(agents=[
        _agent('a1', family='claude', lane='Brain', task='Very long task title that should ellipsize cleanly', needs_you=True),
        _agent('a2', family='gpt', lane='Tests', task='Verify'),
    ]))
    camera = Camera2D()
    camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)
    specs = scene.agent_ring.label_specs(scene.galaxy_radius(), camera, 1280, 800)
    assert len(specs) == 2
    for row in specs:
        assert len(row) == 8
        text, _sx, _sy, _size, _rgba, ax, ay, rot = row
        assert ax == 'center' and ay == 'center' and -90.0 <= rot <= 90.0
        assert text

    assert any(row[0].startswith('! Claude · Brain') for row in specs)
    assert any(row[0].startswith('Codex · Tests') for row in specs)

    # Tiny arc (< 22px) is culled.
    camera.distance = 200.0
    assert scene.agent_ring.label_specs(scene.galaxy_radius(), camera, 1280, 800) == []

    # MapLabels.rows includes ring labels when ring_enabled=True.
    camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)
    rows = MapLabels.rows(scene, camera, 1280, 800, 1.0)
    assert any(len(r) == 8 for r in rows)


def test_hover_hit_testing_follows_live_rotation():
    scene = Scene(ring_enabled=True)
    scene.update(_payload(agents=[_agent('a1'), _agent('a2'), _agent('a3'), _agent('a4')]))
    g_r = scene.galaxy_radius()
    r_ring = ring_radius(g_r)
    camera = Camera2D()
    camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)

    segs0 = scene.agent_ring.layout()
    target_pt = np.array([[r_ring * math.cos(segs0[0].mid_angle), 0.0, r_ring * math.sin(segs0[0].mid_angle)]])
    screen, _ = project_points(target_pt, camera.matrix(1280 / 800), 1280, 800)
    lx, ly = float(screen[0, 0]), float(screen[0, 1])
    assert scene.agent_ring.hit_test(lx, ly, 1280, 800, camera, g_r) == 'a1'

    # Rotate ring by 90 degrees: the stationary cursor now hits a different segment.
    scene.agent_ring.spin.angle += math.pi / 2
    hit_after = scene.agent_ring.hit_test(lx, ly, 1280, 800, camera, g_r)
    assert hit_after is not None and hit_after != 'a1'

    # Center of galaxy misses the ring.
    assert scene.agent_ring.hit_test(640.0, 400.0, 1280, 800, camera, g_r) is None

    # Single-agent 360-degree ring hits anywhere around the circumference.
    single = AgentRing(seed=1)
    single.sync([_agent('only')])
    for theta in (0.0, 1.2, 2.7, 4.5, 5.9):
        pt = np.array([[r_ring * math.cos(theta), 0.0, r_ring * math.sin(theta)]])
        sxy, _ = project_points(pt, camera.matrix(1280 / 800), 1280, 800)
        assert single.hit_test(float(sxy[0, 0]), float(sxy[0, 1]), 1280, 800, camera, g_r) == 'only'


def test_hover_details_card_fields_and_layout_clamping(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()
    assert hud.panels == dict(left=True, board=True, right=False, ring=True, ring_cords=True, lane_cords=True)
    agent = _agent(
        'claude:hover',
        family='claude',
        lane='Brain',
        task='Full detailed task description for hover card',
        action='Inspecting ring geometry',
        command='pytest -q native/tests',
        target='/workspace/brain/native/agent_ring.py',
        model='claude-opus-4-5',
        tokens={'in': 2500, 'out': 12000},
        state='waiting',
        state_reason='awaiting review',
        needs_you=True,
    )
    hud.update(_payload(agents=[agent]), 100.0)
    lines = '\n'.join(hud.ring_card_lines(agent, hud.epoch(100.0)))
    for expected in (
        'Full detailed task description for hover card',
        'Inspecting ring geometry',
        'pytest -q native/tests',
        'agent_ring.py',
        'claude-opus-4-5',
        '2k in · 12k out',
        'waiting',
        'awaiting review',
        'NEEDS YOU',
        'Elapsed:',
    ):
        assert expected in lines

    # Floating card renders in map area even with right Tiles panel closed.
    hud.ring_hover = 'claude:hover'
    hud.mouse = (900.0, 500.0)
    w, h = 1920 / hud.font_scale, 1080 / hud.font_scale
    texts, rects, _hits = hud.layout(w, h, 100.0)
    joined = '\n'.join(t[0] for t in texts)
    assert 'Full detailed task description' in joined
    assert any(r[4] == (12, 20, 34, 240) for r in rects)
    geo = hud.geometry(1920, 1080)
    mx, my, mw, mh = (v / hud.font_scale for v in geo['map'])
    card = next(r for r in rects if r[4] == (12, 20, 34, 240))
    assert mx <= card[0] and card[0] + card[2] <= mx + mw
    assert my <= card[1] and card[1] + card[3] <= my + mh


def test_ring_tiles_toggles_and_click_to_select_segment(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    payload = _payload(agents=[_agent('a1', 'claude'), _agent('a2', 'hermes')])
    captured = {}
    opened = []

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
            captured['selected_drawn'] = getattr(args[0], 'selection', None)

        def release(self):
            pass

    class FakeHUDCache:
        def __init__(self, ctx):
            self.updated = -float('inf')
            captured['hud_cache'] = self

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

    scheduled = {}

    def fake_schedule(cb, interval):
        scheduled[cb.__name__] = cb

    def fake_unschedule(cb):
        scheduled.pop(cb.__name__, None)

    def make_camera():
        cam = Camera2D()
        captured['camera'] = cam
        return cam

    def make_hud():
        hud = HUD()
        captured['hud'] = hud
        return hud

    def fake_run(interval=None):
        window = captured['window']
        camera = captured['camera']
        hud = captured['hud']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)

        _, _, hits = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.)
        hud.hit_rows = hits
        toggles = {h[5]: h for h in hits if h[4] == 'toggle'}
        assert set(toggles) == {'ring', 'ring_cords', 'lane_cords', 'left', 'board', 'right'}
        assert hud.panels['ring'] is True and hud.panels['right'] is False

        # Find screen coords of segment a1 inside the map viewport and click it.
        mx, my, mw, mh = hud.map_rect(window.width, window.height)
        g_r = max(0.5, float(np.linalg.norm([[2.0, 0.0]], axis=1).max()))
        # Use scene radius directly via camera projection from first segment.
        theta = math.pi / 2
        r_ring = ring_radius(0.5)
        # Project using map viewport dimensions for local coords, then add origin.
        pt = np.array([[r_ring * math.cos(theta), 0.0, r_ring * math.sin(theta)]])
        # Wait: let's step draw once and inspect exact segment angle via a1's expected start_angle (pi/2).
        a1_mid = math.pi / 2 + math.pi / 2  # 2 agents: first is [pi/2, 3*pi/2], mid is pi!
        pt = np.array([[r_ring * math.cos(a1_mid), 0.0, r_ring * math.sin(a1_mid)]])
        sxy, _ = project_points(pt, camera.matrix(mw / mh), mw, mh)
        wx, wy = mx + float(sxy[0, 0]), my + float(sxy[0, 1])

        window.handlers['on_mouse_motion'](wx, wy, 0, 0)
        assert hud.ring_hover == 'a1'
        window.handlers['on_mouse_press'](wx, wy, mouse.LEFT, 0)
        assert len(opened) == 1 and opened[0]['id'] == 'a1'

        # Stationary cursor re-hit-testing during draw(dt) as ring spins.
        scheduled['draw'](0.2)
        assert hud.mouse == (wx, wy)

        # Toggle ring off via R key, then back on via Ring toggle button.
        window.handlers['on_key_press'](key.R, 0)
        assert hud.panels['ring'] is False
        assert hud.ring_hover is None
        ring_btn = toggles['ring']
        window.handlers['on_mouse_press'](
            (ring_btn[0] + ring_btn[2]) / 2 * hud.font_scale,
            (ring_btn[1] + ring_btn[3]) / 2 * hud.font_scale,
            mouse.LEFT,
            0,
        )
        assert hud.panels['ring'] is True

        # Toggle Tiles panel on.
        right_btn = toggles['right']
        window.handlers['on_mouse_press'](
            (right_btn[0] + right_btn[2]) / 2 * hud.font_scale,
            (right_btn[1] + right_btn[3]) / 2 * hud.font_scale,
            mouse.LEFT,
            0,
        )
        assert hud.panels['right'] is True

        # Offline None payload updates error and invalidates HUD cache without crashing.
        captured['hud_cache'].updated = 10.0
        poller.messages.put((None, 'server offline: connection refused'))
        scheduled['poll_tick'](0.1)
        assert captured['hud_cache'].updated == -float('inf')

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
    monkeypatch.setattr(brain_native, 'open_agent_async', lambda a: opened.append(a))

    brain_native.desktop(SimpleNamespace(url='', fixture=None))


def test_opengl_renderer_draws_agent_ring_with_no_gl_error(gl):
    scene = Scene(ring_enabled=True)
    scene.update(_payload(
        agents=[
            _agent('a1', 'claude', status='working', state='working'),
            _agent('a2', 'hermes', status='idle', state='waiting', needs_you=True),
        ],
        events=[dict(id='e1', t=1719.0, agent_id='a1', op='write', path='/p/a.py')],
    ))
    scene.layout.pos[:] = [[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
    scene.ring_hover = 'a1'
    scene.selection = 'a1'
    camera = Camera2D()
    camera.fit(scene.layout.pos, 600 / 400, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((600, 400))
    fb.use()
    for _ in range(5):
        scene.step(0.1, spin=True)
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 600, 400)
    pixels = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(400, 600, 3)
    assert np.count_nonzero(pixels.max(axis=2) > 60) > 200
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    fb.release()


def test_viewer_resilience_on_initializing_and_none_poll():
    scene = Scene(ring_enabled=True)
    initial = _payload(agents=[_agent('a1'), _agent('a2')])
    scene.update(initial)
    hud = HUD()
    hud.update(initial, 100.0)

    # Initializing snapshot with empty nodes/agents preserves existing galaxy & live agents.
    init_payload = dict(
        ts=1725.0,
        clusters=[],
        nodes=[],
        links=[],
        agents=[],
        events=[],
        built=[],
        errors=[dict(collector='server', error='initializing')],
    )
    scene.update(init_payload)
    hud.update(init_payload, 102.0)
    assert len(scene.data['nodes']) == 2
    assert {a['id'] for a in scene.data['agents']} == {'a1', 'a2'}
    assert {aid for aid, (_, _, gone) in hud.agents.items() if gone is None} == {'a1', 'a2'}

    # Fresh payload replaces preserved state once ready.
    fresh = _payload(agents=[_agent('a3', 'agy')])
    scene.update(fresh)
    hud.update(fresh, 105.0)
    assert [a['id'] for a in scene.data['agents']] == ['a3']
    assert 'a3' in hud.agents


def test_hover_tames_spin_eases_to_stop_and_resumes_random_turn():
    spin = RingSpin(seed=19, temp=10)
    # Advance until mid-turn with clear angular velocity.
    for _ in range(40):
        spin.step(0.05, enabled=True, tamed=False)
        if abs(spin.velocity) > 0.25:
            break
    assert abs(spin.velocity) > 0.25

    # Entering tamed mode eases spin smoothly to a stop (monotonically shrinking steps).
    deltas = []
    prev = spin.angle
    for _ in range(4):
        spin.step(0.05, enabled=True, tamed=True)
        deltas.append(abs(spin.angle - prev))
        prev = spin.angle
    assert deltas[0] > deltas[1] > deltas[2] > deltas[3] > 0.0
    assert spin.tamed is True and spin.phase == 'tamed'

    # Keep stepping while hovered: reaches complete stop and stays still indefinitely.
    for _ in range(25):
        spin.step(0.05, enabled=True, tamed=True)
    assert spin.velocity == 0.0
    stopped_angle = spin.angle
    for _ in range(40):
        assert spin.step(0.05, enabled=True, tamed=True) == stopped_angle

    # Releasing tame resumes erratic spinning with a new random direction & 5-360° turn.
    resumed_dirs = set()
    resumed_turns = []
    for _ in range(20):
        spin.step(0.05, enabled=True, tamed=False)
        assert spin.tamed is False
        assert spin.phase == 'turn'
        assert 5.0 <= spin.last_delta_deg <= 360.0
        resumed_dirs.add(spin.direction)
        resumed_turns.append(spin.last_delta_deg)
        # Step enough to confirm angle actually moves again, then re-tame.
        before_move = spin.angle
        for _ in range(10):
            spin.step(0.05, enabled=True, tamed=False)
        assert spin.angle != before_move
        for _ in range(30):
            spin.step(0.05, enabled=True, tamed=True)
    assert resumed_dirs == {-1, 1}
    assert len(set(resumed_turns)) > 5


def test_hovered_segment_grows_wider_arc_taller_waveform_and_eases_out():
    ring = AgentRing(seed=11)
    agents = [
        _agent('a1', 'claude', state='thinking', action='Thinking', thinking_tokens=1500),
        _agent('a2', 'hermes', state='thinking', action='Thinking', thinking_tokens=1500),
        _agent('a3', 'agy', state='thinking', action='Thinking', thinking_tokens=1500),
        _agent('a4', 'gpt', state='thinking', action='Thinking', thinking_tokens=1500),
    ]
    ring.sync(agents)
    g_r = 3.0
    epoch = 1716.0
    base_span = 2.0 * math.pi / 4.0

    # Baseline: equal arcs, baseline waveform height.
    np.testing.assert_allclose([s.span for s in ring.layout()], [base_span] * 4, atol=1e-6)
    base_mesh = ring.build_mesh(g_r, epoch=epoch, now_time=0.5, world_per_px=0.02)
    base_max_r = float(np.hypot(base_mesh[:, 0], base_mesh[:, 1]).max())

    # Spin untamed until moving, then hover 'a2'.
    for _ in range(20):
        ring.step(0.05, spin=True, hovered=None)

    # Smooth ease-in: intermediate hover value between 0 and 1.
    ring.step(0.05, spin=True, hovered='a2')
    ring.step(0.05, spin=True, hovered='a2')
    mid_segs = {s.aid: s for s in ring.layout()}
    assert 0.0 < mid_segs['a2'].hover < 1.0
    assert mid_segs['a2'].span > base_span

    # Settle hover: spin fully stops, 'a2' gets wider arc, others make room, waveform grows taller.
    for _ in range(30):
        ring.step(0.05, spin=True, hovered='a2')
    stopped_angle = ring.spin.angle
    for _ in range(20):
        ring.step(0.05, spin=True, hovered='a2')
    assert ring.spin.angle == stopped_angle

    hovered_segs = {s.aid: s for s in ring.layout()}
    assert math.isclose(hovered_segs['a2'].hover, 1.0, abs_tol=1e-6)
    assert hovered_segs['a2'].span > base_span * 1.25
    for other in ('a1', 'a3', 'a4'):
        assert hovered_segs[other].span < base_span
        assert math.isclose(hovered_segs[other].span, hovered_segs['a1'].span, rel_tol=1e-6)
    assert math.isclose(sum(s.span for s in hovered_segs.values()), 2.0 * math.pi, rel_tol=1e-6)

    # Waveform of hovered segment reaches noticeably further outward than baseline.
    hovered_mesh = ring.build_mesh(g_r, epoch=epoch, now_time=0.5, world_per_px=0.02, hovered='a2')
    hovered_max_r = float(np.hypot(hovered_mesh[:, 0], hovered_mesh[:, 1]).max())
    assert hovered_max_r > base_max_r + wave_height(g_r) * 0.20

    # Hit test covers taller waveform tip and visual gap boundary without dropping hover.
    camera = Camera2D()
    camera.distance = 6.0
    r_tip = ring_radius(g_r) + wave_height(g_r) * 1.35
    tip_pt = np.array([[r_tip * math.cos(hovered_segs['a2'].mid_angle), 0.0, r_tip * math.sin(hovered_segs['a2'].mid_angle)]])
    sxy, _ = project_points(tip_pt, camera.matrix(1280 / 800), 1280, 800)
    assert ring.hit_test(float(sxy[0, 0]), float(sxy[0, 1]), 1280, 800, camera, g_r) == 'a2'

    # Direct handoff to 'a3' keeps ring still while smoothly shifting extra arc to 'a3'.
    for _ in range(20):
        ring.step(0.05, spin=True, hovered='a3')
    assert ring.spin.angle == stopped_angle
    handoff_segs = {s.aid: s for s in ring.layout()}
    assert handoff_segs['a3'].span > base_span * 1.25
    assert handoff_segs['a2'].span < base_span

    # Leaving ring smoothly eases 'a3' back out and resumes erratic spin.
    ring.step(0.05, spin=True, hovered=None)
    ring.step(0.05, spin=True, hovered=None)
    easing_out = {s.aid: s for s in ring.layout()}
    assert 0.0 < easing_out['a3'].hover < 1.0

    for _ in range(30):
        ring.step(0.05, spin=True, hovered=None)
    restored = ring.layout()
    np.testing.assert_allclose([s.span for s in restored], [base_span] * 4, atol=1e-6)
    assert all(s.hover == 0.0 for s in restored)
    restored_mesh = ring.build_mesh(g_r, epoch=epoch, now_time=0.5, world_per_px=0.02)
    assert float(np.hypot(restored_mesh[:, 0], restored_mesh[:, 1]).max()) < hovered_max_r - 0.05
    assert ring.spin.angle != stopped_angle


def test_desktop_hover_tames_ring_expands_segment_and_shows_card(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    payload = _payload(agents=[_agent('a1', 'claude'), _agent('a2', 'hermes'), _agent('a3', 'agy')])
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

    scheduled = {}

    def make_scene():
        s = Scene()
        captured['scene'] = s
        return s

    def make_camera():
        c = Camera2D()
        captured['camera'] = c
        return c

    def make_hud():
        h = HUD()
        captured['hud'] = h
        return h

    def fake_run(interval=None):
        window = captured['window']
        scene = captured['scene']
        camera = captured['camera']
        hud = captured['hud']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)

        # Let ring spin untamed for several frames.
        for _ in range(10):
            scheduled['draw'](0.1)
        assert scene.agent_ring.spin.angle != 0.0

        # Move cursor onto segment 'a1'.
        mx, my, mw, mh = hud.map_rect(window.width, window.height)
        seg_a1 = next(s for s in scene.agent_ring.layout() if s.aid == 'a1')
        r_ring = ring_radius(scene.galaxy_radius())
        pt = np.array([[r_ring * math.cos(seg_a1.mid_angle), 0.0, r_ring * math.sin(seg_a1.mid_angle)]])
        sxy, _ = project_points(pt, camera.matrix(mw / mh), mw, mh)
        wx, wy = mx + float(sxy[0, 0]), my + float(sxy[0, 1])

        window.handlers['on_mouse_motion'](wx, wy, 0, 0)
        assert hud.ring_hover == 'a1' and scene.ring_hover == 'a1'

        # Details card appears for hovered segment.
        texts, rects, _ = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.0)
        assert any('Task a1' in t[0] for t in texts)
        assert any(r[4] == (12, 20, 34, 240) for r in rects)

        # Stepping draw tames spin to a stop and expands the hovered segment's arc.
        for _ in range(12):
            scheduled['draw'](0.1)
        stopped_angle = scene.agent_ring.spin.angle
        for _ in range(8):
            scheduled['draw'](0.1)
        assert scene.agent_ring.spin.angle == stopped_angle
        hovered_id = hud.ring_hover
        assert hovered_id is not None
        segs = {s.aid: s for s in scene.agent_ring.layout()}
        others = [s.span for aid, s in segs.items() if aid != hovered_id]
        assert segs[hovered_id].span > max(others)

        # Leaving the window clears hover, hides details card, and resumes spinning.
        window.handlers['on_mouse_leave'](wx, wy)
        assert hud.ring_hover is None and scene.ring_hover is None
        texts_off, rects_off, _ = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 101.0)
        assert not any(r[4] == (12, 20, 34, 240) for r in rects_off)
        assert not any('Task a1' in t[0] for t in texts_off)

        for _ in range(10):
            scheduled['draw'](0.1)
        assert hud.ring_hover is None
        assert scene.agent_ring.spin.angle != stopped_angle
        restored = scene.agent_ring.layout()
        np.testing.assert_allclose([s.span for s in restored], [2.0 * math.pi / 3.0] * 3, atol=1e-4)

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
    monkeypatch.setattr(brain_native, 'Camera2D', make_camera)
    monkeypatch.setattr(brain_native, 'HUD', make_hud)

    brain_native.desktop(SimpleNamespace(url='', fixture=None))


def test_waveform_bars_travel_as_animated_wave_and_ease_gain():
    import agent_ring
    assert hasattr(agent_ring, 'WAVE_BARS')
    assert hasattr(AgentRing, 'waveform_bars')

    # Thinking agent: segmented flat bars travel along the segment as an animated wave.
    agent_th = _agent('th1', family='hermes', status='working', state='thinking', action='Thinking', thinking_tokens=800)
    ring = AgentRing(seed=3, temp=10)
    ring.sync([agent_th])
    g_r = 3.0
    seg = ring.layout()[0]

    bars_t0 = ring.waveform_bars(seg, g_r, epoch=1716.0, now_time=0.0, world_per_px=0.02)
    bars_t1 = ring.waveform_bars(seg, g_r, epoch=1716.0, now_time=0.45, world_per_px=0.02)
    assert bars_t0['direction'] == 1
    assert len(bars_t0['a0']) >= 16
    # Crisp gaps between flat segmented bars.
    assert np.all(bars_t0['a1'][:-1] < bars_t0['a0'][1:])
    # Wave heights travel along the segment over time.
    assert not np.allclose(bars_t0['heights'], bars_t1['heights'])

    # Raising thinking volume smoothly eases gain & bar heights rather than snapping.
    agent_th_more = _agent('th1', family='hermes', status='working', state='thinking', action='Thinking', thinking_tokens=16000)
    ring.sync([agent_th_more])
    h_before = float(ring.waveform_bars(ring.layout()[0], g_r, epoch=1716.0, now_time=0.5)['heights'].mean())
    ring.step(0.15, spin=False)
    h_mid = float(ring.waveform_bars(ring.layout()[0], g_r, epoch=1716.0, now_time=0.5)['heights'].mean())
    for _ in range(40):
        ring.step(0.05, spin=False)
    h_settled = float(ring.waveform_bars(ring.layout()[0], g_r, epoch=1716.0, now_time=0.5)['heights'].mean())
    assert h_before < h_mid < h_settled


def test_waveform_thinking_outward_working_inward_idle_empty():
    g_r = 3.0
    r_ring = ring_radius(g_r)
    times = np.linspace(0.0, 2.4, 25)

    # Thinking agent: outward segmented bars that animate over now_time.
    thinking = _agent('th', family='hermes', status='working', state='working', action='Thinking...', activity=None)
    ring_t = AgentRing(seed=2, temp=10)
    ring_t.sync([thinking])
    seg_t = ring_t.layout()[0]
    t_series = [ring_t.waveform_bars(seg_t, g_r, epoch=1716.0, now_time=t) for t in times]
    assert all(b['direction'] == 1 and len(b['a0']) >= 16 for b in t_series)
    assert all(np.all(b['r_in'] == b['r_base']) and np.all(b['r_out'] > b['r_in']) for b in t_series)
    assert not np.allclose(t_series[0]['heights'], t_series[6]['heights'])

    # Working agent: inward segmented bars that animate over now_time.
    working = _agent('wk', family='claude', status='working', state='working', action='Editing render.py')
    ring_w = AgentRing(seed=2, temp=10)
    ring_w.sync([working])
    seg_w = ring_w.layout()[0]
    w_series = [ring_w.waveform_bars(seg_w, g_r, epoch=1716.0, now_time=t) for t in times]
    assert all(b['direction'] == -1 and len(b['a0']) >= 16 for b in w_series)
    assert all(np.all(b['r_out'] == b['r_base']) and np.all(b['r_in'] < b['r_out']) for b in w_series)
    assert not np.allclose(w_series[0]['heights'], w_series[6]['heights'])

    # Waiting/idle agent: NO bars at all.
    waiting = _agent('idle', family='gpt', status='idle', state='waiting')
    ring_i = AgentRing(seed=2, temp=10)
    ring_i.sync([waiting])
    seg_i = ring_i.layout()[0]
    for t in times:
        b = ring_i.waveform_bars(seg_i, g_r, epoch=1716.0, now_time=t)
        assert b['phase'] == 'idle' and b['direction'] == 0 and len(b['a0']) == 0


def test_segmented_bars_ride_wiggly_ring_and_boost_on_read_write(gl):
    g_r = 3.0
    r_ring = ring_radius(g_r)
    world_per_px = 0.02
    seg_t = max(0.035, min(0.09, world_per_px * 2.5))

    # Multi-agent wiggly ring (temp=0): thinking rides outside edge, working rides inside edge, idle has no bars.
    scene = Scene(ring_enabled=True, ring_temp=0)
    thinking_a = _agent('a1', family='hermes', status='working', state='thinking', action='Thinking', activity=None)
    working_b = _agent('a2', family='agy', status='working', state='working', action='Editing render.py', activity=None)
    idle_c = _agent('a3', family='gpt', status='idle', state='waiting', activity=None)
    scene.update(_payload(agents=[thinking_a, working_b, idle_c], events=[], ts=1720.0))
    scene.layout.pos[:] = [[-g_r, 0.0, 0.0], [g_r, 0.0, 0.0]]
    scene.layout.settled = True

    ring = scene.agent_ring
    segs = {s.aid: s for s in ring.layout()}

    # 1) Thinking bars ride the exact outer wiggly ring offset and visibly move with the ring.
    th_t0 = ring.waveform_bars(segs['a1'], g_r, epoch=1720.0, now_time=0.0, world_per_px=world_per_px)
    th_t1 = ring.waveform_bars(segs['a1'], g_r, epoch=1720.0, now_time=1.1, world_per_px=world_per_px)
    assert th_t0['direction'] == 1 and len(th_t0['a0']) >= 16
    assert np.all(th_t0['a1'][:-1] < th_t0['a0'][1:])
    mid_th = 0.5 * (th_t0['a0'] + th_t0['a1'])
    expected_th_t0 = r_ring + seg_t * 0.5 + ring.ring_cord_radial_offset(mid_th, segs['a1'], g_r, now_time=0.0)
    expected_th_t1 = r_ring + seg_t * 0.5 + ring.ring_cord_radial_offset(mid_th, segs['a1'], g_r, now_time=1.1)
    np.testing.assert_allclose(th_t0['r_in'], expected_th_t0, atol=1e-5)
    np.testing.assert_allclose(th_t1['r_in'], expected_th_t1, atol=1e-5)
    assert float(np.max(np.abs(th_t1['r_in'] - th_t0['r_in']))) > 0.02

    # 2) Working bars ride the exact inner wiggly ring offset and boost on fresh read/write events.
    wk_base = ring.waveform_bars(segs['a2'], g_r, epoch=1720.0, now_time=1.1, world_per_px=world_per_px)
    assert wk_base['direction'] == -1 and len(wk_base['a0']) >= 16
    mid_wk = 0.5 * (wk_base['a0'] + wk_base['a1'])
    expected_wk_base = r_ring - seg_t * 0.5 + ring.ring_cord_radial_offset(mid_wk, segs['a2'], g_r, now_time=1.1)
    np.testing.assert_allclose(wk_base['r_out'], expected_wk_base, atol=1e-5)
    assert np.all(wk_base['r_in'] < wk_base['r_out'])

    # Idle segment has no bars at all.
    idle_bars = ring.waveform_bars(segs['a3'], g_r, epoch=1720.0, now_time=1.1, world_per_px=world_per_px)
    assert idle_bars['direction'] == 0 and len(idle_bars['a0']) == 0

    scene.time = 1.0
    scene.update(_payload(
        agents=[thinking_a, working_b, idle_c],
        events=[
            dict(id='ev_r', t=1720.8, agent_id='a2', op='read', path='/p/a.py'),
            dict(id='ev_w', t=1720.9, agent_id='a2', op='write', path='/p/b.py'),
        ],
        ts=1721.0,
    ))
    seg_a2 = next(s for s in ring.layout() if s.aid == 'a2')
    wk_rw = ring.waveform_bars(seg_a2, g_r, epoch=1721.0, now_time=1.1, world_per_px=world_per_px)
    assert wk_rw['direction'] == -1
    assert wk_rw['rw_boost'] > 0.5
    assert float(wk_rw['heights'].mean()) > float(wk_base['heights'].mean()) * 1.15

    # 3) Full OpenGL draw succeeds cleanly with non-zero rendered pixels.
    camera = Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((320, 320))
    fb.use()
    try:
        fb.clear(0.0, 0.0, 0.0, 1.0)
        renderer.draw(scene, camera, 320, 320)
        assert renderer._last_ring_mesh_verts > 0
        img = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3)
        assert int(np.count_nonzero(img.sum(axis=2) > 20)) > 100
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()


def test_agent_bubbles_stay_still_across_spin_hover_and_join_leave():
    ring = AgentRing(seed=17)
    g_r = 3.0
    ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes'), _agent('a3', 'agy')])
    pos_init = {k: v.copy() for k, v in ring.ship_positions(g_r).items()}
    seg_init = {s.aid: s.mid_angle for s in ring.layout()}

    # All bubbles sit strictly inside the ring at ship_radius.
    for xyz in pos_init.values():
        assert math.isclose(np.linalg.norm(xyz[[0, 2]]), ship_radius(g_r), rel_tol=1e-5)
        assert ship_radius(g_r) < ring_radius(g_r)

    # Erratic spinning moves ring segments, NEVER moves agent bubbles.
    for _ in range(30):
        ring.step(0.05, spin=True)
    pos_after_spin = ring.ship_positions(g_r)
    seg_after_spin = {s.aid: s.mid_angle for s in ring.layout()}
    for aid in ('a1', 'a2', 'a3'):
        np.testing.assert_allclose(pos_after_spin[aid], pos_init[aid], atol=1e-6)
        assert not math.isclose(seg_after_spin[aid], seg_init[aid], abs_tol=1e-3)

    # Hovering/expanding a segment NEVER moves any agent bubble.
    for _ in range(25):
        ring.step(0.05, spin=True, hovered='a2')
    pos_hovered = ring.ship_positions(g_r)
    for aid in ('a1', 'a2', 'a3'):
        np.testing.assert_allclose(pos_hovered[aid], pos_init[aid], atol=1e-6)

    # Reordering the agent feed does not move any bubble.
    ring.sync([_agent('a3', 'agy'), _agent('a1', 'claude'), _agent('a2', 'hermes')])
    ring.step(0.05, spin=False)
    for aid in ('a1', 'a2', 'a3'):
        np.testing.assert_allclose(ring.ship_positions(g_r)[aid], pos_init[aid], atol=1e-6)

    # New agent 'a4' joins: takes a free well-spaced spot; existing bubbles stay STILL (no jump).
    ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes'), _agent('a3', 'agy'), _agent('a4', 'gpt')])
    for _ in range(40):
        ring.step(0.05, spin=False)
    pos_with_a4 = ring.ship_positions(g_r)
    for aid in ('a1', 'a2', 'a3'):
        np.testing.assert_allclose(pos_with_a4[aid], pos_init[aid], atol=1e-6)
    for aid in ('a1', 'a2', 'a3'):
        assert np.linalg.norm(pos_with_a4['a4'] - pos_init[aid]) > 1.0

    # Agent 'a2' departs: remaining bubbles stay STILL.
    ring.sync([_agent('a1', 'claude'), _agent('a3', 'agy'), _agent('a4', 'gpt')])
    for _ in range(80):
        ring.step(0.05, spin=False)
    pos_without_a2 = ring.ship_positions(g_r)
    assert 'a2' not in pos_without_a2
    for aid in ('a1', 'a3', 'a4'):
        np.testing.assert_allclose(pos_without_a2[aid], pos_with_a4[aid], atol=1e-6)

    # Returning agent 'a2' reclaims its original spot while others stay STILL.
    ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes'), _agent('a3', 'agy'), _agent('a4', 'gpt')])
    for _ in range(40):
        ring.step(0.05, spin=False)
    np.testing.assert_allclose(ring.ship_positions(g_r)['a2'], pos_init['a2'], atol=1e-6)

    # Removing 'a2' again and adding brand-new 'a5' puts 'a5' in a free spot without moving others.
    ring.sync([_agent('a1', 'claude'), _agent('a3', 'agy'), _agent('a4', 'gpt')])
    for _ in range(80):
        ring.step(0.05, spin=False)
    ring.sync([_agent('a1', 'claude'), _agent('a3', 'agy'), _agent('a4', 'gpt'), _agent('a5', 'claude')])
    for _ in range(40):
        ring.step(0.05, spin=False)
    pos_with_a5 = ring.ship_positions(g_r)
    for aid in ('a1', 'a3', 'a4'):
        np.testing.assert_allclose(pos_with_a5[aid], pos_with_a4[aid], atol=1e-6)
    for aid in ('a1', 'a3', 'a4'):
        assert np.linalg.norm(pos_with_a5['a5'] - pos_with_a4[aid]) > 1.0


def test_umbilicus_curved_swaying_follows_spin_pulses_on_rw_and_brightens_on_hover(gl):
    ring = AgentRing(seed=23, temp=10)
    ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes')])
    g_r = 3.0
    r_ship = ship_radius(g_r)
    r_ring = ring_radius(g_r)
    seg_t = 0.05

    seg0 = next(s for s in ring.layout() if s.aid == 'a1')
    pts0 = ring.umbilicus_points(seg0, g_r, now_time=0.0, samples=24, seg_t=seg_t)
    expected_p0 = np.array([r_ship * math.cos(seg0.bubble_angle), r_ship * math.sin(seg0.bubble_angle)])
    dr0 = float(ring.ring_cord_radial_offset(np.array([seg0.mid_angle]), seg0, g_r, now_time=0.0)[0])
    expected_p3 = np.array([(r_ring + dr0 - seg_t * 0.5) * math.cos(seg0.mid_angle),
                            (r_ring + dr0 - seg_t * 0.5) * math.sin(seg0.mid_angle)])
    np.testing.assert_allclose(pts0[0], expected_p0, atol=1e-4)
    np.testing.assert_allclose(pts0[-1], expected_p3, atol=1e-4)

    # Interior points gently sway over now_time while bubble end stays pinned and ring end welds to wiggly ring.
    pts_sway = ring.umbilicus_points(seg0, g_r, now_time=0.9, samples=24, seg_t=seg_t)
    dr_sway = float(ring.ring_cord_radial_offset(np.array([seg0.mid_angle]), seg0, g_r, now_time=0.9)[0])
    expected_sway_p3 = np.array([(r_ring + dr_sway - seg_t * 0.5) * math.cos(seg0.mid_angle),
                                 (r_ring + dr_sway - seg_t * 0.5) * math.sin(seg0.mid_angle)])
    np.testing.assert_allclose(pts_sway[0], pts0[0], atol=1e-5)
    np.testing.assert_allclose(pts_sway[-1], expected_sway_p3, atol=1e-4)
    assert float(np.linalg.norm(pts_sway[12] - pts0[12])) > 0.01

    # Sweep spin all 360 degrees (including across dtheta = +-pi): bubble end stays pinned,
    # ring end follows segment, cord is genuinely curved, stretches & swings smoothly with no flip/snap.
    prev_pts = None
    lengths = []
    max_curve_dev = 0.0
    max_step_jump = 0.0
    for step_i in range(73):
        ring.spin.angle = (2.0 * math.pi * step_i) / 72.0
        seg = next(s for s in ring.layout() if s.aid == 'a1')
        pts = ring.umbilicus_points(seg, g_r, now_time=0.5, samples=24, seg_t=seg_t)
        np.testing.assert_allclose(pts[0], expected_p0, atol=1e-4)
        dr_seg = float(ring.ring_cord_radial_offset(np.array([seg.mid_angle]), seg, g_r, now_time=0.5)[0])
        seg_end = np.array([(r_ring + dr_seg - seg_t * 0.5) * math.cos(seg.mid_angle),
                            (r_ring + dr_seg - seg_t * 0.5) * math.sin(seg.mid_angle)])
        np.testing.assert_allclose(pts[-1], seg_end, atol=1e-4)
        chord_len = float(np.linalg.norm(pts[-1] - pts[0]))
        arc_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        lengths.append(arc_len)
        # Measure perpendicular deviation from straight line connecting endpoints.
        t_lin = np.linspace(0.0, 1.0, len(pts))[:, None]
        straight = (1.0 - t_lin) * pts[0] + t_lin * pts[-1]
        max_curve_dev = max(max_curve_dev, float(np.linalg.norm(pts - straight, axis=1).max()))
        if prev_pts is not None:
            max_step_jump = max(max_step_jump, float(np.linalg.norm(pts - prev_pts, axis=1).max()))
        prev_pts = pts
        assert arc_len >= chord_len - 1e-4
    assert max(lengths) > min(lengths) * 5.0   # cord stretches dramatically as ring rotates opposite
    assert max_curve_dev > 0.25                # clearly soft curved cord, not a straight line
    assert max_step_jump < 0.70                # smooth through +-pi (no sudden flip)

    # Hover brightening on umbilicus.
    ring.spin.angle = 1.2
    seg_base = next(s for s in ring.layout() if s.aid == 'a1')
    cord_unhov = ring.umbilicus_mesh(seg_base, g_r, now_time=0.5, hovered=None)
    for _ in range(25):
        ring.step(0.05, spin=False, hovered='a1')
    seg_hov = next(s for s in ring.layout() if s.aid == 'a1')
    cord_hov = ring.umbilicus_mesh(seg_hov, g_r, now_time=0.5, hovered='a1')
    assert float(cord_hov[:, 5].mean()) > float(cord_unhov[:, 5].mean()) * 1.8
    assert float(cord_hov[:, 5].max()) > float(cord_unhov[:, 5].max()) + 0.30
    assert float(cord_hov[:, 2:5].mean()) > float(cord_unhov[:, 2:5].mean())

    # Clear hover and test travelling read/write pulses along the umbilicus.
    for _ in range(25):
        ring.step(0.05, spin=False, hovered=None)
    seg_clean = next(s for s in ring.layout() if s.aid == 'a1')
    base_cord = ring.umbilicus_mesh(seg_clean, g_r, now_time=10.0)
    p0_xy = np.array([r_ship * math.cos(seg_clean.bubble_angle), r_ship * math.sin(seg_clean.bubble_angle)])
    p3_xy = np.array([(r_ring - seg_t * 0.5) * math.cos(seg_clean.mid_angle),
                      (r_ring - seg_t * 0.5) * math.sin(seg_clean.mid_angle)])

    # Read pulse travels from bubble (p0) -> ring segment (p3).
    assert ring.trigger_pulse('a1', op='read', now_time=10.0)
    cord_early = ring.umbilicus_mesh(seg_clean, g_r, now_time=10.25)
    cord_late = ring.umbilicus_mesh(seg_clean, g_r, now_time=10.95)
    cord_expired = ring.umbilicus_mesh(seg_clean, g_r, now_time=12.0)
    assert float(cord_early[:, 5].max()) > float(base_cord[:, 5].max()) + 0.10
    assert float(cord_late[:, 5].max()) > float(base_cord[:, 5].max()) + 0.15
    np.testing.assert_allclose(cord_expired[:, 5], base_cord[:, 5], atol=1e-4)

    peak_early_xy = cord_early[int(np.argmax(cord_early[:, 5] - base_cord[:, 5])), :2]
    peak_late_xy = cord_late[int(np.argmax(cord_late[:, 5] - base_cord[:, 5])), :2]
    assert np.linalg.norm(peak_early_xy - p0_xy) < np.linalg.norm(peak_late_xy - p0_xy)
    assert np.linalg.norm(peak_late_xy - p3_xy) < np.linalg.norm(peak_early_xy - p3_xy)

    # Write pulse travels in reverse: from ring segment (p3) -> bubble (p0).
    assert ring.trigger_pulse('a1', op='write', now_time=20.0)
    w_early = ring.umbilicus_mesh(seg_clean, g_r, now_time=20.25)
    w_late = ring.umbilicus_mesh(seg_clean, g_r, now_time=20.95)
    w_early_xy = w_early[int(np.argmax(w_early[:, 5] - base_cord[:, 5])), :2]
    w_late_xy = w_late[int(np.argmax(w_late[:, 5] - base_cord[:, 5])), :2]
    assert np.linalg.norm(w_early_xy - p3_xy) < np.linalg.norm(w_late_xy - p3_xy)
    assert np.linalg.norm(w_late_xy - p0_xy) < np.linalg.norm(w_early_xy - p0_xy)

    # End-to-end Scene.update triggers umbilicus pulse on fresh read/write events (and ignores stale/failed ones),
    # and renders cleanly through OpenGL with GL_NO_ERROR.
    scene = Scene(ring_enabled=True)
    scene.update(_payload(
        agents=[_agent('a1', 'claude'), _agent('a2', 'hermes', status='idle', state='waiting')],
        events=[
            dict(id='fresh_rw', t=1719.0, agent_id='a1', op='read', path='/p/a.py'),
            dict(id='stale_rw', t=1600.0, agent_id='a2', op='write', path='/p/b.py'),
            dict(id='fail_rw', t=1719.5, agent_id='a2', op='write', path='/p/b.py', ok=False),
        ],
        ts=1720.0,
    ))
    assert len(scene.agent_ring._entries['a1'].pulses) == 1
    assert len(scene.agent_ring._entries['a2'].pulses) == 0

    camera = Camera2D()
    camera.fit(scene.layout.pos, 600 / 400, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((600, 400))
    fb.use()
    for _ in range(8):
        scene.step(0.1, spin=True)
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 600, 400)
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    fb.release()
