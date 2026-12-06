"""Tests for segmented flat-bar ripple (thinking outward, working inward, idle empty),
monotonic thinking gain, collector phase signals, and persisted galaxy skin toggle."""
import json
import math
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pyglet
from pyglet.window import mouse

import brain_native
from agent_ring import (
    AgentRing,
    THINK_MAX_GAIN_SCALE,
    bell_envelope,
    classify_agent_phase,
    compute_thinking_gain_target,
    ring_radius,
    rope_wiggle_amp_scale,
    rope_wiggle_speed,
    wave_height,
)
from hud import GALAXY_SKIN_VERSION, HUD
from model import Scene
from render import Camera2D, Renderer


def _agent(aid, family='hermes', status='working', state='working', **extra):
    row = dict(
        id=aid,
        family=family,
        lane='Brain',
        task=f'Task {aid}',
        action=None,
        command=None,
        model='model-x',
        target=None,
        last_tool=None,
        status=status,
        state=state,
        task_started=1000.0,
        last_evidence=1719.0,
        activity=None,
    )
    row.update(extra)
    return row


def _payload(agents=None, events=None, ts=1720.0):
    clusters = [
        dict(id='vault', label='Vault', kind='vault', anchor=[0.0, 0.0, 0.0]),
        dict(id='native', label='native', kind='project', anchor=[2.2, 0.0, -1.2]),
        dict(id='collectors', label='collectors', kind='project', anchor=[-2.1, 0.0, 1.4]),
    ]
    nodes = [
        dict(id='/p/v0.md', cluster='vault', label='v0.md', deg=2),
        dict(id='/p/n0.py', cluster='native', label='n0.py', deg=3),
        dict(id='/p/n1.py', cluster='native', label='n1.py', deg=2),
        dict(id='/p/c0.py', cluster='collectors', label='c0.py', deg=2),
        dict(id='/p/c1.py', cluster='collectors', label='c1.py', deg=1),
    ]
    links = [
        dict(s='/p/n0.py', t='/p/n1.py'),
        dict(s='/p/c0.py', t='/p/c1.py'),
        dict(s='/p/n0.py', t='/p/v0.md'),
        dict(s='/p/c0.py', t='/p/v0.md'),
    ]
    if agents is None:
        agents = [_agent('a1', 'claude', action='Thinking...')]
    return dict(
        ts=ts,
        clusters=clusters,
        nodes=nodes,
        links=links,
        agents=agents,
        events=list(events or ()),
        built=[],
        errors=[],
        receipts=[],
        needs_you=[],
    )


def test_bars_outward_for_thinking_inward_for_working_none_for_idle():
    g_r = 3.0
    r_ring = ring_radius(g_r)
    ring = AgentRing(seed=42, temp=0)

    thinking = _agent('th', family='hermes', status='working', state='thinking', action='Thinking...', thinking_tokens=900)
    working = _agent('wk', family='claude', status='working', state='working', action='Editing agent_ring.py', last_tool='Edit')
    idle = _agent('id', family='gpt', status='idle', state='waiting', action='Waiting for you')
    ring.sync([thinking, working, idle], epoch=1720.0)

    segs = {s.aid: s for s in ring.layout()}

    # Thinking: segmented flat bars grow OUTWARD from the wiggly ring.
    b_th = ring.waveform_bars(segs['th'], g_r, epoch=1720.0, now_time=1.0, world_per_px=0.02)
    assert b_th['phase'] == 'thinking'
    assert b_th['direction'] == 1
    assert len(b_th['a0']) >= 16
    assert np.all(b_th['a1'][:-1] < b_th['a0'][1:])  # crisp gaps between flat bars
    assert np.all(b_th['r_in'] == b_th['r_base'])
    assert np.all(b_th['r_out'] > b_th['r_base'])
    assert float(b_th['r_out'].mean()) > r_ring + 0.08

    # Working: segmented flat bars grow INWARD toward the galaxy.
    b_wk = ring.waveform_bars(segs['wk'], g_r, epoch=1720.0, now_time=1.0, world_per_px=0.02)
    assert b_wk['phase'] == 'working'
    assert b_wk['direction'] == -1
    assert len(b_wk['a0']) >= 16
    assert np.all(b_wk['a1'][:-1] < b_wk['a0'][1:])
    assert np.all(b_wk['r_out'] == b_wk['r_base'])
    assert np.all(b_wk['r_in'] < b_wk['r_base'])
    assert float(b_wk['r_in'].mean()) < r_ring - 0.08

    # Idle: NO bars at all.
    b_id = ring.waveform_bars(segs['id'], g_r, epoch=1720.0, now_time=1.0, world_per_px=0.02)
    assert b_id['phase'] == 'idle'
    assert b_id['direction'] == 0
    assert len(b_id['a0']) == 0
    assert len(b_id['heights']) == 0

    # Travelling ripple wave: bar heights shift smoothly along the segment over now_time.
    b_th_later = ring.waveform_bars(segs['th'], g_r, epoch=1720.0, now_time=1.6, world_per_px=0.02)
    b_wk_later = ring.waveform_bars(segs['wk'], g_r, epoch=1720.0, now_time=1.6, world_per_px=0.02)
    assert not np.allclose(b_th['heights'], b_th_later['heights'])
    assert not np.allclose(b_wk['heights'], b_wk_later['heights'])


def test_thinking_gain_is_monotonic_smoothed_and_capped():
    g_r = 3.0
    max_h = wave_height(g_r)

    # 1) Direct gain function is strictly monotonic in thinking_tokens, token_rate, duration, and intensity.
    tok_gains = [compute_thinking_gain_target(_agent('a', thinking_tokens=n)) for n in (0, 50, 250, 1000, 5000, 50000)]
    assert all(tok_gains[i] < tok_gains[i + 1] for i in range(len(tok_gains) - 1))
    assert all(0.0 <= g < 1.0 for g in tok_gains)

    rate_gains = [compute_thinking_gain_target(_agent('a'), token_rate=r) for r in (0.0, 5.0, 20.0, 80.0, 300.0)]
    assert all(rate_gains[i] < rate_gains[i + 1] for i in range(len(rate_gains) - 1))
    assert all(0.0 <= g < 1.0 for g in rate_gains)

    dur_gains = [compute_thinking_gain_target(_agent('a'), thinking_elapsed=s) for s in (0.0, 2.0, 8.0, 25.0, 120.0)]
    assert all(dur_gains[i] < dur_gains[i + 1] for i in range(len(dur_gains) - 1))

    # 2) Bar heights increase monotonically with thinking volume and stay strictly capped below max_h.
    mean_heights = []
    for tok in (0, 200, 1500, 12000, 10_000_000):
        ring = AgentRing(seed=9, temp=0)
        ring.sync([_agent('th', state='thinking', action='Thinking', thinking_tokens=tok)])
        bars = ring.waveform_bars(ring.layout()[0], g_r, epoch=1720.0, now_time=1.2)
        mean_heights.append(float(bars['heights'].mean()))
        assert float(bars['heights'].max()) <= max_h * THINK_MAX_GAIN_SCALE + 1e-5
    assert all(mean_heights[i] < mean_heights[i + 1] for i in range(len(mean_heights) - 1))

    # 3) Live Claude/Codex token growth across polls raises gain smoothly over step(dt) without snapping.
    ring_live = AgentRing(seed=9, temp=0)
    ring_live.sync([_agent('c1', family='claude', state='working', action='Thinking', tokens={'in': 1000, 'out': 100})], epoch=1720.0)
    g0 = ring_live.waveform_bars(ring_live.layout()[0], g_r, epoch=1720.0, now_time=1.0)['gain']
    ring_live.step(1.0, spin=False)
    ring_live.sync([_agent('c1', family='claude', state='working', action='Thinking', tokens={'in': 1000, 'out': 1600})], epoch=1721.0)
    g_imm = ring_live.waveform_bars(ring_live.layout()[0], g_r, epoch=1721.0, now_time=1.0)['gain']
    ring_live.step(0.15, spin=False)
    g_mid = ring_live.waveform_bars(ring_live.layout()[0], g_r, epoch=1721.2, now_time=1.0)['gain']
    for _ in range(30):
        ring_live.step(0.1, spin=False)
    g_high = ring_live.waveform_bars(ring_live.layout()[0], g_r, epoch=1724.0, now_time=1.0)['gain']
    assert g0 <= g_imm < g_mid < g_high < 1.0


def test_collector_signals_for_hermes_claude_codex_and_antigravity():
    # Hermes: 'tool running: terminal' -> working; no tool yet (action=None) -> thinking.
    assert classify_agent_phase(_agent('h1', family='hermes', action='tool running: terminal', last_tool='terminal')) == 'working'
    assert classify_agent_phase(_agent('h2', family='hermes', action=None, last_tool=None)) == 'thinking'
    assert classify_agent_phase(_agent('h3', family='hermes', status='idle', state='waiting')) == 'idle'

    # Claude Code: fresh Read event -> working; growing output tokens after Read finished -> thinking.
    assert classify_agent_phase(
        _agent('c1', family='claude', action='Reading hud.py', last_tool='Read'),
        recent_tool_age=1.5,
    ) == 'working'
    assert classify_agent_phase(
        _agent('c1', family='claude', action='Reading hud.py', last_tool='Read'),
        recent_tool_age=12.0,
        token_rate=42.0,
    ) == 'thinking'

    # Codex: past-tense 'Ran ...' / 'Edited ...' -> thinking; active 'Running ...' -> working.
    assert classify_agent_phase(_agent('g1', family='gpt', action='Ran pytest -q', last_tool='exec')) == 'thinking'
    assert classify_agent_phase(_agent('g2', family='gpt', action='Running pytest -q', last_tool='exec')) == 'working'

    # Antigravity: 'Updating its plan' -> thinking; 'Editing render.py' with fresh event -> working;
    # fast file tool >6s ago with newer transcript_mtime -> thinking fallback.
    assert classify_agent_phase(_agent('a1', family='agy', action='Updating its plan', last_tool='update_steps')) == 'thinking'
    assert classify_agent_phase(
        _agent('a2', family='agy', action='Editing render.py', last_tool='edit_file'),
        recent_tool_age=1.0,
    ) == 'working'
    assert classify_agent_phase(
        _agent('a2', family='agy', action='Reading render.py', last_tool='read_file'),
        recent_tool_age=10.0,
        evidence_after_tool=True,
    ) == 'thinking'


def test_galaxy_skin_toggle_defaults_persists_versioned_and_wires_desktop(tmp_path, monkeypatch):
    ui_file = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: ui_file))

    # Default stays 'classic' everywhere.
    hud = HUD()
    assert hud.galaxy_skin == 'classic'
    assert Scene().galaxy_skin == 'classic'

    # HUD renders the Galaxy: Classic | Cord toggle and hit-tests cleanly.
    hud.update(_payload(), 100.0)
    scale = hud.font_scale
    w, h = 1920 / scale, 1080 / scale
    texts, _rects, hits = hud.layout(w, h, 100.0)
    hud.hit_rows = hits
    joined = ' '.join(t[0] for t in texts)
    assert 'Galaxy:' in joined and 'Classic' in joined and 'Cord' in joined
    skin_hit = next(hit for hit in hits if hit[4] == 'galaxy_skin')
    cx = (skin_hit[0] + skin_hit[2]) * 0.5 * scale
    cy = (skin_hit[1] + skin_hit[3]) * 0.5 * scale
    assert hud.item_at(cx, cy) == ('galaxy_skin', 'toggle')
    assert hud.galaxy_skin_at(cx, cy) == 'toggle'

    # Toggling persists galaxy_skin + galaxy_skin_version to ui.json and reloads cleanly.
    hud.toggle_galaxy_skin()
    assert hud.galaxy_skin == 'cord'
    saved = json.loads(ui_file.read_text())
    assert saved['galaxy_skin'] == 'cord'
    assert saved['galaxy_skin_version'] == GALAXY_SKIN_VERSION
    assert HUD().galaxy_skin == 'cord'

    # Toggling back persists 'classic'.
    hud.toggle_galaxy_skin()
    assert hud.galaxy_skin == 'classic'
    assert HUD().galaxy_skin == 'classic'

    # Stale/missing version or invalid skin falls back cleanly to 'classic'.
    ui_file.write_text(json.dumps({'galaxy_skin': 'cord', 'galaxy_skin_version': GALAXY_SKIN_VERSION - 1}))
    assert HUD().galaxy_skin == 'classic'
    ui_file.write_text(json.dumps({'galaxy_skin': 'neon_invalid', 'galaxy_skin_version': GALAXY_SKIN_VERSION}))
    assert HUD().galaxy_skin == 'classic'

    # Desktop click wiring updates both hud.galaxy_skin and scene.galaxy_skin.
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

    def make_hud():
        hh = HUD()
        captured['hud'] = hh
        return hh

    def fake_run(interval=None):
        window = captured['window']
        scene = captured['scene']
        hh = captured['hud']
        poller = captured['poller']
        poller.messages.put((_payload(), None))
        scheduled['poll_tick'](0.1)

        _, _, hits_now = hh.layout(window.width / hh.font_scale, window.height / hh.font_scale, 100.0)
        hh.hit_rows = hits_now
        box = next(hit for hit in hits_now if hit[4] == 'galaxy_skin')
        assert scene.galaxy_skin == 'classic' and hh.galaxy_skin == 'classic'
        window.handlers['on_mouse_press'](
            (box[0] + box[2]) * 0.5 * hh.font_scale,
            (box[1] + box[3]) * 0.5 * hh.font_scale,
            mouse.LEFT,
            0,
        )
        assert hh.galaxy_skin == 'cord' and scene.galaxy_skin == 'cord'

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


def test_galaxy_skin_cord_renders_glowing_edges_and_beads_in_opengl(gl):
    scene = Scene(ring_enabled=True, ring_temp=0, galaxy_skin='classic')
    scene.update(_payload(
        agents=[
            _agent('th', family='hermes', state='thinking', action='Thinking...', thinking_tokens=2000),
            _agent('wk', family='agy', state='working', action='Editing n0.py', last_tool='edit_file', target='/p/n0.py'),
            _agent('id', family='gpt', status='idle', state='waiting'),
        ],
        events=[dict(id='ev1', t=1719.5, agent_id='wk', op='write', path='/p/n0.py')],
        ts=1720.0,
    ))
    for _ in range(15):
        scene.step(0.05)

    camera = Camera2D()
    camera.fit(scene.layout.pos, 400 / 320, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((400, 320))
    fb.use()
    try:
        scene.galaxy_skin = 'classic'
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 400, 320)
        assert renderer._last_galaxy_skin == 'classic'
        assert renderer._last_galaxy_cord_verts == 0
        img_classic = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 400, 3).copy()

        scene.galaxy_skin = 'cord'
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 400, 320)
        assert renderer._last_galaxy_skin == 'cord'
        assert renderer._last_galaxy_cord_verts > 0
        img_cord = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 400, 3).copy()

        # Cord skin adds visible glowing curved edges and brighter glowing beads inside the galaxy.
        diff = np.abs(img_cord.astype(int) - img_classic.astype(int)).sum(axis=2)
        assert int(np.count_nonzero(diff > 12)) > 150
        assert float(img_cord.mean()) > float(img_classic.mean())
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()


def test_v7_bars_translucent_alpha_and_bell_curve_envelope():
    g_r = 3.0
    ring = AgentRing(seed=42, temp=0)
    thinking = _agent('th', family='hermes', status='working', state='thinking', action='Thinking...', thinking_tokens=1800)
    working = _agent('wk', family='claude', status='working', state='working', action='Editing agent_ring.py', last_tool='Edit')
    idle = _agent('id', family='gpt', status='idle', state='waiting', action='Waiting')
    ring.sync([thinking, working, idle], epoch=1720.0)
    segs = {s.aid: s for s in ring.layout()}

    # 1) Gaussian bell_envelope: 1.0 at mid-segment, 0.0 at both ends, symmetric & unimodal.
    u_test = np.linspace(0.0, 1.0, 41)
    env = bell_envelope(u_test)
    assert math.isclose(float(env[20]), 1.0, abs_tol=1e-6)
    assert float(env[0]) == 0.0 and float(env[-1]) == 0.0
    np.testing.assert_allclose(env, env[::-1], atol=1e-6)
    assert np.all(np.diff(env[:21]) > 0.0)
    assert np.all(np.diff(env[20:]) < 0.0)

    # 2) Both thinking (outward) and working (inward) bars are ~50-60% translucent and bell-shaped.
    for aid, expected_dir in (('th', 1), ('wk', -1)):
        bars_series = [ring.waveform_bars(segs[aid], g_r, epoch=1720.0, now_time=t) for t in np.linspace(0.0, 4.0, 25)]
        assert all(b['direction'] == expected_dir for b in bars_series)
        for b in bars_series:
            # Alpha in ~50-60% translucent range (glow kept via luminous RGB + halo quads).
            assert float(b['c_in'][:, 3].min()) >= 0.45
            assert float(b['c_in'][:, 3].max()) <= 0.65
            assert float(b['c_out'][:, 3].min()) >= 0.45
            assert float(b['c_out'][:, 3].max()) <= 0.65
            mean_a = 0.5 * (float(b['c_in'][:, 3].mean()) + float(b['c_out'][:, 3].mean()))
            assert 0.48 <= mean_a <= 0.62

        # Time-averaged bar heights peak near mid-segment and taper to ~0 at both ends.
        mean_h = np.mean([b['heights'] for b in bars_series], axis=0)
        n = len(mean_h)
        mid_idx = int(np.argmax(mean_h))
        assert abs(mid_idx - (n - 1) * 0.5) <= n * 0.16
        peak_h = float(mean_h[mid_idx])
        assert float(mean_h[0]) < peak_h * 0.08
        assert float(mean_h[-1]) < peak_h * 0.08
        mid_band = float(mean_h[n // 3: 2 * n // 3].mean())
        edge_band = 0.5 * (float(mean_h[:2].mean()) + float(mean_h[-2:].mean()))
        assert mid_band > edge_band * 6.0

    # Idle still produces zero bars.
    assert len(ring.waveform_bars(segs['id'], g_r, epoch=1720.0, now_time=1.0)['a0']) == 0


def test_v7_sub_shuttle_ropes_wiggle_follows_ring_temp_and_opacity_raised():
    g_r = 3.0
    times = np.linspace(0.0, 8.0, 161)
    dt = float(times[1] - times[0])

    umb_speeds, umb_omegas, umb_amps = {}, {}, {}
    lane_speeds, lane_omegas, lane_amps = {}, {}, {}
    for temp in (0.0, 4.0, 10.0):
        ring = AgentRing(seed=11, temp=temp)
        ring.sync([_agent('a1', 'claude', action='Editing a.py'), _agent('a2', 'hermes', action='Thinking...')])
        ring.spin.angle = 1.4  # non-trivial rope span
        seg = next(s for s in ring.layout() if s.aid == 'a1')

        # Measure umbilicus wiggle speed (transverse velocity + angular frequency) and oscillation range.
        u_traj = np.stack([ring.umbilicus_points(seg, g_r, now_time=t, samples=24) for t in times], axis=0)
        # Endpoints stay pinned to the bubble and welded to the wiggly ring at every timestamp & temp.
        np.testing.assert_allclose(u_traj[:, 0, :], u_traj[0:1, 0, :].repeat(len(times), axis=0), atol=1e-5)
        for idx, t in enumerate(times):
            dr_end = float(ring.ring_cord_radial_offset(np.array([seg.mid_angle]), seg, g_r, now_time=t)[0])
            expected_end = np.array([
                (ring_radius(g_r) + dr_end - 0.025) * math.cos(seg.mid_angle),
                (ring_radius(g_r) + dr_end - 0.025) * math.sin(seg.mid_angle),
            ])
            np.testing.assert_allclose(u_traj[idx, -1, :], expected_end, atol=1e-4)
        interior_u = u_traj[:, 4:-4, :]
        iu_c = interior_u - interior_u.mean(axis=0, keepdims=True)
        umb_speeds[temp] = float(np.linalg.norm(np.diff(interior_u, axis=0), axis=2).mean() / dt)
        umb_amps[temp] = float(np.linalg.norm(iu_c, axis=2).max())
        u_rms_x = float(np.sqrt(np.mean(np.sum(iu_c ** 2, axis=2))))
        u_rms_v = float(np.sqrt(np.mean(np.sum((np.diff(interior_u, axis=0) / dt) ** 2, axis=2))))
        umb_omegas[temp] = u_rms_v / max(1e-9, u_rms_x)

        # Measure lane/work rope wiggle speed & amplitude too.
        p0 = np.array([3.5, 0.0])
        p3 = np.array([0.8, 1.2])
        l_traj = np.stack([ring.lane_cord_points('a1', p0, p3, now_time=t, samples=24, work_blend=0.0) for t in times], axis=0)
        np.testing.assert_allclose(l_traj[:, 0, :], p0[None, :].repeat(len(times), axis=0), atol=1e-5)
        np.testing.assert_allclose(l_traj[:, -1, :], p3[None, :].repeat(len(times), axis=0), atol=1e-5)
        interior_l = l_traj[:, 4:-4, :]
        il_c = interior_l - interior_l.mean(axis=0, keepdims=True)
        lane_speeds[temp] = float(np.linalg.norm(np.diff(interior_l, axis=0), axis=2).mean() / dt)
        lane_amps[temp] = float(np.linalg.norm(il_c, axis=2).max())
        l_rms_x = float(np.sqrt(np.mean(np.sum(il_c ** 2, axis=2))))
        l_rms_v = float(np.sqrt(np.mean(np.sum((np.diff(interior_l, axis=0) / dt) ** 2, axis=2))))
        lane_omegas[temp] = l_rms_v / max(1e-9, l_rms_x)

    # Higher temp -> less wiggle amplitude (still clearly visible at 10), more wave speed (0 -> 4 -> 10).
    assert rope_wiggle_speed(0.0) < rope_wiggle_speed(4.0) < rope_wiggle_speed(10.0)
    assert rope_wiggle_amp_scale(0.0) > rope_wiggle_amp_scale(4.0) > rope_wiggle_amp_scale(10.0) > 0.25
    assert umb_speeds[0.0] < umb_speeds[4.0] < umb_speeds[10.0]
    assert umb_omegas[0.0] < umb_omegas[4.0] < umb_omegas[10.0]
    assert umb_amps[0.0] > umb_amps[4.0] > umb_amps[10.0] > 0.05
    assert lane_speeds[0.0] < lane_speeds[4.0] < lane_speeds[10.0]
    assert lane_omegas[0.0] < lane_omegas[4.0] < lane_omegas[10.0]
    assert lane_amps[0.0] > lane_amps[4.0] > lane_amps[10.0] > 0.03

    # Activity-driven temp change via Scene updates rope wiggle speed up and amplitude down smoothly.
    scene = Scene(ring_enabled=True, agents_per_temp=1)
    scene.update(_payload(agents=[
        _agent('w1', 'claude', status='working', state='working', action='Editing n0.py'),
        _agent('w2', 'hermes', status='working', state='thinking', action='Thinking...'),
        _agent('w3', 'agy', status='working', state='working', action='Running pytest'),
        _agent('w4', 'gpt', status='working', state='thinking', action='Thinking...'),
    ]))
    s0 = scene.agent_ring.rope_wiggle_speed()
    a0 = scene.agent_ring.rope_wiggle_amp_scale()
    for _ in range(60):
        scene.step(0.1)
    s1 = scene.agent_ring.rope_wiggle_speed()
    a1 = scene.agent_ring.rope_wiggle_amp_scale()
    assert s1 > s0 * 1.6
    assert a1 < a0 * 0.75

    # Raised opacity (~+20-25% over v6 baseline 0.2275 mean / 0.42 max on active umbilici).
    ring_op = AgentRing(seed=11, temp=0.0)
    ring_op.sync([_agent('a1', 'claude', action='Editing a.py')])
    seg_op = ring_op.layout()[0]
    umb_mesh = ring_op.umbilicus_mesh(seg_op, g_r, now_time=1.0)
    assert 0.26 <= float(umb_mesh[:, 5].mean()) <= 0.34
    assert 0.48 <= float(umb_mesh[:, 5].max()) <= 0.56


def test_v7_rope_shuttles_spawn_on_activity_follow_wiggly_curve_and_render_smooth_beads(gl):
    import moderngl

    g_r = 3.0
    scene = Scene(ring_enabled=True, ring_cords_enabled=True, lane_cords_enabled=True, activity_mode='shuttles', ring_temp=3.0)
    scene.update(_payload(
        agents=[
            _agent('a_read', family='claude', lane='native', lane_id='native', status='working', state='working',
                   action='Reading n0.py', target='/p/n0.py'),
            _agent('a_write', family='agy', lane='collectors', lane_id='collectors', status='working', state='working',
                   action='Editing c0.py', target='/p/c0.py'),
        ],
        events=[],
        ts=1720.0,
    ))
    scene.layout.pos[:] = [[0.0, 0.0, 0.0], [2.4, 0.0, -1.2], [2.6, 0.0, -0.8], [-2.3, 0.0, 1.3], [-2.5, 0.0, 0.9]]
    scene.layout.settled = True
    scene.agent_ring.spin.angle = 1.3
    scene.time = 5.0

    # No read/write activity yet -> zero rope shuttles.
    assert len(scene.agent_ring.umbilicus_shuttles(scene.galaxy_radius(), now_time=scene.time)) == 0

    # Ingest fresh read & write events -> spawns rope shuttles on both umbilici and lane ropes.
    scene.update(_payload(
        agents=[
            _agent('a_read', family='claude', lane='native', lane_id='native', status='working', state='working',
                   action='Reading n0.py', target='/p/n0.py'),
            _agent('a_write', family='agy', lane='collectors', lane_id='collectors', status='working', state='working',
                   action='Editing c0.py', target='/p/c0.py'),
        ],
        events=[
            dict(id='ev_r1', t=1720.8, agent_id='a_read', op='read', path='/p/n0.py'),
            dict(id='ev_w1', t=1720.9, agent_id='a_write', op='write', path='/p/c0.py'),
        ],
        ts=1721.0,
    ))
    scene.layout.settled = True

    def _dist_to_polyline(pt, poly):
        best = float('inf')
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            ab = b - a
            denom = float(ab[0] * ab[0] + ab[1] * ab[1])
            t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, float(np.dot(pt - a, ab) / denom)))
            proj = a + t * ab
            best = min(best, float(np.linalg.norm(pt - proj)))
        return best

    # Verify every spawned umbilicus shuttle bead sits directly on the wiggly umbilicus curve and advances over time.
    g_now = scene.galaxy_radius()
    segs = {s.aid: s for s in scene.agent_ring.layout()}
    t_early, t_late = 5.25, 5.95
    u_early = scene.agent_ring.umbilicus_shuttles(g_now, now_time=t_early, world_per_px=0.02)
    u_late = scene.agent_ring.umbilicus_shuttles(g_now, now_time=t_late, world_per_px=0.02)
    assert len(u_early) >= 8 and len(u_late) >= 8
    assert not np.allclose(u_early[:, :2], u_late[:, :2])

    for aid, t_check in (('a_read', t_early), ('a_write', t_late)):
        seg = segs[aid]
        px = 0.02
        seg_t = max(0.035, min(0.09, px * 2.5))
        r_ship = scene.agent_ring.ship_radius(g_now)
        r_ring = ring_radius(g_now)
        dist = math.hypot(
            (r_ring - seg_t * 0.5) * math.cos(seg.mid_angle) - r_ship * math.cos(seg.bubble_angle),
            (r_ring - seg_t * 0.5) * math.sin(seg.mid_angle) - r_ship * math.sin(seg.bubble_angle),
        )
        samples = max(20, min(36, int(round(18 + dist * 3.5))))
        poly = scene.agent_ring.umbilicus_points(seg, g_now, now_time=t_check, samples=samples, seg_t=seg_t)
        # Filter beads belonging to this segment by running a single-segment check via all shuttles.
        all_beads = scene.agent_ring.umbilicus_shuttles(g_now, now_time=t_check, world_per_px=px)
        dists = [_dist_to_polyline(row[:2], poly) for row in all_beads]
        assert sum(1 for d in dists if d < 1e-3) >= 4  # head + trail beads sit right on the wiggly curve

    # Verify lane cord shuttles also spawn and sit directly on the wiggly lane cord curve.
    bubbles_xz = {aid: pos[[0, 2]] for aid, pos in scene.flat_agent_positions().items()}
    targets = scene.cord_targets(rotation_time=0.0)
    lane_beads = scene.agent_ring.lane_cord_shuttles(
        bubbles_xz, targets, scene._live_agents_map(), now_time=t_early,
    )
    assert len(lane_beads) >= 8
    for aid in ('a_read', 'a_write'):
        p0 = bubbles_xz[aid]
        p3 = targets[aid]['target_xz']
        dist = float(np.linalg.norm(p3 - p0))
        samples = max(20, min(36, int(round(18 + dist * 3.5))))
        lpoly = scene.agent_ring.lane_cord_points(aid, p0, p3, now_time=t_early, samples=samples)
        dists = [_dist_to_polyline(row[:2], lpoly) for row in lane_beads]
        assert sum(1 for d in dists if d < 1e-3) >= 4

    # Render in OpenGL and verify smooth anti-aliased glowing round beads for rope shuttles.
    scene.time = t_early
    camera = Camera2D()
    camera.fit(scene.layout.pos, 400 / 400, padding=2.25)
    renderer = Renderer(gl)
    fb = gl.simple_framebuffer((400, 400))
    fb.use()
    try:
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 400, 400)
        assert renderer._last_rope_shuttle_count >= 16
        assert renderer._last_shuttles_drawn is True

        # Isolate one rope shuttle bead at screen center to verify smooth anti-aliased round orb (no pixel square).
        fb.clear(0.0, 0.0, 0.0, 1.0)
        one_bead = np.array([[0.0, 0.0, 1.0, 0.65, 0.25, 0.95, 14.0]], dtype='f4')
        renderer.rope_bead_buffer.write(one_bead.tobytes())
        renderer.rope_bead_program['center'].value = (0.0, 0.0)
        renderer.rope_bead_program['scale'].value = (0.2, 0.2)
        renderer.rope_bead_program['zoom'].value = 1.0
        renderer.rope_bead_vao.render(moderngl.POINTS, vertices=1)
        pix = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(400, 400, 3)
        lum = pix.max(axis=2)
        lit = lum > 5
        ys, xs = np.where(lit)
        assert len(xs) > 30
        assert int(lum.max()) >= 240
        assert int(np.count_nonzero((lum > 20) & (lum < 210))) >= 20
        bbox_area = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
        assert int(np.count_nonzero(lit)) < bbox_area
        assert int(lum[int(ys.min()), int(xs.min())]) == 0
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()
