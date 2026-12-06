"""Tests for ring cords toggle, lane cords toggle, and Activity: Shuttles | Cord switch."""
import json
import math
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyglet
from pyglet.window import mouse

import brain_native
from agent_ring import AgentRing, ring_radius, ship_radius
from hud import HUD
from model import Scene, rotate_xz
from render import Camera2D, Renderer


def _scene_payload(agents=None, events=None, ts=2000.0):
    clusters = [
        dict(id='vault', label='Vault', kind='vault', anchor=[0.0, 0.0, 0.0]),
        dict(id='light1', label='light1', kind='project', anchor=[-2.4, 0.0, 1.4]),
        dict(id='sound1', label='sound1', kind='project', anchor=[2.5, 0.0, -1.6]),
    ]
    nodes = [
        dict(id='/workspace/notes/README.md', cluster='vault', label='README.md', deg=2),
        dict(id='/workspace/worktrees/light1/a.py', cluster='light1', label='a.py', deg=2),
        dict(id='/workspace/worktrees/light1/b.py', cluster='light1', label='b.py', deg=2),
        dict(id='/workspace/worktrees/sound1/c.py', cluster='sound1', label='c.py', deg=2),
        dict(id='/workspace/worktrees/sound1/d.py', cluster='sound1', label='d.py', deg=2),
    ]
    links = [
        dict(s='/workspace/worktrees/light1/a.py', t='/workspace/worktrees/light1/b.py'),
        dict(s='/workspace/worktrees/sound1/c.py', t='/workspace/worktrees/sound1/d.py'),
    ]
    if agents is None:
        agents = [
            dict(
                id='a_light',
                family='claude',
                lane='light1',
                lane_id='/workspace/worktrees/light1',
                cwd='/workspace/worktrees/light1',
                target='/workspace/worktrees/light1/a.py',
                status='working',
                state='working',
            ),
            dict(
                id='a_sound',
                family='hermes',
                lane='sound1',
                lane_id='/workspace/worktrees/sound1',
                cwd='/workspace/worktrees/sound1',
                target=None,
                status='idle',
                state='waiting',
            ),
        ]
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


def _fix_layout_positions(scene):
    positions = {
        '/workspace/notes/README.md': [0.0, 0.0, 0.0],
        '/workspace/worktrees/light1/a.py': [-2.8, 0.0, 1.2],
        '/workspace/worktrees/light1/b.py': [-2.0, 0.0, 1.6],
        '/workspace/worktrees/sound1/c.py': [2.2, 0.0, -1.4],
        '/workspace/worktrees/sound1/d.py': [2.8, 0.0, -1.8],
    }
    for path, xyz in positions.items():
        scene.layout.pos[scene.layout.ids[path]] = xyz
    scene.layout.settled = True
    scene.rotation_time = 0.0


def test_top_row_cord_toggles_and_activity_switch_hittest_and_persist(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()
    assert hud.panels['ring_cords'] is True
    assert hud.panels['lane_cords'] is True
    assert hud.activity_mode == 'shuttles'

    hud.update(_scene_payload(), 100.0)
    scale = hud.font_scale
    w, h = 1920 / scale, 1080 / scale
    texts, _rects, hits = hud.layout(w, h, 100.0)
    hud.hit_rows = hits
    joined = ' '.join(t[0] for t in texts)
    assert 'Cords: on' in joined
    assert 'Lane cords: on' in joined
    assert 'Activity: Shuttles | Cord' in joined

    cords_hit = next(hit for hit in hits if hit[4] == 'toggle' and hit[5] == 'ring_cords')
    lane_hit = next(hit for hit in hits if hit[4] == 'toggle' and hit[5] == 'lane_cords')
    act_hit = next(hit for hit in hits if hit[4] == 'activity_mode')

    for box, expected in (
        (cords_hit, ('toggle', 'ring_cords')),
        (lane_hit, ('toggle', 'lane_cords')),
        (act_hit, ('activity_mode', 'toggle')),
    ):
        cx = (box[0] + box[2]) * 0.5 * scale
        cy = (box[1] + box[3]) * 0.5 * scale
        assert hud.item_at(cx, cy) == expected

    # Toggle each control and confirm persistence across a fresh HUD() load.
    hud.toggle_panel('ring_cords')
    hud.toggle_panel('lane_cords')
    hud.toggle_activity_mode()
    assert hud.panels['ring_cords'] is False
    assert hud.panels['lane_cords'] is False
    assert hud.activity_mode == 'cord'

    reloaded = HUD()
    assert reloaded.panels['ring_cords'] is False
    assert reloaded.panels['lane_cords'] is False
    assert reloaded.activity_mode == 'cord'

    texts2, _, _ = reloaded.layout(w, h, 101.0)
    joined2 = ' '.join(t[0] for t in texts2)
    assert 'Cords: off' in joined2
    assert 'Lane cords: off' in joined2
    assert 'Activity: Shuttles | Cord' in joined2

    # Invalid saved activity_mode falls back cleanly to 'shuttles'.
    (tmp_path / 'ui.json').write_text(json.dumps({'activity_mode': 'bogus'}))
    assert HUD().activity_mode == 'shuttles'


def test_ring_cords_toggle_off_draws_no_ring_cords(gl):
    scene = Scene(ring_enabled=True, ring_cords_enabled=True, lane_cords_enabled=False, activity_mode='shuttles')
    scene.update(_scene_payload())
    _fix_layout_positions(scene)
    # Rotate ring segments so the ring cord spans a long visible chord across the ring interior.
    scene.agent_ring.spin.angle = 1.6

    seg = scene.agent_ring.layout()[0]
    g_r = scene.galaxy_radius()
    assert len(scene.agent_ring.umbilicus_mesh(seg, g_r, now_time=1.0, enabled=True)) > 0
    assert len(scene.agent_ring.umbilicus_mesh(seg, g_r, now_time=1.0, enabled=False)) == 0

    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    world_per_px = 2.0 * camera.distance / 320.0
    mesh_on = scene.agent_ring.build_mesh(g_r, epoch=scene.epoch, now_time=scene.time, world_per_px=world_per_px, show_cords=True)
    mesh_off = scene.agent_ring.build_mesh(g_r, epoch=scene.epoch, now_time=scene.time, world_per_px=world_per_px, show_cords=False)
    assert len(mesh_on) > len(mesh_off) > 0

    # Verify via actual OpenGL draw: toggling ring_cords_enabled off removes ring cord vertices & pixels.
    fb = gl.simple_framebuffer((320, 320))
    fb.use()

    scene.ring_cords_enabled = True
    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    verts_on = renderer._last_ring_mesh_verts
    img_on = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()

    scene.ring_cords_enabled = False
    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    verts_off = renderer._last_ring_mesh_verts
    img_off = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()

    assert verts_on > verts_off > 0
    assert verts_on == len(mesh_on)
    assert verts_off == len(mesh_off)
    assert renderer._last_lane_cord_verts == 0
    # Pixels in the cord region disappeared when Cords was toggled off.
    diff = np.abs(img_on.astype(int) - img_off.astype(int)).sum(axis=2)
    assert int(np.count_nonzero(diff > 10)) > 20
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    fb.release()


def test_lane_cords_cluster_anchor_fainter_style_and_toggle_off(gl):
    scene = Scene(ring_enabled=True, ring_cords_enabled=False, lane_cords_enabled=True, activity_mode='shuttles')
    payload = _scene_payload(
        events=[dict(id='ev1', t=1999.0, agent_id='a_light', op='write', path='/workspace/worktrees/sound1/c.py')],
        ts=2000.0,
    )
    scene.update(payload)
    _fix_layout_positions(scene)

    centroids = scene.cluster_centroids_xz()
    # a_light is actively working in sound1 (via recent write event) -> uses sound1 cluster centroid!
    # a_sound has no working files -> falls back to its lane_id cluster (sound1 centroid).
    np.testing.assert_allclose(centroids['sound1'], [2.5, -1.6], atol=1e-5)
    np.testing.assert_allclose(centroids['light1'], [-2.4, 1.4], atol=1e-5)

    targets = scene.cord_targets(rotation_time=0.0)
    assert set(targets) == {'a_light', 'a_sound'}
    assert all(spec['mode'] == 'lane' and spec['work_blend'] == 0.0 for spec in targets.values())
    np.testing.assert_allclose(targets['a_light']['target_xz'], centroids['sound1'], atol=1e-5)
    np.testing.assert_allclose(targets['a_sound']['target_xz'], centroids['sound1'], atol=1e-5)

    # An agent with no recent events falls back to lane_id/cwd cluster centroid.
    scene2 = Scene(ring_enabled=True, ring_cords_enabled=True, lane_cords_enabled=True, activity_mode='shuttles')
    scene2.update(_scene_payload(agents=[
        dict(
            id='a_cwd',
            family='agy',
            lane='light1',
            lane_id=None,
            cwd='/workspace/worktrees/light1',
            target=None,
            status='working',
            state='working',
        ),
    ]))
    _fix_layout_positions(scene2)
    t2 = scene2.cord_targets(rotation_time=0.0)
    np.testing.assert_allclose(t2['a_cwd']['target_xz'], [-2.4, 1.4], atol=1e-5)

    # Lane cord is fainter than the ring cord for the same active agent, and gently sways over time.
    seg = scene2.agent_ring.layout()[0]
    g_r = scene2.galaxy_radius()
    bubble_xz = scene2.flat_agent_positions()['a_cwd'][[0, 2]]
    ring_cord_mesh = scene2.agent_ring.umbilicus_mesh(seg, g_r, now_time=1.0)
    lane_cord_mesh = scene2.agent_ring.lane_cord_mesh('a_cwd', seg.agent, bubble_xz, t2['a_cwd']['target_xz'], now_time=1.0)
    assert len(lane_cord_mesh) > 0
    assert float(lane_cord_mesh[:, 5].mean()) < float(ring_cord_mesh[:, 5].mean())

    pts_t0 = scene2.agent_ring.lane_cord_points('a_cwd', bubble_xz, t2['a_cwd']['target_xz'], now_time=0.0)
    pts_t1 = scene2.agent_ring.lane_cord_points('a_cwd', bubble_xz, t2['a_cwd']['target_xz'], now_time=1.2)
    np.testing.assert_allclose(pts_t0[0], bubble_xz, atol=1e-4)
    np.testing.assert_allclose(pts_t0[-1], t2['a_cwd']['target_xz'], atol=1e-4)
    assert float(np.linalg.norm(pts_t1[10] - pts_t0[10])) > 0.01

    # Lane cords toggle OFF -> zero lane cords returned and zero lane cord vertices/pixels drawn.
    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    fb = gl.simple_framebuffer((320, 320))
    fb.use()

    scene.lane_cords_enabled = True
    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    assert renderer._last_lane_cord_verts > 0
    img_on = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()

    scene.lane_cords_enabled = False
    assert scene.cord_targets(rotation_time=0.0) == {}
    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    assert renderer._last_lane_cord_verts == 0
    img_off = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()

    diff = np.abs(img_on.astype(int) - img_off.astype(int)).sum(axis=2)
    assert int(np.count_nonzero(diff > 5)) > 15
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    fb.release()


def test_lane_cords_resolve_real_live_snapshot_agents():
    snap_path = Path(__file__).resolve().parent / 'live_snapshot.json'
    raw = json.loads(snap_path.read_text())
    scene = Scene(ring_enabled=True, lane_cords_enabled=True, activity_mode='shuttles')
    scene.update(raw)
    targets = scene.cord_targets(rotation_time=0.0)
    # Every agent in the live snapshot resolves cleanly to a finite galaxy cluster anchor.
    assert len(targets) == len(scene.data['agents'])
    for spec in targets.values():
        assert np.all(np.isfinite(spec['target_xz']))


def test_activity_mode_shuttles_vs_cord_and_magnetic_glide_pulse_idle(gl):
    file_a = '/workspace/worktrees/light1/a.py'
    file_b = '/workspace/worktrees/sound1/d.py'
    payload = _scene_payload(
        events=[dict(id='rw1', t=1999.5, agent_id='a_light', op='write', path=file_a)],
        ts=2000.0,
    )
    scene = Scene(ring_enabled=False, ring_cords_enabled=False, lane_cords_enabled=False, activity_mode='shuttles')
    scene.update(payload)
    _fix_layout_positions(scene)
    scene.time = 1.0

    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    fb = gl.simple_framebuffer((320, 320))
    fb.use()

    # 1) Shuttles mode: draws shuttles and NO work cord.
    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    assert renderer._last_shuttles_drawn is True
    assert renderer._bead_count > 0
    assert renderer._last_lane_cord_verts == 0
    assert scene.cord_targets(rotation_time=0.0) == {}
    img_shuttles = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()

    # 2) Cord mode: draws NO shuttles and ONE live cord per active agent anchored at its current file.
    scene.activity_mode = 'cord'
    targets = scene.cord_targets(rotation_time=0.0)
    # a_light is active on file_a; a_sound is idle and lane_cords_enabled is False -> only a_light draws.
    assert list(targets.keys()) == ['a_light']
    assert targets['a_light']['mode'] == 'work'
    assert targets['a_light']['target_path'] == file_a
    np.testing.assert_allclose(targets['a_light']['target_xz'], [-2.8, 1.2], atol=1e-5)

    # With two active agents working on different files, Cord mode gives exactly one cord per active agent.
    two_active = Scene(ring_enabled=False, ring_cords_enabled=False, lane_cords_enabled=False, activity_mode='cord')
    two_active.update(_scene_payload(
        agents=[
            dict(id='w1', family='claude', lane='light1', lane_id='/workspace/worktrees/light1',
                 cwd='/workspace/worktrees/light1', target=file_a, status='working', state='working'),
            dict(id='w2', family='hermes', lane='sound1', lane_id='/workspace/worktrees/sound1',
                 cwd='/workspace/worktrees/sound1', target=file_b, status='working', state='working'),
        ],
        events=[
            dict(id='e_w1', t=1999.5, agent_id='w1', op='read', path=file_a),
            dict(id='e_w2', t=1999.7, agent_id='w2', op='write', path=file_b),
        ],
        ts=2000.0,
    ))
    _fix_layout_positions(two_active)
    two_targets = two_active.cord_targets(rotation_time=0.0)
    assert set(two_targets) == {'w1', 'w2'}
    assert two_targets['w1']['mode'] == 'work' and two_targets['w1']['target_path'] == file_a
    assert two_targets['w2']['mode'] == 'work' and two_targets['w2']['target_path'] == file_b
    np.testing.assert_allclose(two_targets['w1']['target_xz'], [-2.8, 1.2], atol=1e-5)
    np.testing.assert_allclose(two_targets['w2']['target_xz'], [2.8, -1.8], atol=1e-5)

    # Rotation parity: galaxy rotation rotates the file anchor identically to the node shader.
    rot_targets = scene.cord_targets(rotation_time=40.0)
    np.testing.assert_allclose(rot_targets['a_light']['target_xz'], rotate_xz([-2.8, 1.2], 40.0), atol=1e-5)

    fb.clear(0.0, 0.0, 0.0, 1.0)
    renderer.draw(scene, camera, 320, 320)
    assert renderer._last_shuttles_drawn is False
    assert renderer._last_lane_cord_verts > 0
    img_cord = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3).copy()
    assert not np.array_equal(img_shuttles, img_cord)

    # 3) Smooth magnetic glide when active agent moves to file_b, plus brightening on fresh read/write!
    scene.lane_cords_enabled = True
    # Let previous rw_boost settle before triggering a fresh read on file_b.
    for _ in range(30):
        scene.step(0.1, spin=False)
    before_mesh = scene.agent_ring.build_lane_cords_mesh(
        {aid: p[[0, 2]] for aid, p in scene.flat_agent_positions().items()},
        scene.cord_targets(rotation_time=0.0),
        scene._live_agents_map(),
        now_time=scene.time,
    )
    before_alpha_mean = float(before_mesh[:, 5].mean())

    payload2 = _scene_payload(
        events=[
            dict(id='rw1', t=1999.5, agent_id='a_light', op='write', path=file_a),
            dict(id='rw2', t=2002.9, agent_id='a_light', op='read', path=file_b),
        ],
        ts=2003.0,
    )
    scene.update(payload2)
    _fix_layout_positions(scene)

    # Immediately after switching to file_b, the cord starts gliding from file_a (not teleporting).
    start_pos = scene.cord_targets(rotation_time=0.0)['a_light']['target_xz'].copy()
    np.testing.assert_allclose(start_pos, [-2.8, 1.2], atol=1e-4)

    # Fresh read triggers rw_boost + pulse -> work cord brightens!
    scene.step(0.1, spin=False)
    mid_spec = scene.cord_targets(rotation_time=0.0)['a_light']
    mid_pos = mid_spec['target_xz']
    assert mid_spec['rw_boost'] > 0.5
    dist_total = float(np.linalg.norm(np.array([2.8, -1.8]) - np.array([-2.8, 1.2])))
    dist_from_a = float(np.linalg.norm(mid_pos - np.array([-2.8, 1.2])))
    dist_to_b = float(np.linalg.norm(mid_pos - np.array([2.8, -1.8])))
    assert 0.05 * dist_total < dist_from_a < 0.95 * dist_total
    assert dist_to_b < dist_total

    pulsed_mesh = scene.agent_ring.build_lane_cords_mesh(
        {aid: p[[0, 2]] for aid, p in scene.flat_agent_positions().items()},
        {'a_light': mid_spec},
        scene._live_agents_map(),
        now_time=scene.time,
    )
    assert float(pulsed_mesh[:, 5].mean()) > before_alpha_mean

    # After stepping further, it magnetically settles right onto file_b.
    for _ in range(30):
        scene.step(0.08, spin=False)
    settled_pos = scene.cord_targets(rotation_time=0.0)['a_light']['target_xz']
    np.testing.assert_allclose(settled_pos, [2.8, -1.8], atol=1e-3)

    # 4) Agent goes idle -> glides and dims back to its lane cluster centroid (item 2 as idle anchor).
    active_work_mesh = scene.agent_ring.build_lane_cords_mesh(
        {aid: p[[0, 2]] for aid, p in scene.flat_agent_positions().items()},
        {'a_light': scene.cord_targets(rotation_time=0.0)['a_light']},
        scene._live_agents_map(),
        now_time=scene.time,
    )
    idle_agents = [
        dict(
            id='a_light',
            family='claude',
            lane='light1',
            lane_id='/workspace/worktrees/light1',
            cwd='/workspace/worktrees/light1',
            target=file_b,
            status='idle',
            state='waiting',
        ),
        dict(
            id='a_sound',
            family='hermes',
            lane='sound1',
            lane_id='/workspace/worktrees/sound1',
            cwd='/workspace/worktrees/sound1',
            target=None,
            status='idle',
            state='waiting',
        ),
    ]
    scene.update(_scene_payload(agents=idle_agents, events=[], ts=2006.0))
    _fix_layout_positions(scene)
    for _ in range(40):
        scene.step(0.08, spin=False)

    idle_spec = scene.cord_targets(rotation_time=0.0)['a_light']
    assert idle_spec['mode'] == 'lane'
    assert idle_spec['work_blend'] < 0.05
    # Idle anchor is its lane cluster centroid (sound1 because its recent work file was in sound1).
    expected_lane_anchor = scene.agent_lane_anchor_xz('a_light', idle_agents[0])
    np.testing.assert_allclose(idle_spec['target_xz'], expected_lane_anchor, atol=1e-3)

    idle_mesh = scene.agent_ring.build_lane_cords_mesh(
        {aid: p[[0, 2]] for aid, p in scene.flat_agent_positions().items()},
        {'a_light': idle_spec},
        scene._live_agents_map(),
        now_time=scene.time,
    )
    assert float(idle_mesh[:, 5].mean()) < float(active_work_mesh[:, 5].mean()) * 0.6

    # And with lane_cords_enabled=False, idle fallback cord is not drawn at all.
    scene.lane_cords_enabled = False
    assert 'a_light' not in scene.cord_targets(rotation_time=0.0)
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    fb.release()


def test_desktop_clicks_toggle_cords_and_flip_activity_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    payload = _scene_payload()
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
        def draw(self, scene, *args, **kwargs):
            captured['last_scene'] = scene
        def release(self): pass

    class FakeHUDCache:
        def __init__(self, ctx):
            self.updated = -float('inf')
        def draw(self, *args, **kwargs): pass

    class FakeMapLabels:
        def update(self, *args, **kwargs): pass
        def draw(self): pass

    class FakePoller:
        def __init__(self, url, fixture):
            self.messages = queue.Queue()
            self.stop = threading.Event()
            captured['poller'] = self

    scheduled = {}
    def fake_schedule(cb, interval): scheduled[cb.__name__] = cb
    def fake_unschedule(cb): scheduled.pop(cb.__name__, None)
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
        hud = captured['hud']
        scene = captured['scene']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)

        assert scene.ring_cords_enabled is True
        assert scene.lane_cords_enabled is True
        assert scene.activity_mode == 'shuttles'

        _, _, hits = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.0)
        hud.hit_rows = hits

        def click_hit(kind, ident=None):
            h = next(item for item in hits if item[4] == kind and (ident is None or item[5] == ident))
            cx = (h[0] + h[2]) * 0.5 * hud.font_scale
            cy = (h[1] + h[3]) * 0.5 * hud.font_scale
            window.handlers['on_mouse_press'](cx, cy, mouse.LEFT, 0)

        click_hit('toggle', 'ring_cords')
        assert hud.panels['ring_cords'] is False
        assert scene.ring_cords_enabled is False

        click_hit('toggle', 'lane_cords')
        assert hud.panels['lane_cords'] is False
        assert scene.lane_cords_enabled is False

        click_hit('activity_mode')
        assert hud.activity_mode == 'cord'
        assert scene.activity_mode == 'cord'

        click_hit('activity_mode')
        assert hud.activity_mode == 'shuttles'
        assert scene.activity_mode == 'shuttles'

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
    monkeypatch.setattr(brain_native, 'Scene', make_scene)
    monkeypatch.setattr(brain_native, 'HUD', make_hud)

    brain_native.desktop(SimpleNamespace(url='', fixture=None))


def test_legacy_persisted_cord_resets_to_shuttles_default_and_draws_live_shuttles(tmp_path, monkeypatch, gl):
    import moderngl

    ui_file = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: ui_file))

    # Simulate legacy persisted ui.json stuck in Cord mode (before activity_mode_version).
    ui_file.write_text(json.dumps({
        'hud_font_size': 13.0,
        'panels': {'left': True, 'board': False, 'right': False, 'ring': True, 'ring_cords': True, 'lane_cords': True},
        'activity_mode': 'cord',
        'ring_temp': 0,
    }))
    hud = HUD()
    assert hud.activity_mode == 'shuttles'
    assert hud.ring_temp == 0

    # Explicit user switch to Cord persists under the current version, and switching back restores Shuttles.
    hud.toggle_activity_mode()
    assert hud.activity_mode == 'cord'
    assert HUD().activity_mode == 'cord'
    hud.toggle_activity_mode()
    assert hud.activity_mode == 'shuttles'
    assert HUD().activity_mode == 'shuttles'

    # In Shuttles mode with the wiggly ring (ring_temp=0) and live read/write events,
    # both read and write shuttles are produced and drawn visibly onto the framebuffer.
    file_a = '/workspace/worktrees/light1/a.py'
    file_b = '/workspace/worktrees/sound1/c.py'
    payload = _scene_payload(
        events=[
            dict(id='live_read', t=1999.2, agent_id='a_light', op='read', path=file_a),
            dict(id='live_write', t=1999.6, agent_id='a_light', op='write', path=file_b),
        ],
        ts=2000.0,
    )
    scene = Scene(
        ring_enabled=True,
        ring_cords_enabled=True,
        lane_cords_enabled=True,
        activity_mode=hud.activity_mode,
        ring_temp=hud.ring_temp,
    )
    scene.update(payload)
    _fix_layout_positions(scene)
    scene.step(0.1, spin=True)

    beads = scene.bead_vertices()
    assert len(beads) == 2
    assert set(beads[:, 4].tolist()) == {0.0, 1.0}  # both read (0) and write (1) shuttles

    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    fb = gl.simple_framebuffer((320, 320))
    fb.use()
    try:
        fb.clear(0.0, 0.0, 0.0, 1.0)
        renderer.draw(scene, camera, 320, 320)
        assert renderer._last_shuttles_drawn is True
        assert renderer._bead_count == 2
        # Isolate shuttle bead render pass to confirm bright visible shuttle pixels are drawn.
        fb.clear(0.0, 0.0, 0.0, 1.0)
        renderer.endpoints.use(0)
        renderer.bead_vao.render(moderngl.POINTS, vertices=renderer._bead_count, instances=4)
        bead_img = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(320, 320, 3)
        assert int(np.count_nonzero(bead_img.sum(axis=2) > 40)) > 20
        assert int(bead_img.max()) > 180
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()
