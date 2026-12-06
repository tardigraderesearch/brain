from hud import fit
"""Readable zoom and bounded map text, without opening a desktop window."""
import json
from pathlib import Path

import numpy as np

from brain_native import rotated
from hud import HUD
from map_labels import MapLabels
from model import Scene
from render import Camera2D


def test_labels_zoom_culling_and_activity_order():
    scene = Scene()
    data = json.loads(Path(__file__).with_name('fixture_min.json').read_text())
    scene.update(data)
    scene.time = 1  # arrival has reached the ring
    scene.rotation_time = 0
    camera = Camera2D()
    camera.fit(scene.layout.pos, 1.6)
    names = {a.get('label', a['id']) for a in scene.data['agents']}
    fit = MapLabels.rows(scene, camera, 1280, 800, 2)
    assert not [row for row in fit if row[0] in names]          # no ordinary worker names at fit
    some = scene.data['agents'][0]['id']
    picked = MapLabels.rows(scene, camera, 1280, 800, 2, selected=some)
    assert len(picked) == len(fit) + 1 and all(row[3] >= 12 for row in picked)
    flagged = dict(scene.ring_agents[some][0], needs_you=True)
    scene.ring_agents[some] = (flagged,) + scene.ring_agents[some][1:]
    rows = MapLabels.rows(scene, camera, 1280, 800, 2, selected=some)
    assert sum(1 for row in rows if (flagged.get('task') or flagged.get('label', some)) in row[0]) == 1
    camera.distance /= 4
    rows = MapLabels.rows(scene, camera, 1280, 800, 2)
    names = {Path(n['id']).name for n in scene.data['nodes']}
    files = [row for row in rows if row[0] in names]
    assert 0 < len(files) <= 150
    assert all(0 <= row[1] - 8 <= 1280 and 0 <= row[2] - 4 <= 800 for row in files)
    camera.target[:] = [1000, 0, 1000]
    assert MapLabels.rows(scene, camera, 1280, 800, 2) == []


def test_map_work_throttled_until_view_changes():
    labels = MapLabels.__new__(MapLabels)
    labels.signature = None
    labels.updated = -float('inf')
    labels.labels = []
    camera = Camera2D()
    # Disabled update exercises the gate without allocating any GL text.
    assert labels.update(None, camera, 800, 600, 1, 0, False)
    assert not labels.update(None, camera, 800, 600, 1, .49, False)
    assert labels.update(None, camera, 800, 600, 1, .5, False)
    camera.pan(1, 0, 600)
    assert labels.update(None, camera, 800, 600, 1, .51, False)


def test_hud_font_persists_and_preserves_other_preferences(tmp_path, monkeypatch):
    path = tmp_path / 'ui.json'
    path.write_text('{"other": true}')
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: path))
    hud = HUD()
    assert hud.font_size == 18
    hud.change_font(1)
    assert HUD().font_size == 19
    assert json.loads(path.read_text())['other']
    hud.change_font(100)
    assert HUD().font_size == 24
    path.write_text('{broken')
    assert HUD().font_size == 18


def test_agent_and_bead_raster_clamps(gl):
    from render import Renderer
    import moderngl
    scene = Scene()
    scene.update(dict(nodes=[dict(id='/a', cluster='vault')],
                      agents=[dict(id='a', family='hermes')],
                      events=[dict(id='e', t=1, agent_id='a', path='/a', op='read')]))
    scene.layout.pos[:] = 0
    scene.flat_agent_positions = lambda: {'a': np.zeros(3)}
    scene.time = 1
    renderer, camera = Renderer(gl), Camera2D()
    fb = gl.simple_framebuffer((128, 128)); fb.use()
    bead_counts = []
    for zoom, agent_size, bead_max_d in ((.1, 4, 8), (1, 5, 12), (4, 20, 18), (20, 28, 18)):
        camera.distance = camera.fit_distance / zoom
        renderer.draw(scene, camera, 128, 128)
        fb.clear()
        renderer.agents.draw()
        pixels = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
        assert np.count_nonzero(pixels.max(axis=2) > 100) == agent_size ** 2

        # Main shuttle beads are smooth anti-aliased round orbs clamped smoothly with zoom.
        fb.clear()
        renderer.bead_vao.render(moderngl.POINTS, vertices=1)
        bpix = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
        lit = bpix.max(axis=2) > 10
        ys, xs = np.where(lit)
        assert len(xs) > 0
        span_x = int(xs.max()) - int(xs.min()) + 1
        span_y = int(ys.max()) - int(ys.min()) + 1
        assert span_x <= bead_max_d and span_y <= bead_max_d
        assert int(np.count_nonzero(lit)) < span_x * span_y  # round, not a solid square
        bead_counts.append(int(np.count_nonzero(lit)))
    assert bead_counts[0] < bead_counts[1] < bead_counts[2] == bead_counts[3]


def test_unreal_pause_preference(tmp_path, monkeypatch):
    path = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: path))
    hud = HUD()
    assert not hud.pause_during_unreal_tests
    hud.toggle_unreal_pause()
    assert HUD().pause_during_unreal_tests
    hud.change_font(1)
    assert HUD().pause_during_unreal_tests
    hud.toggle_unreal_pause()
    assert not HUD().pause_during_unreal_tests
    assert HUD().font_size == 19
    for value in ('{broken', '[]', '{"pause_during_unreal_tests": "false"}'):
        path.write_text(value)
        assert not HUD().pause_during_unreal_tests
    for size in (9, 12, 24):
        hud.font_size = size
        scale = hud.font_scale
        assert hud.pause_at(25 * scale, 800 - 88 * scale, 800)
        assert not hud.pause_at(25 * scale, 800 - 110 * scale, 800)


def panel_fixture(workers=70):
    """Four families from the collectors' real shapes, expanded to 70 workers."""
    now = 1796100000.
    workspaces = [('move1', '/w/wt/move1'), ('terrain1', '/w/wt/terrain1'),
                  ('review', '/w/wt/review'), ('main', '/w/wt/main'),
                  ('Brain', '/w/brain'), ('Unknown lane', None)]
    families = ['claude', 'gpt', 'hermes', 'agy']
    agents = [dict(id='claude:392354c4', family='claude', lane='Brain', lane_id='/w/brain',
                   task='Brain readable rows', action='Survey repo layout and doc sizes', state='waiting',
                   needs_you=True, state_reason='asked you a question', task_started=now - 720,
                   last_evidence=now - 8, status='idle', label='CLAUDE · brain')]
    long_title = 'A deliberately long task title that will not fit in one panel row ' * 2
    for i in range(workers - 1):
        lane, lane_id = workspaces[i % len(workspaces)]
        agents.append(dict(id=f'w{i:02}', family=families[i % 4], lane=lane, lane_id=lane_id,
                           task=long_title if i == 4 else f'Task {i}', action=f'Editing file_{i}.py',
                           state='working', status='working', task_started=now - 60 * i,
                           last_evidence=now - i, label=f'L{i}'))
    receipts = [dict(id='job:20261130-203648', t=now - 120, kind='job', level='ok',
                     text='Two removals in the native Brain viewer · 13 files changed · checks passed'),
                dict(id='job:20261130-200149', t=now - 300, kind='job', level='fail',
                     text='Native Brain viewer, 2D mode · Acceptance failed · exit 1 · 12 files changed')]
    needs = [dict(id='job:20261130-200149', t=now - 300, kind='job', agent_id=None,
                  text=receipts[1]['text'], lane_id='/w/brain'),
             dict(id='ask:claude:392354c4', t=now - 8, kind='ask', agent_id='claude:392354c4',
                  text='asked you a question', lane_id='/w/brain')]
    usage = dict(claude=dict(week_used=74), codex=dict(week_used=80))
    return dict(ts=now, agents=agents, receipts=receipts, needs_you=needs, built=[], events=[], usage=usage)


def test_panel_order_capacity_clocks_and_details(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()                                   # 18 pt default
    hud.panels['right'] = True
    data = panel_fixture()
    data['needs_you'] = data['needs_you'][:1]     # one attention row, one landing, details closed
    hud.update(data, 100.)
    width, height = 1280 / hud.font_scale, 800 / hud.font_scale
    texts, rects, hits = hud.layout(width, height, 100.)
    words = [t[0] for t in texts]
    attention = next(i for i, w in enumerate(words) if 'Acceptance failed' in w)
    landed = next(i for i, w in enumerate(words) if 'checks passed' in w)
    assert words.index('NEEDS YOU · 1') < attention < words.index('JUST LANDED') < landed
    assert sum(1 for h in hits if h[4] == 'agent') >= 2  # larger performance tiles scroll
    assert any('CLAUDE · brain · Brain' in w for w in words)
    assert any('Survey repo layout' in w for w in words)
    assert not any(w.startswith('L4 ') for w in words)                     # no 21-char label slicing
    long = fit('A deliberately long task title that will not fit in one panel row', 100, 9)
    assert long.endswith('…')                                              # ellipsized to the width...
    hud.hover = 'w04'
    texts, _rects, _hits = hud.layout(width, height, 100.)
    assert any('A deliberately long task title that will not fit in one panel row' in t[0] for t in texts)


def test_row_clicks_after_scroll_ack_and_changed_files_clear(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()
    hud.panels['right'] = True
    data = panel_fixture()
    hud.update(data, 100.)
    width, height = 1280 / hud.font_scale, 800 / hud.font_scale
    hud.offset = 20
    _texts, _rects, hits = hud.layout(width, height, 100.)
    hud.hit_rows = hits
    row = next(h for h in hits if h[4] == 'agent')
    first_visible = ('agent',) + hud.agent_rows(100.)[20]
    x, y = (row[0] + 40) * hud.font_scale, (row[1] + 10) * hud.font_scale
    assert hud.agent_at(x, y) == first_visible[1]['id']
    ack = next(h for h in hits if h[4] == 'ack')
    assert hud.item_at((ack[0] + 5) * hud.font_scale, (ack[1] + 5) * hud.font_scale) == ('ack', ack[5])
    hud.acked.add(ack[5])
    assert ack[5] not in [p['id'] for p in hud.attention()]
    change = dict(path='/w/brain/a.py', agent_id='w01', first_t=1, last_t=2, exists=True)
    hud.update(dict(data, built=[change]), 101.)
    assert len(hud.built_rows(101.)) == 1
    hud.update(dict(data, built=[]), 102.)
    assert hud.built_rows(102.) == []


def test_panel_sizes_and_narrow_list_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    for size, w, h, ratio in ((9, 1280, 800, 1), (24, 1280, 800, 1), (12, 3840, 2160, 2), (12, 700, 800, 1)):
        hud = HUD(); hud.font_size = size; hud.pixel_ratio = ratio
        hud.panels['right'] = True
        hud.update(panel_fixture(), 100.)
        texts, _rects, hits = hud.layout(w / hud.font_scale, h / hud.font_scale, 100.)
        assert any(hit[4] == 'agent' for hit in hits) and texts
        left = hud.panel_left(w)
        assert left >= 320
        assert w - left == min(hud.panel_width, w - 320)
