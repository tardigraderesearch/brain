"""Mission Control panels: geometry, collapse/persistence, board, needs, log, details."""
import json

from hud import HUD
from test_readability import panel_fixture

NOW = 1796100000.


def mission_fixture():
    data = panel_fixture(20)
    lane = '/workspace/worktrees/'
    cards = []
    for i, column in enumerate(['working', 'waiting', 'review', 'review', 'merge-ready', 'merged', 'queued']):
        name = f'lane{i}'
        cards.append(dict(id=name, path=lane + name, column=column, why=f'why {i}', task=f'Task for {name}',
                          brief=f'briefs-{name}-1.md', agent=dict(id='claude:392354c4', family='claude',
                                                                 model='claude-opus-5-5', action='Editing aim.cpp', state='working') if i == 0 else None,
                          workers=1 if i == 0 else 0, branch=f'lane/{name}', ahead=i,
                          commits=[dict(sha='a' * 40, short='a' * 10, t=NOW - 600, subject=f'{name}: subject')] if i else [],
                          last=dict(sha='a' * 40, short='a' * 10, t=NOW - 600, subject=f'{name}: subject'),
                          handback=dict(file=f'q-{name}.md', t=NOW - 900, title=f'q-{name}', line='first line',
                                        asks=['Continue after death?'], done=False, empty=False) if i == 2 else None,
                          verdict=dict(word='MERGE AFTER FIXES', reason='gate hides stalls', blockers=1) if i == 3 else None,
                          disk_gb=1.7 if i == 1 else None, admit=[]))
    data['mission'] = dict(
        columns=[dict(id=c, title=c.upper()) for c in ('queued', 'working', 'waiting', 'review', 'merge-ready', 'merged')],
        worktrees=cards, trunk=dict(ahead_main=50, last=dict(subject='ROADMAP polish', t=NOW - 3600), commits=[]),
        machine=dict(budget=dict(total=91.9, free_ram=11.3, reserved=56, free_vram=1.4, vram_used=4.9, vram_reserved=23),
                     rows=[dict(state='RUN', name='lane0', kind='render-worker', prio=0, ram_gb=40, vram_gb=23, now_gb=14.2, seconds=59),
                           dict(state='WAIT', name='lane1', kind='build', prio=2, ram_gb=16, vram_gb=0, seconds=50,
                                reason='need 16 GB RAM/0 GB VRAM, free 11.3/1.4')],
                     disk=dict(home=dict(free_gb=495), data=dict(free_gb=153)), error=None),
        needs=[dict(id='verdict:lane3:MERGE AFTER FIXES', t=NOW - 3600, kind='verdict', level='warn', lane='lane3',
                    text='lane3: MERGE AFTER FIXES · 1 blocker', detail='gate hides stalls'),
               dict(id='job:1', t=NOW - 60, kind='job', level='fail', text='Viewer · Acceptance failed', agent_id='w01')],
        log=[dict(t=NOW - 60 * i, kind='commit', level='ok', lane='lane2', text=f'Committed on lane2 · change {i}') for i in range(60)],
        cost=dict(plans=[dict(id='claude', label='Claude', week_used=81, reset_in_h=6, per_hour=2.2, hours_left=8.6, before_reset=False),
                         dict(id='codex', label='Codex', week_used=81, reset_in_h=114, per_hour=.3, hours_left=59, before_reset=True),
                         dict(id='agy', label='Antigravity', week_used=None, note='not exposed')],
                  tokens=[dict(id='claude:392354c4', family='claude', model='claude-opus-5-5', lane='Brain',
                               tokens={'in': 1200, 'out': 45000, 'cache_read': 3_400_000})]))
    data['agents'][0].update(model='claude-opus-5-5', tokens={'in': 1200, 'out': 45000, 'cache_read': 3_400_000})
    data['events'] = [dict(t=NOW - 9, agent_id='claude:392354c4', op='read', path='/workspace/brain/mission.py'),
                      dict(t=NOW - 5, agent_id='claude:392354c4', op='write', path='/workspace/brain/hud.py')]
    return data


def make(tmp_path, monkeypatch, **prefs):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    if prefs:
        (tmp_path / 'ui.json').write_text(json.dumps(prefs))
    hud = HUD()
    hud.update(mission_fixture(), 100.)
    return hud


def test_4k_geometry_shows_every_panel_and_map_between(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch)
    hud.panels['right'] = True
    for w, h in ((3840, 2160), (2880, 1620)):
        geo = hud.geometry(w, h)
        assert geo['left'] and geo['board'] and geo['right'] and not geo['hidden']
        mx, my, mw, mh = geo['map']
        assert mx == geo['left'][2] and my == geo['board'][3] and mx + mw == geo['right']
        assert mw >= 320 and mh >= 260
        assert hud.in_map(mx + 5, my + 5, w, h) and not hud.in_map(mx - 5, my + 5, w, h)


def test_small_window_hides_extra_panels_keeps_old_right_panel(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch, hud_font_size=12)
    hud.panels['right'] = True
    geo = hud.geometry(1280, 800)
    assert geo['left'] is None and geo['board'] is None and set(geo['hidden']) == {'left', 'board'}
    texts, _rects, _hits = hud.layout(1280 / hud.font_scale, 800 / hud.font_scale, 100.)
    words = [t[0] for t in texts]
    assert any(w.startswith('NEEDS YOU') for w in words) and 'Left: no room' in ' '.join(words)


def test_panels_collapse_and_persist(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch, hud_font_size=12)
    assert hud.panels == dict(left=True, board=True, right=False, ring=True, ring_cords=True, lane_cords=True)
    hud.toggle_panel('right')
    full = hud.map_rect(1920, 1080)
    hud.toggle_panel('left'); hud.toggle_panel('board')
    assert HUD().panels == dict(left=False, board=False, right=True, ring=True, ring_cords=True, lane_cords=True)
    assert hud.map_rect(1920, 1080)[2] > full[2] and hud.map_rect(1920, 1080)[1] == 0
    hud.toggle_panel('right')
    assert hud.map_rect(1920, 1080) == (0., 0., 1920, 1080)
    texts, _rects, hits = hud.layout(1920 / hud.font_scale, 1080 / hud.font_scale, 100.)
    assert {h[5] for h in hits if h[4] == 'toggle'} == {'left', 'board', 'right', 'ring', 'ring_cords', 'lane_cords'}
    assert not any(h[4] == 'agent' for h in hits)
    (tmp_path / 'ui.json').write_text('{"panels": {"left": "yes", "board": false, "right": true, "bogus": true}}')
    assert HUD().panels == dict(left=True, board=False, right=False, ring=True, ring_cords=True, lane_cords=True)
    (tmp_path / 'ui.json').write_text('{"panels": {"left": "yes", "board": false, "right": true, "ring": false, "bogus": true}}')
    assert HUD().panels == dict(left=True, board=False, right=True, ring=False, ring_cords=True, lane_cords=True)


def test_board_left_panel_and_details_at_4k(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch, hud_font_size=12)
    hud.panels['right'] = True
    w, h = 3840 / hud.font_scale, 2160 / hud.font_scale
    texts, _rects, hits = hud.layout(w, h, 100.)
    words = [t[0] for t in texts]
    joined = '\n'.join(words)
    for header in ('MACHINE', 'COST · plan week used, burn per hour', 'NEEDS YOU · 2', 'WORKING · 1',
                   'WAITING · 3', 'QUEUED · 1', 'AGENTS · 20'):
        assert header in words, header
    assert not any(w.startswith(('MERGE-READY ·', 'MERGED ·', 'REVIEW ·')) for w in words)
    assert 'RAM gate: 11.3 GB free of 92' in joined
    assert any(w.startswith('WAIT lane1 · build · 50s · need 16 GB') for w in words)
    assert any(w.startswith('Claude 81% · resets in 6.0h · +2.2%/h · lasts 9h') for w in words)
    assert any(w.startswith('Codex 81% · resets in 114.0h · +0.3%/h · RUNS OUT in 59h') for w in words)
    assert any('1k in · 45k out · 3.4M cached' in w for w in words)
    assert any(w.startswith('MERGE AFTER FIXES · 1 blocker · gate hides stalls') for w in words)
    assert any(w.startswith('Claude · opus-5-5: Editing aim.cpp') for w in words)
    assert not any(w.startswith('JUST LANDED') for w in words)      # landings live in the activity log
    log = [w for w in words if 'Committed on lane2 · change' in w]
    assert log and log[0].endswith('change 0')                        # newest first
    # Needs failures first; acking hides one.
    needs = [h for h in hits if h[4] == 'ack']
    assert needs[0][5] == 'verdict:lane3:MERGE AFTER FIXES' or needs[0][5] == 'job:1'
    hud.acked.add('job:1')
    assert 'NEEDS YOU · 1' in [t[0] for t in hud.layout(w, h, 100.)[0]]
    # Lane click -> lane details; agent selection -> full agent details.
    lane = next(hh for hh in hits if hh[4] == 'lane' and hh[5] == 'lane3')
    hud.hit_rows = hits
    assert hud.lane_at((lane[0] + 5) * hud.font_scale, (lane[1] + 5) * hud.font_scale) == 'lane3'
    hud.selected_lane = 'lane3'
    words = [t[0] for t in hud.layout(w, h, 100.)[0]]
    assert any(w.startswith('Review: MERGE AFTER FIXES · gate hides stalls') for w in words)
    assert any(w.startswith('Branch lane/lane3 · 3 commits ahead of review') for w in words)
    words = [t[0] for t in hud.layout(w, h, 100., selected='claude:392354c4')[0]]
    assert any(w.startswith('Model: Claude · claude-opus-5-5 · 1k in · 45k out') for w in words)
    assert any(w.startswith('Files: wrote hud.py, read mission.py') for w in words)
    assert any(w.startswith('Clocks: 12m on task') for w in words)


def test_without_mission_data_panels_say_so(tmp_path, monkeypatch):
    hud = make(tmp_path, monkeypatch)
    data = mission_fixture(); data.pop('mission')
    hud.update(data, 101.)
    words = [t[0] for t in hud.layout(1920 / hud.font_scale, 1080 / hud.font_scale, 101.)[0]]
    assert any('waiting for server data' in w for w in words)
