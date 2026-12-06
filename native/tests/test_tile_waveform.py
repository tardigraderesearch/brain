from hud import activity_values, sparkline_rects


def test_waveform_uses_evidence_and_ages_when_feed_stops():
    a = dict(state='working', activity=dict(start=0, step=4, values=[0, 1, 0, 2] + [0] * 26))
    assert max(activity_values(a, 116)) == 2
    assert activity_values(a, 240) == [0] * 30
    a['state'] = 'lost'
    assert activity_values(a, 116) == [0] * 30
    rects = sparkline_rects(a, 116, 0, 0, 100, 40, (255, 138, 0, 100))
    assert len(rects) < 70
    assert all(0 <= x <= 101 and 0 <= y <= 40 for x,y,w,h,c in rects)


def test_idle_activity_is_flat_even_with_recent_history():
    a = dict(status='idle', state='waiting', activity=dict(start=0, step=4, values=[1, 0, 3] * 10))
    assert activity_values(a, 116) == [0] * 30


def test_tiles_own_panel_and_changed_files_are_bounded(tmp_path, monkeypatch):
    from hud import HUD
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    hud = HUD()
    hud.panels['right'] = True
    agents = [dict(id=str(i), family='gpt', label=f'Worker {i}', lane='Brain',
                   model='GPT', status='working', command='Running tests') for i in range(2)]
    built = [dict(path=f'/file{i}.py', last_t=100, exists=True) for i in range(30)]
    hud.update(dict(ts=100, agents=agents, events=[], built=built), 100)
    args = (3840 / hud.font_scale, 2160 / hud.font_scale, 100)
    texts, rects, hits = hud.layout(*args)
    tiles = [h for h in hits if h[4] == 'agent']
    assert len(tiles) == 2 and all(h[3] - h[1] > 250 for h in tiles)
    assert any(h[4] == 'changed' for h in hits)
    assert not any('/file' in t[0] or 'file0.py' in t[0] for t in texts)
    assert sum(w == 120 and h == 50 for x, y, w, h, c in rects) == 2
    hud.changed_expanded = True
    texts, _, _ = hud.layout(*args)
    assert sum(t[0].startswith('file') for t in texts) == 8
