import json

from hud import HUD, MIN_MAP, MIN_PANEL, wrap_text


def test_edges_drag_clamps_and_persist(tmp_path, monkeypatch):
    path = tmp_path / 'ui.json'
    path.write_text(json.dumps({'other': 42}))
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: path))
    hud = HUD()
    hud.panels['right'] = True
    hud.pixel_ratio = 1.5
    w, h = 3840, 2160
    geo = hud.geometry(w, h)
    mx, my, mw, mh = geo['map']
    assert hud.resize_edge_at(mx, my + 50, w, h) == 'left'
    assert hud.resize_edge_at(mx + mw, my + 50, w, h) == 'right'
    assert hud.resize_edge_at(mx + 50, my, w, h) == 'board'
    hud.resize_panel('left', 10, 0, w, h)
    assert hud.panel_sizes['left'] == MIN_PANEL
    hud.resize_panel('board', 0, 99999, w, h)
    assert hud.geometry(w, h)['map'][3] == MIN_MAP
    hud.resize_panel('right', -10000, 0, w, h)
    assert hud.geometry(w, h)['map'][2] == MIN_MAP
    hud.save_preferences()
    assert json.loads(path.read_text())['other'] == 42
    assert HUD().panel_sizes == hud.panel_sizes


def test_rewrap_changes_line_count():
    text = 'A long description of the task that needs enough room to fit naturally'
    narrow = wrap_text(text, 120, 8)
    wide = wrap_text(text, 350, 8)
    assert len(narrow) > len(wide)
    assert ' '.join(narrow) == ' '.join(wide) == text
