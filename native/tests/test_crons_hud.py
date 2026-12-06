from test_mission_panels import mission_fixture, NOW
from hud import HUD


def test_cron_local_timer_and_scroll(tmp_path, monkeypatch):
    from mission_hud import countdown
    assert countdown(dict(next=NOW + 61, enabled=True), NOW) == '00:01:01'
    assert countdown(dict(next=NOW + 61, enabled=True), NOW + 1) == '00:01:00'
    assert countdown(dict(next=NOW - 1, enabled=False), NOW) == 'paused'
    hud = HUD()
    hud.panels['right'] = True
    hud.data = mission_fixture()
    hud.data['mission']['crons'] = dict(rows=[dict(id=str(i), owner='Hermes', name='Check '+str(i),
        schedule='every 15m', enabled=True, next=NOW+900, last=NOW-900, status='ok') for i in range(20)])
    rows, _, _ = hud.layout(1920, 1080, 0)
    assert any('CRONS · 20' in r[0] for r in rows)
    assert any('Check 0' in r[0] for r in rows)
    hud.cron_offset = 19
    rows, _, _ = hud.layout(1920, 1080, 0)
    assert any('Check 19' in r[0] for r in rows)


def test_admission_card_details():
    from mission_hud import card_lines
    card = dict(name='render', admission=dict(state='WAIT', kind='render-worker', prio=2,
        position=3, ram_gb=28, vram_gb=18, seconds=120, sampled_at=NOW,
        budget=dict(free_ram=13, free_vram=4)))
    lines = [r[0] for r in card_lines(card, NOW + 60)]
    assert lines[0] == '#3 · render'
    assert 'needs 28 GB, 13 free RAM' in lines
    assert lines[-1] == 'waited 3m'


def test_five_crons_show_models():
    hud = HUD()
    hud.panels['right'] = True
    hud.data = mission_fixture()
    hud.data['mission']['crons'] = dict(rows=[dict(id=str(i), owner='Hermes', model='opus', provider='Claude',
        name='Report ' + str(i), schedule='06:00', enabled=True) for i in range(8)])
    texts, _, _ = hud.layout(1920, 1080, 0)
    assert sum('opus / Claude' in r[0] for r in texts) >= 5


def test_needs_ack_shared_source():
    from mission_hud import visible_needs
    data = mission_fixture()
    data['needs_you'] = [dict(id='stale')]
    expected = data['mission']['needs'][1:]
    assert visible_needs(data, {data['mission']['needs'][0]['id']}) == expected
