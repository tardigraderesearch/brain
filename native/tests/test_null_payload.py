from hud import HUD
from model import parse_contract


def test_null_optional_fields_survive_scene_and_hud_layout():
    payload = dict(mission=None, usage=None, crons=None, agents=None,
                   events=None, clusters=None)
    hud = HUD()
    hud.update(parse_contract(payload), 100)
    hud.layout(1920, 1080, 100)
    assert hud.data['mission'] == {}
    assert hud.data['usage'] == {}
    assert hud.data['crons'] == []

    hud.update({}, 101)
    hud.layout(1920, 1080, 101)
