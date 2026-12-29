from unittest.mock import Mock
from brain import Brain


def test_activity_dedupes_calls_across_paths_and_ages_to_flat():
    b = Brain({}, Mock(), lambda: {})
    b.agents = {'a': dict(last_evidence=100)}
    events = [dict(id=str(i), call='one', agent_id='a', t=100, op='read', path=str(i)) for i in range(5)]
    replies = [dict(agent_id='a', call='one', t=101)]
    b.update_activity(102, events, replies)
    assert sum(b.agents['a']['activity']['values']) == .5
    b.update_activity(103, events, replies)
    assert sum(b.agents['a']['activity']['values']) == .5
    b.agents['a']['last_evidence'] = 104
    b.update_activity(104, [], [])
    assert sum(b.agents['a']['activity']['values']) == .75
    b.update_activity(230, [], [])
    assert b.agents['a']['activity']['values'] == [0] * 30
    assert not b.activity_seen


def test_concurrent_session_survives_when_newer_disappears():
    b = Brain({}, Mock(), lambda: {})
    def row(aid, birth):
        return dict(id=aid, family='claude', lane_id='/sound1', session_started=birth,
                    started=birth, last_evidence=990, state='working', parent=None)
    old, new = row('old', 100), row('new', 900)
    b.merge_agents(1000, {'c': dict(agents=[old, new])})
    assert set(b.agents) == {'old', 'new'}
    b.merge_agents(1002, {'c': dict(agents=[old])})
    assert set(b.agents) == {'old'}


def test_initial_lane_discovery(monkeypatch):
    import graphdata
    from pathlib import Path
    monkeypatch.setattr(graphdata, '_roots', None)
    monkeypatch.setattr(graphdata, 'discover_checkouts', lambda: [Path('/project/lane1')])
    b = Brain({}, Mock(), lambda: {})
    b.merge_agents(100, {'c': dict(agents=[dict(id='a', family='claude', cwd='/project/lane1/src',
        state='working', parent=None)])})
    assert b.agents['a']['lane'] == 'lane1'


def test_cached_graph_available_before_poll(tmp_path):
    import json
    cache = tmp_path / 'graph.json'
    graph = dict(nodes=[dict(id='/a', cluster='a')], clusters=[dict(id='a')], links=[])
    cache.write_text(json.dumps(graph))
    b = Brain({}, Mock(), graph_cache=cache)
    assert json.loads(b.snapshot)['nodes'] == []
    assert json.loads(b.snapshot)['clusters'] == graph['clusters']


def test_needs_you_payload_uses_mission():
    mission = Mock()
    needs = [dict(id='verdict:a', text='Fix gate')]
    mission.snapshot.return_value = dict(needs=needs)
    b = Brain({}, Mock(), lambda: {}, mission=mission)
    assert b.payload(100, False, {}, [])['needs_you'] == needs
