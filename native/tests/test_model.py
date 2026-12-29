import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import COLORS, EventDeduper, Layout, Scene, parse_contract, rgb


@pytest.fixture
def data():
    return json.loads(Path(__file__).with_name('fixture_min.json').read_text())


def test_contract(data):
    parsed = parse_contract(data)
    assert len(parsed['nodes']) == 150
    assert len(parsed['clusters']) == 4
    assert len(parsed['events']) == 30
    assert len(parsed['built']) == 5
    assert {a['family'] for a in parsed['agents']} == set(COLORS)
    assert all(e['s'] in {n['id'] for n in parsed['nodes']} for e in parsed['links'])


def test_missing_paths(data):
    data['events'].append(dict(t=4, agent_id='hermes', op='read', path='/Projects/atlas/new.py'))
    data['built'].append(dict(path='/unknown/new.md', agent_id='gpt', first_t=1, last_t=2, exists=True))
    before = {n['id'] for n in data['nodes']}
    nodes = {n['id']: n for n in parse_contract(data)['nodes']}
    # Only the server adds file nodes; unknown paths never land in the vault.
    assert '/Projects/atlas/new.py' not in nodes and '/unknown/new.md' not in nodes
    assert set(nodes) <= before


def test_force_finite_bounded(data):
    layout = Layout(parse_contract(data))
    original = layout.pos.copy()
    for _ in range(200):
        layout.step(1)
    assert np.isfinite(layout.pos).all()
    assert np.max(np.abs(layout.pos - layout.anchors)) <= 2.5
    assert not np.allclose(original, layout.pos)


def test_empty_layout():
    layout = Layout(parse_contract({}))
    layout.step()
    assert layout.pos.shape == (0, 3)


def test_dedupe(data):
    d = EventDeduper()
    assert len(list(d.fresh(data['events']))) == 30
    assert not list(d.fresh(data['events']))
    e = dict(data['events'][0]); e['op'] = 'write' if e['op'] == 'read' else 'read'
    assert len(list(d.fresh([e]))) == 1


def test_cap_and_expiry(data):
    scene = Scene(); scene.update(data)
    for i in range(10):
        for event in data['events']:
            event['t'] += 100
        scene.update(data)
    assert len(scene.particles) == 600
    scene.step(.5)
    assert 0 < len(scene.particle_vertices()) <= 600
    scene.step(5)
    assert not scene.particles


def test_colors():
    assert COLORS == dict(hermes='#FFD400', gpt='#FFFFFF', claude='#FF8A00', agy='#2F8BFF')
    np.testing.assert_allclose(rgb('agy'), [47 / 255, 139 / 255, 1])


def test_deleted_fade_does_not_restart(data):
    scene = Scene(); scene.update(data)
    data['built'][0]['exists'] = False
    scene.update(data)
    start = scene.built[data['built'][0]['path']][1]
    scene.step(1)
    scene.update(data)
    assert scene.built[data['built'][0]['path']][1] == start


def test_positions_survive_poll(data):
    scene = Scene(); assert scene.update(data)
    scene.step(.06)
    old = scene.layout.pos.copy()
    assert not scene.update(data)
    np.testing.assert_array_equal(old, scene.layout.pos)


@pytest.fixture(scope='module')
def large_layout():
    from bench_layout import make_graph
    graph = make_graph()
    layout = Layout(graph)
    for _ in range(500):
        old = layout.pos.copy()
        layout.step()
        assert np.isfinite(layout.pos).all()
        assert np.max(np.linalg.norm(layout.pos - old, axis=1)) <= Layout.MAX_STEP + 1e-12
    return graph, layout


def test_large_graph_finite_bounded(large_layout):
    _, layout = large_layout
    assert np.isfinite(layout.vel).all()
    assert np.max(np.linalg.norm(layout.pos - layout.anchors, axis=1)) < 2.5


def test_cluster_separation(large_layout):
    graph, layout = large_layout
    groups = np.array([n['cluster'] for n in graph['nodes']])
    # Sample actual node distances, without constructing an n-by-n matrix.
    rng = np.random.default_rng(42)
    a, b = rng.integers(len(groups), size=(2, 100000))
    distance = np.linalg.norm(layout.pos[a] - layout.pos[b], axis=1)
    same = groups[a] == groups[b]
    assert distance[same].mean() < distance[~same].mean()
    for group in np.unique(groups):
        assert distance[same & (groups[a] == group)].mean() < distance[~same].mean()


def test_add_remove_preserves_motion(data):
    scene = Scene()
    scene.update(data)
    for _ in range(20):
        scene.step(1 / 15)
    previous = scene.layout
    removed = data['nodes'].pop(0)['id']
    # Poll reorder and stale incident links must not corrupt edge indices.
    data['nodes'].reverse()
    data['nodes'].append(dict(id='new-file', cluster=data['clusters'][1]['id'], deg=1))
    data['events'] = []
    data['built'] = []
    data['agents'] = []
    scene.update(data)
    layout = scene.layout
    assert removed not in layout.ids
    assert layout.pos.shape == layout.vel.shape == layout.phase.shape == layout.anchors.shape
    assert len(layout.pos) == len(layout.ids)
    for name in layout.ids.keys() & previous.ids.keys():
        i, j = layout.ids[name], previous.ids[name]
        np.testing.assert_array_equal(layout.pos[i], previous.pos[j])
        np.testing.assert_array_equal(layout.vel[i], previous.vel[j])
        np.testing.assert_array_equal(layout.phase[i], previous.phase[j])
    i = layout.ids['new-file']
    assert np.linalg.norm(layout.pos[i] - layout.anchors[i]) < 1.5
    assert layout.time == previous.time
    expected = [(layout.ids[e['s']], layout.ids[e['t']]) for e in scene.data['links']]
    np.testing.assert_array_equal(layout.edges, np.asarray(expected).reshape(-1, 2))
    layout.step()
    scene.update({})
    scene.step(1 / 15)
    assert scene.layout.pos.shape == scene.layout.vel.shape == (0, 3)
    assert scene.layout.edges.shape == (0, 2)


def test_orbit_and_coherent_wiggle(data):
    layout = Layout(parse_contract(data))
    start = layout.anchors.copy()
    for _ in range(30):
        layout.step()
    np.testing.assert_allclose(np.linalg.norm(start, axis=1),
                               np.linalg.norm(layout.anchors, axis=1), atol=1e-12)
    np.testing.assert_array_equal(start, layout.anchors)  # Rotation belongs to the GPU.
    np.testing.assert_array_equal(layout.anchors[np.linalg.norm(start, axis=1) == 0], 0)
    pos = layout.pos.copy()
    for dt in (0, -1, float('nan'), float('inf')):
        layout.step(dt)
        np.testing.assert_array_equal(pos, layout.pos)


def test_dense_coincident_grid():
    from bench_layout import make_graph
    layout = Layout(make_graph(nodes=8000, links=12000, clusters=1))
    layout.pos[:] = 0
    for _ in range(10):
        layout.step()
    assert np.isfinite(layout.pos).all()
    assert np.std(layout.pos) > 0  # Per-node phases break perfect symmetry.


def test_grid_repulsion_direction():
    graph = dict(clusters=[dict(id='vault', kind='vault', anchor=[0, 0, 0])],
                 nodes=[dict(id=str(i), cluster='vault') for i in range(2)], links=[])
    layout = Layout(graph)
    layout.pos[:] = [[-.05, 0, 0], [.05, 0, 0]]
    force = layout._repulsion()
    assert force[0, 0] < 0 < force[1, 0]
    np.testing.assert_allclose(force.sum(axis=0), 0, atol=1e-12)
    layout.pos[1, 0] = 10
    np.testing.assert_array_equal(layout._repulsion(), 0)


def test_state_paths_and_deleted_event_do_not_create_nodes():
    from native.model import Scene
    scene = Scene()
    path = '/workspace/project/a.py'
    state = '/workspace/.codex/state.json'
    data = dict(clusters=[],nodes=[],links=[],agents=[],errors=[],
                events=[dict(t=1,agent_id='a',op='write',path=p) for p in (path,state)],
                built=[dict(path=path,agent_id='a',exists=False)])
    scene.update(data)
    assert not scene.data['nodes']
    data['built'] = []
    scene.update(data)
    assert not scene.data['nodes']


def test_layout_sleeps_and_topology_wakes(data):
    scene = Scene(); scene.update(data)
    for _ in range(600):
        scene.step(.1)
        if scene.layout.settled:
            break
    assert scene.layout.settled
    revision = scene.layout.revision
    pos = scene.layout.pos.copy()
    scene.step(.1)
    assert scene.layout.revision == revision
    np.testing.assert_array_equal(pos, scene.layout.pos)
    data['nodes'].append(dict(id='wake-file', cluster='vault', deg=0))
    scene.update(data)
    assert not scene.layout.settled


def test_flat_initial_clusters(data):
    layout = Layout(parse_contract(data))
    offset = layout.pos - layout.anchors
    assert np.std(offset[:, 1]) < .3 * np.std(offset[:, 0])


def test_dense_clump_keeps_gaussian_scatter():
    # Dense cells must not amplify repulsion into visible grid boundaries.
    graph = dict(clusters=[dict(id='vault', kind='vault', anchor=[0, 0, 0])],
                 nodes=[dict(id=str(i), cluster='vault') for i in range(6000)], links=[])
    layout = Layout(graph)
    initial = layout.pos.copy()
    for _ in range(200):
        layout.step(.1)
    assert layout.settled
    assert np.sqrt(np.mean((layout.pos - initial) ** 2)) < .04
    assert len(np.unique(layout.pos[:, 0])) == len(layout.pos)
    assert len(np.unique(layout.pos[:, 2])) == len(layout.pos)


def test_flat_legacy_anchors_are_compacted(data):
    import copy
    legacy = copy.deepcopy(data)
    for i, cluster in enumerate(legacy['clusters']):
        if cluster['kind'] != 'vault':
            cluster['anchor'] = [8 + i, .08, 0]
    parsed = parse_contract(legacy)
    projects = [c for c in parsed['clusters'] if c['kind'] != 'vault']
    assert all(np.linalg.norm(c['anchor']) < 5 for c in projects)
    assert parsed['clusters'] != legacy['clusters']
    scene = Scene(); scene.update(legacy)
    for _ in range(100):
        scene.step(.1)
    layout = scene.layout
    legacy['agents'][0]['elapsed_s'] += 2
    scene.update(legacy)
    assert scene.layout is layout and layout.settled


def test_cached_graph_keeps_telemetry_and_activity_live(data, monkeypatch):
    import model
    cache = {}
    first = parse_contract(data, graph_cache=cache)
    prepare = model.project_anchors
    calls = []
    def counted(*args):
        calls.append(True)
        return prepare(*args)
    monkeypatch.setattr(model, 'project_anchors', counted)
    path = '/Projects/atlas/new-usage.py'
    data['usage'] = {'claude': {'week_used': 91}}
    data['events'].append(dict(t=99, agent_id='hermes', op='read', path=path))
    current = parse_contract(data, graph_cache=cache)
    assert not calls
    assert current['usage']['claude']['week_used'] == 91
    assert current['events'][-1]['path'] == path              # activity stays live...
    assert path not in {n['id'] for n in current['nodes']}    # ...without inventing a node
    gone = data['nodes'][0]['id']
    deleted = parse_contract(data, removed={gone}, graph_cache=cache)
    assert gone not in {n['id'] for n in deleted['nodes']}
    assert gone in {n['id'] for n in parse_contract(data, graph_cache=cache)['nodes']}
    data['nodes'][0]['deg'] += 1  # In-place changes must also invalidate.
    rebuilt = parse_contract(data, graph_cache=cache)
    assert len(calls) == 1
    assert rebuilt == parse_contract(data)


def test_small_topology_refresh_keeps_rest_positions_and_settles_quickly(data):
    scene = Scene(); scene.update(data)
    for _ in range(600):
        scene.step(.1)
        if scene.layout.settled:
            break
    previous = scene.layout
    assert previous.settled
    data['nodes'].append(dict(id='new-telemetry-target', cluster='vault', deg=0))
    scene.update(data)
    for path, old in previous.ids.items():
        np.testing.assert_array_equal(scene.layout.rest[scene.layout.ids[path]], previous.rest[old])
    assert not scene.layout.settled  # A real step still checks the new equilibrium.
    scene.step(.1)
    assert scene.layout.settled


def test_tool_event_without_file_has_no_shuttles(data):
    data['events'] = [dict(id='tool1', t=100, agent_id=data['agents'][0]['id'], op='tool', path=None)]
    data['ts'] = 100
    scene = Scene()
    scene.update(data)
    scene.time += .2
    assert len(scene.particle_vertices()) == 0
    assert not scene.flashes


def test_unknown_clusters_are_dropped_and_counted_with_cache():
    data = {'clusters': [{'id': 'vault', 'label': 'vault', 'kind': 'vault', 'anchor': [0, 0, 0]}],
            'nodes': [{'id': '/good', 'cluster': 'vault', 'label': 'good'},
                      {'id': '/bad', 'cluster': '/missing', 'label': 'bad'}],
            'links': [{'s': '/good', 't': '/bad', 'kind': 'cross'}]}
    cache = {}
    for _ in range(2):
        result = parse_contract(data, graph_cache=cache)
        assert [n['id'] for n in result['nodes']] == ['/good']
        assert result['dropped_unknown_cluster_nodes'] == 1
        assert result['links'] == []


def test_touch_metadata_does_not_rebuild_layout(data):
    import copy
    scene = Scene()
    scene.update(data)
    layout = scene.layout
    newer = copy.deepcopy(data)
    newer['nodes'][0]['last_touch'] = 123
    scene.update(newer)
    assert scene.layout is layout
