"""Integration coverage; parser behavior is tested in test_col_*.py."""
import json
from pathlib import Path
import shutil
from unittest.mock import Mock, patch
import brain
import graphdata
from collectors import claude

FIXTURES = Path(__file__).parent / 'fixtures'
V21_AGENT = {'task', 'cwd', 'branch', 'lane', 'lane_id', 'action', 'task_started', 'task_clock',
             'last_evidence', 'ended_at', 'state', 'state_reason', 'needs_you', 'stale'}
TOP = {'ts', 'unreal_test_running', 'stale', 'mission', 'crons', 'clusters', 'nodes', 'links', 'agents', 'events',
       'built', 'errors', 'usage', 'relationships', 'receipts', 'needs_you'}


def agent(aid='hermes:session', parent=None):
    return dict(id=aid, family='hermes', color='#FFD400', label='test', parent=parent,
                status='working', started=1, elapsed_s=1, target=None, last_tool='Read')


def test_crons_api_exposes_job_list_and_preserves_viewer_metadata():
    rows = [dict(id=str(i), owner='Hermes', name=f'Job {i}') for i in range(4)]
    schedules = dict(rows=rows, t=123, errors=[])
    mission = Mock()
    mission.snapshot.return_value = dict(crons=schedules)
    b = brain.Brain({}, Mock(), mission=mission)
    data = json.loads(b.snapshot)
    assert isinstance(data['crons'], list)
    assert data['crons'][:3] == rows[:3]
    assert data['crons'] == data['mission']['crons']['rows']
    assert data['mission']['crons'] == schedules
    mission.snapshot.side_effect = RuntimeError('unavailable')
    assert b.payload(124, False, {}, [])['crons'] == []


def test_merge_lifecycle_and_contract():
    path = '/workspace/notes/new.md'
    state = '/workspace/.hermes/state.json'
    collector = Mock()
    events = [dict(t=i, agent_id='hermes:session', op='write', path=path, evidence='confirmed', ok=True)
              for i in range(301)]
    events.append(dict(t=301, agent_id='hermes:session', op='read', path=state))
    collector.poll.return_value = dict(agents=[agent(), agent('child', 'hermes:session')], events=events,
                                       errors=[dict(collector='test', error='example')])
    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[path, state], removed=[])
    build = Mock(return_value=dict(clusters=[dict(id='vault',label='vault',kind='vault',anchor=[0,0,0])], nodes=[],links=[]))
    b = brain.Brain({'test':collector},watch,build,isfile=lambda p: True)
    with patch.object(graphdata, 'VAULT', Path('/workspace/notes')), \
            patch.object(brain, 'unreal_test_running', return_value=True):
        b.poll(302)
        data = json.loads(b.snapshot)
        assert set(data) == TOP
        assert all(V21_AGENT <= set(a) for a in data['agents'])
        assert {a['state'] for a in data['agents']} == {'working'}
        assert data['unreal_test_running'] and len(data['events']) == 300
        assert data['events'][-1]['path'] == state
        assert [n['id'] for n in data['nodes']] == [path]
        assert b.agents['child']['parent'] == 'hermes:session'
        assert data['built'][0]['first_t'] == 0
        assert data['errors'] == collector.poll.return_value['errors']
        collector.poll.return_value = dict(agents=[],events=[],errors=[])
        watch.exists.return_value = False
        watch.changes.return_value = dict(added=[], removed=[path])
        b.poll(304)
        assert not b.agents and not b.graph['nodes']
        assert not b.built[path]['exists']
        watch.changes.return_value = dict(added=[],removed=[])
        b.poll(313)
        assert path in b.built
        b.poll(314)
        assert path not in b.built
        build.assert_called_once()
        b.poll(902)
        assert build.call_count == 2


def test_collector_failure_isolated():
    bad = Mock(); bad.poll.side_effect = RuntimeError('private transcript')
    good = Mock(); good.poll.return_value = dict(agents=[agent()],events=[],errors=[])
    watch = Mock(); watch.changes.return_value = dict(added=[],removed=[])
    b = brain.Brain({'bad':bad,'good':good},watch,lambda:dict(clusters=[],nodes=[],links=[]))
    b.poll(10)
    data = json.loads(b.snapshot)
    assert len(data['agents']) == 1
    assert data['errors'] == [dict(collector='bad',error='RuntimeError')]


def test_initial_snapshot_never_waits_for_usage_or_graph():
    build = Mock(side_effect=AssertionError('graph build must be deferred'))
    usage = {'claude': {'week_used': 74}, 'codex': {'week_used': 80},
             'agy': {'week_used': None, 'note': 'not exposed'}}
    with patch.object(brain.Usage, 'poll', side_effect=AssertionError('usage must be deferred')):
        b = brain.Brain({}, Mock(), build)
    initial = json.loads(b.snapshot)
    assert initial['usage'] == {}
    assert initial['nodes'] == []
    assert set(initial) == TOP
    assert initial['errors'] == [{'collector': 'graphdata', 'error': 'initializing'}]
    build.assert_not_called()


def test_real_claude_row_and_clocks_do_not_advance(tmp_path):
    sid = '11111111-2222-3333-4444-555555555555'
    project_cwd = '/workspace/demo-app'
    lines = (FIXTURES / 'claude_real.jsonl').read_text().splitlines()
    project = tmp_path / '.claude/projects/-workspace-demo-app'
    project.mkdir(parents=True)
    (project / (sid + '.jsonl')).write_text('\n'.join(lines[:3]) + '\n')
    col = claude.Collector(tmp_path)
    col.proc = tmp_path / 'proc'
    col.proc.mkdir()
    proc = col.proc / '42'
    proc.mkdir()
    (proc / 'cmdline').write_bytes(b'claude\0--resume\0' + sid.encode())
    (proc / 'cwd').symlink_to(project_cwd)
    t0 = claude._stamp('2026-12-01T03:51:46.933Z')
    watch = Mock(); watch.changes.return_value = dict(added=[], removed=[]); watch.exists.return_value = False
    b = brain.Brain({'claude': col}, watch, lambda: dict(clusters=[], nodes=[], links=[]))
    with patch.object(graphdata, '_roots', [Path(project_cwd)]), \
            patch.object(brain, 'unreal_test_running', return_value=False):
        b.poll(t0 + 8)
        row = json.loads(b.snapshot)['agents'][0]
        assert (row['task'], row['branch'], row['lane']) == ('Brain readable rows', 'master', 'demo-app')
        assert row['action'] == 'Survey repo layout and doc sizes'
        assert row['lane_id'] == project_cwd
        assert row['last_evidence'] == t0 and row['task_started'] == t0
        b.poll(t0 + 70)
        again = json.loads(b.snapshot)['agents'][0]
        assert (again['task_started'], again['last_evidence']) == (row['task_started'], row['last_evidence'])
        assert len(json.loads(b.snapshot)['events']) == len(json.loads(b.snapshot)['events'])


def test_old_snapshots_parse_without_new_fields():
    import sys
    sys.path.insert(0, str(Path(__file__).parents[1] / 'native'))
    try:
        import model
    except ImportError:  # numpy is only present in the native environment
        return
    for name in (FIXTURES / 'brain_v2_sample.json', Path(__file__).parents[1] / 'native/tests/fixture_min.json'):
        data = model.parse_contract(json.loads(name.read_text()))
        assert data['receipts'] == [] and data['needs_you'] == [] and data['relationships'] == []


def _brain(collector, exists=lambda p: True, isfile=lambda p: True, clusters=None):
    watch = Mock()
    watch.exists.side_effect = exists
    watch.changes.return_value = dict(added=[], removed=[], modified=[])
    graph = dict(clusters=clusters or [dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
                 nodes=[], links=[])
    return brain.Brain({'c': collector}, watch, lambda: dict(graph), isfile=isfile), watch


def test_changed_files_need_confirmed_evidence(tmp_path):
    """Duplicate Bash call + failed `> out.txt` (claude_real.jsonl), request and result on different polls."""
    sid = '11111111-2222-3333-4444-555555555555'
    lines = (FIXTURES / 'claude_real.jsonl').read_text().splitlines()
    project = tmp_path / '.claude/projects/-workspace-demo-app'
    project.mkdir(parents=True)
    transcript = project / (sid + '.jsonl')
    transcript.write_text('\n'.join(lines[:5]) + '\n')          # both Bash requests, no failed result yet
    col = claude.Collector(tmp_path)
    col.proc = tmp_path / 'proc'
    col.proc.mkdir()
    t0 = claude._stamp('2026-12-01T03:52:15.339Z')
    b, watch = _brain(col)
    with patch.object(brain, 'unreal_test_running', return_value=False):
        b.poll(t0)
        with transcript.open('a') as f:
            f.write('\n'.join(lines[5:]) + '\n')               # the is_error result arrives later
        b.poll(t0 + 2)
        b.poll(t0 + 4)
        data = json.loads(b.snapshot)
    out_txt = '/workspace/demo-app/out.txt'
    assert data['built'] == []                                  # a failed redirect changed nothing
    redirect = [e for e in data['events'] if e['path'] == out_txt]
    assert len(redirect) == 1                                   # the duplicated block counts once
    assert len({e['id'] for e in data['events']}) == len(data['events'])


def test_reconcile_changed_files_and_server_only_nodes():
    collector = Mock()
    project = '/workspace/demo-app'
    vault_file = '/workspace/notes/real.md'
    state_file = '/workspace/.claude/x.json'
    good = project + '/new_module.py'
    present = {good, vault_file}
    edit = dict(t=10, agent_id='claude:s', op='write', path=good, evidence='attempt', call='c1', change='update')
    unknown = [dict(t=10, agent_id='claude:s', op='read', path=p, id=p) for p in
               ('/unknown/new.md', project + '/native', state_file)]
    collector.poll.return_value = dict(agents=[], events=[edit] + unknown, errors=[], results=[])
    clusters = [dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0]),
                dict(id='demo-app', label='demo-app', kind='project', anchor=[3, 0, 0])]
    b, watch = _brain(collector, exists=lambda p: p in present or p == project + '/native',
                      isfile=lambda p: p in present, clusters=clusters)
    with patch.object(graphdata, 'VAULT', Path('/workspace/notes')), \
            patch.object(graphdata, '_roots', [Path(project)]), \
            patch.object(brain, 'unreal_test_running', return_value=False):
        b.poll(11)
        assert b.built == {}                                    # an attempt without a result
        ok = dict(agent_id='claude:s', call='c1', ok=True, t=12)
        collector.poll.return_value = dict(agents=[], events=[], errors=[], results=[ok])
        b.poll(12)
        assert (b.built[good]['evidence'], b.built[good]['change']) == ('confirmed', 'update')
        b.poll(13)                                              # a duplicate result changes nothing
        assert b.built[good]['last_t'] == 10
        assert [n['id'] for n in b.graph['nodes']] == [good]    # no nodes for unknown/dir/state paths
        # An unknown author's modification does not create a changed file.
        collector.poll.return_value = dict(agents=[], events=[], errors=[], results=[])
        watch.changes.return_value = dict(added=[], removed=[], modified=[vault_file])
        b.poll(14)
        assert set(b.built) == {good}
        # Deletion (even when already gone), grace, then the authoritative empty list.
        present.discard(good)
        watch.changes.return_value = dict(added=[], removed=[good], modified=[])
        b.poll(15)
        assert b.built[good]['exists'] is False
        watch.changes.return_value = dict(added=[], removed=[], modified=[])
        b.poll(26)
        assert json.loads(b.snapshot)['built'] == []
        # Recreation by a confirmed FileChange comes back.
        present.add(good)
        recreate = dict(t=30, agent_id='gpt:job:1', op='write', path=good, id='fc1', evidence='confirmed',
                        ok=True, change='add')
        collector.poll.return_value = dict(agents=[], events=[recreate], errors=[])
        b.poll(31)
        assert (b.built[good]['change'], b.built[good]['agent_id']) == ('add', 'gpt:job:1')


def test_job_receipts_retained_pinned_and_feed_changed_files():
    collector = Mock()
    fail = dict(id='job:20261130-200149', t=100, kind='job', level='fail', outcome='Acceptance failed · exit 1',
                text='Update viewer · Acceptance failed · exit 1 · 12 files changed', cwd='/w',
                agent_id='gpt:job:20261130-200149', files=['/w/a.py'], files_count=12)
    collector.poll.return_value = dict(agents=[], events=[], errors=[], receipts=[fail])
    b, _watch = _brain(collector)
    with patch.object(brain, 'unreal_test_running', return_value=False):
        b.poll(101)
        assert b.built['/w/a.py']['evidence'] == 'job-reported'
        many = [dict(id=f'job:x{i}', t=200 + i, kind='job', level='ok', text='ok', agent_id=None) for i in range(60)]
        many.append(dict(id='job:other', t=300, kind='job', level='ok', text='a pass elsewhere', cwd='/w', agent_id=None))
        collector.poll.return_value = dict(agents=[], events=[], errors=[], receipts=many)
        b.poll(301)
        data = json.loads(b.snapshot)
        assert len(data['receipts']) == brain.RECEIPTS_KEPT
        assert 'job:20261130-200149' not in [r['id'] for r in data['receipts']]   # rolled out of the feed...
        assert [p['id'] for p in data['needs_you']] == ['job:20261130-200149']   # ...still pinned
        collector.poll.return_value = dict(agents=[], events=[], errors=[], receipts=[])
        b.poll(303)
        assert [p['id'] for p in json.loads(b.snapshot)['needs_you']] == ['job:20261130-200149']


def test_failed_collector_keeps_last_rows_stale_then_recovers():
    collector = Mock()
    row = dict(agent('claude:a'), family='claude', state='working', last_evidence=10, task='T')
    collector.poll.return_value = dict(agents=[row], events=[], errors=[])
    b, _watch = _brain(collector)
    with patch.object(brain, 'unreal_test_running', return_value=False):
        b.poll(10)
        collector.poll.side_effect = RuntimeError('private')
        b.poll(12)
        assert json.loads(b.snapshot)['agents'] == []
        assert b.agents['claude:a']['stale'] is True
        assert b.agents['claude:a']['task'] == 'T'
        b.poll(10 + brain.STALE_GRACE + 1)
        assert json.loads(b.snapshot)['agents'] == []
        collector.poll.side_effect = None
        b.poll(400)
        assert [(a['id'], a['stale']) for a in json.loads(b.snapshot)['agents']] == [('claude:a', False)]


def test_finish_transition_receipt_only_when_observed():
    collector = Mock()
    work = dict(agent('claude:a'), family='claude', state='working', last_evidence=10, task='Fix HUD')
    done = dict(work, state='finished', ended_at=20, last_evidence=20)
    seen_done = dict(agent('claude:b'), family='claude', state='finished', ended_at=5, last_evidence=5)
    b, _watch = _brain(collector)
    with patch.object(brain, 'unreal_test_running', return_value=False):
        collector.poll.return_value = dict(agents=[work, seen_done], events=[], errors=[])
        b.poll(10)
        collector.poll.return_value = dict(agents=[done, seen_done], events=[], errors=[])
        b.poll(21)
        b.poll(23)                                               # repeated terminal snapshot
        collector.poll.return_value = dict(agents=[], events=[], errors=[])
        b.poll(90)
        receipts = [r for r in json.loads(b.snapshot)['receipts'] if r['kind'] == 'finish']
    assert [(r['id'], r['t'], r['text']) for r in receipts] == [('finish:claude:a', 20, 'Fix HUD · Finished')]


def test_graph_published_before_collectors_watchers_and_usage():
    """Each potentially slow dependency sees the already published graph."""
    graph = dict(clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])], nodes=[dict(id='/tmp/a.py', label='a.py', cluster='vault', deg=0)], links=[])
    watch = Mock()
    watch.changes.return_value = dict(added=[], removed=[])
    collector = Mock()
    b = brain.Brain({'slow': collector}, watch, lambda: graph)
    def published(*args):
        assert json.loads(b.snapshot)['nodes'] == []
        assert json.loads(b.snapshot)['clusters'] == graph['clusters']
    watch.add_roots.side_effect = published
    def poll(now):
        published()
        return dict(agents=[], events=[], errors=[])
    collector.poll.side_effect = poll
    b.usage.poll = lambda now: published() or {}
    b.poll(10)


def test_concurrent_sessions_stay_and_expire_after_thirty_minutes():
    b = brain.Brain({}, Mock(), lambda: {})
    def row(aid, birth, state='working', family='claude', parent=None):
        return dict(agent(aid, parent), family=family, session_started=birth, started=birth,
                    last_evidence=990, lane_id='/lane/sound1', state=state)
    rows = [row('old', 100, 'lost'), row('older', 50), row('live', 900),
            row('codex', 800, family='gpt'), row('child', 850, parent='live')]
    b.merge_agents(1000, {'test': {'agents': rows}})
    assert set(b.agents) == {'old', 'older', 'live', 'codex', 'child'}
    b.merge_agents(1001, {'test': {'agents': [row('live', 900, 'lost')]}})
    assert set(b.agents) == {'live'}
    b.merge_agents(2790, {'test': {'agents': [row('live', 900, 'lost')]}})
    assert not b.agents
    b.mission = Mock(handbacks={'sound1': {'done': True, 't': 995}})
    b.merge_agents(1001, {'test': {'agents': [row('live', 900, 'lost')]}})
    assert set(b.agents) == {'live'}  # handbacks do not identify a session


def test_slow_graph_build_does_not_block_telemetry():
    import threading
    entered, release = threading.Event(), threading.Event()
    def slow():
        entered.set()
        assert release.wait(5)
        return dict(clusters=[], nodes=[], links=[])
    with patch.object(brain, 'isolated_graph', slow):
        watch = Mock(); watch.changes.return_value = dict(added=[], removed=[])
        b = brain.Brain({}, watch, slow)
        try:
            b.poll(100)
            assert entered.wait(1)
            b.poll(102)
            assert json.loads(b.snapshot)['ts'] == 102
        finally:
            release.set()
            b.graph_worker.join(2)
        b.poll(104)
        assert b.map_at == 104


def test_dynamic_nodes_are_bounded_per_cluster(monkeypatch):
    monkeypatch.setattr(graphdata, 'NODE_LIMIT', 2)
    watch = Mock()
    watch.exists.return_value = True
    b = brain.Brain({}, watch, lambda: None, isfile=lambda path: True)
    b.graph['clusters'] = [dict(id='vault', kind='vault')]
    for name in ('a.md', 'b.md', 'c.md'):
        b.add_node(str(graphdata.VAULT / name))
    assert len(b.nodes) == 2
    assert b.dynamic_counts['vault'] == 2


def test_brain_http_gzip_and_identity(tmp_path):
    import gzip
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    b = brain.Brain({}, Mock())
    server = ThreadingHTTPServer(('127.0.0.1', 0), brain.make_handler(b, tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for accept, compressed in [('gzip, deflate', True), ('gzip;q=0', False), ('identity', False)]:
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port)
            conn.request('GET', '/api/brain', headers={'Accept-Encoding': accept})
            response = conn.getresponse()
            body = response.read()
            assert response.status == 200
            assert int(response.getheader('Content-Length')) == len(body)
            assert response.getheader('Vary') == 'Accept-Encoding'
            assert (response.getheader('Content-Encoding') == 'gzip') == compressed
            assert json.loads(gzip.decompress(body) if compressed else body) == json.loads(b.snapshot)
            conn.close()
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_payload_excludes_nodes_from_removed_agent_lane():
    b = brain.Brain({}, Mock(), lambda: {})
    b.graph = {'clusters': [{'id': 'vault', 'label': 'vault', 'kind': 'vault', 'anchor': [0, 0, 0]}],
               'nodes': [{'id': '/good', 'cluster': 'vault'}, {'id': '/orphan', 'cluster': '/gone'}],
               'links': [{'s': '/good', 't': '/orphan', 'kind': 'cross'}]}
    b.file_touches = {'/good': 0, '/orphan': 0}
    payload = b.payload(0, False, {}, [])
    assert [n['id'] for n in payload['nodes']] == ['/good']
    assert payload['links'] == []


def test_restart_keeps_last_known_agents_and_graph_until_fresh_poll(tmp_path):
    import time
    now = time.time()
    graph_cache = tmp_path / 'graph.json'
    state_cache = tmp_path / 'state.json'
    graph1 = dict(
        clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
        nodes=[dict(id='/workspace/notes/note.md', cluster='vault', label='note.md', deg=0)],
        links=[],
    )
    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[], removed=[])
    col1 = Mock()
    col1.poll.return_value = dict(
        agents=[dict(agent('claude:live-1'), family='claude', state='working', last_evidence=now - 5)],
        events=[], errors=[],
    )
    b1 = brain.Brain({'c': col1}, watch, lambda: dict(graph1), graph_cache=graph_cache, state_cache=state_cache)
    b1.file_touches[graph1['nodes'][0]['id']] = now
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b1.usage, 'poll', return_value={'claude': {'week_used': 42}}):
        b1.poll(now)
    assert graph_cache.exists() and state_cache.exists()

    seen_during_collect = []
    fresh_agent = dict(agent('claude:fresh-2'), family='claude', state='working', last_evidence=now + 5)
    col2 = Mock()
    def collect_poll(t):
        seen_during_collect.append(json.loads(b2.snapshot))
        return dict(agents=[fresh_agent], events=[], errors=[])
    col2.poll.side_effect = collect_poll
    b2 = brain.Brain({'c': col2}, watch, lambda: dict(graph1), graph_cache=graph_cache, state_cache=state_cache)

    boot = json.loads(b2.snapshot)
    assert boot['stale'] is True
    assert [a['id'] for a in boot['agents']] == ['claude:live-1']
    assert all(a['stale'] is True for a in boot['agents'])
    assert [n['id'] for n in boot['nodes']] == ['/workspace/notes/note.md']
    assert boot['usage'] == {'claude': {'week_used': 42}}

    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b2.usage, 'poll', return_value={'claude': {'week_used': 42}}):
        b2.poll(now + 2)
        assert seen_during_collect[0]['stale'] is True
        assert [a['id'] for a in seen_during_collect[0]['agents']] == ['claude:live-1']
        assert all(a['stale'] is True for a in seen_during_collect[0]['agents'])
        assert [n['id'] for n in seen_during_collect[0]['nodes']] == ['/workspace/notes/note.md']
        after = json.loads(b2.snapshot)
        assert after['stale'] is False
        assert [a['id'] for a in after['agents']] == ['claude:fresh-2']
        assert all(a['stale'] is False for a in after['agents'])

        col2.poll.side_effect = None
        col2.poll.return_value = dict(agents=[], events=[], errors=[])
        b2.poll(now + 4)
        empty = json.loads(b2.snapshot)
        assert empty['stale'] is False
        assert empty['agents'] == []


def test_fake_restart_serves_persisted_snapshot_gz_immediately(tmp_path):
    import gzip
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    snapshot_cache = tmp_path / 'last-snapshot.json.gz'
    graph1 = dict(
        clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
        nodes=[dict(id='/workspace/notes/note.md', cluster='vault', label='note.md', deg=0)],
        links=[],
    )
    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[], removed=[])
    col1 = Mock()
    col1.poll.return_value = dict(
        agents=[
            dict(agent('claude:live-1'), family='claude', state='working', last_evidence=100),
            dict(agent('gpt:live-2'), family='gpt', state='waiting', last_evidence=100),
        ],
        events=[], errors=[],
    )
    mission1 = Mock()
    mission1.snapshot.return_value = dict(worktrees=[{'id': 'move1'}], crons=dict(rows=[{'id': 'c1'}]))
    b1 = brain.Brain({'c': col1}, watch, lambda: dict(graph1), mission=mission1, snapshot_cache=snapshot_cache)
    b1.file_touches[graph1['nodes'][0]['id']] = 100
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b1.usage, 'poll', return_value={'claude': {'week_used': 55}}):
        b1.poll(100)

    assert snapshot_cache.exists()
    assert not list(tmp_path.glob('*.tmp'))
    persisted = json.loads(gzip.decompress(snapshot_cache.read_bytes()))
    assert persisted['stale'] is False
    assert [a['id'] for a in persisted['agents']] == ['claude:live-1', 'gpt:live-2']
    assert [n['id'] for n in persisted['nodes']] == ['/workspace/notes/note.md']

    # Fake restart: brand-new Brain + HTTP server, slow collector blocked on an event.
    entered, release = threading.Event(), threading.Event()
    col2 = Mock()
    def blocked_collect(now):
        entered.set()
        assert release.wait(5)
        return dict(
            agents=[dict(agent('claude:fresh-3'), family='claude', state='working', last_evidence=now)],
            events=[], errors=[],
        )
    col2.poll.side_effect = blocked_collect
    mission2 = Mock()
    mission2.snapshot.return_value = dict(worktrees=[{'id': 'move2'}], crons=dict(rows=[{'id': 'c2'}]))
    b2 = brain.Brain({'c': col2}, watch, lambda: dict(graph1), mission=mission2, snapshot_cache=snapshot_cache)
    server = ThreadingHTTPServer(('127.0.0.1', 0), brain.make_handler(b2, tmp_path))
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()

    def get_brain():
        conn = http.client.HTTPConnection('127.0.0.1', server.server_port)
        conn.request('GET', '/api/brain', headers={'Accept-Encoding': 'identity'})
        resp = conn.getresponse()
        assert resp.status == 200
        body = json.loads(resp.read())
        conn.close()
        return body

    poll_thread = None
    try:
        # Very first request after restart, before poll() has even started.
        first = get_brain()
        assert set(first) == TOP
        assert first['stale'] is True
        assert [a['id'] for a in first['agents']] == ['claude:live-1', 'gpt:live-2']
        assert all(a['stale'] is True for a in first['agents'])
        assert first['nodes'] == []
        assert first['usage'] == {'claude': {'week_used': 55}}
        assert first['mission'] == {'worktrees': [{'id': 'move1'}], 'crons': {'rows': [{'id': 'c1'}]}}
        assert first['crons'] == [{'id': 'c1'}]

        def run_poll():
            with patch.object(brain, 'unreal_test_running', return_value=False), \
                    patch.object(b2.usage, 'poll', return_value={'claude': {'week_used': 56}}):
                b2.poll(106)

        poll_thread = threading.Thread(target=run_poll, daemon=True)
        poll_thread.start()
        assert entered.wait(2)

        # Mid-poll while collector is still running: still serves persisted stale snapshot.
        during = get_brain()
        assert during['stale'] is True
        assert [a['id'] for a in during['agents']] == ['claude:live-1', 'gpt:live-2']
        assert all(a['stale'] is True for a in during['agents'])
        assert [n['id'] for n in during['nodes']] == ['/workspace/notes/note.md']

        release.set()
        poll_thread.join(3)
        assert not poll_thread.is_alive()

        # Once fresh collector data lands, stale flips to False and persisted cache updates.
        fresh = get_brain()
        assert fresh['stale'] is False
        assert [a['id'] for a in fresh['agents']] == ['claude:fresh-3']
        assert all(a['stale'] is False for a in fresh['agents'])
        assert fresh['mission'] == {'worktrees': [{'id': 'move2'}], 'crons': {'rows': [{'id': 'c2'}]}}

        updated = json.loads(gzip.decompress(snapshot_cache.read_bytes()))
        assert updated['stale'] is False
        assert [a['id'] for a in updated['agents']] == ['claude:fresh-3']
    finally:
        release.set()
        if poll_thread is not None:
            poll_thread.join(2)
        server.shutdown()
        http_thread.join()
        server.server_close()


def test_persisted_snapshot_survives_corrupt_file_and_initial_collector_failure(tmp_path):
    import gzip

    snapshot_cache = tmp_path / 'last-snapshot.json.gz'
    snapshot_cache.write_bytes(b'\x1f\x8btruncated-garbage')
    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[], removed=[])
    graph1 = dict(
        clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
        nodes=[dict(id='/workspace/notes/note.md', cluster='vault', label='note.md', deg=0)],
        links=[],
    )
    col1 = Mock()
    col1.poll.return_value = dict(
        agents=[dict(agent('claude:live-1'), family='claude', state='working', last_evidence=100)],
        events=[], errors=[],
    )
    b1 = brain.Brain({'c': col1}, watch, lambda: dict(graph1), snapshot_cache=snapshot_cache)
    assert json.loads(b1.snapshot)['stale'] is False
    assert json.loads(b1.snapshot)['agents'] == []
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b1.usage, 'poll', return_value={}):
        b1.poll(100)

    # Restart where the collector fails on the first poll: keep serving persisted stale agents.
    col2 = Mock()
    col2.poll.side_effect = RuntimeError('boom')
    b2 = brain.Brain({'c': col2}, watch, lambda: dict(graph1), snapshot_cache=snapshot_cache)
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b2.usage, 'poll', return_value={}):
        b2.poll(102)
        during_fail = json.loads(b2.snapshot)
        assert during_fail['stale'] is True
        assert [a['id'] for a in during_fail['agents']] == ['claude:live-1']
        assert all(a['stale'] is True for a in during_fail['agents'])
        # Persisted file was not overwritten with stale/failed output.
        on_disk = json.loads(gzip.decompress(snapshot_cache.read_bytes()))
        assert [a['id'] for a in on_disk['agents']] == ['claude:live-1']

        col2.poll.side_effect = None
        col2.poll.return_value = dict(
            agents=[dict(agent('claude:recovered'), family='claude', state='working', last_evidence=105)],
            events=[], errors=[],
        )
        b2.poll(105)
        recovered = json.loads(b2.snapshot)
        assert recovered['stale'] is False
        assert [a['id'] for a in recovered['agents']] == ['claude:recovered']
        assert all(a['stale'] is False for a in recovered['agents'])


def test_graph_rebuild_keeps_publishing_live_agents():
    import http.client
    import threading
    from http.server import ThreadingHTTPServer

    entered, release = threading.Event(), threading.Event()
    calls = 0
    g1 = dict(
        clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
        nodes=[dict(id='/tmp/one.md', cluster='vault', label='one.md', deg=0)],
        links=[],
    )
    g2 = dict(
        clusters=[dict(id='vault', label='vault', kind='vault', anchor=[0, 0, 0])],
        nodes=[dict(id='/tmp/two.md', cluster='vault', label='two.md', deg=0)],
        links=[],
    )
    def build_slow_on_rebuild():
        nonlocal calls
        calls += 1
        if calls == 1:
            return dict(g1)
        entered.set()
        assert release.wait(5)
        return dict(g2)

    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[], removed=[])
    col = Mock()
    col.poll.return_value = dict(
        agents=[dict(agent('claude:live'), family='claude', state='working', last_evidence=100)],
        events=[], errors=[],
    )
    with patch.object(brain, 'isolated_graph', build_slow_on_rebuild), \
            patch.object(brain, 'unreal_test_running', return_value=False):
        b = brain.Brain({'c': col}, watch, build_slow_on_rebuild)
        b.file_touches.update({'/tmp/one.md': 100, '/tmp/two.md': 100})
        server = ThreadingHTTPServer(('127.0.0.1', 0), brain.make_handler(b, Path(__file__).parent))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        def get_brain():
            conn = http.client.HTTPConnection('127.0.0.1', server.server_port)
            conn.request('GET', '/api/brain', headers={'Accept-Encoding': 'identity'})
            resp = conn.getresponse()
            body = json.loads(resp.read())
            conn.close()
            return body
        try:
            with patch.object(b.usage, 'poll', return_value={}):
                b.poll(100)
                if b.graph_worker is not None:
                    b.graph_worker.join(2)
                    b.poll(102)
                assert [n['id'] for n in get_brain()['nodes']] == ['/tmp/one.md']
                b.poll(702)
                assert entered.wait(2)
                b.poll(704)
                during = get_brain()
                assert [a['id'] for a in during['agents']] == ['claude:live']
                assert [n['id'] for n in during['nodes']] == ['/tmp/one.md']
                release.set()
                b.graph_worker.join(2)
                b.poll(706)
                done = get_brain()
                assert [a['id'] for a in done['agents']] == ['claude:live']
                assert [n['id'] for n in done['nodes']] == ['/tmp/two.md']
        finally:
            release.set()
            server.shutdown()
            thread.join()
            server.server_close()


def test_poll_failure_marks_snapshot_stale_and_recovers():
    """A poll exception must report an error and stale, never re-stamp old data as fresh."""
    watch = Mock()
    watch.changes.return_value = dict(added=[], removed=[])
    b = brain.Brain({}, watch, lambda: dict(clusters=[], nodes=[], links=[]))
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b.usage, 'poll', return_value={}):
        assert b.poll_safely(1000.0) is True
        assert json.loads(b.snapshot)['ts'] == 1000.0
        with patch.object(b, 'merge_agents', side_effect=KeyError('t')):
            assert b.poll_safely(1002.0) is False
        failed = json.loads(b.snapshot)
        assert failed['ts'] == 1000.0
        assert failed['stale'] is True
        assert failed['errors'] == [dict(collector='brain', error='KeyError')]
        assert b.poll_safely(1004.0) is True
    healed = json.loads(b.snapshot)
    assert healed['ts'] == 1004.0 and healed['errors'] == [] and healed['stale'] is False


def test_invalid_file_touches_cache_does_not_crash(tmp_path):
    state = tmp_path / 'state.json'
    state.write_text(json.dumps(dict(agents=[], file_touches={'/bad': 'oops', '/nan': float('nan'), '/valid': 100.0})))
    watch = Mock()
    watch.changes.return_value = dict(added=[], removed=[])
    b = brain.Brain({}, watch, lambda: dict(clusters=[], nodes=[], links=[]), state_cache=state)
    assert b.file_touches == {'/valid': 100.0}
    assert brain.valid_file_touches(['wrong shape']) == {}
