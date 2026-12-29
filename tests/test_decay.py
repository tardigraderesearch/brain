from unittest.mock import Mock
from brain import Brain, FILES_PER_CLUSTER, FILE_DECAY_SECONDS


def test_files_expire_caps_prefer_recent_and_pins_survive():
    b = Brain({}, Mock())
    b.graph = dict(clusters=[dict(id='vault'), dict(id='empty')], nodes=[
        dict(id=f'/file/{i}', cluster='vault') for i in range(200)], links=[
        dict(s='/file/0', t='/file/199')])
    b.file_touches = {f'/file/{i}': 10000-i for i in range(200)}
    b.graph['nodes'].append(dict(id='/old', cluster='vault'))
    b.file_touches['/old'] = 10000-FILE_DECAY_SECONDS
    assert len(b.payload(10000, False, {}, [])['nodes']) == FILES_PER_CLUSTER
    b.add_receipt(dict(id='failure', level='fail', kind='job', t=1,
                       path='/old', text='Fix this file'))
    data = b.payload(10000, False, {}, [])
    nodes = {n['id']: n for n in data['nodes']}
    assert nodes['/old']['pinned']
    assert '/file/0' in nodes and '/file/199' not in nodes
    assert data['links'] == []
    expired = b.payload(20000, False, {}, [])
    assert [n['id'] for n in expired['nodes']] == ['/old']
    assert expired['clusters'] == b.graph['clusters']


def test_read_touch_survives_event_window_and_state_restart(tmp_path):
    b = Brain({}, Mock(), state_cache=tmp_path/'state.json')
    b.file_touches['/a'] = 10000
    data = dict(ts=10001, agents=[], events=[], built=[], relationships=[],
                receipts=[], needs_you=[], usage={})
    b._save_state_cache(10001, data)
    restored = Brain({}, Mock(), state_cache=tmp_path/'state.json')
    restored.graph = dict(clusters=[dict(id='vault')], nodes=[dict(id='/a', cluster='vault')], links=[])
    assert restored.payload(10002, False, {}, [])['nodes'][0]['last_touch'] == 10000
    assert restored.payload(17200, False, {}, [])['nodes'] == []


def test_untouched_pin_has_stable_topology_timestamp():
    b = Brain({}, Mock())
    b.graph = dict(clusters=[dict(id='vault')], nodes=[dict(id='/old', cluster='vault')], links=[])
    b.add_receipt(dict(id='failure', level='fail', kind='job', t=1, path='/old', text='Fix'))
    assert b.payload(10000, False, {}, [])['nodes'] == b.payload(10002, False, {}, [])['nodes']


def test_process_placeholder_ages_from_process_birth(tmp_path):
    import os
    from collectors.processes import inventory, placeholders
    (tmp_path / 'stat').write_text('btime 10000\n')
    process = tmp_path / '123'; process.mkdir()
    (process / 'cmdline').write_bytes(b'agy\0--remote-control\0')
    (process / 'cwd').symlink_to('/work')
    fields = ['S', '1'] + ['0'] * 18
    fields[19] = str(60 * os.sysconf('SC_CLK_TCK'))
    (process / 'stat').write_text('123 (agy) ' + ' '.join(fields))
    processes = inventory('agy', tmp_path)
    assert processes[0]['started'] == 10060
    rows = []; placeholders(processes, rows, 'agy', 12000)
    from brain import visible_agents
    assert visible_agents(rows, 12000)[0]['state'] == 'dormant'
    assert visible_agents(rows, 17260) == []
