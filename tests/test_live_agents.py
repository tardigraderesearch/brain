"""Fixture regressions for every CLI mode and Brain's process-backed lifecycle."""
import json
import os
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import brain
import graphdata
from collectors import codex, claude, hermes, agy
from collectors.processes import inventory, bind

FIXTURES = Path(__file__).parent / 'fixtures/live_agents'
NOW = 100000
CWD = '/work/demo-project'


def proc(root, pid, argv, cwd=CWD, transcript=None):
    p = root / str(pid)
    p.mkdir(parents=True)
    (p / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in argv))
    (p / 'cwd').symlink_to(cwd)
    if transcript:
        (p / 'fd').mkdir()
        (p / 'fd/3').symlink_to(transcript)
    return p


def transcript(home, family, name, template, **changes):
    root = home / ('.codex/sessions' if family == 'gpt' else '.claude/projects/-work-demo-project')
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    text = (FIXTURES / template).read_text()
    for a, b in changes.items():
        text = text.replace(a, b)
    path.write_text(text)
    os.utime(path, (NOW, NOW))
    return path


def merged(reports, now=NOW):
    b = brain.Brain({}, Mock(), lambda: {})
    b.merge_agents(now, reports)
    return b


def test_codex_exec_and_tui_same_cwd_flat_and_nested_rollouts(tmp_path):
    c = codex.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    first = transcript(tmp_path, 'gpt', 'exec.jsonl', 'codex_exec.jsonl')
    second = transcript(tmp_path, 'gpt', 'tui.jsonl', 'codex_exec.jsonl', **{'"id":"run1"': '"id":"run2"', '"source":"exec"': '"source":"cli"'})
    rows = first.read_text().splitlines()
    head = json.loads(rows[0])
    head['payload']['base_instructions'] = 'x' * 24000  # real CLI metadata exceeds 8 KiB
    first.write_text(json.dumps(head) + '\n' + '\n'.join(rows[1:]) + '\n')
    os.utime(first, (NOW, NOW))
    proc(c.proc, 11, ['codex', 'exec'], transcript=first)
    proc(c.proc, 12, ['codex'], transcript=second)
    result = c.poll(NOW)
    assert not result['errors']
    assert {a['pid'] for a in result['agents']} == {11, 12}
    assert all(a['task'] == 'Build the Demo report' and a['model'] == 'gpt-fixture' for a in result['agents'])
    assert 'Private body' not in json.dumps(result)
    b = merged({'codex': result})
    assert len(b.agents) == 2
    assert all(a['state'] == 'working' for a in b.agents.values())
    assert all(a['lane'] == 'demo-project' for a in b.agents.values())
    assert graphdata.cluster_for_path(CWD + '/report.md', b.graph['clusters']) == CWD
    quiet = merged({'codex': c.poll(NOW + 22000)}, NOW + 22000)
    assert len(quiet.agents) == 2
    assert all(a['state'] == 'waiting' for a in quiet.agents.values())


def test_headless_claude_any_cwd_and_interactive_resume(tmp_path):
    c = claude.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    first = transcript(tmp_path, 'claude', 'headless.jsonl', 'claude_headless.jsonl')
    second = transcript(tmp_path, 'claude', 'interactive.jsonl', 'claude_headless.jsonl', headless='interactive')
    proc(c.proc, 21, ['claude', '-p', 'Review'], transcript=first)
    proc(c.proc, 22, ['claude', '--resume', 'interactive'], transcript=second)
    r = c.poll(NOW)
    assert not r['errors']
    assert len(r['agents']) == 2
    assert all(a['task'] == 'Review the Demo report' and a['provider'] == 'anthropic' for a in r['agents'])
    assert all(a['model'] == 'claude-fixture' for a in r['agents'])
    assert 'Private body' not in json.dumps(r)
    b = merged({'claude': c.poll(NOW + 22000)}, NOW + 22000)
    assert {a['state'] for a in b.agents.values()} == {'waiting'}
    assert len(b.agents) == 2


def test_gateway_claude_children_belong_to_hermes(tmp_path, monkeypatch):
    root = tmp_path / 'proc'
    gateway = proc(root, 100, [str(tmp_path / '.hermes/python3'), '-I', '-c', 'bootstrap', 'gateway', 'run'])
    (gateway / 'stat').write_text('100 (python3) S 1 ' + '0 ' * 22)
    shell = proc(root, 101, ['sh'])
    (shell / 'stat').write_text('101 (sh) S 100 ' + '0 ' * 22)
    helper = proc(root, 106, [str(tmp_path / '.hermes/python3'), str(tmp_path / '.hermes/scripts/helper-bot.py')])
    (helper / 'stat').write_text('106 (python3) S 1 ' + '0 ' * 22)
    zombie_gw = proc(root, 108, [str(tmp_path / '.hermes/python3'), 'gateway', 'run'])
    (zombie_gw / 'stat').write_text('108 (python3) Z 1 ' + '0 ' * 22)
    hermes_child_tx = transcript(tmp_path, 'claude', 'hermes-child-sid.jsonl', 'claude_headless.jsonl')
    for pid, parent, argv in [
        (102, 100, ['claude', '-p', '--input-format', 'stream-json', '--output-format', 'stream-json', '--session-id', 'hermes-child-sid']),
        (103, 101, ['claude', '-p', '--input-format', 'stream-json', '--output-format', 'stream-json']),
        (104, 1, ['claude', '-p', '--input-format', 'stream-json', '--output-format', 'stream-json']),
        (105, 1, ['claude']),
        (107, 106, ['claude', '-p', 'real']),
        (109, 108, ['claude', '-p', 'real2']),
    ]:
        p = proc(root, pid, argv, transcript=hermes_child_tx if pid == 102 else None)
        (p / 'stat').write_text(f'{pid} (claude) S {parent} ' + '0 ' * 22)
    c = claude.Collector(tmp_path)
    c.proc = root
    h = hermes.Collector(tmp_path)
    h.proc = root
    def poll_hermes(now, result):
        result['agents'].append(dict(id='hermes:gw', family='hermes', pid=100, alive=True,
                                     state='ready', status='idle', action='Waiting for you',
                                     last_evidence=1, started=1))
    monkeypatch.setattr(h, '_poll', poll_hermes)
    cr, hr = c.poll(NOW), h.poll(NOW)
    assert {a['pid'] for a in cr['agents']} == {104, 105, 107, 109}
    assert 'claude:hermes-child-sid' not in {a['id'] for a in cr['agents']}
    gw = merged({'claude': cr, 'hermes': hr}).agents['hermes:gw']
    assert (gw['pid'], gw['state'], gw['status'], gw['action']) == (100, 'working', 'working', None)
    (root / '102' / 'cmdline').unlink()
    (root / '103' / 'cmdline').unlink()
    assert h.poll(NOW + 1)['agents'][0]['state'] == 'ready'


def test_explicit_finish_lingers_exactly_thirty_minutes(tmp_path):
    c = codex.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    c.proc.mkdir()
    path = transcript(tmp_path, 'gpt', 'exec.jsonl', 'codex_exec.jsonl')
    with path.open('a') as f:
        f.write(json.dumps(dict(type='event_msg', timestamp=NOW, payload=dict(type='task_complete'))) + '\n')
    os.utime(path, (NOW, NOW))
    b = merged({'codex': c.poll(NOW)})
    assert next(iter(b.agents.values()))['state'] == 'done'
    b.merge_agents(NOW + 1799, {'codex': c.poll(NOW + 1799)})
    assert len(b.agents) == 1
    b.merge_agents(NOW + 1800, {'codex': c.poll(NOW + 1800)})
    assert not b.agents


def test_disappeared_idle_process_keeps_a_completion_receipt(tmp_path):
    c = claude.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    path = transcript(tmp_path, 'claude', 'headless.jsonl', 'claude_headless.jsonl')
    p = proc(c.proc, 21, ['claude', '-p'], transcript=path)
    b = merged({'claude': c.poll(NOW + 22000)}, NOW + 22000)
    (p / 'cmdline').unlink()
    b.merge_agents(NOW + 22003, {'claude': c.poll(NOW + 22003)})
    assert next(iter(b.agents.values()))['state'] == 'done'
    b.merge_agents(NOW + 23803, {'claude': c.poll(NOW + 23803)})
    assert not b.agents


def test_process_identity_ignores_servers_shell_prompts_and_zombies(tmp_path):
    proc(tmp_path, 1, ['bash', '-c', 'codex exec something'])
    proc(tmp_path, 2, ['codex', 'app-server'])
    proc(tmp_path, 3, ['codex', 'exec-server'])
    p = proc(tmp_path, 4, ['codex', 'exec'])
    (p / 'stat').write_text('4 (codex) Z 1 ' + '0 ' * 22)
    proc(tmp_path, 5, ['node', '/opt/codex/bin/codex.js', 'exec'])
    assert [p['pid'] for p in inventory('gpt', tmp_path)] == [5]
    assert inventory('claude', tmp_path) == []


def test_hermes_live_lease_survives_old_messages(tmp_path, monkeypatch):
    root = tmp_path / '.hermes'
    root.mkdir()
    with sqlite3.connect(root / 'state.db') as db:
        db.executescript('CREATE TABLE sessions(id, started_at, cwd, model); CREATE TABLE messages(session_id, timestamp, role);')
        db.execute('INSERT INTO sessions VALUES ("gw", 1, ?, "hermes-model")', (CWD,))
        db.execute('INSERT INTO messages VALUES ("gw", 1, "assistant")')
    c = hermes.Collector(tmp_path)
    monkeypatch.setattr(c, 'live_sessions', lambda: {'gw': dict(pid=33, cwd=CWD)})
    b = merged({'hermes': c.poll(NOW)})
    a = next(iter(b.agents.values()))
    assert (a['pid'], a['state'], a['model'], a['lane']) == (33, 'waiting', 'hermes-model', 'demo-project')


def test_external_training_folder_does_not_fall_into_game_cluster(monkeypatch, tmp_path):
    monkeypatch.setattr(graphdata, 'HOME', tmp_path)
    loose = graphdata.HOME / 'Projects/sandbox'
    loose.mkdir(parents=True)
    monkeypatch.setattr(graphdata, 'EXTRA_ROOTS', (loose,))
    cwd = str(loose / 'nested/demo-project')
    assert brain.resolve_lane(cwd, [loose]) == ('demo-project', cwd)


def test_antigravity_prompt_only_transcript_and_engine_liveness(tmp_path):
    c = agy.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    p = proc(c.proc, 41, ['language_server_linux_x64'])
    path = tmp_path / '.gemini/antigravity-cli/brain/agy-session/.system_generated/logs/transcript.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(role='user', content='Inspect Epic assets\nprivate body',
                                   cwd=CWD, model='gemini-fixture', timestamp=NOW)) + '\n')
    os.utime(path, (NOW, NOW))
    b = merged({'agy': c.poll(NOW)})
    a = next(iter(b.agents.values()))
    assert (a['state'], a['pid'], a['task'], a['model']) == ('working', 41, 'Inspect Epic assets', 'gemini-fixture')
    (p / 'cmdline').unlink()
    b.merge_agents(NOW + 1, {'agy': c.poll(NOW + 1)})
    assert next(iter(b.agents.values()))['state'] == 'dead'


def test_headless_claude_completion_is_done_not_dead(tmp_path):
    c = claude.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    c.proc.mkdir()
    path = transcript(tmp_path, 'claude', 'headless.jsonl', 'claude_headless.jsonl')
    with path.open('a') as f:
        f.write(json.dumps(dict(type='assistant', timestamp=NOW, sessionId='headless', cwd=CWD,
                               message=dict(role='assistant', stop_reason='end_turn', content=[]))) + '\n')
    os.utime(path, (NOW, NOW))
    b = merged({'claude': c.poll(NOW)})
    assert next(iter(b.agents.values()))['state'] == 'done'
    b.merge_agents(NOW + 1799, {'claude': c.poll(NOW + 1799)})
    assert len(b.agents) == 1
    b.merge_agents(NOW + 1800, {'claude': c.poll(NOW + 1800)})
    assert not b.agents


def test_codex_mise_binary_cd_option_binds_lane_rollout(tmp_path):
    c = codex.Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    path = transcript(tmp_path, 'gpt', 'lane.jsonl', 'codex_exec.jsonl')
    proc(c.proc, 51, ['/opt/mise/installs/codex/1/bin/codex',
                      'exec', '--json', '-C', CWD], cwd='/work')
    result = c.poll(NOW)
    assert not result['errors']
    agent = next(a for a in result['agents'] if a['pid'] == 51)
    assert agent['cwd'] == CWD
    assert agent['model'] == 'gpt-fixture'
    assert agent['alive']


def test_parallel_processes_have_models_parents_and_fade(tmp_path):
    root = tmp_path / 'proc'
    parent = proc(root, 100, ['hermes'])
    (parent / 'stat').write_text('100 (hermes) S 1 ' + '0 ' * 22)
    shell = proc(root, 101, ['bash'])
    (shell / 'stat').write_text('101 (bash) S 100 ' + '0 ' * 22)
    for pid in range(110, 120):
        p = proc(root, pid, ['codex', 'exec', '-m', 'gpt-6.1-terra', '-C', '/work/train'])
        (p / 'stat').write_text(f'{pid} (codex) S 101 ' + '0 ' * 22)
    c = codex.Collector(tmp_path)
    c.proc = root
    result = c.poll(NOW)
    rows = result['agents']
    assert len(rows) == 10
    assert all(a['model'] == 'gpt-6.1-terra' and a['cwd'] == '/work/train' for a in rows)
    h = dict(id='hermes:parent', family='hermes', label='parent', pid=100, alive=True, state='working')
    b = merged({'codex': result, 'hermes': dict(agents=[h], errors=[])})
    assert all(a['parent'] == 'hermes:parent' for a in b.agents.values() if a['family'] == 'gpt')
    for pid in range(110, 120):
        (root / str(pid) / 'cmdline').unlink()
    b.merge_agents(NOW + 6, {'codex': c.poll(NOW + 6)})
    assert all(a['state'] in ('done', 'dead') for a in b.agents.values() if a['family'] == 'gpt')


def test_gateway_session_stays_visible_and_emits_file_events(tmp_path):
    root = tmp_path / 'proc'
    gateway = proc(root, 100, [str(tmp_path / '.hermes/python3'), 'gateway', 'run'])
    (gateway / 'stat').write_text('100 (python3) S 1 ' + '0 ' * 22)
    state = tmp_path / '.hermes'
    state.mkdir()
    with sqlite3.connect(state / 'state.db') as db:
        db.executescript('''CREATE TABLE sessions (id TEXT, source TEXT, parent_session_id TEXT,
                            started_at REAL, ended_at REAL, cwd TEXT);
                            CREATE TABLE messages (session_id TEXT, timestamp REAL, role TEXT, tool_calls TEXT);''')
        db.execute('INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?)',
                   ('gw', 'telegram', 'old-parent', 1, None, CWD))
        calls = [{'function': {'name': name, 'arguments': json.dumps(args)}} for name, args in [
            ('read_file', {'path': 'read.py'}), ('search_files', {'path': 'src'}),
            ('write_file', {'path': 'write.py'}), ('patch', {'path': 'patch.py'}),
            ('terminal', {'command': f'cat {tmp_path}/repo/file.py'})]]
        db.execute('INSERT INTO messages VALUES (?, ?, ?, ?)', ('gw', NOW, 'assistant', json.dumps(calls)))
    c = hermes.Collector(tmp_path)
    c.proc = root
    report = c.poll(NOW)
    b = merged({'hermes': report})
    visible = brain.visible_agents(b.agents.values(), NOW)
    assert [(a['id'], a['color'], a['alive'], a['parent']) for a in visible] == [
        ('hermes:gw', '#FFD400', True, None)]
    assert [e['op'] for e in report['events']] == ['read', 'read', 'write', 'write', 'read']
    assert all(e['agent_id'] == 'hermes:gw' for e in report['events'])
    # The gateway keeps an inactive session visible beyond the transcript window.
    later = c.poll(NOW + 10000)
    assert brain.visible_agents(merged({'hermes': later}, NOW + 10000).agents.values(), NOW + 10000)[0]['id'] == 'hermes:gw'
    (gateway / 'cmdline').unlink()
    assert not brain.visible_agents(merged({'hermes': c.poll(NOW + 10001)}, NOW + 10001).agents.values(), NOW + 10001)


def test_gateway_session_key_lease_and_tilde_terminal_events(tmp_path):
    root = tmp_path / 'proc'
    state = tmp_path / '.hermes'
    (state / 'runtime').mkdir(parents=True)
    gateway = proc(root, 100, [str(state / 'python3'), '-I', '-c', 'bootstrap', 'gateway', 'run'], cwd=str(state))
    (root / 'stat').write_text('btime 1000\n')
    (gateway / 'stat').write_text('100 (python3) S 1 ' + '0 ' * 20)
    (state / 'runtime' / 'active_sessions.json').write_text(json.dumps({
        'entries': [{'session_id': 'agent:main:telegram:dm:100001', 'pid': 100, 'process_start_time': 1000.0}]
    }))
    with sqlite3.connect(state / 'state.db') as db:
        db.executescript('''CREATE TABLE sessions (id TEXT, source TEXT, parent_session_id TEXT,
                            started_at REAL, ended_at REAL, cwd TEXT, session_key TEXT, billing_provider TEXT);
                            CREATE TABLE messages (session_id TEXT, timestamp REAL, role TEXT, tool_calls TEXT);''')
        db.execute('INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                   ('20261130_151643_1680d38c', 'telegram', '20261130_150309_17fbb498',
                    1, None, None, 'agent:main:telegram:dm:100001', 'claude-direct'))
        calls = [{'function': {'name': name, 'arguments': json.dumps(args)}} for name, args in [
            ('read_file', {'path': '~/a.py'}),
            ('write_file', {'path': '~/b.py'}),
            ('patch', {'path': '~/c.py'}),
            ('search_files', {'path': '~/src'}),
            ('terminal', {'command': 'cat ~/notes.md > ~/out.md'}),
        ]]
        db.execute('INSERT INTO messages VALUES (?, ?, ?, ?)', ('20261130_151643_1680d38c', NOW, 'assistant', json.dumps(calls)))
    c = hermes.Collector(tmp_path)
    c.proc = root
    report = c.poll(NOW)
    b = merged({'hermes': report})
    visible = brain.visible_agents(b.agents.values(), NOW)
    assert len(visible) == 1
    row = visible[0]
    assert (row['id'], row['color'], row['alive'], row['pid'], row['parent'], row['cwd'], row['provider']) == (
        'hermes:20261130_151643_1680d38c', '#FFD400', True, 100, None, None, 'claude-direct')
    assert [e['op'] for e in report['events']] == ['read', 'write', 'write', 'read', 'read', 'write']
    assert all(not e['activity_only'] and e['agent_id'] == 'hermes:20261130_151643_1680d38c' for e in report['events'])
    assert [e['path'] for e in report['events']] == [
        str(tmp_path / p) for p in ('a.py', 'b.py', 'c.py', 'src', 'notes.md', 'out.md')]
