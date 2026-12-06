"""Codex identity, completed-item evidence and coder-job verdicts.

Record shapes are sanitized from real rollouts / job dirs of 2026-11-30
(jobs 20261130-203648, -200149, -180112, -175337).
"""
import json
import os
from pathlib import Path
import sqlite3
import time

import pytest

from collectors import codex
from collectors.codex import Collector

A1 = '0aaaaaaa-1111-7000-8000-000000000001'   # job 200149 attempt 1
A2 = '0aaaaaaa-2222-7000-8000-000000000002'   # job 200149 attempt 2 (== output.log)
OTHER = '0bbbbbbb-3333-7000-8000-000000000003'  # unrelated thread, same cwd
CHILD = '0ccccccc-4444-7000-8000-000000000004'  # spawned by attempt 2
NOW = time.time()


class Env:
    def __init__(self, home):
        self.home = home
        self.repo = str(home / 'work/demo-app')
        self.day = home / '.codex/sessions/2026/11/30'
        self.day.mkdir(parents=True)
        self.jobs = home / '.hermes/state/coder-jobs'
        self.jobs.mkdir(parents=True)

    def rollout(self, uuid, *rows, source='exec', age=0):
        path = self.day / f'rollout-2026-11-30T20-10-58-{uuid}.jsonl'
        head = {'type': 'session_meta', 'timestamp': NOW - 900,
                'payload': {'id': uuid, 'source': source, 'cli_version': '0.160.0', 'cwd': self.repo,
                            'timestamp': NOW - 900}}
        with path.open('a') as f:
            if path.stat().st_size == 0:
                f.write(json.dumps(head) + '\n')
            for row in rows:
                f.write(json.dumps(row) + '\n')
        os.utime(path, (NOW - age, NOW - age))
        return path

    def job(self, name, task='Update viewer\nlong private body', **files):
        path = self.jobs / name
        path.mkdir(exist_ok=True)
        (path / 'meta.json').write_text(json.dumps({'id': name, 'repo': self.repo, 'task': task,
                                                    'started': '2026-11-30 20:01:49', 'via': 'coder-launch'}))
        (path / 'pid').write_text(str(os.getpid()))
        for fname, text in files.items():
            target = path / fname.replace('__', '/').replace('_log', '.log')
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text)
        return path


def item(kind, iid, turn='t1', **fields):
    return {'type': 'event_msg', 'timestamp': NOW - 10,
            'payload': {'type': 'item_completed', 'thread_id': 'th', 'turn_id': turn,
                        'started_at_ms': int((NOW - 11) * 1000), 'completed_at_ms': int((NOW - 10) * 1000),
                        'item': dict(type=kind, id=iid, **fields)}}


def command(iid, cmd, code=0, parsed=None, cwd='file:///work/demo-app', turn='t1'):
    fields = dict(cwd=cwd, command=['/usr/bin/bash', '-lc', cmd], status='completed',
                  parsed_cmd=parsed if parsed is not None else [{'type': 'unknown', 'cmd': cmd}])
    if code is not None:
        fields['exit_code'] = code
    return item('CommandExecution', iid, turn=turn, **fields)


def wrapper(call, code):
    return {'type': 'response_item', 'timestamp': NOW - 12,
            'payload': {'type': 'custom_tool_call', 'name': 'exec', 'call_id': call, 'input': code}}


def wrapper_output(call):
    return {'type': 'response_item', 'timestamp': NOW - 9,
            'payload': {'type': 'custom_tool_call_output', 'call_id': call,
                        'output': [{'type': 'input_text', 'text': 'PRIVATE STDOUT'}]}}


def thread_db(home):
    db = sqlite3.connect(home / '.codex/state_5.sqlite')
    db.execute('CREATE TABLE threads (id TEXT, rollout_path TEXT, name TEXT, title TEXT, cwd TEXT, '
               'git_branch TEXT, source TEXT, updated_at INTEGER)')
    db.execute('CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT)')
    db.execute('INSERT INTO threads VALUES (?,?,?,?,?,?,?,?)',
               (OTHER, '', 'Check assistant status', 'u alive?', '/w', 'master', 'cli', int(NOW)))
    db.execute('INSERT INTO threads VALUES (?,?,?,?,?,?,?,?)',
               (CHILD, '', None, 'PRIVATE first line of a prompt that goes on\nand on PRIVATE', '/w', None, 'cli', int(NOW)))
    db.execute('INSERT INTO thread_spawn_edges VALUES (?,?)', (A2, CHILD))
    db.commit()
    db.close()


@pytest.mark.parametrize('order', ['rollout_first', 'job_first'])
def test_job_attempts_share_one_worker_and_event_owner(tmp_path, order):
    env = Env(tmp_path)
    thread_db(tmp_path)
    col = Collector(tmp_path)
    read = command('exec-1', 'cat README.md', parsed=[{'type': 'read', 'name': 'README.md', 'path': 'README.md',
                                                       'cmd': 'cat README.md'}])
    if order == 'job_first':
        env.job('20261130-200149', attempts__1_log=f'session id: {A1}\n', attempts__2_log=f'session id: {A2}\n',
                output_log=f'banner\nsession id: {A2}\n')
    env.rollout(A1, read)
    env.rollout(A2, command('exec-2', 'cat a.py', parsed=[{'type': 'read', 'path': 'a.py', 'name': 'a.py', 'cmd': 'x'}]))
    env.rollout(OTHER, command('exec-3', 'ls', parsed=[{'type': 'list_files', 'cmd': 'ls'}]), source='cli')
    env.rollout(CHILD, command('exec-4', 'cat b.py', parsed=[{'type': 'read', 'path': 'b.py', 'name': 'b.py', 'cmd': 'x'}]),
                source='cli')
    first = col.poll(NOW)
    assert first['errors'] == []
    if order == 'rollout_first':
        assert {e['agent_id'] for e in first['events']} >= {'gpt:' + str(env.day / f'rollout-2026-11-30T20-10-58-{A1}.jsonl')}
        env.job('20261130-200149', attempts__1_log=f'session id: {A1}\n', attempts__2_log=f'session id: {A2}\n',
                output_log=f'banner\nsession id: {A2}\n')
    second = col.poll(NOW + 2)
    third = col.poll(NOW + 4)
    job = 'gpt:job:20261130-200149'
    for result in (second, third):
        ids = [a['id'] for a in result['agents']]
        assert ids.count(job) == 1
        assert sum(1 for i in ids if i.endswith(f'{A1}.jsonl') or i.endswith(f'{A2}.jsonl')) == 0
        assert any(i.endswith(f'{OTHER}.jsonl') for i in ids)  # same cwd is not an identity
    events = first['events'] + second['events'] + third['events']
    assert len(events) == 4 and len({e['id'] for e in events}) == 4   # nothing replayed
    owners = {e['path'].rsplit('/', 1)[-1]: e['agent_id'] for e in events}
    if order == 'job_first':
        assert owners['README.md'] == owners['a.py'] == job
    else:
        aliases = second['aliases']
        assert set(aliases.values()) == {job} and len(aliases) == 2
    assert owners['.'.join(['b', 'py'])].endswith(f'{CHILD}.jsonl')
    rows = {a['id']: a for a in third['agents']}
    child = next(a for a in rows.values() if a['id'].endswith(f'{CHILD}.jsonl'))
    other = next(a for a in rows.values() if a['id'].endswith(f'{OTHER}.jsonl'))
    assert child['parent'] == job
    assert third['relationships'] == [dict(id=f'spawn:{job}>{child["id"]}', kind='spawn', source=job,
                                           target=child['id'], t=NOW - 900)]
    assert other['task'] == 'Check assistant status' and other['branch'] == 'master'
    assert 'PRIVATE' not in json.dumps(third).replace('PRIVATE first line of a prompt that goes on', '')
    assert rows[job]['task'] == 'Update viewer' and 'task_detail' not in rows[job]
    assert rows[job]['task_started'] == codex._local_time('2026-11-30 20:01:49', 0)


def test_completed_items_win_over_wrapper_echoes(tmp_path):
    env = Env(tmp_path)
    col = Collector(tmp_path)
    exists = tmp_path / 'work/demo-app/native/tests'
    exists.mkdir(parents=True)
    path = env.rollout(A1,
        wrapper('call_1', 'await tools.exec_command({cmd: "cat x.py"}); await tools.apply_patch("*** Update File: y.py");'),
        command('exec-a', 'cat x.py', parsed=[{'type': 'read', 'name': 'x.py', 'path': 'x.py', 'cmd': 'cat x.py'}]),
        command('exec-b', 'cat x.py', parsed=[{'type': 'read', 'name': 'x.py', 'path': 'x.py', 'cmd': 'cat x.py'}]),
        command('exec-a', 'cat x.py', parsed=[{'type': 'read', 'name': 'x.py', 'path': 'x.py', 'cmd': 'cat x.py'}]),
        item('FileChange', 'patch-1', status='completed',
             changes={'/work/demo-app/native/tests/conftest.py': {'type': 'update', 'unified_diff': 'PRIVATE',
                                                                    'move_path': None}}))
    first = col.poll(NOW)
    env.rollout(A1, wrapper_output('call_1'),
        command('exec-c', 'pytest -q', code=1),
        command('exec-d', 'cat "my notes.md"', code=None, cwd='file:///work/my%20dir',
                parsed=[{'type': 'read', 'path': 'my notes.md', 'name': 'my notes.md', 'cmd': 'x'}]),
        item('FileChange', 'patch-2', status='failed',
             changes={'/work/demo-app/README.md': {'type': 'update', 'unified_diff': 'PRIVATE'}}),
        item('FileChange', 'patch-3', status='completed',
             changes={'file:///work/demo-app/old%20name.md': {'type': 'update', 'move_path': '/work/demo-app/new name.md'}}),
        item('FileChange', 'patch-4', status='completed',
             changes={'/work/demo-app/added.py': {'type': 'add', 'content': 'PRIVATE'}}))
    second = col.poll(NOW + 2)
    assert first['errors'] == second['errors'] == []
    events = first['events'] + second['events']
    summary = [(e['op'], e['path'], e['evidence'], e.get('ok'), e.get('change'), e.get('from_path')) for e in events if e['op'] != 'tool']
    assert summary == [
        ('read', '/work/demo-app/x.py', 'inferred', True, None, None),
        ('read', '/work/demo-app/x.py', 'inferred', True, None, None),     # distinct item ids
        ('write', '/work/demo-app/native/tests/conftest.py', 'confirmed', True, 'update', None),
        ('read', '/work/my dir/my notes.md', 'inferred', None, None, None),     # no exit code: unknown
        ('write', '/work/demo-app/README.md', 'attempt', False, 'update', None),
        ('write', '/work/demo-app/new name.md', 'confirmed', True, 'move', '/work/demo-app/old name.md'),
        ('write', '/work/demo-app/added.py', 'confirmed', True, 'add', None),
    ]
    assert len({e['id'] for e in events}) == len(events)
    assert second['results'] == [dict(agent_id='gpt:' + str(path), call='call_1', ok=None, t=NOW - 9)]
    assert 'PRIVATE' not in json.dumps([first, second])
    row = second['agents'][0]
    assert row['action'] == 'Edited added.py'


def test_failed_command_is_a_last_result(tmp_path):
    env = Env(tmp_path)
    col = Collector(tmp_path)
    env.rollout(A1, command('exec-c', 'pytest -q', code=1), source='cli')
    row = col.poll(NOW)['agents'][0]
    assert (row['state'], row['state_reason'], row['action']) == ('working', 'last command failed',
                                                                 'Command failed (exit 1): pytest -q')
    assert row['needs_you'] is False
    env.rollout(A1, command('exec-d', 'pytest -q', code=0, turn='t2'), source='cli')
    row = col.poll(NOW + 2)['agents'][0]
    assert (row['state'], row['action']) == ('working', 'Ran pytest -q')
    env.rollout(A1, {'type': 'event_msg', 'timestamp': NOW - 5, 'payload': {'type': 'task_complete'}}, source='cli')
    row = col.poll(NOW + 4)['agents'][0]
    assert (row['state'], row['needs_you']) == ('ready', False)


JOBS = {
    '20261130-203648': dict(finished='1796096407', status='0', verdict=dict(
        status='pass', accept=dict(passed=True, skipped=False, rc='0'), files_changed_count=13,
        files_changed=['brain.py', 'native/hud.py', '../escape.py', '/etc/passwd'])),
    '20261130-200149': dict(status='1', verdict=dict(
        status='fail', accept=dict(passed=False, skipped=False, rc='1'), files_changed_count=12, failure_kinds=[])),
    '20261130-180112': dict(status='cancelled'),
    '20261130-175337': dict(status='0', verdict=dict(status='pass-scope-violation', files_changed_count=3,
                                                     accept=dict(passed=True, skipped=False, rc='0'))),
    '20261130-170000': dict(status='0', verdict=dict(status='pass', timed_out=True, files_changed_count=1,
                                                     accept=dict(passed=True, skipped=False, rc='0'))),
    '20261130-160000': dict(status='0', verdict=dict(status='pass', files_changed_count=2,
                                                     accept=dict(passed=None, skipped=True, rc=''))),
}
EXPECT = {
    '20261130-203648': ('ok', 'Update viewer · 13 files changed · checks passed', 'finished'),
    '20261130-200149': ('fail', 'Update viewer · Acceptance failed · exit 1 · 12 files changed', 'failed'),
    '20261130-180112': ('warn', 'Update viewer · Cancelled', 'cancelled'),
    '20261130-175337': ('warn', 'Update viewer · Scope violation · 3 files changed · review it', 'finished'),
    '20261130-170000': ('warn', 'Update viewer · 1 file changed · checks passed · timed out', 'finished'),
    '20261130-160000': ('warn', 'Update viewer · 2 files changed · checks skipped', 'finished'),
}


def test_verdicts_read_once_and_land_between_polls(tmp_path, monkeypatch):
    env = Env(tmp_path)
    col = Collector(tmp_path)
    parses = []
    real = Collector._read_verdict
    def counted(self, path):
        verdict = real(self, path)
        parses.append(path.name)   # successful parses only
        return verdict
    monkeypatch.setattr(Collector, '_read_verdict', counted)
    assert col.poll(NOW)['receipts'] == []          # startup: nothing yet
    for name in JOBS:
        env.job(name)                                 # discovered running...
    col.poll(NOW + 1)
    for name, spec in JOBS.items():                   # ...and landed between polls
        path = env.jobs / name
        (path / 'status').write_text(spec['status'])
        if 'finished' in spec:
            (path / 'finished').write_text(spec['finished'])
        if 'verdict' in spec:
            (path / 'verdict.json').write_text('{"status": "pa')   # still being written
    delayed = col.poll(NOW + 2)
    assert [r['id'] for r in delayed['receipts']] == ['job:20261130-180112']  # cancel needs no verdict
    for name, spec in JOBS.items():
        if 'verdict' in spec:
            (env.jobs / name / 'verdict.json').write_text(json.dumps(spec['verdict']))
    landed = col.poll(NOW + 3)
    again = col.poll(NOW + 4)
    assert again['receipts'] == []
    receipts = {r['id'][4:]: r for r in delayed['receipts'] + landed['receipts']}
    assert set(receipts) == set(JOBS)
    for name, (level, text, state) in EXPECT.items():
        assert (receipts[name]['level'], receipts[name]['text']) == (level, text), name
    assert sorted(parses) == sorted(n for n in JOBS if 'verdict' in JOBS[n])   # once each
    good = receipts['20261130-203648']
    assert good['t'] == 1796096407.0 and good['files_count'] == 13
    assert good['files'] == [env.repo + '/brain.py', env.repo + '/native/hud.py']
    assert receipts['20261130-175337']['needs_you'] is True
    rows = {a['id'][8:]: a for a in again['agents']}
    for name, (_level, _text, state) in EXPECT.items():
        if name in rows:
            assert rows[name]['state'] == state
    assert rows['20261130-200149']['needs_you'] and rows['20261130-200149']['ended_at'] == receipts['20261130-200149']['t']


def test_startup_history_and_pid_loss_is_recoverable(tmp_path):
    env = Env(tmp_path)
    old = env.job('20261129-010101')
    (old / 'status').write_text('0')
    for p in [old, *old.iterdir()]:
        os.utime(p, (NOW - 9000, NOW - 9000))
    recent = env.job('20261130-203648')
    (recent / 'status').write_text('0')
    (recent / 'verdict.json').write_text(json.dumps(JOBS['20261130-203648']['verdict']))
    live = env.job('20261130-210000')
    col = Collector(tmp_path)
    first = col.poll(NOW)
    assert [(r['id'], r['historical']) for r in first['receipts']] == [('job:20261130-203648', True)]
    (live / 'pid').write_text('999999999')
    row = next(a for a in col.poll(NOW + 2)['agents'] if a['id'].endswith('210000'))
    assert row['state'] == 'lost'
    (live / 'status').write_text('0')
    (live / 'verdict.json').write_text(json.dumps(JOBS['20261130-203648']['verdict']))
    late = col.poll(NOW + 4)
    assert [r['id'] for r in late['receipts']] == ['job:20261130-210000']
    assert late['receipts'][0]['historical'] is False


def test_resolved_marker_unpins_even_after_job_retired(tmp_path):
    import brain
    from unittest.mock import Mock
    env = Env(tmp_path)
    job = env.job('20261203-214232')
    collector = Collector(tmp_path)
    collector.proc = tmp_path / 'proc'
    b = brain.Brain({'codex': collector}, Mock())
    b.add_receipt(dict(id='job:20261203-214232', kind='job', level='fail', text='failed', t=NOW))
    collector._retired.add(job.name)
    b.collect(NOW, [])
    assert 'job:' + job.name in b.pins
    (job / 'resolved').write_text('superseded\n')
    b.collect(NOW + 1, [])
    assert 'job:' + job.name not in b.pins
