import json
import os
import time
from pathlib import Path

from collectors.claude import Collector

# ISO timestamps have microsecond precision; use the same precision for numeric rows.
NOW = round(time.time(), 6)
CWD = '/workspace/test-project'
P = CWD + '/file.py'


def setup(tmp_path):
    c = Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    c.proc.mkdir()
    path = tmp_path / '.claude/projects' / CWD.replace('/', '-') / 'session.jsonl'
    path.parent.mkdir(parents=True)
    return c, path


CALLS = iter(range(10**6))


def line(name='Read', args=None, t=NOW, call=None, **extra):
    return dict(timestamp=t, sessionId='session', cwd=CWD, type='assistant',
                message={'content': [{'type': 'text', 'text': 'PRIVATE MESSAGE'},
                         {'type': 'tool_use', 'id': call or f'call-{next(CALLS)}', 'name': name,
                          'input': args or {'file_path': P}}]}, **extra)


def result(call, t=NOW, error=None, **extra):
    block = {'type': 'tool_result', 'tool_use_id': call, 'content': 'PRIVATE OUTPUT'}
    if error is not None:
        block['is_error'] = error
    return dict(timestamp=t, sessionId='session', cwd=CWD, type='user',
                message={'role': 'user', 'content': [block]}, **extra)


def append(path, *rows):
    with path.open('a') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    os.utime(path, (NOW, NOW))


def process(c, cwd=CWD, args=('claude',)):
    p = c.proc / '123'
    p.mkdir()
    (p / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in args))
    (p / 'cwd').symlink_to(cwd)


def test_incremental_cutoff_partial_and_privacy(tmp_path):
    c, path = setup(tmp_path)
    append(path, line(t=NOW-7201), line(t=NOW-50))
    out = c.poll(NOW)
    assert len(out['events']) == 1
    assert out['agents'][0]['elapsed_s'] == 50
    assert 'PRIVATE' not in json.dumps(out)
    assert c.poll(NOW+1)['events'] == []
    raw = json.dumps(line('Write', t=NOW+2)).encode()
    with path.open('ab') as f:
        f.write(raw[:40])
    assert not c.poll(NOW+2)['events']
    with path.open('ab') as f:
        f.write(raw[40:] + b'\n')
    assert c.poll(NOW+3)['events'][0]['op'] == 'write'
    assert not c.poll(NOW+4)['events']


def test_tools_and_shell_destinations(tmp_path):
    c, path = setup(tmp_path)
    rows = [line(n) for n in ('Read', 'LS', 'Edit', 'Write', 'MultiEdit', 'NotebookEdit')]
    rows += [line('Glob', {'pattern': CWD+'/**/*.py'}), line('Grep', {'pattern': 'SECRET', 'path': CWD})]
    rows += [line('Bash', {'command': "cat /workspace/a > /workspace/b; cp /workspace/c /workspace/d; mv /workspace/e /workspace/f; tee -a /workspace/g; sed -i 's/x/y/' /workspace/h"})]
    append(path, *rows)
    events = c.poll(NOW)['events']
    assert [e['op'] for e in events[:6]] == ['read', 'read', 'write', 'write', 'write', 'write']
    assert [e['path'] for e in events[6:8]] == [CWD, CWD]
    assert sorted((e['op'], e['path'][11:]) for e in events[8:]) == sorted([
        ('read', 'a'), ('write', 'b'), ('read', 'c'), ('write', 'd'), ('read', 'e'), ('write', 'f'),
        ('write', 'g'), ('write', 'h')])
    assert 'SECRET' not in json.dumps(events)


def test_process_mapping_telegram_expiry_and_streak(tmp_path):
    c, path = setup(tmp_path)
    process(c, args=('claude', '--channels', 'plugin:telegram'))
    append(path, line(t=NOW-7000), line(t=NOW-1900), line(t=NOW-100))
    out = c.poll(NOW)
    a = out['agents'][0]
    assert a['label'] == 'CLAUDE · test-project (telegram)'
    assert a['started'] == NOW-1900  # exactly 30 minutes remains one streak
    assert c.poll(NOW+1000)['agents']
    (c.proc/'123/cmdline').unlink()
    assert not c.poll(NOW+1801)['agents']
    append(path, line(t=NOW+2100))
    os.utime(path, (NOW+2100, NOW+2100))
    assert c.poll(NOW+2100)['agents'][0]['elapsed_s'] == 0


def test_resume_overrides_project_and_stale_transcripts(tmp_path):
    c, path = setup(tmp_path)
    process(c, '/workspace/elsewhere', ('claude', '--resume', 'session'))
    append(path, line(t=NOW-500))
    assert c.poll(NOW)['agents'][0]['label'] == 'CLAUDE · elsewhere'
    c2 = Collector(c.home)
    c2.proc = c.proc
    os.utime(path, (NOW-21601, NOW-21601))
    assert c2.poll(NOW)['agents'][0]['alive'] is True


def test_children(tmp_path):
    c, path = setup(tmp_path)
    spawn = result('spawn-1', toolUseResult={'agentId': 'worker', 'status': 'async_launched'})
    append(path, line('Agent', {'prompt': 'PRIVATE CHILD', 'description': 'Check the build'}, call='spawn-1'),
           spawn, line(isSidechain=True, agentId='side'))
    sub = path.parent / 'session/subagents/agent-worker.jsonl'
    sub.parent.mkdir(parents=True)
    append(sub, line('Write', agentId='worker'))
    out = c.poll(NOW)
    agents = {a['id']: a for a in out['agents']}
    # One child per real agent id; never a second one named after the tool call.
    assert not any('spawn-1' in aid for aid in agents)
    assert agents['claude:session:agent:worker']['task'] == 'Check the build'
    assert agents['claude:session:agent:side']['parent'] == 'claude:session'
    assert agents['claude:session:agent:worker']['parent'] == 'claude:session'
    assert out['events'][-1]['agent_id'] == 'claude:session:agent:worker'
    assert 'PRIVATE' not in json.dumps(out)


def test_malformed_rotation_and_missing_proc(tmp_path):
    c, path = setup(tmp_path)
    append(path, [], {'timestamp': None}, line())
    with path.open('ab') as f:
        f.write(b'{broken}\n')
    assert len(c.poll(NOW)['events']) == 1
    path.unlink()
    append(path, line('Write'))
    assert c.poll(NOW+1)['events'][0]['op'] == 'write'
    c.proc = Path('/nonexistent-proc')
    assert c.poll(NOW)['errors'] == [{'collector': 'claude', 'error': 'FileNotFoundError'}]


def test_large_incremental_line_and_schema(tmp_path):
    c, path = setup(tmp_path)
    append(path, line())
    c.poll(NOW)
    row = line('Write', t=NOW+1)
    row['message']['content'][0]['text'] = 'PRIVATE' * 60000
    append(path, row)
    out = c.poll(NOW+1)
    assert len(out['events']) == 1
    assert set(out['events'][0]) == {'t', 'agent_id', 'op', 'path', 'call', 'id', 'evidence', 'activity_only'}
    assert set(out['agents'][0]) >= {'id','family','color','label','parent','status',
                                    'started','elapsed_s','target','last_tool', 'task', 'cwd',
                                    'branch', 'action', 'task_started', 'last_evidence', 'state',
                                    'state_reason', 'needs_you'}
    assert not c.poll(NOW+3)['events']


def test_iso_user_messages_and_target_directory(tmp_path):
    from datetime import datetime, timezone
    c, path = setup(tmp_path)
    row = line(t=datetime.fromtimestamp(NOW, timezone.utc).isoformat())
    user = line('Write')
    user['type'] = 'user'
    append(path, user, row, line('Bash', {'command': 'cp -t /workspace/dest /workspace/src'}))
    out = c.poll(NOW)
    # User-side tool_use blocks are not calls; cp -t marks the directory written.
    assert [(e['op'], e['path']) for e in out['events']] == [
        ('read', P), ('read', '/workspace/src'), ('write', '/workspace/dest')]


FIXTURE = Path(__file__).parent / 'fixtures/claude_real.jsonl'
REAL_CWD = '/workspace/demo-app'
REAL_SID = '11111111-2222-3333-4444-555555555555'


def real_rows(shift_to=NOW):
    """Sanitized real transcript lines, re-timed so the newest is `shift_to`."""
    from datetime import datetime
    rows = [json.loads(l) for l in FIXTURE.read_text().splitlines()]
    def ts(r):
        return datetime.fromisoformat(r['timestamp'].replace('Z', '+00:00')).timestamp()
    newest = max(ts(r) for r in rows if 'timestamp' in r)
    for r in rows:
        if 'timestamp' in r:
            r['timestamp'] = ts(r) - newest + shift_to
    return rows


def real_setup(tmp_path):
    c = Collector(tmp_path)
    c.proc = tmp_path / 'proc'
    c.proc.mkdir()
    path = tmp_path / '.claude/projects' / REAL_CWD.replace('/', '-') / (REAL_SID + '.jsonl')
    path.parent.mkdir(parents=True)
    return c, path


def test_real_lines_dedupe_pairing_title_and_child_identity(tmp_path):
    c, path = real_setup(tmp_path)
    process(c, REAL_CWD)
    append(path, *real_rows())
    out = c.poll(NOW + 1)
    main = next(a for a in out['agents'] if not a['parent'])
    # The duplicated Bash block counts once.
    calls = [r['call'] for r in out['results']]
    assert calls.count('toolu_synth_01') == 1
    assert {r['call']: r['ok'] for r in out['results']} == {
        'toolu_synth_01': True, 'toolu_synth_02': False,
        'toolu_synth_03': True}
    # Relative operand resolved against the cd; the failed redirect is tied to its call.
    failed = [(e['op'], e['path']) for e in out['events'] if e['call'] == 'toolu_synth_02']
    assert ('read', REAL_CWD + '/brain.py') in failed
    assert ('write', REAL_CWD + '/out.txt') in failed
    assert {r['agent_id'] for r in out['results']} == {main['id']}
    assert main['task'] == 'Brain readable rows'
    assert main['branch'] == 'master'
    assert (main['state'], main['state_reason'], main['action']) == ('ready', 'turn ended', 'Waiting for you')
    assert main['last_evidence'] == NOW
    assert not any(a['id'].endswith('toolu_synth_03') for a in out['agents'])
    assert 'PRIVATE' not in json.dumps(out)


def test_real_subagent_meta_title_and_finish(tmp_path):
    c, path = real_setup(tmp_path)
    process(c, REAL_CWD)
    append(path, *real_rows(NOW - 5))
    sub = path.parent / REAL_SID / 'subagents/agent-afba4763d2a5898f9.jsonl'
    sub.parent.mkdir(parents=True)
    sub.with_name(sub.stem + '.meta.json').write_text(json.dumps(
        {'agentType': 'Explore', 'description': 'Verify pickup, punch, reload, outfit', 'toolUseId': 'x'}))
    append(sub, dict(line('Read', t=NOW - 4), agentId='afba4763d2a5898f9', isSidechain=True))
    out = c.poll(NOW)
    child = next(a for a in out['agents'] if a['parent'])
    assert child['id'] == 'claude:' + REAL_SID + ':agent:afba4763d2a5898f9'
    assert child['task'] == 'Verify pickup, punch, reload, outfit'
    assert (child['state'], child['action']) == ('working', 'Reading file.py')
    done = dict(timestamp=NOW - 2, sessionId=REAL_SID, agentId='afba4763d2a5898f9',
                isSidechain=True, type='assistant',
                message={'role': 'assistant', 'stop_reason': 'end_turn', 'content': []})
    append(sub, done)
    child = next(a for a in c.poll(NOW)['agents'] if a['parent'])
    assert child['state'] == 'finished'
    assert not [a for a in c.poll(NOW + 1800)['agents'] if a['parent']]


def test_question_and_permission_wait_need_you(tmp_path):
    c, path = setup(tmp_path)
    process(c)
    append(path, line('AskUserQuestion', {'questions': ['PRIVATE']}, call='ask-1', t=NOW - 10))
    a = c.poll(NOW)['agents'][0]
    assert (a['state'], a['needs_you'], a['state_reason']) == ('waiting', True, 'asked you a question')
    append(path, result('ask-1', t=NOW + 1), line('Edit', call='edit-1', t=NOW + 2))
    a = c.poll(NOW + 3)['agents'][0]
    assert (a['state'], a['needs_you'], a['action']) == ('working', False, 'Editing file.py')
    # Silence after a fast tool is not an approval request: say so, never pin it.
    a = c.poll(NOW + 182)['agents'][0]
    assert (a['state'], a['needs_you'], a['state_reason']) == ('working', False, 'no update for 3m')


def test_task_clock_survives_pauses_and_heading_prompt_title(tmp_path):
    c, path = setup(tmp_path)
    process(c)
    prompt = dict(timestamp=NOW - 3000, sessionId='session', cwd=CWD, type='user',
                  message={'role': 'user', 'content': '# terrain1 — step 1: terrain streaming (Claude)\nPRIVATE body'})
    append(path, prompt, line(t=NOW - 2900), line(t=NOW - 60))
    a = c.poll(NOW)['agents'][0]
    assert a['task'] == 'terrain1 — step 1: terrain streaming'
    assert a['task_started'] == NOW - 3000      # through the 47-minute pause
    assert a['last_evidence'] == NOW - 60
    assert 'PRIVATE' not in json.dumps(a)


def test_process_match_requires_claude_binary(tmp_path):
    c, path = setup(tmp_path)
    process(c, args=('bash', '-c', 'claude -p "$(cat prompt)"'))
    assert c._processes() == []


def test_no_file_tools_and_large_output_are_visible_next_poll(tmp_path):
    c, path = setup(tmp_path)
    append(path, line())
    c.poll(NOW)
    # Big tool output followed by a new call must not queue behind 256 KiB ticks.
    large = result('previous', t=NOW+1)
    large['message']['content'][0]['content'] = 'x' * (3 * 1024 * 1024)
    append(path, large, line('Bash', {'command': 'pytest -q'}, t=NOW+1, call='test'),
           line('Agent', {'description': 'Check tests'}, t=NOW+1, call='spawn'))
    out = c.poll(NOW+2)
    assert {e['call'] for e in out['events']} == {'test', 'spawn'}
    assert all(e['op'] == 'tool' for e in out['events'])
    assert not c.poll(NOW+4)['events']


def test_subagent_reads_and_binding_beat_idle_session(tmp_path):
    c, path = setup(tmp_path)
    process(c, CWD)
    # Parent transcript is old (waiting on subagent), while another idle session in the same project is newer.
    append(path, line('Agent', {'description': 'Explore repo'}, t=NOW - 1900, call='spawn-1'))
    os.utime(path, (NOW - 1900, NOW - 1900))
    idle = path.parent / 'idle-other.jsonl'
    append(idle, dict(line('Read', t=NOW - 300, call='idle-read'), sessionId='idle-other'))
    os.utime(idle, (NOW - 300, NOW - 300))
    sub = path.parent / 'session/subagents/agent-sub1.jsonl'
    sub.parent.mkdir(parents=True)
    append(
        sub,
        line('Read', {'file_path': CWD + '/a.py'}, t=NOW - 10, call='r1', agentId='sub1'),
        line('Grep', {'pattern': 'foo', 'path': CWD + '/src'}, t=NOW - 9, call='g1', agentId='sub1'),
        line('Glob', {'pattern': CWD + '/lib/*.py'}, t=NOW - 8, call='gl1', agentId='sub1'),
        line('Edit', {'file_path': CWD + '/b.py'}, t=NOW - 7, call='e1', agentId='sub1'),
        line('Write', {'file_path': CWD + '/c.py'}, t=NOW - 6, call='w1', agentId='sub1'),
    )
    os.utime(sub, (NOW - 6, NOW - 6))
    out = c.poll(NOW)
    agents = {a['id']: a for a in out['agents']}
    child = agents['claude:session:agent:sub1']
    assert child['parent'] == 'claude:session'
    assert child['alive'] is True
    assert child['pid'] == 123
    assert agents['claude:session']['alive'] is True
    assert agents['claude:idle-other']['alive'] is False
    sub_events = [e for e in out['events'] if e['agent_id'] == 'claude:session:agent:sub1']
    assert [(e['op'], e['path']) for e in sub_events] == [
        ('read', CWD + '/a.py'),
        ('read', CWD + '/src'),
        ('read', CWD + '/lib'),
        ('write', CWD + '/b.py'),
        ('write', CWD + '/c.py'),
    ]


def test_nested_workflow_subagent_and_skips_journal(tmp_path):
    c, path = setup(tmp_path)
    process(c, CWD)
    append(path, line('Agent', {'description': 'Run workflow'}, t=NOW - 20, call='wf-spawn'))
    wf_dir = path.parent / 'session/subagents/workflows/wf_abc'
    wf_dir.mkdir(parents=True)
    journal = wf_dir / 'journal.jsonl'
    append(journal, line('Read', {'file_path': CWD + '/ignored.py'}, t=NOW - 10, call='j1', agentId='journal'))
    sub = wf_dir / 'agent-wf1.jsonl'
    append(sub, line('Read', {'file_path': CWD + '/wf.py'}, t=NOW - 5, call='wf-r1', agentId='wf1'))
    out = c.poll(NOW)
    agents = {a['id']: a for a in out['agents']}
    assert 'claude:session:agent:wf1' in agents
    assert agents['claude:session:agent:wf1']['parent'] == 'claude:session'
    assert agents['claude:session:agent:wf1']['alive'] is True
    assert not any('journal' in aid for aid in agents)
    assert not any(e['path'] == CWD + '/ignored.py' for e in out['events'])
    assert ('read', CWD + '/wf.py', 'claude:session:agent:wf1') in [
        (e['op'], e['path'], e['agent_id']) for e in out['events']
    ]


def test_agent_progress_inline_and_dedupe_with_subagent_file(tmp_path):
    c, path = setup(tmp_path)
    process(c, CWD)
    progress_read = {
        'type': 'progress',
        'timestamp': NOW - 8,
        'sessionId': 'session',
        'cwd': CWD,
        'data': {
            'type': 'agent_progress',
            'agentId': 'prog1',
            'message': {
                'type': 'assistant',
                'timestamp': NOW - 8,
                'message': {
                    'role': 'assistant',
                    'content': [
                        {'type': 'tool_use', 'id': 'dup-call', 'name': 'Read', 'input': {'file_path': CWD + '/one.py'}},
                        {'type': 'tool_use', 'id': 'inline-only', 'name': 'Edit', 'input': {'file_path': CWD + '/two.py'}},
                    ],
                },
            },
        },
    }
    append(path, line('Agent', {'description': 'Inline worker'}, t=NOW - 10, call='spawn-p'), progress_read)
    sub = path.parent / 'session/subagents/agent-prog1.jsonl'
    sub.parent.mkdir(parents=True)
    append(sub, line('Read', {'file_path': CWD + '/one.py'}, t=NOW - 8, call='dup-call', agentId='prog1'))
    out = c.poll(NOW)
    agents = {a['id']: a for a in out['agents']}
    assert agents['claude:session:agent:prog1']['parent'] == 'claude:session'
    child_events = [e for e in out['events'] if e['agent_id'] == 'claude:session:agent:prog1']
    assert [(e['call'], e['op'], e['path']) for e in child_events] == [
        ('dup-call', 'read', CWD + '/one.py'),
        ('inline-only', 'write', CWD + '/two.py'),
    ]


def test_subagent_inherits_parent_cwd_for_relative_and_default_tools(tmp_path):
    c, path = setup(tmp_path)
    # No live /proc match so cwd must come from parent transcript, not processes.
    append(path, line('Agent', {'description': 'Relative worker'}, t=NOW - 10, call='spawn-rel'))
    sub = path.parent / 'session/subagents/agent-rel1.jsonl'
    sub.parent.mkdir(parents=True)
    def no_cwd_line(name, args, call, t):
        row = line(name, args, t=t, call=call, agentId='rel1')
        row.pop('cwd', None)
        return row
    append(
        sub,
        no_cwd_line('Read', {'file_path': 'rel/a.py'}, 'r-rel', NOW - 5),
        no_cwd_line('Edit', {'file_path': 'rel/b.py'}, 'e-rel', NOW - 4),
        no_cwd_line('Grep', {'pattern': 'needle'}, 'g-def', NOW - 3),
        no_cwd_line('Glob', {'pattern': '**/*.py'}, 'gl-def', NOW - 2),
    )
    out = c.poll(NOW)
    child_events = [e for e in out['events'] if e['agent_id'] == 'claude:session:agent:rel1']
    assert [(e['op'], e['path']) for e in child_events] == [
        ('read', CWD + '/rel/a.py'),
        ('write', CWD + '/rel/b.py'),
        ('read', CWD),
        ('read', CWD),
    ]


def test_brain_end_to_end_claude_subagent_visibility_and_activity(tmp_path):
    from unittest.mock import Mock, patch
    import brain

    c, path = setup(tmp_path)
    process(c, CWD)
    append(path, line('Agent', {'description': 'Inspect files'}, t=NOW - 20, call='spawn-e2e'))
    sub = path.parent / 'session/subagents/agent-e2e.jsonl'
    sub.parent.mkdir(parents=True)
    append(
        sub,
        line('Read', {'file_path': CWD + '/x.py'}, t=NOW - 6, call='e2e-r', agentId='e2e'),
        line('Write', {'file_path': CWD + '/y.py'}, t=NOW - 4, call='e2e-w', agentId='e2e'),
    )
    watch = Mock()
    watch.exists.return_value = True
    watch.changes.return_value = dict(added=[], removed=[])
    b = brain.Brain(
        {'claude': c},
        watch,
        lambda: dict(clusters=[dict(id=CWD, label='test-project', kind='project', anchor=[0, 0, 0])], nodes=[], links=[]),
        isfile=lambda p: True,
    )
    with patch.object(brain, 'unreal_test_running', return_value=False), \
            patch.object(b.usage, 'poll', return_value={}):
        b.poll(NOW)
    snap = json.loads(b.snapshot)
    agents = {a['id']: a for a in snap['agents']}
    assert 'claude:session' in agents
    assert 'claude:session:agent:e2e' in agents
    assert agents['claude:session:agent:e2e']['parent'] == 'claude:session'
    child_events = [e for e in snap['events'] if e['agent_id'] == 'claude:session:agent:e2e']
    assert [(e['op'], e['path']) for e in child_events] == [
        ('read', CWD + '/x.py'),
        ('write', CWD + '/y.py'),
    ]
    assert sum(agents['claude:session:agent:e2e']['activity']['values']) > 0
