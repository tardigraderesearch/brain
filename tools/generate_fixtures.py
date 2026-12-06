#!/usr/bin/env python3
"""Generate deterministic synthetic fixtures for Brain tests and native viewer checks."""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TS = 1796100000.0


def _build_graph():
    clusters = [
        dict(id='vault', label='notes', kind='vault', anchor=[0.0, 0.0, 0.0]),
        dict(id='alpha', label='alpha', kind='project', anchor=[-2.4, 0.05, 1.4]),
        dict(id='beta', label='beta', kind='project', anchor=[2.2, -0.04, -1.8]),
        dict(id='gamma', label='gamma', kind='project', anchor=[1.8, 0.03, 2.3]),
    ]
    specs = [
        ('vault', '/workspace/notes', 'index.md', [f'note_{i:03d}.md' for i in range(1, 60)], 'wikilink'),
        ('alpha', '/workspace/alpha', 'README.md', [f'mod_{i:02d}.py' for i in range(1, 30)], 'import'),
        ('beta', '/workspace/beta', 'README.md', [f'src_{i:02d}.py' for i in range(1, 30)], 'import'),
        ('gamma', '/workspace/gamma', 'README.md', [f'lib_{i:02d}.py' for i in range(1, 30)], 'import'),
    ]
    nodes = []
    by_cluster = {}
    for cid, base, entry, rest, kind in specs:
        paths = [f'{base}/{entry}'] + [f'{base}/{name}' for name in rest]
        by_cluster[cid] = (paths, kind)
        for path in paths:
            nodes.append(dict(id=path, label=path.rsplit('/', 1)[-1], cluster=cid, deg=0))

    links = []
    seen = set()

    def add_link(src, dst, kind):
        if src == dst:
            return False
        pair = (src, dst) if src < dst else (dst, src)
        if pair in seen:
            return False
        seen.add(pair)
        links.append(dict(s=src, t=dst, kind=kind))
        return True

    for cid, (paths, kind) in by_cluster.items():
        for i in range(1, len(paths)):
            add_link(paths[(i - 1) // 2], paths[i], kind)

    for cid, (paths, kind) in by_cluster.items():
        n = len(paths)
        target_chords = n + 1 if cid == 'vault' else n
        added = 0
        for step in (5, 7, 11, 13):
            for i in range(n):
                if added >= target_chords:
                    break
                if add_link(paths[i], paths[(i + step) % n], kind):
                    added += 1
            if added >= target_chords:
                break

    for cid in ('alpha', 'beta', 'gamma'):
        add_link(f'/workspace/{cid}/README.md', '/workspace/notes/index.md', 'ref')

    counts = Counter(endpoint for link in links for endpoint in (link['s'], link['t']))
    for node in nodes:
        node['deg'] = counts[node['id']]
    return clusters, nodes, links


def build_sample_snapshot():
    """Build the 9-key minimal snapshot shared by fixture_min.json and brain_v2_sample.json."""
    clusters, nodes, links = _build_graph()
    agent_specs = [
        ('hermes:demo', 'hermes', '#FFD400', 'Hermes', None, '/workspace/notes/index.md', '/workspace/notes'),
        ('gpt:demo', 'gpt', '#FFFFFF', 'Codex', 'hermes:demo', '/workspace/alpha/README.md', '/workspace/alpha'),
        ('claude:demo', 'claude', '#FF8A00', 'Claude', None, '/workspace/beta/README.md', '/workspace/beta'),
        ('agy:demo', 'agy', '#2F8BFF', 'Antigravity', None, '/workspace/gamma/README.md', '/workspace/gamma'),
    ]
    agents = [
        dict(
            id=aid,
            family=family,
            color=color,
            label=label,
            parent=parent,
            target=target,
            cwd=cwd,
            status='working',
            state='working',
            started=TS - 180,
            elapsed_s=180,
            last_tool='Read',
        )
        for aid, family, color, label, parent, target, cwd in agent_specs
    ]
    node_ids = [n['id'] for n in nodes]
    agent_ids = [a['id'] for a in agents]
    events = [
        dict(
            t=TS - 29 + i,
            agent_id=agent_ids[i % len(agent_ids)],
            op='read' if i % 2 == 0 else 'write',
            path=node_ids[(i * 7) % len(node_ids)],
            ok=True,
        )
        for i in range(30)
    ]
    built_indices = [0, 60, 90, 120, 65]
    built = [
        dict(
            path=node_ids[idx],
            agent_id=agent_ids[i % len(agent_ids)],
            first_t=TS - 120,
            last_t=TS - 10,
            exists=True,
        )
        for i, idx in enumerate(built_indices)
    ]
    return dict(
        ts=TS,
        unreal_test_running=False,
        clusters=clusters,
        nodes=nodes,
        links=links,
        agents=agents,
        events=events,
        built=built,
        errors=[],
    )


def build_live_snapshot():
    """Build a full live snapshot with 8 agents across all 4 families and mission telemetry."""
    base = build_sample_snapshot()
    nodes = base['nodes']
    node_ids = [n['id'] for n in nodes]

    agents = [
        dict(
            id='hermes:main',
            family='hermes',
            color='#FFD400',
            label='Hermes',
            parent=None,
            status='working',
            state='working',
            started=TS - 420,
            elapsed_s=420,
            task_started=TS - 600,
            last_evidence=TS - 2,
            last_tool='Read',
            lane='notes',
            lane_id='/workspace/notes',
            cwd='/workspace/notes',
            target='/workspace/notes/index.md',
            task='Synthesize workspace index',
            action='Reading index.md',
            model='hermes-3-70b',
            activity=dict(start=TS - 120, step=4, values=[0.8, 0.9, 0.7]),
            tokens={'in': 4200, 'out': 950, 'cache_read': 18000},
        ),
        dict(
            id='hermes:sub1',
            family='hermes',
            color='#FFD400',
            label='Hermes Worker',
            parent='hermes:main',
            status='working',
            state='working',
            started=TS - 180,
            elapsed_s=180,
            task_started=TS - 180,
            last_evidence=TS - 4,
            last_tool='Grep',
            lane='alpha',
            lane_id='/workspace/alpha',
            cwd='/workspace/alpha',
            target='/workspace/alpha/mod_01.py',
            task='Scan alpha module exports',
            action='Searching mod_01.py',
            model='hermes-3-70b',
            activity=dict(start=TS - 120, step=4, values=[0.6, 0.7, 0.8]),
            tokens={'in': 1800, 'out': 420, 'cache_read': 6200},
        ),
        dict(
            id='gpt:alpha',
            family='gpt',
            color='#FFFFFF',
            label='Codex Alpha',
            parent='hermes:main',
            status='working',
            state='working',
            started=TS - 240,
            elapsed_s=240,
            task_started=TS - 300,
            last_evidence=TS - 3,
            last_tool='Edit',
            lane='alpha',
            lane_id='/workspace/alpha',
            cwd='/workspace/alpha',
            target='/workspace/alpha/README.md',
            task='Refactor alpha pipeline',
            action='Editing README.md',
            model='gpt-5.3-codex',
            activity=dict(start=TS - 120, step=4, values=[0.9, 0.85, 0.95]),
            tokens={'in': 3100, 'out': 1120, 'cache_read': 24000},
        ),
        dict(
            id='gpt:beta',
            family='gpt',
            color='#FFFFFF',
            label='Codex Beta',
            parent=None,
            status='idle',
            state='waiting',
            started=TS - 900,
            elapsed_s=0,
            task_started=TS - 900,
            last_evidence=TS - 65,
            last_tool='Bash',
            lane='beta',
            lane_id='/workspace/beta',
            cwd='/workspace/beta',
            target='/workspace/beta/src_02.py',
            task='Verify beta test suite',
            action='Waiting for next step',
            model='gpt-5.3-codex',
            activity=dict(start=TS - 120, step=4, values=[0.2, 0.1, 0.0]),
            tokens={'in': 2600, 'out': 840, 'cache_read': 15400},
        ),
        dict(
            id='claude:beta',
            family='claude',
            color='#FF8A00',
            label='Claude Beta',
            parent=None,
            status='working',
            state='working',
            started=TS - 310,
            elapsed_s=310,
            task_started=TS - 480,
            last_evidence=TS - 1,
            last_tool='Write',
            lane='beta',
            lane_id='/workspace/beta',
            cwd='/workspace/beta',
            target='/workspace/beta/README.md',
            task='Document beta architecture',
            action='Writing README.md',
            model='claude-opus-4-6',
            activity=dict(start=TS - 120, step=4, values=[0.85, 0.9, 0.88]),
            tokens={'in': 5400, 'out': 1640, 'cache_read': 42000},
        ),
        dict(
            id='claude:sub1',
            family='claude',
            color='#FF8A00',
            label='Claude Reviewer',
            parent='claude:beta',
            status='idle',
            state='waiting',
            needs_you=True,
            state_reason='asked you a question',
            started=TS - 120,
            elapsed_s=0,
            task_started=TS - 150,
            last_evidence=TS - 15,
            last_tool='AskUserQuestion',
            lane='beta',
            lane_id='/workspace/beta',
            cwd='/workspace/beta',
            target='/workspace/beta/src_05.py',
            task='Confirm beta schema choice',
            action='Asked you a question',
            model='claude-haiku-4-5',
            activity=dict(start=TS - 120, step=4, values=[0.1, 0.1, 0.05]),
            tokens={'in': 980, 'out': 260, 'cache_read': 4100},
        ),
        dict(
            id='agy:gamma',
            family='agy',
            color='#2F8BFF',
            label='Antigravity Gamma',
            parent=None,
            status='working',
            state='working',
            started=TS - 210,
            elapsed_s=210,
            task_started=TS - 360,
            last_evidence=TS - 5,
            last_tool='edit_file',
            lane='gamma',
            lane_id='/workspace/gamma',
            cwd='/workspace/gamma',
            target='/workspace/gamma/README.md',
            task='Update gamma bindings',
            action='Editing README.md',
            model='gemini-3-pro',
            activity=dict(start=TS - 120, step=4, values=[0.75, 0.82, 0.78]),
            tokens={'in': 3900, 'out': 910, 'cache_read': 19500},
        ),
        dict(
            id='agy:sub1',
            family='agy',
            color='#2F8BFF',
            label='Antigravity Helper',
            parent='agy:gamma',
            status='idle',
            state='waiting',
            started=TS - 95,
            elapsed_s=0,
            task_started=TS - 95,
            last_evidence=TS - 45,
            last_tool='read_file',
            lane='gamma',
            lane_id='/workspace/gamma',
            cwd='/workspace/gamma',
            target='/workspace/gamma/lib_03.py',
            task='Inspect gamma helpers',
            action='Idle',
            model='gemini-3-flash',
            activity=dict(start=TS - 120, step=4, values=[0.15, 0.1, 0.0]),
            tokens={'in': 1100, 'out': 310, 'cache_read': 5200},
        ),
    ]

    agent_ids = [a['id'] for a in agents]
    events = [
        dict(
            t=TS - 29 + i,
            agent_id=agent_ids[i % len(agent_ids)],
            op='read' if i % 2 == 0 else 'write',
            path=node_ids[(i * 7) % len(node_ids)],
            ok=True,
        )
        for i in range(30)
    ]
    built = [
        dict(
            path=node_ids[idx],
            agent_id=agent_ids[i % len(agent_ids)],
            first_t=TS - 120,
            last_t=TS - 10,
            exists=True,
        )
        for i, idx in enumerate([0, 60, 90, 120, 65])
    ]
    receipts = [
        dict(
            id='job:20261201-01',
            t=TS - 90,
            kind='job',
            level='ok',
            agent_id='gpt:alpha',
            text='Alpha unit checks passed',
            lane_id='/workspace/alpha',
        ),
        dict(
            id='finish:claude:beta',
            t=TS - 40,
            kind='finish',
            level='ok',
            agent_id='claude:beta',
            text='Beta doc pass · Finished',
            lane_id='/workspace/beta',
        ),
    ]
    needs_you = [
        dict(
            id='ask:claude:sub1',
            t=TS - 15,
            kind='ask',
            agent_id='claude:sub1',
            text='Confirm beta schema choice',
            lane_id='/workspace/beta',
        ),
    ]
    relationships = [
        dict(id='spawn:hermes:main>hermes:sub1', kind='spawn', source='hermes:main', target='hermes:sub1'),
        dict(id='spawn:hermes:main>gpt:alpha', kind='spawn', source='hermes:main', target='gpt:alpha'),
        dict(id='spawn:claude:beta>claude:sub1', kind='spawn', source='claude:beta', target='claude:sub1'),
        dict(id='spawn:agy:gamma>agy:sub1', kind='spawn', source='agy:gamma', target='agy:sub1'),
    ]
    usage = dict(
        claude=dict(week_used=42, reset_in_h=18),
        codex=dict(week_used=35, reset_in_h=72),
    )
    crons = [
        dict(
            id='cron-notes-index',
            owner='Hermes',
            name='Refresh notes index',
            schedule='*/15 * * * *',
            enabled=True,
            next=TS + 600,
            last=TS - 300,
            status='ok',
            model='hermes-3-70b',
            provider='Hermes',
        ),
        dict(
            id='cron-alpha-check',
            owner='Codex',
            name='Nightly alpha lint',
            schedule='0 * * * *',
            enabled=True,
            next=TS + 1800,
            last=TS - 1800,
            status='ok',
            model='gpt-5.3-codex',
            provider='OpenAI',
        ),
    ]
    worktrees = [
        dict(id='alpha', path='/workspace/alpha', branch='main', dirty=False, ahead=1),
        dict(id='beta', path='/workspace/beta', branch='feat/docs', dirty=True, ahead=2),
        dict(id='gamma', path='/workspace/gamma', branch='main', dirty=False, ahead=0),
    ]
    mission = dict(
        worktrees=worktrees,
        columns=[dict(id=c, title=c.upper()) for c in ('queued', 'working', 'waiting', 'review', 'merge-ready', 'merged')],
        trunk=dict(ahead_main=3, last=dict(subject='Update workspace pipeline', t=TS - 1200), commits=[]),
        machine=dict(
            budget=dict(total=64.0, free_ram=24.5, reserved=16.0, free_vram=8.0, vram_used=4.0, vram_reserved=4.0),
            rows=[],
            disk=dict(home=dict(free_gb=250), data=dict(free_gb=500)),
            error=None,
        ),
        needs=needs_you,
        log=[dict(t=TS - 60, kind='commit', level='ok', lane='alpha', text='Committed alpha refactor')],
        cost=dict(
            plans=[
                dict(id='claude', label='Claude', week_used=42, reset_in_h=18, per_hour=1.1, hours_left=18, before_reset=True),
                dict(id='codex', label='Codex', week_used=35, reset_in_h=72, per_hour=0.8, hours_left=72, before_reset=True),
            ],
            tokens=[dict(id=a['id'], family=a['family'], model=a['model'], lane=a['lane'], tokens=a['tokens']) for a in agents],
        ),
        crons=dict(rows=crons),
    )

    return dict(
        ts=TS,
        unreal_test_running=False,
        clusters=base['clusters'],
        nodes=nodes,
        links=base['links'],
        agents=agents,
        events=events,
        built=built,
        errors=[],
        receipts=receipts,
        needs_you=needs_you,
        relationships=relationships,
        usage=usage,
        mission=mission,
        crons=crons,
    )


def build_claude_real_lines():
    sid = '11111111-2222-3333-4444-555555555555'
    cwd = '/workspace/demo-app'
    return [
        {'type': 'custom-title', 'sessionId': sid, 'customTitle': 'Brain readable rows'},
        {
            'type': 'user',
            'timestamp': '2026-12-01T03:51:46.933Z',
            'sessionId': sid,
            'cwd': cwd,
            'gitBranch': 'master',
            'message': {'role': 'user', 'content': 'Inspect repository layout\nPRIVATE body'},
        },
        {
            'type': 'assistant',
            'timestamp': '2026-12-01T03:51:46.933Z',
            'sessionId': sid,
            'cwd': cwd,
            'gitBranch': 'master',
            'message': {
                'role': 'assistant',
                'model': 'claude-fixture',
                'content': [
                    {'type': 'text', 'text': 'PRIVATE'},
                    {
                        'type': 'tool_use',
                        'id': 'toolu_synth_01',
                        'name': 'Bash',
                        'input': {'command': 'ls -la', 'description': 'Survey repo layout and doc sizes'},
                    },
                ],
            },
        },
        {
            'type': 'assistant',
            'timestamp': '2026-12-01T03:51:47.000Z',
            'sessionId': sid,
            'cwd': cwd,
            'gitBranch': 'master',
            'message': {
                'role': 'assistant',
                'model': 'claude-fixture',
                'content': [
                    {
                        'type': 'tool_use',
                        'id': 'toolu_synth_01',
                        'name': 'Bash',
                        'input': {'command': 'ls -la', 'description': 'Survey repo layout and doc sizes'},
                    },
                    {
                        'type': 'tool_use',
                        'id': 'toolu_synth_02',
                        'name': 'Bash',
                        'input': {
                            'command': 'cd /workspace/demo-app && cat brain.py > out.txt',
                            'description': 'Write test output',
                        },
                    },
                ],
            },
        },
        {
            'type': 'assistant',
            'timestamp': '2026-12-01T03:52:10.000Z',
            'sessionId': sid,
            'cwd': cwd,
            'gitBranch': 'master',
            'message': {
                'role': 'assistant',
                'model': 'claude-fixture',
                'content': [
                    {
                        'type': 'tool_use',
                        'id': 'toolu_synth_02',
                        'name': 'Bash',
                        'input': {
                            'command': 'cd /workspace/demo-app && cat brain.py > out.txt',
                            'description': 'Write test output',
                        },
                    },
                    {
                        'type': 'tool_use',
                        'id': 'toolu_synth_03',
                        'name': 'Agent',
                        'input': {'description': 'Verify helper', 'prompt': 'PRIVATE'},
                    },
                ],
            },
        },
        {
            'type': 'user',
            'timestamp': '2026-12-01T03:52:12.000Z',
            'sessionId': sid,
            'cwd': cwd,
            'message': {
                'role': 'user',
                'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_synth_01', 'is_error': False, 'content': 'PRIVATE'}],
            },
        },
        {
            'type': 'user',
            'timestamp': '2026-12-01T03:52:13.000Z',
            'sessionId': sid,
            'cwd': cwd,
            'message': {
                'role': 'user',
                'content': [
                    {'type': 'tool_result', 'tool_use_id': 'toolu_synth_02', 'is_error': True, 'content': 'PRIVATE error'}
                ],
            },
        },
        {
            'type': 'user',
            'timestamp': '2026-12-01T03:52:14.000Z',
            'sessionId': sid,
            'cwd': cwd,
            'toolUseResult': {'agentId': 'sub_synth_01', 'status': 'completed'},
            'message': {
                'role': 'user',
                'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_synth_03', 'is_error': False, 'content': 'PRIVATE'}],
            },
        },
        {
            'type': 'assistant',
            'timestamp': '2026-12-01T03:52:15.339Z',
            'sessionId': sid,
            'cwd': cwd,
            'message': {
                'role': 'assistant',
                'model': 'claude-fixture',
                'stop_reason': 'end_turn',
                'content': [{'type': 'text', 'text': 'PRIVATE summary'}],
            },
        },
    ]


def build_agy_fixtures():
    home = '/workspace/demo'
    observed = [
        {
            'step_index': 1,
            'created_at': '2026-11-30T22:10:00Z',
            'tool_calls': [
                {'name': 'read_file', 'args': {'Path': json.dumps(f'{home}/projects/alpha/main.py')}},
            ],
        },
        {
            'step_index': 2,
            'created_at': '2026-11-30T22:10:05Z',
            'tool_calls': [
                {
                    'name': 'edit_file',
                    'args': {
                        'Path': json.dumps(f'{home}/projects/alpha/main.py'),
                        'Target': json.dumps('PRIVATE'),
                        'Replacement': json.dumps('PRIVATE'),
                    },
                },
            ],
        },
        {
            'step_index': 3,
            'created_at': '2026-11-30T22:10:10Z',
            'tool_calls': [
                {
                    'name': 'write_file',
                    'args': {
                        'Path': json.dumps(f'{home}/projects/alpha/utils.py'),
                        'Content': json.dumps('PRIVATE'),
                    },
                },
            ],
        },
    ]
    commands = [
        {
            'step_index': 10,
            'created_at': '2026-11-30T22:12:00Z',
            'tool_calls': [
                {'name': 'run_command', 'args': {'CommandLine': json.dumps(f'cd {home}/projects/alpha')}},
            ],
        },
    ]
    batch = [
        {
            'step_index': 202,
            'created_at': '2026-11-30T22:16:33Z',
            'tool_calls': [
                {
                    'name': 'read_file',
                    'args': {'Path': json.dumps(f'{home}/projects/alpha/tests/WeatherVisualsTests.cpp')},
                },
                {
                    'name': 'read_file',
                    'args': {'Path': json.dumps(f'{home}/projects/alpha/tests/WeatherTests.cpp')},
                },
                {
                    'name': 'edit_file',
                    'args': {
                        'Path': json.dumps(f'{home}/projects/alpha/tests/WeatherVisualsTests.cpp'),
                        'Target': json.dumps('PRIVATE'),
                        'Replacement': json.dumps('PRIVATE'),
                    },
                },
                {
                    'name': 'run_command',
                    'args': {'CommandLine': json.dumps(f'cd {home}/projects/alpha/wt-tools && git status')},
                },
                {
                    'name': 'send_message',
                    'args': {'Recipient': json.dumps('conv-child'), 'Message': json.dumps('PRIVATE message')},
                },
            ],
        },
        {
            'step_index': 203,
            'created_at': '2026-11-30T22:17:05Z',
            'content': f'Made 1 replacement in {home}/projects/alpha/tests/WeatherVisualsTests.cpp',
        },
        {
            'step_index': 204,
            'created_at': '2026-11-30T22:17:08Z',
            'content': 'Command exited with code 0\nPRIVATE output',
        },
        {
            'step_index': 205,
            'created_at': '2026-11-30T22:17:10Z',
            'content': 'Message sent to conv-child',
        },
    ]
    return observed, commands, batch


def build_live_agent_fixtures():
    cwd = '/work/demo-project'
    now = 100000
    codex_exec = [
        {
            'type': 'session_meta',
            'timestamp': now,
            'payload': {
                'id': 'run1',
                'timestamp': now,
                'cwd': cwd,
                'source': 'exec',
                'cli_version': '0.160.0',
                'model_provider': 'openai',
            },
        },
        {
            'type': 'turn_context',
            'timestamp': now,
            'payload': {'cwd': cwd, 'model': 'gpt-fixture', 'model_provider': 'openai'},
        },
        {
            'type': 'response_item',
            'timestamp': now,
            'payload': {
                'role': 'user',
                'content': [{'type': 'input_text', 'text': 'Build the Demo report\nPrivate body'}],
            },
        },
        {
            'type': 'event_msg',
            'timestamp': now,
            'payload': {'type': 'task_started', 'started_at': now},
        },
        {
            'type': 'response_item',
            'timestamp': now,
            'payload': {
                'type': 'function_call',
                'call_id': 'call-1',
                'name': 'exec_command',
                'arguments': '{"cmd":"ls"}',
            },
        },
    ]
    claude_headless = [
        {
            'type': 'user',
            'timestamp': now,
            'sessionId': 'headless',
            'cwd': cwd,
            'message': {'role': 'user', 'content': 'Review the Demo report\nPrivate body'},
        },
        {
            'type': 'assistant',
            'timestamp': now,
            'sessionId': 'headless',
            'cwd': cwd,
            'message': {
                'role': 'assistant',
                'model': 'claude-fixture',
                'content': [
                    {'type': 'text', 'text': 'Private body'},
                    {
                        'type': 'tool_use',
                        'id': 'call-h1',
                        'name': 'Read',
                        'input': {'file_path': f'{cwd}/report.md'},
                    },
                ],
            },
        },
    ]
    return codex_exec, claude_headless


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def _write_jsonl(path, rows, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {'separators': (',', ':')} if compact else {}
    path.write_text(''.join(json.dumps(row, **kwargs) + '\n' for row in rows))


def main():
    sample = build_sample_snapshot()
    _write_json(ROOT / 'native/tests/fixture_min.json', sample)
    _write_json(ROOT / 'tests/fixtures/brain_v2_sample.json', sample)
    _write_json(ROOT / 'native/tests/live_snapshot.json', build_live_snapshot())
    _write_jsonl(ROOT / 'tests/fixtures/claude_real.jsonl', build_claude_real_lines(), compact=True)

    agy_observed, agy_commands, agy_batch = build_agy_fixtures()
    _write_jsonl(ROOT / 'tests/fixtures/agy_observed.jsonl', agy_observed, compact=True)
    _write_jsonl(ROOT / 'tests/fixtures/agy_commands.jsonl', agy_commands, compact=True)
    _write_jsonl(ROOT / 'tests/fixtures/agy_batch.jsonl', agy_batch, compact=True)

    codex_exec, claude_headless = build_live_agent_fixtures()
    _write_jsonl(ROOT / 'tests/fixtures/live_agents/codex_exec.jsonl', codex_exec, compact=True)
    _write_jsonl(ROOT / 'tests/fixtures/live_agents/claude_headless.jsonl', claude_headless, compact=True)


if __name__ == '__main__':
    main()
