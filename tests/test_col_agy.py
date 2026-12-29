import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch
from subprocess import CompletedProcess, TimeoutExpired

from collectors.agy import Collector, command_events, tool_events

FIXTURE = Path(__file__).parent / 'fixtures/agy_observed.jsonl'
HOME = '/workspace/demo'


class AntigravityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.root = self.home / '.gemini/antigravity-cli'
        self.now = time.time()
        self.collector = Collector(self.home)
        self.collector.proc = self.home / 'proc'

    def write(self, sid, content, suffix='transcript.jsonl'):
        p = self.root / 'brain' / sid / '.system_generated/logs' / suffix
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content if isinstance(content, bytes) else content.encode())
        os.utime(p, (self.now, self.now))
        return p

    def line(self, t=None, name='read_file', path=None, step=1):
        return json.dumps({'step_index': step, 'created_at': self.now if t is None else t,
                           'tool_calls': [{'name': name, 'args': {'Path': json.dumps(
                               str(path or self.home / 'source.cpp'))}}]}) + '\n'

    def test_observed_fixture(self):
        operations = []
        for line in (FIXTURE.read_text() + (FIXTURE.parent / 'agy_commands.jsonl').read_text()).splitlines():
            row = json.loads(line)
            for call in row['tool_calls']:
                events = tool_events(call['name'], call['args'], HOME)
                if 'CommandLine' in call['args']:
                    self.assertEqual(events, [])  # a bare cd sets the lane; it reads nothing
                else:
                    self.assertTrue(events)
                operations.extend(op for op, _ in events)
        self.assertIn('read', operations)
        self.assertIn('write', operations)

    def test_planner_batch_results_actions_and_edges(self):
        """Step 202 batch with generic results 203-206 (shape from the real main transcript)."""
        self.write('conv-main', (FIXTURE.parent / 'agy_batch.jsonl').read_text())
        stamp = '2026-11-30T22:17:10Z'
        now = __import__('collectors.agy', fromlist=['timestamp']).timestamp(stamp) + 5
        db = self.root / 'conversation_summaries.db'
        with sqlite3.connect(db) as con:
            con.execute('CREATE TABLE conversation_summaries (conversation_id, title, agent_name, '
                        'parent_conversation_id, workspace_uris, status, not_fully_idle, killed, '
                        'last_user_input_time, last_modified_time)')
            con.execute('INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)',
                        ('conv-main', 'Weather visuals test fix', '', '',
                         json.dumps(['file:///workspace/demo/notes',
                                     'file:///workspace/demo/projects/command']),
                         'CASCADE_RUN_STATUS_RUNNING', 1, 0, '0001-01-01T00:00:00Z', stamp))
            con.execute('INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)',
                        ('conv-child', None, 'light-reader', 'conv-main', '[]',
                         'CASCADE_RUN_STATUS_IDLE', 0, 1, None, None))
        os.utime(self.root / 'brain/conv-main/.system_generated/logs/transcript.jsonl', (now, now))
        self.collector.home = HOME   # fixture paths are real home paths; transcripts stay in tmp
        result = self.collector.poll(now)
        self.assertEqual(result['errors'], [])
        review = '/workspace/demo/projects/alpha/tests/'
        ops = [(e['op'], e['path'].rsplit('/', 1)[-1], e['evidence']) for e in result['events'] if e['op'] != 'tool']
        self.assertEqual(ops, [('read', 'WeatherVisualsTests.cpp', 'inferred'),
                               ('read', 'WeatherTests.cpp', 'inferred'),
                               ('write', 'WeatherVisualsTests.cpp', 'attempt')])  # no invented dir reads
        edit = next(e for e in result['events'] if e['op'] == 'write')
        self.assertEqual(edit['path'], review + 'WeatherVisualsTests.cpp')
        self.assertEqual(sorted((r['call'] == edit['call'], r['ok']) for r in result['results']),
                         [(False, True), (True, True)])   # the edit and the one command, nothing else
        self.assertEqual([(r['kind'], r['source'], r['target']) for r in result['relationships']],
                         [('message', 'agy:conv-main', 'agy:conv-child')])
        row = next(a for a in result['agents'] if a['id'] == 'agy:conv-main')
        self.assertEqual(row['task'], 'Weather visuals test fix')
        self.assertEqual(row['action'], 'Messaging an agent')
        self.assertEqual(row['cwd'], '/workspace/demo/projects/alpha/wt-tools')  # evidenced cd wins
        self.assertEqual(row['state'], 'working')
        first = row['task_started']
        self.assertEqual(first, __import__('collectors.agy', fromlist=['timestamp']).timestamp('2026-11-30T22:16:33Z'))
        # Over a 90 s gap the legacy streak restarts but the task clock does not.
        later = self.line(now + 200, step=300)
        with (self.root / 'brain/conv-main/.system_generated/logs/transcript.jsonl').open('a') as f:
            f.write(later)
        row = next(a for a in self.collector.poll(now + 201)['agents'] if a['id'] == 'agy:conv-main')
        self.assertEqual((row['task_started'], row['started']), (first, now + 200))
        self.assertNotIn('PRIVATE', json.dumps(result))

    def test_words_for_planner_tools(self):
        from collectors.agy import tool_words
        self.assertEqual(tool_words('update_steps', {'steps': json.dumps(
            [{'status': 'in_progress', 'title': 'Locate Project Command and active agents'}])})[0],
            'Locate Project Command and active agents')
        self.assertEqual(tool_words('manage_task', {'Action': '"kill"', 'TaskId': '"c/task-88"'})[0],
                         'Stopping task task-88')
        self.assertEqual(tool_words('swarm_wait', {'since': 1}), ('Waiting for agents', None, True))
        self.assertEqual(tool_words('run_command', {'CommandLine': '"cd x"', 'toolSummary':
                                                    '"Read-only git status and log of tools0"'})[0],
                         'Read-only git status and log of tools0')

    def test_nested_encoded_paths_and_no_prose(self):
        args = json.dumps({'nested': json.dumps({'AbsolutePath': json.dumps(HOME + '/x')})})
        self.assertEqual(tool_events('view_file', args, HOME), [('read', HOME + '/x')])
        for name in ('list_directory', 'grep_search', 'find_by_name'):
            self.assertEqual(tool_events(name, {'SearchPath': HOME + '/src'}, HOME),
                             [('read', HOME + '/src')])
        self.assertEqual(tool_events('send_message', {'Message': HOME + '/x'}, HOME), [])
        self.assertEqual(tool_events('write_file', {'Content': HOME + '/x'}, HOME), [])

    def test_commands(self):
        events = dict((p, op) for op, p in command_events(
            f'cat {HOME}/a > {HOME}/b && cp {HOME}/b {HOME}/c; '
            f'mv {HOME}/c {HOME}/d; cp -t {HOME}/dest {HOME}/source; '
            f'cat {HOME}/z >> {HOME}/log', HOME))
        for name in ('b', 'c', 'd', 'dest', 'log'):
            self.assertEqual(events[HOME + '/' + name], 'write')
        for name in ('a', 'source', 'z'):
            self.assertEqual(events[HOME + '/' + name], 'read')
        self.assertEqual(command_events('cat /etc/passwd /workspace/demo-other/x', HOME), [])

    def test_window_offsets_partial_lines_streak_and_rotation(self):
        p = self.write('main', self.line(self.now-7201, step=0) +
                       self.line(self.now-120, step=1) + self.line(self.now-30, step=2) +
                       self.line(self.now-10, step=3))
        result = self.collector.poll(self.now)
        self.assertEqual(len(result['events']), 3)
        agent = result['agents'][0]
        self.assertEqual(agent['started'], self.now-30)
        self.assertEqual(agent['elapsed_s'], 30)
        self.assertEqual(agent['status'], 'working')
        self.assertLessEqual({'id','family','color','label','parent','status',
                              'started','elapsed_s','target','last_tool'}, set(agent))
        self.assertEqual(agent['task_started'], self.now - 7201)
        self.assertEqual(self.collector.poll(self.now)['events'], [])
        new = self.line(self.now+1, name='edit_file', step=4).encode()
        with p.open('ab') as f:
            f.write(new[:40])
        self.assertEqual(self.collector.poll(self.now+1)['events'], [])
        with p.open('ab') as f:
            f.write(new[40:])
        self.assertEqual(self.collector.poll(self.now+2)['events'][0]['op'], 'write')
        p.unlink()
        self.write('main', new + self.line(self.now+5, step=5).encode())
        self.assertEqual(len(self.collector.poll(self.now+5)['events']), 1)
        self.assertEqual(self.collector.poll(self.now+100)['agents'][0]['status'], 'idle')

    def test_main_chunk_duplicate_and_chunk_boundaries(self):
        data = self.line().encode()
        self.write('main', data)
        self.write('main', data + self.line(self.now+1, step=9).encode(), 'chunks/transcript/00000000.jsonl')
        self.write('child', data[:30], 'chunks/transcript/00000000.jsonl')
        self.write('child', data[30:], 'chunks/transcript/00000001.jsonl')
        self.assertEqual(len(self.collector.poll(self.now)['events']), 3)
        self.assertEqual(self.collector.poll(self.now)['events'], [])
        extra = self.line(self.now+1, step=2).encode()
        self.write('child', extra, 'chunks/transcript/00000002.jsonl')
        self.assertEqual(len(self.collector.poll(self.now+1)['events']), 1)

    def test_database_child_name_parent_read_only(self):
        self.write('main', self.line())
        self.write('child', self.line())
        db = self.root / 'conversation_summaries.db'
        with sqlite3.connect(db) as con:
            con.execute('CREATE TABLE conversation_summaries (conversation_id, agent_name, parent_conversation_id)')
            con.execute("INSERT INTO conversation_summaries VALUES ('child', 'carbon-judge', 'main')")
        before = db.read_bytes()
        agents = {a['id']:a for a in self.collector.poll(self.now)['agents']}
        self.assertEqual(agents['agy:child']['label'], 'carbon-judge')
        self.assertEqual(agents['agy:child']['parent'], 'agy:main')
        self.assertEqual(db.read_bytes(), before)

    def test_neon_label_fallback(self):
        self.collector.proc = self.home / 'proc'
        environ = self.collector.proc / '123/environ'
        environ.parent.mkdir(parents=True)
        environ.write_text('TMUX=/tmp/tmux-test/default,99,0\0TMUX_PANE=%2\0')
        cases = [
            ('model', '', '', 'Gemini 4 Neon', False, 'Antigravity'),
            ('model-id', '', '', 'gemini-4-neon-high', False, 'Antigravity'),
            ('tmux', '', '', None, True, 'Neon'),
            ('tmux-workspace', '', '', None, True, 'Neon'),
            ('ordinary', '', '', 'Gemini 4', False, 'Antigravity'),
            ('named', 'custom', '', 'Gemini 4 Neon', True, 'custom'),
            ('child', 'reviewer', 'model', 'Gemini 4 Neon', True, 'reviewer'),
            ('unnamed-child', '', 'model', 'Gemini 4 Neon', True, 'Antigravity'),
            ('other-tmux', '', '', None, True, 'Antigravity'),
            ('timeout', '', '', None, True, 'Antigravity'),
        ]
        for sid, name, parent, model, running, expected in cases:
            with self.subTest(sid=sid):
                collector = Collector(self.home)
                collector.proc = self.collector.proc
                self.write(sid, self.line() + json.dumps({'model': model}) + '\n')
                collector._meta(sid).update(name=name, parent=parent)
                processes = [dict(pid=123, sid=sid, files=set(), cwd=str(self.home))] if running else []
                if sid == 'tmux-workspace':
                    processes[0].update(sid=None, cwd=str(self.home / 'vault'))
                    collector._meta(sid)['workspaces'] = [str(self.home / 'vault')]
                output = 'other-vault\n' if sid == 'other-tmux' else 'demo-vault\n'
                with patch('collectors.agy.TMUX_SESSION', 'demo-vault'), \
                     patch('collectors.agy.TMUX_LABEL', 'Neon'), \
                     patch('collectors.agy.inventory', return_value=processes), \
                     patch('collectors.agy.subprocess.run', return_value=CompletedProcess([], 0, output),
                           side_effect=TimeoutExpired('tmux', 1) if sid == 'timeout' else None) as run:
                    result = collector.poll(self.now)
                self.assertEqual(result['errors'], [])
                agent = next(a for a in result['agents'] if a['id'] == 'agy:' + sid)
                self.assertEqual(agent['label'], expected)
                if sid == 'tmux':
                    self.assertEqual(run.call_args.args[0], [
                        'tmux', '-S', '/tmp/tmux-test/default', 'display-message',
                        '-p', '-t', '%2', '#{session_name}'])

    def test_spawn_fallback_and_nested_entries(self):
        self.write('main', json.dumps({'created_at': self.now, 'content':
            'Created the following subagent: {"conversationId":"child"}'}) + '\n' +
            json.dumps({'created_at': self.now, 'children': [dict(
                json.loads(self.line()), conversationId='nested', name='reviewer')]}) + '\n')
        self.write('child', self.line())
        result = self.collector.poll(self.now)
        agents = {a['id']: a for a in result['agents']}
        self.assertEqual(agents['agy:child']['parent'], 'agy:main')
        self.assertEqual(agents['agy:nested']['parent'], 'agy:main')
        self.assertEqual(agents['agy:nested']['label'], 'reviewer')

    def test_command_quoted_paths_and_redirected_copy(self):
        self.assertEqual(set(command_events(
            f'cp "{HOME}/with spaces" "{HOME}/dest file" > {HOME}/log', HOME)),
            {('read', HOME+'/with spaces'), ('write', HOME+'/dest file'), ('write', HOME+'/log')})

    def test_bad_input_missing_sources_and_age(self):
        self.assertEqual(self.collector.poll(self.now)['errors'], [])
        self.write('main', 'garbage\n[]\n{"tool_calls":42}\n' + self.line())
        old = self.write('old', self.line())
        os.utime(old, (self.now-21601, self.now-21601))
        result = self.collector.poll(self.now)
        self.assertEqual(len(result['events']), 1)
        self.assertFalse(result['errors'])
        (self.root / 'conversation_summaries.db').write_bytes(b'broken')
        self.assertTrue(self.collector.poll(self.now)['errors'])


    def test_summary_only_worker_has_title_parent_and_stable_evidence(self):
        self.root.mkdir(parents=True, exist_ok=True)
        db = self.root / 'conversation_summaries.db'
        with sqlite3.connect(db) as con:
            con.execute('CREATE TABLE conversation_summaries (conversation_id, title, agent_name, '
                        'parent_conversation_id, last_modified_time, workspace_uris, status)')
            con.execute('INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?)',
                        ('worker', 'Review files', 'reader', 'main', self.now-60,
                         json.dumps([str(self.home)]), 'RUNNING'))
        before = db.read_bytes()
        first = self.collector.poll(self.now)
        worker = next(a for a in first['agents'] if a['id'] == 'agy:worker')
        self.assertEqual((worker['label'], worker['task'], worker['parent']),
                         ('reader', 'Review files', 'agy:main'))
        self.assertTrue(worker['alive'])
        later = self.collector.poll(self.now+100)
        self.assertEqual(later['agents'][0]['last_evidence'], worker['last_evidence'])
        self.assertEqual(self.collector.poll(self.now+7200)['agents'], [])
        self.assertEqual(db.read_bytes(), before)

if __name__ == '__main__':
    unittest.main()


def test_explicit_old_conversation_stays_bound_to_neon(tmp_path):
    import time
    from unittest.mock import patch
    c = Collector(tmp_path)
    sid = 'main'
    path = c.root / 'brain' / sid / '.system_generated/logs/transcript.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text('{}\n')
    os.utime(path, (1, 1))
    c.proc = tmp_path / 'proc'
    env = c.proc / '123/environ'
    env.parent.mkdir(parents=True)
    env.write_text('TMUX=/tmp/tmux,9,0\0TMUX_PANE=%0\0')
    process = dict(pid=123, sid=sid, cwd=str(tmp_path), files=set(), model='neon')
    with patch('collectors.agy.TMUX_SESSION', 'demo-vault'), \
         patch('collectors.agy.TMUX_LABEL', 'Neon'), \
         patch('collectors.agy.inventory', return_value=[process]), \
         patch('collectors.agy.subprocess.run', return_value=CompletedProcess([], 0, 'demo-vault\n')):
        result = c.poll(time.time())
    row = next(a for a in result['agents'] if a['id'] == 'agy:main')
    assert row['alive'] and row['pid'] == 123 and row['label'] == 'Neon'
