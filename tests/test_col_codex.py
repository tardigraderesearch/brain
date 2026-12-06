import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from collectors.codex import Collector, _shell


class CodexCollectorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name)
        self.now = time.time()
        self.repo = str(self.home / 'project')
        self.rollout = self.home / '.codex/sessions/2026/11/30/rollout-test.jsonl'
        self.rollout.parent.mkdir(parents=True)
        self.collector = Collector(self.home)
        self.collector.proc = self.home / 'proc'
        self.collector.proc.mkdir()
        self.append({'type': 'session_meta', 'payload': {'cwd': self.repo}})

    def append(self, *rows):
        with self.rollout.open('a') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')
        os.utime(self.rollout, (self.now, self.now))

    def call(self, name, value, stamp=None, kind='function_call'):
        return {'type': 'response_item', 'timestamp': self.now if stamp is None else stamp,
                'payload': {'type': kind, 'name': name,
                            'input' if kind == 'custom_tool_call' else 'arguments': value}}

    def test_patch_cwd_incremental_and_contract(self):
        self.append(self.call('apply_patch', '*** Begin Patch\n*** Update File: src/a.py\n'
                             '*** Add File: new.txt\n*** Delete File: /tmp/old.txt\n*** End Patch',
                             kind='custom_tool_call'))
        result = self.collector.poll(self.now)
        self.assertEqual([(e['op'], e['path']) for e in result['events']],
                         [('write', self.repo + '/src/a.py'), ('write', self.repo + '/new.txt'),
                          ('write', '/tmp/old.txt')])
        self.assertEqual(result['errors'], [])
        agent = result['agents'][0]
        self.assertLessEqual({'id', 'family', 'color', 'label', 'parent', 'status', 'started',
                              'elapsed_s', 'target', 'last_tool'}, set(agent))
        self.assertEqual(agent['state'], 'working')
        self.assertEqual(agent['cwd'], self.repo)
        self.assertEqual(agent['action'], 'Editing a.py, new.txt, old.txt')
        self.assertEqual(agent['last_evidence'], self.now)
        first = result['events'][0]
        self.assertLessEqual({'t', 'agent_id', 'op', 'path'}, set(first))
        self.assertEqual((first['evidence'], first['change'], 'ok' in first), ('attempt', 'update', False))
        self.assertEqual(len({e['id'] for e in result['events']}), 3)
        self.assertEqual((agent['family'], agent['color'], agent['label']), ('gpt', '#FFFFFF', 'GPT · project'))
        self.assertEqual(self.collector.poll(self.now + 1)['events'], [])
        self.append({'type': 'turn_context', 'payload': {'cwd': '/tmp/next'}},
                    self.call('exec_command', json.dumps({'cmd': 'cat README'})))
        self.assertEqual(self.collector.poll(self.now + 2)['events'][0]['path'], '/tmp/next/README')

    def test_shell_reads_and_writes(self):
        command = ('cat a > out; sed -n "1,10p" b; rg -n needle src; ls lib; head -n 4 c; '
                   'tee log; cp a copy; mv b moved; sed -i "s/a/b/" edit; cat a >> append')
        events = _shell(command, self.repo, self.home)
        for name in ('a', 'b', 'src', 'lib', 'c'):
            self.assertIn(('read', self.repo + '/' + name), events)
        for name in ('out', 'log', 'copy', 'moved', 'edit', 'append'):
            self.assertIn(('write', self.repo + '/' + name), events)
        for name in ('needle', '1,10p', 's/a/b/', '4'):
            self.assertNotIn(self.repo + '/' + name, [e[1] for e in events])
        self.assertEqual(_shell('cd sub && cat "file name"', self.repo, self.home),
                         [('read', self.repo + '/sub/file name')])

    def test_window_streak_and_partial_line(self):
        for age in (8000, 7000, 6000, 100):
            self.append(self.call('exec_command', {'cmd': 'cat a'}, self.now - age))
        result = self.collector.poll(self.now)
        self.assertEqual(len(result['events']), 3)
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['agents'][0]['started'], self.now - 100)
        row = json.dumps(self.call('exec_command', {'cmd': 'cat tail'}))
        with self.rollout.open('a') as stream:
            stream.write(row[:30])
        self.assertEqual(self.collector.poll(self.now)['events'], [])
        with self.rollout.open('a') as stream:
            stream.write(row[30:] + '\n')
        self.assertEqual(self.collector.poll(self.now)['events'][0]['path'], self.repo + '/tail')

    def test_hermes_parent_and_liveness(self):
        job = self.home / '.hermes/state/coder-jobs/test'
        job.mkdir(parents=True)
        (job / 'pid').write_text(str(os.getpid()))
        (job / 'meta.json').write_text(json.dumps({'repo': self.repo, 'started': self.now - 1000}))
        self.append(self.call('exec_command', {'cmd': 'cat a'}, self.now - 700))
        os.utime(self.rollout, (self.now - 700, self.now - 700))
        result = self.collector.poll(self.now)
        self.assertEqual(result['errors'], [])
        coder = next(a for a in result['agents'] if a['label'].startswith('CODER'))
        self.assertEqual(len(result['agents']), 2)  # dead rollout lingers independently of the job
        self.assertIsNone(coder['parent'])
        self.assertEqual(coder['label'], 'CODER · project')
        (job / 'pid').write_text('999999999')
        self.assertEqual(next(a for a in self.collector.poll(self.now)['agents'] if a['id'] == coder['id'])['state'], 'lost')

    def test_live_session_pid_and_six_hour_limit(self):
        self.append({'type': 'session_meta', 'payload': {'cwd': self.repo, 'pid': os.getpid()}},
                    self.call('exec_command', {'cmd': 'cat a'}, self.now - 1000))
        os.utime(self.rollout, (self.now - 1000, self.now - 1000))
        result = self.collector.poll(self.now)
        self.assertEqual((len(result['agents']), result['errors']), (1, []))
        os.utime(self.rollout, (self.now - 22000, self.now - 22000))
        self.assertEqual(len(self.collector.poll(self.now + 3)['agents']), 1)  # live PID survives old mtime

    def test_malformed_rotation_and_read_failure(self):
        self.append([], {'payload': []}, self.call('exec_command', {'cmd': 'cat "'}),
                    self.call('exec_command', {'cmd': 'cat good'}))
        with self.rollout.open('a') as stream:
            stream.write('not json\n')
        result = self.collector.poll(self.now)
        self.assertEqual(len(result['events']), 2)  # tool activity survives an unbalanced quote is unparseable, not an error
        self.assertEqual(result['errors'], [{'collector': 'codex', 'error': 'JSONDecodeError'}])
        self.rollout.write_text(json.dumps(self.call('apply_patch', '*** Add File: /tmp/new',
                                                   kind='custom_tool_call')) + '\n')
        self.assertEqual(self.collector.poll(self.now)['events'][0]['path'], '/tmp/new')
        with patch.object(Path, 'glob', side_effect=PermissionError):
            errors = self.collector.poll(self.now + 16)['errors']
        self.assertEqual(errors, [{'collector': 'codex', 'error': 'PermissionError'}])

    def test_wrapper_and_workdir(self):
        code = 'text(await tools.apply_patch("*** Add File: wrapped"));'
        self.append(self.call('functions.exec', code, kind='custom_tool_call'),
                    self.call('exec_command', {'cmd': ['bash', '-lc', 'cat local'], 'workdir': '/tmp'}),
                    self.call('functions.exec', 'await tools.exec_command({cmd: "cat nested", workdir: "/tmp"});',
                              kind='custom_tool_call'))
        result = self.collector.poll(self.now)
        self.assertEqual(result['errors'], [])
        self.assertEqual([e['path'] for e in result['events']],
                         [self.repo + '/wrapped', '/tmp/local', '/tmp/nested'])

    def test_exec_session_meta_contract(self):
        # Sanitized from the job 20261130-203648 rollout header.
        self.rollout.write_text(json.dumps({'type': 'session_meta', 'timestamp': '2026-11-30T03:36:50.000Z',
            'payload': {'id': '01a22fad-2d20-7a10-8b5f-8279b1d75556', 'source': 'exec',
                        'cli_version': '0.160.0', 'cwd': '/work/demo-app',
                        'timestamp': '2026-11-30T03:36:50.000Z'}}) + '\n'
            + json.dumps(self.call('exec_command', {'cmd': 'cat README'})) + '\n')
        os.utime(self.rollout, (self.now, self.now))
        result = self.collector.poll(self.now)
        self.assertEqual(result['errors'], [])
        agent = result['agents'][0]
        self.assertIsInstance(agent['state'], str)
        self.assertEqual((agent['status'], agent['state'], agent['cwd']), ('working', 'working', '/work/demo-app'))

    def test_streak_before_event_window_and_no_reread(self):
        for age in range(8000, -1, -1000):
            self.append(self.call('exec_command', {'cmd': 'cat a'}, self.now - age))
        result = self.collector.poll(self.now)
        self.assertEqual(len(result['events']), 8)
        self.assertEqual(result['errors'], [])
        self.assertEqual(result['agents'][0]['started'], self.now - 8000)
        with patch.object(Path, 'open', side_effect=AssertionError('unexpected reread')):
            result = self.collector.poll(self.now + 1)
        self.assertEqual(result['events'], [])
        self.assertEqual(result['errors'], [])

    def test_process_cwd_only_keeps_newest_rollout(self):
        self.append(self.call('exec_command', {'cmd': 'cat a'}, self.now - 1000))
        other = self.rollout.with_name('rollout-other.jsonl')
        other.write_bytes(self.rollout.read_bytes())
        os.utime(self.rollout, (self.now - 1000, self.now - 1000))
        os.utime(other, (self.now - 900, self.now - 900))
        with patch.object(self.collector, '_process_cwds', return_value={'123': self.repo}):
            result = self.collector.poll(self.now)
        self.assertEqual((len(result['agents']), result['errors']), (2, []))
        live = [a for a in result['agents'] if a['alive']]
        self.assertEqual(len(live), 1)
        self.assertTrue(live[0]['id'].endswith('rollout-other.jsonl'))


if __name__ == '__main__':
    unittest.main()
