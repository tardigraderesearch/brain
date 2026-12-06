"""Large sparse transcripts exercise actual seek/replay, rotation and append paths."""
import json
import os
from pathlib import Path
import tempfile
import time
import tracemalloc
import unittest
from unittest.mock import patch

from collectors import agy, claude, codex
from collectors.tail import Tail, WINDOW


class TailTests(unittest.TestCase):
    def test_sparse_gigabyte_seek_partial_append_and_rotation(self):
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / 'log'
            with path.open('wb') as stream:
                stream.seek(1024**3)
                stream.write(b'\n{"ok":1}\n{"par')
            tail = Tail()
            tracemalloc.start()
            try:
                self.assertEqual(list(tail.lines(path)), [b'{"ok":1}\n'])
                self.assertLess(tracemalloc.get_traced_memory()[1], 2 * 1024**2)
            finally:
                tracemalloc.stop()
            with path.open('ab') as stream:
                stream.write(b't":2}\n')
            self.assertEqual(list(tail.lines(path)), [b'{"part":2}\n'])
            self.assertEqual(list(tail.lines(path)), [])
            path.write_bytes(b'{}\n')
            self.assertEqual(list(tail.lines(path)), [b'{}\n'])
            path.unlink()
            path.write_bytes(b'[]\n')
            self.assertEqual(list(tail.lines(path)), [b'[]\n'])

    def test_oversize_append_discards_through_newline(self):
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / 'log'
            path.write_bytes(b'{}\n')
            tail = Tail()
            list(tail.lines(path))
            with path.open('ab') as stream:
                stream.write(b'x' * (WINDOW + 1))
            self.assertEqual(list(tail.lines(path)), [None])
            self.assertEqual(tail.pending, b'')
            with path.open('ab') as stream:
                stream.write(b'{"fake":true}\n{"real":true}\n')
            self.assertEqual(list(tail.lines(path)), [b'{"real":true}\n'])

    def test_chunk_stream_uses_one_replay_window(self):
        with tempfile.TemporaryDirectory() as home:
            now = time.time()
            root = Path(home) / '.gemini/antigravity-cli/brain/session/.system_generated/logs/chunks/transcript'
            root.mkdir(parents=True)
            def row(name):
                return json.dumps({'timestamp': now, 'tool_calls': [
                    {'name': 'read_file', 'args': {'Path': home + '/' + name}}]}).encode() + b'\n'
            (root / '000.jsonl').write_bytes(row('old'))
            (root / '001.jsonl').write_bytes(b'x' * 300 + b'\n' + row('new'))
            c = agy.Collector(home)
            with patch.object(agy, 'WINDOW', 256):
                result = c.poll(now)
                self.assertEqual([e['path'] for e in result['events']], [home + '/new'])
                self.assertEqual(c.poll(now + 1)['events'], [])

    def test_collectors_replay_tail_and_keep_metadata(self):
        for module, relative, row in (
            (claude, '.claude/projects/project/session.jsonl',
             {'sessionId': 'session', 'cwd': '/tmp', 'message': {'role': 'assistant',
              'content': [{'type': 'tool_use', 'name': 'Read', 'input': {'file_path': '/tmp/target'}}]}}),
            (codex, '.codex/sessions/2026/11/30/rollout-test.jsonl',
             {'type': 'response_item', 'payload': {'type': 'function_call',
              'name': 'exec_command', 'arguments': {'cmd': 'cat target'}}}),
            (agy, '.gemini/antigravity-cli/brain/session/.system_generated/logs/transcript.jsonl',
             {'tool_calls': [{'name': 'read_file', 'args': {'Path': '/tmp/target'}}]}),
        ):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as home:
                now = time.time()
                path = Path(home) / relative
                path.parent.mkdir(parents=True)
                row = json.loads(json.dumps(row).replace('/tmp', home))
                row['timestamp'] = now
                with path.open('wb') as stream:
                    stream.write(json.dumps({'type': 'session_meta', 'payload': {'cwd': home}}).encode() + b'\n')
                    stream.seek(1024**3)
                    stream.write(b'\n' + json.dumps(row).encode() + b'\n')
                c = module.Collector(home)
                if module is claude:
                    c._processes = lambda: []
                result = c.poll(now)
                self.assertEqual(result['errors'], [])
                self.assertEqual(len(result['events']), 1)
                self.assertEqual(result['events'][0]['path'], home + '/target')
                self.assertEqual(c.poll(now + 1)['events'], [])
