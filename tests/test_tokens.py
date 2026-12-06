import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collectors import claude, codex  # noqa: E402


def test_claude_message_usage_counted_once_per_message():
    a = dict(model=None, usage_id=None, usage_last=None, tokens_done={}, tokens_since=None)
    usage = dict(input_tokens=10, output_tokens=3, cache_read_input_tokens=1000, cache_creation_input_tokens=50)
    for _ in range(3):                       # one message written as three content-block lines
        claude.Collector._usage(a, dict(id='m1', model='claude-opus-5-5', usage=usage), {}, 100.)
    claude.Collector._usage(a, dict(id='m2', model='<synthetic>', usage=dict(input_tokens=1, output_tokens=7)), {}, 101.)
    assert claude.Collector._tokens(a) == {'in': 11, 'out': 10, 'cache_read': 1000, 'cache_write': 50}
    assert a['model'] == 'claude-opus-5-5' and a['tokens_since'] == 100.
    assert claude.Collector._tokens(dict(usage_last=None)) is None


def test_codex_token_count_and_model(tmp_path):
    path = tmp_path / 'rollout-2026-11-30T21-00-00-0199aaaa-bbbb-cccc-dddd-eeeeeeeeeeee.jsonl'
    rows = [dict(type='session_meta', timestamp='2026-11-30T21:00:00Z', payload=dict(id='u1', cwd='/tmp', source='exec')),
            dict(type='turn_context', timestamp='2026-11-30T21:00:01Z', payload=dict(cwd='/tmp', model='gpt-6-astra')),
            dict(type='event_msg', timestamp='2026-11-30T21:00:02Z', payload=dict(type='token_count', info=dict(
                total_token_usage=dict(input_tokens=2000, cached_input_tokens=1500, output_tokens=40)))),
            dict(type='event_msg', timestamp='2026-11-30T21:00:03Z', payload=dict(type='token_count', info=None))]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    c = codex.Collector(home=str(tmp_path))
    c._read(path, path.stat(), 1796100000., [], [], [])
    state = c._sources[str(path)]
    assert state['model'] == 'gpt-6-astra'
    assert state['tokens'] == {'in': 500, 'out': 40, 'cache_read': 1500}
