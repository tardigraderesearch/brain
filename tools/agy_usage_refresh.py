#!/usr/bin/env python3
"""Refresh exact quota telemetry using AGY's zero-inference native usage command."""
import fcntl
import json
import math
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def require(ok, why):
    if not ok:
        raise ValueError(why)


def exact_reset(value):
    if value in (None, ''):
        return None
    require(isinstance(value, str), 'invalid reset timestamp')
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    require(dt.tzinfo is not None, 'reset timestamp lacks timezone')
    result = dt.timestamp()
    require(math.isfinite(result), 'nonfinite reset timestamp')
    return result


def parse_native(document, now):
    require(isinstance(document, dict) and document.get('status') == 'SUCCESS', 'native usage failed')
    require(type(document.get('num_turns')) is int and document['num_turns'] == 0, 'native usage reported inference turns')
    usage = document.get('usage')
    keys = ('input_tokens', 'output_tokens', 'thinking_tokens', 'cache_read_tokens', 'total_tokens')
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] == 0 for k in keys)
            and all(type(v) is int and v == 0 for v in usage.values()), 'native usage reported nonzero or missing token counters')
    command = document.get('command')
    require(isinstance(command, dict) and command.get('name') == 'usage', 'unexpected native command')
    data = command.get('data')
    require(isinstance(data, dict) and isinstance(data.get('groups'), list), 'missing native groups')
    expected = {
        'Gemini Models': ('gemini', ('gemini-weekly', 'gemini-5h')),
        'Claude and GPT models': ('claude_gpt', ('3p-weekly', '3p-5h')),
    }
    pools = {}
    for group in data['groups']:
        require(isinstance(group, dict) and group.get('name') in expected, 'unexpected native quota group')
        name, ids = expected[group['name']]
        require(name not in pools and isinstance(group.get('buckets'), list), 'duplicate or invalid quota group')
        pool = {}
        for bucket in group['buckets']:
            require(isinstance(bucket, dict), 'invalid quota bucket')
            ident = bucket.get('id')
            require(ident in ids, 'unexpected quota bucket')
            i = ids.index(ident)
            key = ('weekly', 'five_hour')[i]
            require(key + '_left' not in pool and bucket.get('window') == ('weekly','5h')[i]
                    and bucket.get('name') == ('Weekly Limit Remaining','Five Hour Limit Remaining')[i], 'duplicate or invalid quota window')
            fraction = bucket.get('remaining_fraction')
            require(type(fraction) in (int, float) and math.isfinite(fraction) and 0 <= fraction <= 1,
                    'invalid remaining fraction')
            reset = exact_reset(bucket.get('reset_time'))
            require(reset is not None or fraction == 1, 'missing reset for not-full quota')
            pool[key + '_left'] = fraction * 100
            pool[key + '_resets_at'] = reset
        require(len(pool) == 4, 'incomplete quota group')
        pools[name] = pool
    require(set(pools) == {'gemini','claude_gpt'}, 'incomplete native quota')
    return dict(set_at=now, pools=pools)


def refresh(home=None, run=subprocess.run, now=None):
    state = Path(home if home is not None else Path.home()) / '.hermes/state'
    state.mkdir(parents=True, exist_ok=True)
    with (state / '.agy-usage.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        proc = run(['agy','usage','--json'], check=True, capture_output=True, text=True, timeout=20)
        require(len(proc.stdout) <= 128 * 1024, 'oversized native usage response')
        receipt = parse_native(json.loads(proc.stdout), int(time.time()) if now is None else now)
        path = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', dir=state, prefix='.agy-usage.', delete=False) as out:
                path = Path(out.name)
                json.dump(receipt, out, allow_nan=False)
                out.write('\n')
                out.flush()
                os.fsync(out.fileno())
            os.replace(path, state / 'agy-usage.json')
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        return True


if __name__ == '__main__':
    try:
        refresh()
    except (ValueError, OSError, OverflowError, subprocess.SubprocessError) as exc:
        # Do not log raw native output or alter previous telemetry on errors.
        print('AGY quota refresh failed: ' + type(exc).__name__, file=sys.stderr)
        sys.exit(1)
