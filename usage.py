"""Read-only plan telemetry. Bounded local tails; no credentials or network."""
from datetime import datetime
import json
import math
from pathlib import Path
import re
import time

TAIL_BYTES = 1024 * 1024


def number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def timestamp(value):
    numeric = number(value)
    if numeric is not None:
        return numeric
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None


def tail(path, limit=TAIL_BYTES):
    try:
        with path.open('rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - limit))
            data = stream.read(limit)
        # A truncated first line must never become a JSON record.
        if size > limit:
            data = data.partition(b'\n')[2]
        return data.decode('utf-8', errors='replace').splitlines()
    except OSError:
        return []


class Usage:
    def __init__(self, home=None):
        self.home = Path(home) if home is not None else Path.home()
        self.cached_at = -math.inf
        self.sweep = {}
        self.codex = None

    def refresh(self):
        self.sweep, self.codex = {}, None
        for line in reversed(tail(self.home / '.hermes/state/claude-usage.jsonl', 65536)):
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    self.sweep = row
                    break
            except ValueError:
                continue
        try:
            paths = self.home.glob('.codex/sessions/*/*/*/rollout-*.jsonl')
            newest = max(paths, key=lambda p: p.stat().st_mtime, default=None)
            if newest is None:
                return
            for line in reversed(tail(newest)):
                if not re.search(r'"rate_limits"\s*:', line):
                    continue
                try:
                    row = json.loads(line)
                    limits = row.get('payload', {}).get('rate_limits') or row.get('rate_limits')
                    observed = timestamp(row.get('timestamp'))
                    windows = {}
                    for name in ('primary', 'secondary'):
                        item = limits.get(name) if isinstance(limits, dict) else None
                        if not isinstance(item, dict):
                            continue
                        used, reset = number(item.get('used_percent')), timestamp(item.get('resets_at'))
                        duration = number(item.get('window_minutes'))
                        key = 'five_hour' if duration == 300 else 'weekly' if duration == 10080 else None
                        # Older rollout records omitted duration and used primary for the week.
                        if key is None and duration is None:
                            key = 'weekly' if name == 'primary' else 'five_hour'
                        if key and used is not None and 0 <= used <= 100:
                            windows[key] = dict(left=100 - used, resets_at=reset)
                    if windows and observed is not None:
                        self.codex = (windows, observed)
                        break
                except (ValueError, AttributeError, TypeError):
                    continue
        except OSError:
            pass

    def poll(self, now=None):
        now = time.time() if now is None else now
        clock = time.monotonic()
        if clock - self.cached_at >= 30:
            self.refresh()
            self.cached_at = clock
        row = self.sweep
        observed = timestamp(row.get('t'))
        age = max(0, now - observed) if observed is not None else None
        def window(used, reset):
            used = number(used)
            return dict(left=100 - used if used is not None and 0 <= used <= 100 else None,
                        resets_at=timestamp(reset))

        def plan(prefix=''):
            reset_h = number(row.get(prefix + 'reset_in_h'))
            return dict(weekly=window(row.get(prefix + 'week_used'),
                                      observed + reset_h * 3600 if observed is not None and reset_h is not None else None),
                        five_hour=window(row.get(prefix + 'five_hour'), row.get(prefix + 'five_hour_resets_at')))
        claude = plan()
        direct_info = None
        # A newer direct account reading replaces only Claude quota windows.
        # Never reuse unrelated disk/Codex history or stale missing windows.
        try:
            with (self.home / '.hermes/state/claude-direct-usage.json').open() as stream:
                direct = json.load(stream)
            direct_t = timestamp(direct.get('set_at'))
            windows = direct.get('windows')
            if (direct.get('source') == 'claude_usage_ui' and direct_t is not None
                    and direct_t <= now and (observed is None or direct_t > observed)
                    and isinstance(windows, dict)):
                def direct_window(key):
                    item = windows.get(key, {})
                    left = number(item.get('left')) if isinstance(item, dict) else None
                    reset = timestamp(item.get('resets_at')) if isinstance(item, dict) else None
                    return dict(left=left if left is not None and 0 <= left <= 100 else None,
                                resets_at=reset)
                weekly = direct_window('weekly')
                if weekly['left'] is not None and weekly['resets_at'] is not None:
                    claude = dict(weekly=weekly, five_hour=direct_window('five_hour'))
                    if 'fable' in windows:
                        claude['fable'] = direct_window('fable')
                    direct_info = dict(source='claude_usage_ui', set_at=direct_t,
                                       age_s=max(0, now-direct_t))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        codex = plan('codex_')
        codex_age = number(row.get('codex_age_min')) or 0
        sweep_codex_t = observed - codex_age * 60 if observed is not None else -math.inf
        if self.codex and (codex['weekly']['left'] is None or self.codex[1] > sweep_codex_t):
            codex.update(self.codex[0])
        empty = lambda: dict(left=None, resets_at=None)
        agy = dict(set_at=None, age_s=None, pools={name: dict(weekly=empty(), five_hour=empty())
                                                       for name in ('gemini', 'claude_gpt')})
        try:
            with (self.home / '.hermes/state/agy-usage.json').open() as stream:
                m = json.load(stream)
            set_at = timestamp(m.get('set_at'))
            pools = m.get('pools')
            if set_at is not None and isinstance(pools, dict):
                agy['set_at'], agy['age_s'] = set_at, max(0, now - set_at)
                for name in agy['pools']:
                    source = pools.get(name, {})
                    if not isinstance(source, dict):
                        continue
                    for key in ('weekly', 'five_hour'):
                        left = number(source.get(key + '_left'))
                        agy['pools'][name][key] = dict(left=left if left is not None and 0 <= left <= 100 else None,
                                                       resets_at=timestamp(source.get(key + '_resets_at')))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        result = dict(claude=claude, codex=codex, agy=agy,
                      disk=dict(home_gb=number(row.get('free_home_gb')), data_gb=number(row.get('free_data_gb', row.get('free_mnt_data_gb')))),
                      updated_s_ago=round(age, 1) if age is not None else None)
        if direct_info is not None:
            result['claude_direct'] = direct_info
        return result
