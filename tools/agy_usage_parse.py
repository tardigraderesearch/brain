#!/usr/bin/env python3
"""Parse a captured /usage screen into Antigravity quota telemetry."""
import json
import re
import sys
import time


def parse(text, now):
    # Reassemble the numbered overlay viewport, avoiding duplicated partial
    # sections when consecutive tmux captures overlap.
    if '\f' in text:
        lines = {}
        for page in text.split('\f'):
            rows = page.splitlines()
            for i, row in enumerate(rows):
                match = re.search(r'\((\d+)[–-](\d+) of (\d+) lines\)', row)
                if match:
                    first, last = map(int, match.group(1, 2))
                    content = rows[i - (last - first + 1):i]
                    for index, value in enumerate(content, first):
                        lines[index] = value
                    break
        if not lines:
            raise ValueError('missing usage viewport')
        text = '\n'.join(lines[index] for index in sorted(lines))
    pools = {}
    for name, heading, next_heading in (
        ('gemini', 'GEMINI MODELS', 'CLAUDE AND GPT MODELS'),
        ('claude_gpt', 'CLAUDE AND GPT MODELS', None),
    ):
        if heading not in text:
            raise ValueError('missing ' + heading)
        section = text.split(heading, 1)[1]
        if next_heading:
            if next_heading not in section:
                raise ValueError('missing ' + next_heading)
            section = section.split(next_heading, 1)[0]
        pool = {}
        for key, title in (('weekly', 'Weekly Limit Remaining'), ('five_hour', 'Five Hour Limit Remaining')):
            # Limit each match to its own window: missing weekly reset must
            # never borrow the following five-hour window's reset.
            window = re.split(r'Five Hour Limit Remaining', section, maxsplit=1, flags=re.I)[0] if key == 'weekly' else section
            match = re.search(re.escape(title) + r'.*?(\d+(?:\.\d+)?)\s*%', window, re.I | re.S)
            if not match:
                raise ValueError('missing ' + heading + ' ' + title)
            left = float(match.group(1))
            if not 0 <= left <= 100:
                raise ValueError('invalid percentage')
            tail = window[match.end():]
            reset = re.search(r'Refreshes in\s+((?:\d+\s*[dhm]\s*)+)', tail, re.I)
            if reset:
                delta = sum(int(n) * {'d': 86400, 'h': 3600, 'm': 60}[unit.lower()]
                            for n, unit in re.findall(r'(\d+)\s*([dhm])', reset.group(1), re.I))
                resets_at = now + delta
            elif left == 100 and re.search(r'Quota available', tail, re.I):
                resets_at = None
            else:
                raise ValueError('missing reset for ' + heading + ' ' + title)
            pool[key + '_left'] = left
            pool[key + '_resets_at'] = resets_at
        pools[name] = pool
    return dict(set_at=now, pools=pools)


if __name__ == '__main__':
    try:
        print(json.dumps(parse(sys.stdin.read(), int(time.time()))))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
