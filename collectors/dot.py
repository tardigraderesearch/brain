"""Explicit, bounded lifecycle telemetry for Dot and its remote workers.

No prompt/log discovery. No fabricated file operations or PIDs.
"""
import hashlib
import json
import math
import re
from pathlib import Path

TTL = 600
MAX_BYTES = 4096
MAX_ROWS = 128
STATES = {'running': 'working', 'waiting': 'waiting', 'finished': 'finished',
          'failed': 'failed', 'cancelled': 'cancelled'}
COLOR = '#FFFFFF'
ID = re.compile(r'[A-Za-z0-9_:/.-]{1,200}\Z')


def filename(aid):
    return hashlib.sha256(aid.encode('utf-8')).hexdigest() + '.json'


def valid_id(value):
    return isinstance(value, str) and bool(ID.fullmatch(value))


def validate(record, now):
    if not isinstance(record, dict) or record.get('version') != 1:
        return False
    if not valid_id(record.get('id')) or record.get('status') not in STATES:
        return False
    parent = record.get('parent')
    if parent is not None and (not valid_id(parent) or parent == record['id']):
        return False
    label = record.get('label')
    if not isinstance(label, str) or not 1 <= len(label) <= 80 or not label.isprintable():
        return False
    cwd = record.get('cwd')
    if cwd is not None and (not isinstance(cwd, str) or not cwd.startswith('/') or len(cwd) > 512 or not cwd.isprintable()):
        return False
    start, updated = record.get('started'), record.get('updated')
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in (start, updated)):
        return False
    return 0 < start <= updated <= now + 30


class Collector:
    family = 'dot'

    def __init__(self, home=None):
        self.directory = Path(home or Path.home()) / '.cache/brain/dot-status'

    def poll(self, now):
        agents, errors, relationships = [], [], []
        try:
            files = sorted(self.directory.glob('*.json'))
        except OSError:
            return dict(agents=[], events=[], errors=[dict(collector='dot', error='status directory unavailable')])
        if len(files) > MAX_ROWS:
            errors.append(dict(collector='dot', error='status record limit'))
        for path in files[:MAX_ROWS]:
            try:
                if path.is_symlink() or path.stat().st_size > MAX_BYTES:
                    raise ValueError
                record = json.loads(path.read_text(encoding='utf-8'))
                if not validate(record, now) or path.name != filename(record['id']):
                    raise ValueError
            except (OSError, UnicodeError, ValueError, TypeError):
                errors.append(dict(collector='dot', error='invalid status record'))
                continue
            updated = record['updated']
            state = STATES[record['status']]
            if now - updated >= TTL:
                continue
            aid = 'dot:' + record['id']
            parent = 'dot:' + record['parent'] if record.get('parent') else None
            terminal = state in ('finished', 'failed', 'cancelled')
            start = record['started']
            label = record['label']
            agents.append(dict(id=aid, parent=parent, family=self.family, color=COLOR,
                provider='openai', label='Dot · ' + label, task=label,
                status='working' if state == 'working' else 'idle', state=state,
                state_reason='Explicit Dot lifecycle update', action=label,
                cwd=record.get('cwd'), started=start, task_started=start,
                last_evidence=updated, elapsed_s=max(0, (updated if terminal else now)-start),
                ended_at=updated if terminal else None, target=None, last_tool=None,
                needs_you=False, stale=False))
            if parent:
                relationships.append(dict(id='spawn:' + aid, kind='spawn', source=parent,
                    target=aid, t=start))
        return dict(agents=agents, events=[], errors=errors, relationships=relationships)
