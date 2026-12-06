"""Bounded, read-only scheduler telemetry. Called only by Mission's worker."""
from contextlib import closing
from datetime import datetime
import json
import re
import sqlite3
import subprocess
from pathlib import Path

from brain_config import SYSTEMD_TIMER_PATTERN


def stamp(value):
    if isinstance(value, (int, float)):
        return value if 0 < value < 1e11 else None
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (ValueError, TypeError, AttributeError):
        return None


def schedule_label(expr):
    m = re.fullmatch(r'\*/(\d+) \* \* \* \*', expr)
    if m:
        return f'every {m[1]}m'
    m = re.fullmatch(r'(\d+) (\d+) \* \* \*', expr)
    return f'{int(m[2]):02}:{int(m[1]):02}' if m else expr


def simple_next(expr, now):
    """Only compute schedules we understand; never invent a time for other syntax."""
    m = re.fullmatch(r'\*/(\d+) \* \* \* \*', expr)
    if m and 0 < int(m[1]) <= 60:
        step = int(m[1])
        for minute in range(int(now // 60) + 1, int(now // 60) + 62):
            if datetime.fromtimestamp(minute * 60).minute % step == 0:
                return minute * 60
    m = re.fullmatch(r'(\d+) (\d+) \* \* \*', expr)
    if m and int(m[1]) < 60 and int(m[2]) < 24:
        from datetime import timedelta
        dt = datetime.fromtimestamp(now).replace(hour=int(m[2]), minute=int(m[1]), second=0, microsecond=0)
        return (dt if dt.timestamp() > now else dt + timedelta(days=1)).timestamp()
    return None


def protobuf(data):
    """Decode just the wire fields needed from agy's task_details (no generated deps)."""
    pos, out = 0, {}
    def varint():
        nonlocal pos
        value = shift = 0
        while pos < len(data) and shift < 70:
            b = data[pos]; pos += 1
            value |= (b & 127) << shift
            if b < 128:
                return value
            shift += 7
        raise ValueError('bad protobuf')
    while pos < len(data):
        tag = varint(); kind = tag & 7
        if kind == 0:
            value = varint()
        elif kind == 2:
            size = varint()
            if size > len(data) - pos:
                raise ValueError('short protobuf')
            value = data[pos:pos + size]; pos += size
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            value = data[pos:pos + size]; pos += size
        else:
            raise ValueError('unsupported protobuf')
        out[tag >> 3] = value
    return out


class Schedules:
    def __init__(self, home, run, timer_pattern=None):
        self.home, self.run = home, run
        self.timer_pattern = timer_pattern if timer_pattern is not None else SYSTEMD_TIMER_PATTERN
        self.t = self.system_t = -1e18
        self.data = dict(rows=[], errors={}, t=None)
        self.system_rows, self.system_errors = [], {}
        self.agy_cache = {}

    def hermes_defaults(self):
        # Only read the model block; do not load credentials or require PyYAML.
        path = self.home / '.hermes/config.yaml'
        result, inside = {}, False
        try:
            for line in path.read_text().splitlines():
                if line.startswith('model:'):
                    inside = True
                    scalar = line.partition(':')[2].strip().strip("\"'")
                    if scalar:
                        result['default'] = scalar
                elif inside and line and not line[0].isspace() and not line.startswith('#'):
                    break
                elif inside:
                    match = re.match(r'  (default|provider):\s*(.*?)\s*(?:#.*)?$', line)
                    if match:
                        result[match[1]] = match[2].strip("\"'")
        except OSError:
            pass
        return result

    def hermes_last(self, job_id):
        root = self.home / '.hermes/cron'
        db = root / 'executions.db'
        if db.exists():
            try:
                with closing(sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True, timeout=.2)) as conn:
                    row = conn.execute("SELECT coalesce(finished_at, started_at, claimed_at), status FROM executions "
                                       "WHERE job_id=? ORDER BY coalesce(finished_at, started_at, claimed_at) DESC LIMIT 1",
                                       (job_id,)).fetchone()
                if row and stamp(row[0]):
                    return stamp(row[0]), {'completed': 'ok'}.get(row[1], row[1])
            except sqlite3.Error:
                pass
        if re.fullmatch(r'[a-zA-Z0-9_-]+', job_id):
            outputs = [p for p in (root / 'output' / job_id).glob('*') if p.is_file()]
            if outputs:
                return max(p.stat().st_mtime for p in outputs), 'output saved'
        return None, 'unknown'

    def hermes(self):
        path = self.home / '.hermes/cron/jobs.json'
        if not path.exists():
            return []
        with path.open() as f:
            raw = json.load(f)
        rows = []
        defaults = self.hermes_defaults()
        for job in raw.get('jobs', []):
            schedule = job.get('schedule') or {}
            expr = schedule.get('expr') or schedule.get('display') or job.get('schedule_display') or '?'
            enabled = job.get('enabled', True) and job.get('state') not in ('paused', 'completed', 'disabled')
            last, status = self.hermes_last(job['id'])
            if (stamp(job.get('last_run_at')) or 0) >= (last or 0):
                last, status = stamp(job.get('last_run_at')), job.get('last_status') or 'unknown'
            rows.append(dict(id='hermes:' + job['id'], owner='Hermes', provider=job.get('provider') or defaults.get('provider') or 'Hermes',
                             model=job.get('model') or defaults.get('default') or 'unknown', name=job.get('name') or job['id'], schedule=schedule_label(expr),
                             enabled=enabled, next=stamp(job.get('next_run_at')) if enabled else None,
                             last=last, status=status,
                             running=bool(job.get('fire_claim')) or job.get('state') == 'running'))
        return rows

    def agy(self, now):
        root = self.home / '.gemini/antigravity-cli'
        db = root / 'conversation_summaries.db'
        if not db.exists():
            return []
        rows = []
        with closing(sqlite3.connect(f'{db.as_uri()}?mode=ro', uri=True, timeout=.2)) as conn:
            sessions = conn.execute('SELECT conversation_id, agent_name FROM conversation_summaries '
                                    'WHERE killed=0 ORDER BY last_modified_time DESC').fetchall()
        live = {sid for sid, _name in sessions}
        self.agy_cache = {sid: value for sid, value in self.agy_cache.items() if sid in live}
        for sid, name in sessions:
            if not re.fullmatch(r'[a-zA-Z0-9-]+', sid):
                continue
            path = root / 'conversations' / (sid + '.db')
            if not path.exists():
                continue
            def version(p):
                try:
                    st = p.stat()
                    return st.st_mtime_ns, st.st_size
                except OSError:
                    return None
            signature = (version(path), version(path.with_name(path.name + '-wal')))
            cached = self.agy_cache.get(sid)
            if cached and cached[0] == signature:
                records = cached[1]
            else:
                with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True, timeout=.2)) as conn:
                    # Select only active small task records, never transcript payloads.
                    records = conn.execute('SELECT idx,status,task_details FROM steps WHERE status=2 '
                                           'AND length(task_details)<16384 '
                                           "AND instr(task_details, 'Cron:')>0 ORDER BY idx DESC").fetchall()
                self.agy_cache[sid] = (signature, records)
            for idx, status, payload in records:
                if b'Cron:' not in payload or status != 2:
                    continue
                fields = protobuf(payload)
                command = fields.get(4, b'').decode('utf8', 'replace')
                match = re.match(r'Cron: (.*?), Prompt: (.*)', command, re.S)
                if not match:
                    continue
                expr, prompt = match.groups()
                rows.append(dict(id=f'agy:{sid}:{idx}', owner=name or 'Antigravity', provider='Antigravity',
                                 model='gemini?', name=prompt.split('\n')[0][:100], schedule=schedule_label(expr),
                                 enabled=True, next=simple_next(expr, now), estimated=True, last=None,
                                 status='unknown', running=False, note='Session timer active; fire time/result not exposed'))
        return rows

    def system(self):
        if not self.timer_pattern:
            return []
        try:
            rc, out = self.run(['systemctl', '--user', 'list-timers', '--all', '--output=json'], timeout=5)
        except FileNotFoundError:
            return []
        if rc:
            raise ValueError('systemctl list-timers failed')
        timers = [t for t in json.loads(out) if re.search(self.timer_pattern, t['unit'])]
        if not timers:
            return []
        units = [u for t in timers for u in (t['unit'], t['activates'])]
        rc, out = self.run(['systemctl', '--user', 'show', *units, '-p', 'Id', '-p', 'ActiveState',
                            '-p', 'SubState', '-p', 'Result', '-p', 'TimersMonotonic', '-p', 'TimersCalendar'], timeout=5)
        if rc:
            raise ValueError('systemctl show failed')
        props = {}
        for block in out.strip().split('\n\n'):
            values = {}
            for line in block.splitlines():
                if '=' in line:
                    key, value = line.split('=', 1)
                    values[key] = (values.get(key, '') + ' ' + value).strip() if key.startswith('Timers') else value
            props[values.get('Id')] = values
        rows = []
        for timer in timers:
            unit = props.get(timer['unit'], {})
            service = props.get(timer['activates'], {})
            spec = unit.get('TimersCalendar') or unit.get('TimersMonotonic') or ''
            m = re.search(r'(?:OnUnitActiveUSec|OnUnitInactiveUSec)=([^;]+)', spec)
            cal = re.search(r'OnCalendar=([^;]+)', spec)
            label = 'every ' + m[1].strip() if m else cal[1].strip() if cal else 'systemd timer'
            last = stamp((timer.get('last') or 0) / 1e6)
            result = service.get('Result')
            rows.append(dict(id=timer['unit'], owner='system', provider='systemd', model='system',
                             name=timer['unit'].removesuffix('.timer'), schedule=label, enabled=True,
                             next=stamp((timer.get('next') or 0) / 1e6), last=last,
                             status=('ok' if result == 'success' else 'failed') if result and last else 'unknown',
                             running=service.get('SubState') in ('running', 'start', 'start-pre', 'start-post')))
        return rows

    def crontab(self, now):
        try:
            rc, out = self.run(['crontab', '-l'], timeout=5)
        except FileNotFoundError:
            return []
        if rc == 1 and not out.strip():
            return []
        if rc:
            raise ValueError('crontab -l failed')
        rows = []
        for i, line in enumerate(out.splitlines()):
            line = line.strip()
            if not line or line.startswith('#') or re.match(r'\w+\s*=', line):
                continue
            parts = line.split(None, 1 if line.startswith('@') else 5)
            if len(parts) not in (2, 6):
                continue
            expr, command = ' '.join(parts[:-1]), parts[-1]
            rows.append(dict(id=f'crontab:{i}', owner='system', provider='crontab', model='system', name=command[:120],
                             schedule=schedule_label(expr), enabled=True, next=simple_next(expr, now),
                             last=None, status='unknown', running=False))
        return rows

    def refresh(self, now):
        if now - self.t < 30:
            return
        self.t = now
        rows, errors = [], {}
        for source, call in [('Hermes', self.hermes), ('Antigravity', lambda: self.agy(now)), ('crontab', lambda: self.crontab(now))]:
            try:
                rows.extend(call())
            except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as exc:
                errors[source] = type(exc).__name__
        if now - self.system_t >= 60:
            self.system_t = now
            try:
                self.system_rows = self.system()
                self.system_errors = {}
            except Exception as exc:
                self.system_rows = []
                self.system_errors = {'systemd': type(exc).__name__}
        rows.extend(self.system_rows)
        errors.update(self.system_errors)
        rows.sort(key=lambda r: (not r['enabled'], r['owner'], r['name'], r['id']))
        self.data = dict(rows=rows, errors=errors, t=now)
