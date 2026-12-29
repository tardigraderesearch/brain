"""Discover recent desktop conversations without writing to Antigravity's state."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from urllib.parse import unquote, urlsplit

from .agy import timestamp

RECENT = 7200
ACTIVE = 1200
APP_ID = 'antigravity-app'


def app_pid(proc):
    """Find the top-level Electron process which owns an Antigravity server."""
    records = {}
    for path in Path(proc).glob('[0-9]*'):
        try:
            args = (path / 'cmdline').read_bytes().split(b'\0')
            stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            records[int(path.name)] = (int(stat[1]), [a.decode(errors='replace') for a in args if a])
        except (OSError, ValueError, IndexError):
            continue
    for pid, (parent, args) in records.items():
        if not args or Path(args[0]).name != 'language_server':
            continue
        if not any(args[i:i+2] == ['--override_ide_name', 'antigravity'] for i in range(len(args))):
            continue
        seen = {pid}
        while parent in records and parent not in seen:
            seen.add(parent)
            pp, pargs = records[parent]
            if pargs and Path(pargs[0].split(' ', 1)[0]).name == 'antigravity' and not any(a.startswith('--type=') or a.startswith('--import=') for a in pargs[1:]):
                return parent
            parent = pp
    return None


def collect(home, proc, now, agents=()):
    pid = app_pid(proc)
    db = Path(home) / '.gemini/antigravity/conversation_summaries.db'
    if pid is None or not db.is_file():
        return []
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=0.1)) as con:
        cols = {row[1] for row in con.execute('PRAGMA table_info(conversation_summaries)')}
        wanted = [x for x in ('conversation_id', 'title', 'preview', 'agent_name', 'parent_conversation_id', 'last_modified_time', 'status', 'not_fully_idle', 'killed', 'workspace_uris', 'model', 'source') if x in cols]
        if 'conversation_id' not in wanted:
            return []
        rows = {r['conversation_id']: r for values in con.execute('SELECT ' + ','.join(wanted) + ' FROM conversation_summaries') if (r := dict(zip(wanted, values)))['conversation_id']}
    # Select whole live trees, not just recently modified individual members.
    def root(sid):
        seen = set()
        while sid in rows and sid not in seen:
            seen.add(sid)
            parent = rows[sid].get('parent_conversation_id')
            if not parent or parent not in rows or rows[parent].get('killed') or parent in seen:
                break
            sid = parent
        return sid

    roots = {root(sid) for sid, row in rows.items() if not row.get('killed')
             and 0 <= now - (timestamp(row.get('last_modified_time')) or 0) < RECENT}
    selected = {sid for sid, row in rows.items() if not row.get('killed') and root(sid) in roots}
    if not selected:
        return []
    result = [dict(id=APP_ID, kind='app', family='agy', label='Antigravity app', parent=None,
                   status='idle', state='waiting', alive=True, pid=pid, started=now, last_evidence=now)]
    for sid in sorted(selected):
        row = rows[sid]
        modified = timestamp(row.get('last_modified_time'))
        t = modified if modified is not None else now
        working = bool(row.get('not_fully_idle') or (modified is not None and 0 <= now - modified < ACTIVE))
        try:
            uris = json.loads(row.get('workspace_uris') or '[]')
            uri = uris[0] if isinstance(uris, list) and uris else ''
            cwd = unquote(urlsplit(uri).path) if isinstance(uri, str) and uri.startswith('file://') else None
        except (ValueError, TypeError):
            cwd = None
        preview = (row.get('preview') or '').splitlines()
        preview = preview[0].strip() if preview else ''
        if preview.lower().startswith('you are '):
            preview = preview[8:]
        title = row.get('agent_name') or preview or row.get('title') or 'Antigravity conversation'
        model = row.get('model') or None
        parent = row.get('parent_conversation_id')
        candidates = [a for a in agents if a.get('family') == 'agy' and a.get('pid') and
                      (a.get('id') == 'agy:' + sid or (cwd and a.get('cwd') == cwd))]
        exact = [a for a in candidates if a.get('id') == 'agy:' + sid]
        match = exact[0] if len(exact) == 1 else candidates[0] if len(candidates) == 1 else None
        root_parent = match['id'] if match and row.get('source') == 'CORTEX_TRAJECTORY_SOURCE_CLI' else APP_ID
        result.append(dict(id='antigravity-app:' + sid, kind='antigravity', family='agy',
                           label=title, task=row.get('title') or None, model=model,
                           parent='antigravity-app:' + parent if parent in selected and parent != sid else root_parent,
                           status='working' if working else 'idle', state='working' if working else 'waiting',
                           state_reason=None if working else 'idle', alive=True, started=t,
                           last_evidence=t, cwd=cwd, color='#2F8BFF', provider='google'))
    return result
