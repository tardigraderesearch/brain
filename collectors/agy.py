"""Read-only Antigravity collector (Gemini).

Observed 2026-11-30, recent live transcripts, newest directories first:
read_file: Path, StartLine, EndLine, ByteOffset; edit_file: Path, Target,
Replacement; write_file: Path, Content, Overwrite; run_command: CommandLine,
WaitMsBeforeAsync, NotificationTimeoutSeconds, toolSummary. Path/CommandLine
values themselves are JSON strings. Only Path and CommandLine imply I/O.
Other observed tools: manage_task, read_board, update_steps, manage_subagents,
swarm, send_message, swarm_wait, invoke_subagent, post_message. Their prompts,
briefs, messages and workspace arguments do not imply file access, but some
give the current action in words (toolSummary, the in-progress step title,
manage_task Action/TaskId, send_message Recipient, swarm_wait).

Children have separate brain directories. conversation_summaries supplies
title, agent_name, parent_conversation_id, workspace_uris, status, killed and
times (year-0001 values are sentinels). Spawn result text also supplies IDs.
Conversation DB steps contain binary payloads, unnecessary for transcript I/O.

Chunks are 102400-byte slices, NOT necessarily complete JSONL records. Read both
streams, concatenate chunk boundaries, and deduplicate mirrored calls.

A planner status "DONE" confirms neither a file change nor a finished worker.
A result confirms an edit only when it names that edit's path ("Made 1
replacement in <path>"), and a command only when it is the one command pending.
"""
from .tail import Tail, WINDOW
from contextlib import closing
import datetime
import hashlib
from .processes import bind, inventory, placeholders
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

from brain_config import EXTRA_DATA_ROOTS, AGY_TMUX_SESSION, AGY_TMUX_LABEL
from collectors.shell import _shell
from collectors.words import base, clip


PATH_KEYS = {'path', 'paths', 'filepath', 'filepaths', 'absolutepath',
             'targetfile', 'filename', 'directory', 'directorypath',
             'searchpath', 'searchdirectory', 'rootpath', 'dirpath'}
ROOTS = EXTRA_DATA_ROOTS
TMUX_SESSION = AGY_TMUX_SESSION
TMUX_LABEL = AGY_TMUX_LABEL
EDIT_RESULT = re.compile(r'Made \d+ replacements? in (/[^\s"\'`]+)')
EXIT_RESULT = re.compile(r'Command exited with code (-?\d+)')


def decode(value, depth=0):
    if depth > 16:
        return None
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return value
        return decode(parsed, depth + 1)
    if isinstance(value, dict):
        return {k: decode(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, depth + 1) for v in value]
    return value


def leaves(value, key=''):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, re.sub('[^a-z]', '', k.lower()))
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v, key)
    elif isinstance(value, str):
        yield key, value


def _known(path, home):
    return any(path == r or path.startswith(str(r).rstrip('/') + '/') for r in (home, *ROOTS))


def command_cwd(command, home):
    """The last literal `cd <absolute known path>` in a command, else None."""
    cwd = None
    for match in re.finditer(r'(?:^|[;&|\n]\s*)cd\s+("[^"]+"|\'[^\']+\'|[^\s;&|]+)', command):
        target = os.path.normpath(match[1].strip('"\''))
        if target.startswith('/') and _known(target, home):
            cwd = target
    return cwd


def command_events(command, home, cwd=None):
    """Shared, conservative shell operand parser; write wins over read per path."""
    try:
        ops = _shell(command, cwd or '', home)
    except ValueError:
        return []
    found = {}
    for op, path in ops:
        if _known(path, home) and found.get(path) != 'write':
            found[path] = op
    return [(op, path) for path, op in found.items()]


def tool_events(name, args, home, cwd=None):
    values = list(leaves(decode(args)))
    name = name.lower().rsplit('.', 1)[-1]
    if name in ('run_command', 'execute_command', 'shell'):
        return [e for k, v in values if k in ('commandline', 'command', 'cmd')
                for e in command_events(v, home, cwd)]
    if any(word in name for word in ('edit', 'replace', 'write', 'create', 'patch')):
        op = 'write'
    elif any(word in name for word in ('read', 'view', 'list', 'grep', 'search', 'find', 'glob')):
        op = 'read'
    else:
        return []
    return [(op, os.path.normpath(v)) for k, v in values if k in PATH_KEYS and _known(v, home)]


def tool_words(name, args):
    """(action words, message recipient|None, waiting-for-agents)."""
    args = decode(args)
    args = args if isinstance(args, dict) else {}
    short = name.lower().rsplit('.', 1)[-1]
    path = next((v for k, v in leaves(args) if k in PATH_KEYS), None)
    if short in ('run_command', 'execute_command', 'shell'):
        summary = clip(args.get('toolSummary'), 70) if isinstance(args.get('toolSummary'), str) else None
        command = args.get('CommandLine') or args.get('command') or ''
        return summary or clip('Running ' + str(command).split('\n')[0], 70), None, False
    if short == 'update_steps':
        steps = args.get('steps') if isinstance(args.get('steps'), list) else []
        active = next((s for s in steps if isinstance(s, dict) and s.get('status') == 'in_progress'), None)
        return clip(active.get('title'), 70) if active else 'Updating its plan', None, False
    if short == 'manage_task':
        task = str(args.get('TaskId') or '').rsplit('/', 1)[-1]
        action = str(args.get('Action') or 'manage').lower()
        verb = {'kill': 'Stopping', 'create': 'Starting', 'start': 'Starting'}.get(action, action.capitalize())
        return clip(f'{verb} task {task}'.strip(), 70), None, False
    if short in ('send_message', 'post_message'):
        recipient = args.get('Recipient') or args.get('recipient')
        return 'Messaging an agent', recipient if isinstance(recipient, str) else None, False
    if short == 'swarm_wait':
        return 'Waiting for agents', None, True
    if 'read' in short or 'view' in short:
        return (f'Reading {base(path)}' if path else 'Reading files'), None, False
    if 'edit' in short or 'replace' in short or 'patch' in short:
        return (f'Editing {base(path)}' if path else 'Editing files'), None, False
    if 'write' in short or 'create' in short:
        return (f'Writing {base(path)}' if path else 'Writing files'), None, False
    if any(w in short for w in ('list', 'grep', 'search', 'find', 'glob')):
        return 'Searching files', None, False
    return clip(short.replace('_', ' ').capitalize(), 70), None, False


def timestamp(value):
    if isinstance(value, (float, int)):
        return float(value)
    try:
        dt = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
        t = dt.replace(tzinfo=dt.tzinfo or datetime.timezone.utc).timestamp()
        return t if dt.year > 1 else None   # year-0001 is a sentinel
    except (ValueError, AttributeError, TypeError, OverflowError):
        return None


class Collector:
    family = 'agy'

    def __init__(self, home=None):
        self.home = str(home or Path.home()).rstrip('/')
        self.root = Path(self.home) / '.gemini/antigravity-cli'
        self.offsets = {}
        self.proc = Path('/proc')
        self.pending = {}
        self.seen = {}
        self.agents = {}
        self.meta = {}       # conversation id -> dict(name, parent, title, workspaces, status, idle, killed, user_t)
        self.calls = {}      # conversation id -> [(call id, name, path)] from the newest planner step
        self.db_stamp = None
        self.cutoff = None

    def _metadata(self):
        db = self.root / 'conversation_summaries.db'
        if not db.exists():
            return
        stamp = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None
                      for p in (db, Path(str(db) + '-wal')))
        if stamp == self.db_stamp:
            return
        with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=0.02)) as con:
            cols = {r[1] for r in con.execute('PRAGMA table_info(conversation_summaries)')}
            want = [c for c in ('conversation_id', 'agent_name', 'parent_conversation_id', 'title',
                                'workspace_uris', 'status', 'not_fully_idle', 'killed',
                                'last_user_input_time', 'last_modified_time') if c in cols]
            for row in con.execute('SELECT ' + ','.join(want) + ' FROM conversation_summaries'):
                row = dict(zip(want, row))
                try:
                    uris = json.loads(row.get('workspace_uris') or '[]')
                except (ValueError, TypeError):
                    uris = []
                spaces = [u[7:] if isinstance(u, str) and u.startswith('file://') else u
                          for u in uris if isinstance(u, str)] if isinstance(uris, list) else []
                self.meta[row['conversation_id']] = dict(
                    name=row.get('agent_name') or '', parent=row.get('parent_conversation_id') or '',
                    title=clip(row.get('title'), 72) if isinstance(row.get('title'), str) else None,
                    workspaces=spaces, status=str(row.get('status') or ''),
                    idle=not row.get('not_fully_idle'), killed=bool(row.get('killed')),
                    user_t=timestamp(row.get('last_user_input_time')),
                    modified=timestamp(row.get('last_modified_time')))
        self.db_stamp = stamp

    def _meta(self, sid):
        return self.meta.setdefault(sid, dict(name='', parent='', title=None, workspaces=[], status='',
                                              idle=True, killed=False, user_t=None))

    def _entry(self, d, sid, fallback, rows):
        if not isinstance(d, dict):
            return
        sid = d.get('conversationId', d.get('conversation_id', sid))
        t = timestamp(d.get('created_at', d.get('timestamp'))) or fallback
        for key in ('message', 'entry', 'entries', 'children'):
            value = d.get(key)
            for child in value if isinstance(value, list) else [value]:
                if isinstance(child, dict):
                    child_sid = child.get('conversationId', child.get('conversation_id', sid))
                    if child_sid != sid:
                        meta = self._meta(child_sid)
                        meta['name'] = meta['name'] or child.get('name', '')
                        meta['parent'] = meta['parent'] or sid
                    self._entry(child, child_sid, t, rows)
        meta = self._meta(sid)
        if isinstance(d.get('cwd'), str) and d['cwd'].startswith('/') and not meta['workspaces']:
            meta['workspaces'] = [d['cwd']]
        if isinstance(d.get('model'), str):
            meta['model'] = d['model']
        content = d.get('content', '')
        if d.get('role') == 'user' and isinstance(content, str) and not meta.get('title'):
            meta['title'] = clip(content.splitlines()[0], 72) if content else None
        if isinstance(content, str) and 'Created the following subagent:' in content:
            for child in re.findall(r'"conversationId"\s*:\s*"([\w-]+)"', content):
                meta = self._meta(child)
                meta['parent'] = meta['parent'] or sid
        calls = d.get('tool_calls') or []
        if d.get('type') in ('tool_use', 'function_call'):
            calls = [d]
        if not isinstance(calls, list):
            return
        if not calls and isinstance(content, str) and content:
            self._result(d, sid, t, content, rows)
            return
        step = d.get('step_index')
        pending = []
        for i, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            call = call.get('function', call)
            if not isinstance(call, dict) or not isinstance(call.get('name'), str):
                continue
            # Stable across main/chunk copies, truncation and transcript rewrites.
            digest = hashlib.sha256(json.dumps(call, sort_keys=True).encode()).hexdigest()[:16]
            key = (sid, step, t, i, digest)
            if key in self.seen:
                continue
            self.seen[key] = t
            args = call.get('args', call.get('arguments', call.get('input')))
            name = call['name']
            cid = f'agy:{sid}:{step if step is not None else digest}:{i}'
            cwd = None
            command = None
            if name.lower() in ('run_command', 'execute_command', 'shell'):
                command = next((v for k, v in leaves(decode(args)) if k in ('commandline', 'command', 'cmd')), '')
                cwd = command_cwd(command, self.home)
            events = tool_events(name, args, self.home, cwd)
            action, recipient, waiting = tool_words(name, args)
            path = events[-1][1] if events and events[-1][0] == 'write' else None
            pending.append((cid, name.lower(), path))
            rows.append((t, sid, 'call', dict(name=name, events=events, action=action, command=clip('Running ' + command, 160) if command else action, call=cid, cwd=cwd,
                                              recipient=recipient, waiting=waiting, step=step)))
        if pending:
            self.calls[sid] = pending

    def _result(self, d, sid, t, content, rows):
        """Pair a generic result with a call only on unambiguous evidence."""
        pending = self.calls.get(sid) or []
        edit = EDIT_RESULT.search(content)
        if edit:
            path = os.path.normpath(edit[1])
            match = [c for c in pending if c[2] == path and ('edit' in c[1] or 'replace' in c[1] or 'write' in c[1])]
            if len(match) == 1:
                rows.append((t, sid, 'result', dict(call=match[0][0], ok=True)))
                pending.remove(match[0])
            return
        code = EXIT_RESULT.search(content)
        if code:
            commands = [c for c in pending if c[1] in ('run_command', 'execute_command', 'shell')]
            if len(commands) == 1:
                rows.append((t, sid, 'result', dict(call=commands[0][0], ok=int(code[1]) == 0)))
                pending.remove(commands[0])

    def _read(self, file, sid, carry, rows, errors):
        stat = file.stat()
        tail = self.offsets.setdefault(str(file), Tail())
        if str(file) in self.pending:
            carry = self.pending.pop(str(file))
        for line in tail.lines(file, carry):
            if line is None:
                errors.append({'collector': 'agy', 'error': 'OversizedRecord'})
                continue
            try:
                self._entry(json.loads(line), sid, stat.st_mtime, rows)
            except (ValueError, TypeError, KeyError, RecursionError):
                continue
        return tail.take_pending()

    def _cwd(self, a, meta):
        """Evidenced task cwd, else a file's checkout, else a non-vault workspace."""
        if a['_cwd']:
            return a['_cwd']
        spaces = [w for w in meta['workspaces'] if isinstance(w, str) and w.startswith('/')]
        if a['target']:
            inside = [w for w in spaces if a['target'].startswith(w.rstrip('/') + '/')]
            if inside:
                return max(inside, key=len)
            return os.path.dirname(a['target'])   # the file's own checkout beats an unrelated workspace
        return spaces[0] if spaces else None

    def poll(self, now):
        result = {'agents': [], 'events': [], 'errors': [], 'results': [], 'relationships': []}
        try:
            processes = inventory('agy', self.proc)
            self.cutoff = now - 7200
            self.seen = {key: t for key, t in self.seen.items() if t >= self.cutoff}
            try:
                self._metadata()
            except Exception as exc:
                result['errors'].append({'collector': 'agy', 'error': type(exc).__name__})
            rows = []
            dirs = []
            for directory in (self.root / 'brain').glob('*'):
                log = directory / '.system_generated/logs'
                main = log / 'transcript.jsonl'
                streams = [[main]] if main.exists() else []
                streams.append(sorted((log / 'chunks/transcript').glob('*.jsonl')))
                keep_live = any(p.get('sid') == directory.name for p in processes) or (bool(processes) and 'RUNNING' in self._meta(directory.name)['status'])
                recent_streams = [[p for p in files if p.stat().st_mtime >= now - 1800 or keep_live]
                                  for files in streams]
                recent = [p for files in recent_streams for p in files]
                if recent:
                    dirs.append((max(p.stat().st_mtime for p in recent), directory.name, recent_streams))
            # Summary-only workers still have an identity, title and parent. A
            # source timestamp ages them; the poll and live PID never refresh it.
            selected = {sid for sid, meta in self.meta.items() if not meta['killed'] and
                        ((meta.get('modified') or 0) >= self.cutoff or
                         any(p.get('sid') == sid for p in processes))}
            for sid in sorted(selected):
                meta = self._meta(sid)
                stamp = meta.get('modified') or meta.get('user_t')
                if stamp is not None and not any(item[1] == sid for item in dirs):
                    dirs.append((stamp, sid, []))
            active = {str(p) for _, _, streams in dirs for files in streams for p in files}
            self.offsets = {key: tail for key, tail in self.offsets.items() if key in active}
            self.pending = {key: value for key, value in self.pending.items() if key in active}
            for _, sid, streams in sorted(dirs, reverse=True):
                for files in streams:
                    # Chunk files form one logical transcript, so apply the
                    # replay window across the stream, not once per chunk.
                    start, size = len(files), 0
                    while start and size < WINDOW:
                        start -= 1
                        size += files[start].stat().st_size
                    carry = None if start else b''
                    files = files[start:]
                    for file in files:
                        try:
                            carry = self._read(file, sid, carry, rows, result['errors'])
                        except OSError as exc:
                            result['errors'].append({'collector': 'agy', 'error': type(exc).__name__})
                    if files:
                        self.pending[str(files[-1])] = carry
            for t, sid, kind, data in sorted(rows, key=lambda row: row[0]):
                aid = 'agy:' + sid
                if kind == 'result':
                    if t >= self.cutoff:
                        result['results'].append(dict(agent_id=aid, call=data['call'], ok=data['ok'], t=t))
                    continue
                a = self.agents.setdefault(aid, dict(id=aid, family='agy', color='#2F8BFF',
                    label='Antigravity', parent=None, started=t, elapsed_s=0,
                    status='idle', target=None, last_tool=None, _last=t, _first=t, _cwd=None,
                    _action=None, _waiting=False))
                a['_first'] = min(a['_first'], t)
                if t >= a['_last']:
                    if t - a['_last'] >= 90:
                        a['started'] = t   # legacy streak start; the task clock does not reset
                    a['_last'] = t
                    a['last_tool'] = data['name']
                    a['_action'] = data['action']
                    a['command'] = data['command']
                    a['_waiting'] = data['waiting']
                    if data['events']:
                        a['target'] = data['events'][-1][1]
                    if data['cwd']:
                        a['_cwd'] = data['cwd']
                if data['recipient']:
                    target = 'agy:' + data['recipient']
                    result['relationships'].append(dict(id=f'message:{aid}>{target}',
                                                        kind='message', source=aid, target=target, t=t))
                if t >= self.cutoff:
                    for n, (op, p) in enumerate(dict.fromkeys(data['events']) or [('tool', a['_cwd'])]):
                        event = dict(t=t, agent_id=aid, op=op, path=p, id=f'{data["call"]}:{n}',
                                     activity_only=op not in ('read', 'write'),
                                     call=data['call'], evidence='attempt' if op == 'write' else 'inferred')
                        result['events'].append(event)
            for mtime, sid, _streams in dirs:
                aid = 'agy:' + sid
                a = self.agents.setdefault(aid, dict(id=aid, family='agy', color='#2F8BFF',
                    label='Antigravity', parent=None, started=mtime, elapsed_s=0,
                    status='idle', target=None, last_tool=None, _last=mtime, _first=mtime,
                    _cwd=None, _action=None, _waiting=False))
                a['_mtime'] = mtime
                a['_last'] = max(a['_last'], mtime)
            for aid in [aid for aid, a in self.agents.items() if now - a['_last'] >= 7200 and not any(p.get('sid') == aid[4:] for p in processes) and not (processes and 'RUNNING' in self._meta(aid[4:])['status'])]:
                del self.agents[aid]
            sessions = {key: dict(sid=key[4:], cwd=next((p['cwd'] for p in processes if p['cwd'] in self._meta(key[4:])['workspaces']), self._cwd(agent, self._meta(key[4:]))), path=str(self.root / 'brain' / key[4:] / '.system_generated/logs/transcript.jsonl'), mtime=agent.get('_mtime', agent['_last'])) for key, agent in self.agents.items()}
            bindings = bind(processes, sessions)
            for aid, a in self.agents.items():
                if now - a['_last'] >= 7200 and not any(p.get('sid') == aid[4:] for p in processes) and not (processes and 'RUNNING' in self._meta(aid[4:])['status']):
                    continue
                meta = self._meta(aid[4:])
                a['label'] = meta['name'] or meta['title'] or 'Antigravity'
                if TMUX_SESSION and not meta['name'] and not meta['parent']:
                    matched = False
                    if processes:
                        process = bindings.get(aid)
                        if process:
                            try:
                                environ = dict(entry.split('=', 1) for entry in
                                               (self.proc / str(process['pid']) / 'environ')
                                               .read_text().split('\0') if '=' in entry)
                                if environ.get('TMUX') and environ.get('TMUX_PANE'):
                                    session = subprocess.run(
                                        ['tmux', '-S', environ['TMUX'].rsplit(',', 2)[0],
                                         'display-message', '-p', '-t', environ['TMUX_PANE'],
                                         '#{session_name}'], capture_output=True, text=True, timeout=1)
                                    matched = session.returncode == 0 and session.stdout.strip() == TMUX_SESSION
                            except (OSError, ValueError, subprocess.SubprocessError):
                                pass
                    if matched:
                        a['label'] = TMUX_LABEL
                a['parent'] = 'agy:' + meta['parent'] if meta['parent'] else None
                quiet = now - a['_last']
                if meta['killed']:
                    state, reason, action = 'cancelled', 'stopped', 'Stopped'
                elif a['_waiting'] and quiet < 900:
                    state, reason, action = 'waiting', 'waiting for agents', 'Waiting for agents'
                elif 'RUNNING' in meta['status'] or not meta['idle'] or quiet < 90:
                    state, reason, action = 'working', None, a['_action']
                elif 'IDLE' in meta['status']:
                    state, reason, action = 'ready', 'idle', a['_action']
                else:
                    state, reason, action = 'quiet', f'no update for {int(quiet // 60)}m', a['_action']
                a['status'] = 'working' if quiet < 90 else 'idle'
                a['elapsed_s'] = max(0, now - a['started'])
                row = {k: v for k, v in a.items() if not k.startswith('_')}
                user_t = meta['user_t'] if meta['user_t'] and meta['user_t'] <= a['_last'] + 60 else None
                row.update(session_started=a['_first'], task=meta['title'], cwd=self._cwd(a, meta), branch=None, action=action,
                           task_started=user_t or a['_first'], task_clock='task',
                           last_evidence=a['_last'], transcript_mtime=a.get('_mtime', a['_last']), state=state, state_reason=reason, needs_you=False,
                           alive=not meta['killed'] and (aid in bindings or bool(meta.get('modified') and now - meta['modified'] < 7200)), pid=bindings[aid]['pid'] if aid in bindings else None,
                           ancestors=bindings[aid].get('ancestors', []) if aid in bindings else [],
                           provider=meta.get('provider') or 'google', model=(bindings[aid].get('model') if aid in bindings else None) or meta.get('model'))
                if aid in bindings:
                    row['cwd'] = bindings[aid]['cwd']
                result['agents'].append(row)
            placeholders(processes, result['agents'], 'agy', now)
        except Exception as exc:
            result['errors'].append({'collector': 'agy', 'error': type(exc).__name__})
        try:
            from .antigravity_app import collect
            result['agents'].extend(collect(self.home, self.proc, now, result['agents']))
        except (OSError, sqlite3.Error) as exc:
            result['errors'].append({'collector': 'antigravity_app', 'error': type(exc).__name__})
        return result
