"""Read-only incremental Codex rollout and Hermes coder-job telemetry.

Identity: a coder job is one worker, 'gpt:job:<id>', joined to its rollouts by
the exact session UUID printed in output.log / attempts/N.log. A shared cwd is
never an identity. Standalone rollouts keep 'gpt:<rollout path>'.

Evidence: completed CommandExecution / FileChange items (with exit codes and
change types) win over wrapper echoes; a request only sets the current action.
Coder-job verdicts are parsed once per landed job and emitted as receipts.
Only a bounded first prompt line is exposed; bodies, diffs, stdout and stderr stay local.
"""
from .tail import Tail, WINDOW
from .processes import inventory, bind, placeholders

import datetime
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import unquote, urlparse

from collectors.shell import _path, _shell
from collectors.words import base, clip, short_title


def _time(value, fallback):
    try:
        if isinstance(value, str):
            value = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
            if value.tzinfo is None:
                value = value.replace(tzinfo=datetime.timezone.utc)
            value = value.timestamp()
        value = float(value)
        if value > 1e12:  # milliseconds
            value /= 1000
        return value if math.isfinite(value) else fallback
    except (ValueError, TypeError, OverflowError):
        return fallback


def _alive(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        os.kill(pid, 0)
        # kill(0) succeeds for zombies, which cannot be doing work.
        stat = Path('/proc', str(pid), 'stat')
        if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
            return False
        return True
    except PermissionError:
        return True
    except (OSError, ValueError, TypeError, IndexError):
        return False


PATCH = re.compile(r'^\*\*\* (Update|Add|Delete) File: (.+?)\r?$', re.M)
CHANGE = {'Update': 'update', 'Add': 'add', 'Delete': 'delete'}


def _tool_ops(name, raw, cwd, home):
    """[(op, path, change)] literally named by a tool request; never evaluates code."""
    name = str(name).rsplit('.', 1)[-1]
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw)
        except ValueError:
            args = {}
    if not isinstance(args, dict):
        args = {}
    cwd = _path(args.get('workdir', args.get('cwd')), cwd, home) or cwd
    if name == 'apply_patch':
        patch = args.get('patch', args.get('input', raw))
        if not isinstance(patch, str):
            return []
        return [('write', path, CHANGE[m[1]]) for m in PATCH.finditer(patch)
                if (path := _path(m[2].strip(), cwd, home))]
    if name == 'exec' and isinstance(raw, str) and not args:
        # Literal JSON strings in the JS tool wrapper; never eval the wrapper.
        literal = r'"(?:[^"\\]|\\.)*"'
        result = []
        for match in re.finditer(r'\bapply_patch\(\s*(' + literal + ')', raw):
            result.extend(_tool_ops('apply_patch', json.loads(match[1]), cwd, home))
        for match in re.finditer(r'\bexec_command\(\s*(\{[^{}]*\})\s*\)', raw):
            try:
                nested = json.loads(match[1])
            except ValueError:
                nested = {}
                for field in re.finditer(r'\b(cmd|command|workdir|cwd)\s*:\s*(' + literal + ')', match[1]):
                    nested[field[1]] = json.loads(field[2])
            result.extend(_tool_ops('exec_command', nested, cwd, home))
        return result
    if name in ('exec',) + SHELL_TOOLS:
        try:
            return [(op, path, None) for op, path in _shell(args.get('cmd', args.get('command', raw)), cwd, home)]
        except ValueError:
            return []
    return []


def _tool(name, raw, cwd, home):
    """Legacy (op, path) view of _tool_ops."""
    return [(op, path) for op, path, _change in _tool_ops(name, raw, cwd, home)]


def _request_words(name, raw):
    """Current action for a tool request, in words."""
    short = str(name).rsplit('.', 1)[-1]
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw)
        except ValueError:
            args = {}
    args = args if isinstance(args, dict) else {}
    if short == 'apply_patch' or (short == 'exec' and isinstance(raw, str) and 'apply_patch(' in raw):
        names = [base(m[2].strip()) for m in PATCH.finditer(str(args.get('input', raw)))]
        return clip('Editing ' + (', '.join(names[:3]) or 'files'), 70)
    if short in ('exec',) + SHELL_TOOLS:
        command = args.get('cmd', args.get('command'))
        if command is None and short == 'exec' and isinstance(raw, str):
            match = re.search(r'\b(?:cmd|command)\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
            command = json.loads('"' + match[1] + '"') if match else None
        text = _command_text(command)
        return clip('Running ' + text.split('\n')[0], 70) if text else 'Running a command'
    if short in ('update_plan',):
        return 'Updating its plan'
    return clip('Using ' + short.replace('_', ' '), 70)


UUID = re.compile(r'([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})')
SESSION = re.compile(rb'session id: ?([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})')
SHELL_TOOLS = ('exec_command', 'shell', 'shell_command', 'bash', 'run_command')
JOB_ID = re.compile(r'^\d{8}-\d{6}$')


def _local_time(value, fallback):
    """Coder-job meta 'started' is naive local time ('2026-11-30 20:36:48')."""
    if isinstance(value, str):
        try:
            return datetime.datetime.fromisoformat(value).timestamp()
        except ValueError:
            return fallback
    return _time(value, fallback)


def _command_text(command):
    if isinstance(command, list):
        if len(command) >= 3 and command[1] in ('-c', '-lc'):
            return command[2]
        return ' '.join(map(str, command))
    return command if isinstance(command, str) else ''


def _version(text):
    try:
        return tuple(int(x) for x in str(text).split('.')[:2])
    except ValueError:
        return (0, 0)


def _uri(value):
    if isinstance(value, str) and value.startswith('file://'):
        return unquote(urlparse(value).path)
    return value


def _output_ok(output):
    """Outcome of a function/custom tool output: True, False or None (unknown)."""
    if isinstance(output, list):
        return None  # wrapper text blocks: nested operations may each differ
    if isinstance(output, dict):
        output = json.dumps(output)
    if not isinstance(output, str):
        return None
    try:
        data = json.loads(output)
    except ValueError:
        data = None
    if isinstance(data, dict):
        meta = data.get('metadata') if isinstance(data.get('metadata'), dict) else data
        code = meta.get('exit_code')
        if isinstance(code, int):
            return code == 0
        if isinstance(data.get('success'), bool):
            return data['success']
        return None
    first = output.lstrip().split('\n', 1)[0].lower()
    if first.startswith('success'):
        return True
    if re.search(r'\b(failed|error|rejected|denied)\b', first):
        return False
    return None


def _read_head(path, limit=8192):
    with open(path, 'rb') as stream:
        return stream.read(limit)


def _task_line(job):
    try:
        text = _read_head(job / 'task.txt', 4096).decode('utf-8', 'replace')
    except OSError:
        return None
    return short_title(text)


def _job_receipt(name, meta, verdict, status, finished_t, aid, repo, home):
    """One plain-words receipt for a landed coder job (keyed job:<id>)."""
    title = short_title(meta.get('task')) or name
    accept = verdict.get('accept') if isinstance(verdict.get('accept'), dict) else {}
    files = verdict.get('files_changed') if isinstance(verdict.get('files_changed'), list) else []
    count = verdict.get('files_changed_count')
    count = count if isinstance(count, int) else len(files)
    changed = f'{count} file{"s" * (count != 1)} changed'
    vstatus = str(verdict.get('status') or '')
    rc = accept.get('rc')
    timed_out = verdict.get('timed_out') is True
    needs = False
    if status == 'cancelled' or vstatus == 'cancelled':
        level, outcome = 'warn', 'Cancelled'
    elif vstatus == 'pass-scope-violation':
        level, outcome, needs = 'warn', f'Scope violation · {changed} · review it', True
    elif vstatus == 'pass':
        if accept.get('skipped'):
            level, outcome = 'warn', f'{changed} · checks skipped'
        else:
            level, outcome = 'ok', f'{changed} · checks passed'
    elif vstatus == 'fail' or (not verdict and status == '1'):
        kinds = [k for k in verdict.get('failure_kinds') or [] if isinstance(k, str) and k and k != 'none']
        if accept.get('passed') is False:
            why = 'Acceptance failed' + (f' · exit {rc}' if rc not in (None, '') else '')
        elif timed_out:
            why = 'Timed out'
        else:
            why = kinds[0].replace('_', ' ').capitalize() if kinds else 'Failed'
        level, outcome = 'fail', f'{why} · {changed}' if verdict else f'{why} · no verdict'
    elif not verdict and status == '0':
        level, outcome = 'warn', 'Ended · no verdict'
    else:
        level, outcome = 'warn', f'Ended ({clip(vstatus or status or "unknown", 24)})'
    if timed_out and 'Timed out' not in outcome:
        outcome += ' · timed out'
        level = 'fail' if level == 'fail' else 'warn'
    paths = []
    for item in files[:40]:
        item = item.get('path') if isinstance(item, dict) else item
        if not isinstance(item, str) or '\n' in item:
            continue
        path = _path(item, repo, home)
        if path and (path == repo or path.startswith(repo.rstrip('/') + '/')):
            paths.append(path)
    return dict(id='job:' + name, t=finished_t, kind='job', level=level, outcome=outcome, title=title,
                text=f'{title} · {outcome}', cwd=repo, agent_id=aid, files=paths, files_count=count,
                needs_you=needs, verdict=vstatus or None, timed_out=timed_out)


class Collector:
    family = 'gpt'

    def __init__(self, home=None):
        self.home = Path(home) if home is not None else Path.home()
        self._sources = {}
        self._paths = []
        self._discovered = float('-inf')
        self._jobs = {}           # tracked (running or recently landed) jobs
        self._retired = set()     # landed jobs fully reported; never reread
        self._session_job = {}    # session uuid -> job id (kept after retirement)
        self._heads = {}          # log path -> (size, uuid|None) bounded header reads
        self._threads = {}        # thread uuid -> metadata from state_5.sqlite
        self._edges = {}          # child thread uuid -> parent thread uuid
        self._threads_at = float('-inf')
        self._first = True
        self._processes = {}
        self.proc = Path('/proc')
        self._process_poll = float('-inf')
        self._items = {}          # (thread, turn, item id) -> t   (completed items seen)
        self._calls = {}          # (thread, call id) -> t          (requests seen)

    def _error(self, errors, exc):
        errors.append({'collector': 'codex', 'error': type(exc).__name__})

    def _process_cwds(self, now):
        if now - self._process_poll < 5:
            return self._processes
        self._process_poll = now
        self._live = inventory('gpt', self.proc)
        processes = {str(p['pid']): p['cwd'] for p in self._live}
        self._processes = processes
        return processes

    def _thread_metadata(self, now, errors):
        """Titles, branches and spawn edges; refreshed every 15 s, read-only."""
        if now - self._threads_at < 15:
            return
        self._threads_at = now
        db = self.home / '.codex/state_5.sqlite'
        if not db.exists():
            return
        import sqlite3
        try:
            con = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=.05)
            try:
                cols = {r[1] for r in con.execute('PRAGMA table_info(threads)')}
                want = [c for c in ('id', 'rollout_path', 'name', 'title', 'cwd', 'git_branch', 'source')
                        if c in cols]
                if 'id' not in want:
                    return
                where = ' WHERE updated_at >= ?' if 'updated_at' in cols else ''
                rows = con.execute('SELECT ' + ','.join(want) + ' FROM threads' + where,
                                   (int(now - 21600),) if where else ())
                threads = {}
                for r in rows:
                    row = dict(zip(want, r))
                    # Some titles hold the whole first prompt: keep a bounded first line only.
                    row['display'] = clip(row.pop('name', None), 72) or short_title(row.pop('title', None))
                    row.pop('title', None)
                    threads[row['id']] = row
                self._threads = threads
                try:
                    self._edges = {c: p for p, c in con.execute(
                        'SELECT parent_thread_id, child_thread_id FROM thread_spawn_edges')}
                except sqlite3.Error:
                    self._edges = {}
            finally:
                con.close()
        except sqlite3.Error as exc:
            self._error(errors, exc)

    # ---- identity -------------------------------------------------------
    def _owner(self, state):
        job = self._session_job.get(state['uuid'])
        return 'gpt:job:' + job if job else 'gpt:' + state['key']

    def _emit(self, state, events, stamp, op, target, ok=None, ident=None, call=None,
              evidence='inferred', change=None, from_path=None, activity_only=False):
        state['target'] = target
        if stamp >= state['cutoff']:
            owner = self._owner(state)
            state['emitted_as'] = owner
            event = dict(t=stamp, agent_id=owner, op=op, path=target, activity_only=activity_only)
            event['id'] = 'gpt:' + (state['uuid'] or state['key']) + ':' + (ident or f'{stamp}:{op}:{target}')
            if call:
                event['call'] = call
            event['evidence'] = evidence
            if ok is not None:
                event['ok'] = ok
            if change:
                event['change'] = change
            if from_path:
                event['from_path'] = from_path
            events.append(event)

    # ---- rollout rows ---------------------------------------------------
    def _row(self, state, row, stat, events, results, offset):
        payload = row.get('payload', row)
        if not isinstance(payload, dict):
            return
        kind, ptype = row.get('type'), payload.get('type')
        if kind in ('session_meta', 'turn_context'):
            state['cwd'] = _path(_uri(payload.get('cwd', row.get('cwd'))), state['cwd'], self.home) or state['cwd']
            state['pid'] = payload.get('pid', state['pid'])
            state['provider'] = payload.get('model_provider') or state['provider']
            if isinstance(payload.get('model'), str) and payload['model']:
                state['model'] = payload['model'][:48]
            if kind == 'session_meta':
                state['source'] = payload.get('source') or state['source']
                if isinstance(state['source'], dict):
                    state['source'] = 'subagent'
                state['uuid'] = payload.get('id') or state['uuid']
                state['born'] = _time(payload.get('timestamp', row.get('timestamp')), state['born'])
                if _version(payload.get('cli_version')) >= (0, 160):
                    state['items'] = True
            return
        stamp = _time(row.get('timestamp', payload.get('timestamp')), stat.st_mtime)
        thread = state['uuid'] or state['key']
        if kind == 'response_item' and payload.get('role') == 'user' and not state['task']:
            content = payload.get('content', [])
            text = next((b.get('text', '') for b in content if isinstance(b, dict)
                         and b.get('type') in ('input_text', 'text')), '') if isinstance(content, list) else content
            if isinstance(text, str) and not text.lstrip().startswith(('<', '# AGENTS')):
                state['task'] = short_title(text)
        if kind == 'event_msg':
            if ptype == 'task_started':
                state.update(turn_open=True, ended=None, turn_t=_time(payload.get('started_at'), stamp))
            elif ptype == 'task_complete':
                state.update(turn_open=False, ended=_time(payload.get('completed_at'), stamp), asking=False)
            elif isinstance(ptype, str) and ptype.endswith('approval_request'):
                state['asking'] = True
            elif ptype == 'item_completed':
                self._item(state, payload, stamp, events)
            elif ptype == 'token_count':
                info = payload.get('info')
                total = info.get('total_token_usage') if isinstance(info, dict) else None
                if isinstance(total, dict):
                    def n(key):
                        v = total.get(key)
                        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0
                    cached = n('cached_input_tokens')
                    state['tokens'] = {'in': max(0, n('input_tokens') - cached), 'out': n('output_tokens'),
                                       'cache_read': cached}
                return
            else:
                return
            state['last'] = max(stamp, state['last'] or stamp)
            return
        if ptype in ('custom_tool_call_output', 'function_call_output'):
            call = payload.get('call_id')
            ok = _output_ok(payload.get('output'))
            if isinstance(call, str):
                results.append(dict(agent_id=self._owner(state), call=call, ok=ok, t=stamp))
            if ok is False and not state['items']:
                state['error'] = clip('Failed: ' + (state['action'] or 'a tool call'), 70)
            elif ok:
                state['error'] = None
            state['last'] = max(stamp, state['last'] or stamp)
            return
        if ptype not in ('custom_tool_call', 'function_call'):
            return
        call = payload.get('call_id')
        if isinstance(call, str):
            if (thread, call) in self._calls:
                return  # a repeated request echo
            self._calls[(thread, call)] = stamp
        if state['last'] is None or stamp - state['last'] > 1800:
            state['started'] = stamp
        state['last'] = max(stamp, state['last'] or stamp)
        state['asking'] = False
        name = str(payload.get('name', ''))
        raw = payload.get('arguments', payload.get('input'))
        state['last_tool'] = name
        state['action'] = _request_words(name, raw)
        if state['items'] or not _tool_ops(name, raw, state['cwd'], self.home):
            self._emit(state, events, stamp, 'tool', state['cwd'] or str(self.home),
                       ident=f'{call or offset}:tool', call=call, evidence='observed')
        if state['items']:
            return  # completed items carry the evidence for this rollout
        cwd = _path(row.get('cwd'), state['cwd'], self.home) or state['cwd']
        for n, (op, target, change) in enumerate(_tool_ops(name, raw, cwd, self.home)):
            self._emit(state, events, stamp, op, target, ident=f'{call or "L" + str(offset)}:{n}',
                       call=call if isinstance(call, str) else None, evidence='attempt',
                       change=change, activity_only=op not in ('read', 'write'))

    def _item(self, state, payload, stamp, events):
        item = payload.get('item')
        if not isinstance(item, dict):
            return
        state['items'] = True
        thread = payload.get('thread_id') or state['uuid'] or state['key']
        turn = payload.get('turn_id') or ''
        iid = item.get('id')
        if isinstance(iid, str):
            key = (thread, turn, iid)
            if key in self._items:
                return
            self._items[key] = stamp
        stamp = _time(payload.get('completed_at_ms'), stamp)
        ident = f'{turn}:{iid}' if isinstance(iid, str) else f'{stamp}'
        kind = item.get('type')
        if kind == 'CommandExecution':
            cwd = _path(_uri(item.get('cwd') or ''), state['cwd'], self.home) or state['cwd']
            text = _command_text(item.get('command'))
            code = item.get('exit_code')
            ok = (code == 0) if isinstance(code, int) else None
            words = clip(text.split('\n')[0], 60) or 'a command'
            if ok is False:
                state['action'] = clip(f'Command failed (exit {code}): {words}', 70)
                state['error'] = state['action']
            else:
                state['action'] = clip(f'Ran {words}', 70)
                state['error'] = None if ok else state['error']
            ops = []
            parsed = item.get('parsed_cmd') if isinstance(item.get('parsed_cmd'), list) else []
            structured = [p for p in parsed if isinstance(p, dict) and p.get('type') in ('read', 'list_files', 'search')]
            if parsed and len(structured) == len(parsed):
                for p in structured:
                    target = _path(p.get('path'), cwd, self.home) if p.get('path') else (
                        cwd if p.get('type') in ('list_files', 'search') else None)
                    if target:
                        ops.append(('read', target))
            else:
                try:
                    ops = _shell(text, cwd, self.home)
                except ValueError:
                    ops = []
            for n, (op, target) in enumerate(ops or [('tool', cwd)]):
                self._emit(state, events, stamp, op, target, ok, ident=f'{ident}:{n}', evidence='inferred', activity_only=op not in ('read', 'write'))
        elif kind == 'FileChange':
            changes = item.get('changes') if isinstance(item.get('changes'), dict) else {}
            status = item.get('status')
            ok = True if status == 'completed' else False if status in ('failed', 'declined') else None
            evidence = 'confirmed' if ok else 'attempt'
            names = []
            for n, (path, change) in enumerate(changes.items()):
                change = change if isinstance(change, dict) else {}
                source = _path(_uri(path), state['cwd'], self.home)
                if not source:
                    continue
                kind_ = change.get('type') if change.get('type') in ('add', 'update', 'delete') else 'changed'
                moved = change.get('move_path')
                moved = _path(_uri(moved), state['cwd'], self.home) if moved else None
                if moved:
                    self._emit(state, events, stamp, 'write', moved, ok, ident=f'{ident}:{n}',
                               evidence=evidence, change='move', from_path=source)
                    names.append(base(moved))
                else:
                    self._emit(state, events, stamp, 'write', source, ok, ident=f'{ident}:{n}',
                               evidence=evidence, change=kind_)
                    names.append(base(source))
            verb = 'Edited' if ok else 'Edit failed:' if ok is False else 'Editing'
            state['action'] = clip(f'{verb} ' + (', '.join(names[:3]) or 'files'), 70)

    def _read(self, path, stat, now, events, results, errors):
        key = str(path)
        state = self._sources.get(key)
        identity = (stat.st_dev, stat.st_ino)
        if state is None or state['identity'] != identity or stat.st_size < state['offset']:
            match = UUID.search(path.name)
            state = dict(identity=identity, offset=0, cwd='', pid=None, started=None, key=key,
                         last=None, target=None, last_tool=None, cutoff=now - 7200, source=None,
                         uuid=match[1] if match else None, born=None, items=False, turn_open=False,
                         turn_t=None, ended=None, asking=False, action=None, error=None, emitted_as=None,
                         model=None, provider='openai', task=None, tokens=None, tail=Tail())
            self._sources[key] = state
        state['mtime'] = stat.st_mtime
        if stat.st_size == state['offset']:
            return
        tail = state['tail']
        if not tail.identity and stat.st_size > WINDOW:
            # Preserve session identity, cwd, item protocol and model at the head.
            with path.open('rb') as stream:
                head = stream.read(min(WINDOW, 65536))
            try:
                for line in head.splitlines()[:-1]:
                    row = json.loads(line)
                    if isinstance(row, dict) and (row.get('type') in ('session_meta', 'turn_context') or row.get('payload', {}).get('role') == 'user'):
                        self._row(state, row, stat, [], [], 0)
            except (ValueError, TypeError, AttributeError):
                pass
        for line in tail.lines(path):
            state['offset'] = tail.offset
            if line is None:
                errors.append(dict(collector='codex', error='OversizedRecord'))
                continue
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    self._row(state, row, stat, events, results, tail.offset - len(line))
            except Exception as exc:
                self._error(errors, exc)
        state['offset'] = tail.offset

    def _rollout_state(self, state, now, alive):
        """(state, reason, needs_you, action) from explicit rollout evidence."""
        if state['asking']:
            return 'waiting', 'asked for approval', True, 'Asking for your approval'
        if state['ended'] is not None and not state['turn_open']:
            if state['source'] == 'exec':
                return 'finished', 'run complete', False, 'Finished'
            return 'ready', 'turn ended', False, 'Waiting for you'
        last = state['last'] or state['mtime']
        if not alive and now - last > 120:
            return 'lost', 'process gone', False, state['action']
        if state['error']:
            return 'working', 'last command failed', False, state['action']
        if now - last > 600:
            return 'quiet', f'no update for {int((now - last) // 60)}m', False, state['action']
        return 'working', None, False, state['action']

    def _agent(self, aid, label, parent, source, now, fallback, **extra):
        started = source.get('started')
        if started is None:
            started = fallback
        last = source.get('last')
        agent = dict(id=aid, family='gpt', color='#FFFFFF', label=label, parent=parent,
                     status='working' if last is not None and now - last < 600 else 'idle',
                     started=started, elapsed_s=max(0, now - started), target=source.get('target'),
                     last_tool=source.get('last_tool'), session_started=source.get('born') or fallback)
        agent.update(extra)
        if agent.get('state') != 'working':
            agent['status'] = 'idle'
        return agent

    def poll(self, now):
        result = dict(agents=[], events=[], errors=[], receipts=[], results=[], relationships=[], aliases={})
        try:
            now = float(now)
            self._poll(now, result)
        except Exception as exc:
            self._error(result['errors'], exc)
        placeholders(getattr(self, '_live', []), result['agents'], 'gpt', now)
        self._first = False
        return result

    # ---- coder jobs -----------------------------------------------------
    def _session_of(self, log):
        """Session UUID from the first 8 KB of a log; reread only while it grows and has none."""
        try:
            size = log.stat().st_size
        except OSError:
            return None
        cached = self._heads.get(str(log))
        if cached and (cached[1] or cached[0] == size or size > 8192 and cached[0] >= 8192):
            return cached[1]
        match = SESSION.search(_read_head(log))
        self._heads[str(log)] = (size, match[1].decode() if match else None)
        return self._heads[str(log)][1]

    def _job_sessions(self, path, job):
        attempts = []
        try:
            names = os.listdir(path / 'attempts')
        except OSError:
            names = []
        for name in names:
            stem = name[:-4] if name.endswith('.log') else None
            if stem and stem.isdigit():
                attempts.append((int(stem), self._session_of(path / 'attempts' / name)))
        output = self._session_of(path / 'output.log') if (path / 'output.log').exists() else None
        known = sorted((n, uuid) for n, uuid in attempts if uuid)
        job['sessions'].update(uuid for _n, uuid in known)
        if output:
            job['sessions'].add(output)
        current = known[-1][1] if known else output  # the newest attempt drives the row
        if current:
            job['sessions'].add(current)
            job['current'] = current
        for uuid in job['sessions']:
            self._session_job[uuid] = job['name']

    def _read_verdict(self, path):
        return json.loads((path / 'verdict.json').read_text())

    def _finished_t(self, path):
        try:
            text = (path / 'finished').read_text().strip()
            try:
                return _time(float(text), None) or (path / 'finished').stat().st_mtime
            except ValueError:  # documented fallback: the marker's mtime
                return _time(text, None) or (path / 'finished').stat().st_mtime
        except OSError:
            try:
                return (path / 'status').stat().st_mtime
            except OSError:
                return None

    def _jobs_poll(self, now, result):
        root = self.home / '.hermes/state/coder-jobs'
        try:
            names = os.listdir(root)
        except FileNotFoundError:
            return
        result['resolved'] = ['job:' + name for name in names if (root / name / 'resolved').is_file()]
        for name in names:
            if name in self._retired or name in self._jobs:
                continue
            path = root / name
            try:
                if self._first:
                    # Startup: only recent history (2 h) gets rows/receipts.
                    stamps = [path.stat().st_mtime] + [(path / f).stat().st_mtime for f in
                              ('status', 'finished', 'output.log') if (path / f).exists()]
                    pid = (path / 'pid').read_text().strip() if (path / 'pid').exists() else 0
                    if now - max(stamps) > 7200 and not _alive(pid):
                        self._retired.add(name)
                        continue
                self._jobs[name] = dict(name=name, meta=None, repo=None, started=None, sessions=set(),
                                        current=None, receipt=None, tries=0, done_seen=None,
                                        lost_t=None, history=self._first)
            except OSError as exc:
                self._retired.add(name)
                self._error(result['errors'], exc)
        for name, job in list(self._jobs.items()):
            path = root / name
            aid = 'gpt:job:' + name
            try:
                if job['meta'] is None:
                    try:
                        meta = json.loads((path / 'meta.json').read_text())
                        repo = _path(meta.get('repo'), '', self.home) if isinstance(meta, dict) else None
                    except (OSError, ValueError):
                        meta, repo = None, None
                    if not repo:
                        job['tries'] += 1
                        if job['tries'] > 30:  # ~1 minute of partial metadata
                            self._retired.add(name)
                            del self._jobs[name]
                        continue
                    job.update(meta=meta, repo=repo,
                               title=short_title(meta.get('task')) or _task_line(path) or name,
                               started=_local_time(meta.get('started'), path.stat().st_mtime))
                if job['receipt'] is None:
                    self._job_sessions(path, job)
                    status = (path / 'status').read_text().strip() if (path / 'status').exists() else ''
                    done = (path / 'finished').exists() or status in ('0', '1', 'cancelled') or status.isdigit()
                    pid = (path / 'pid').read_text().strip() if (path / 'pid').exists() else 0
                    job['pid'] = int(pid) if str(pid).isdigit() else None
                    if done:
                        job['done_seen'] = job['done_seen'] or now
                        verdict = None
                        if (path / 'verdict.json').exists():
                            try:
                                verdict = self._read_verdict(path)
                            except ValueError:
                                verdict = None  # still being written: retry next poll
                        if verdict is None and status != 'cancelled' and now - job['done_seen'] < 120:
                            continue
                        meta = dict(job['meta'], task=job['meta'].get('task') or job['title'])
                        job['receipt'] = _job_receipt(name, meta, verdict if isinstance(verdict, dict) else {},
                                                      status, self._finished_t(path) or now, aid,
                                                      job['repo'], self.home)
                        job['receipt']['historical'] = self._first  # seen landing live -> not history
                        result['receipts'].append(job['receipt'])
                    elif not _alive(pid):
                        job['lost_t'] = job['lost_t'] or now
                        if now - job['lost_t'] > 600 and not job.get('lost_receipt'):
                            job['lost_receipt'] = True
                            result['receipts'].append(dict(
                                id='job:' + name, t=now, kind='job', level='fail',
                                outcome='Stopped without a verdict', title=job['title'],
                                text=job['title'] + ' · Stopped without a verdict', cwd=job['repo'],
                                agent_id=aid, files=[], files_count=0, historical=False))
                        if now - job['lost_t'] > 7200:
                            self._retired.add(name)
                            del self._jobs[name]
                    else:
                        job['lost_t'] = None
                elif now - job['receipt']['t'] > 900:
                    self._retired.add(name)
                    del self._jobs[name]
            except Exception as exc:
                self._error(result['errors'], exc)
        if len(self._session_job) > 4000:
            for uuid in list(self._session_job)[:1000]:
                del self._session_job[uuid]

    def _prune(self, now):
        for table in (self._items, self._calls):
            if len(table) > 20000:
                for key in [k for k, t in table.items() if now - t > 10800]:
                    del table[key]

    def _poll(self, now, result):
        errors, events = result['errors'], result['events']
        processes = self._process_cwds(now)
        self._jobs_poll(now, result)
        self._thread_metadata(now, errors)
        if now - self._discovered >= 2:
            # Discover new sessions within the two-second telemetry cadence.
            self._paths = []
            paths = []
            for path in (self.home / '.codex/sessions').rglob('*.jsonl'):
                try:
                    paths.append((path.stat().st_mtime, path))
                except OSError:
                    continue
            remaining = {cwd: sum(c == cwd for c in processes.values()) for cwd in processes.values()}
            opened = {f for p in getattr(self, '_live', []) for f in p['files']}
            for mtime, path in sorted(paths, reverse=True):
                try:
                    with path.open('rb') as stream:
                        head = json.loads(stream.readline(WINDOW))
                    payload = head.get('payload', {}) if isinstance(head, dict) else {}
                    payload = payload if isinstance(payload, dict) else {}
                    cwd = payload.get('cwd')
                    live_candidate = remaining.get(cwd, 0) > 0 or _alive(payload.get('pid') or self._sources.get(str(path), {}).get('pid'))
                    if remaining.get(cwd, 0) > 0:
                        remaining[cwd] -= 1
                    if now - mtime < 1800 or str(path) in opened or live_candidate:
                        self._paths.append(path)
                except (OSError, ValueError, AttributeError):
                    continue
            self._discovered = now
            live = {str(p) for p in self._paths}
            for key in [k for k in self._sources if k not in live]:
                del self._sources[key]
            self._prune(now)
        for path in self._paths:
            try:
                stat = path.stat()
                self._read(path, stat, now, events, result['results'], errors)
            except FileNotFoundError:
                continue
            except Exception as exc:
                self._error(errors, exc)
        # A rollout matched to its job after its first events: rename, never replay.
        for state in self._sources.values():
            owner = self._owner(state)
            if state['emitted_as'] and state['emitted_as'] != owner:
                result['aliases'][state['emitted_as']] = owner
                state['emitted_as'] = owner
        owners = {s['uuid']: self._owner(s) for s in self._sources.values() if s['uuid']}
        owners.update({u: 'gpt:job:' + j for u, j in self._session_job.items()})
        bindings = bind(getattr(self, '_live', [dict(pid=int(pid), cwd=cwd, files=set(), sid=None) for pid, cwd in processes.items()]), {
            key: dict(cwd=s['cwd'], path=key, sid=s['uuid'], mtime=s['mtime'])
            for key, s in self._sources.items()})
        linked = {}
        for key, state in self._sources.items():
            process = bindings.get(key)
            alive = bool(process) or (_alive(state['pid']) if state['pid'] else False)
            job = self._session_job.get(state['uuid'])
            if job is not None:
                if job in self._jobs and (state['uuid'] == self._jobs[job]['current'] or job not in linked):
                    linked[job] = (key, state, alive)
                continue  # the job row and its rollouts are one worker
            state_name, reason, needs, action = self._rollout_state(state, now, alive)
            quiet = now - state['mtime']
            if state_name == 'finished' and quiet >= 1800 and not alive:
                continue
            if quiet >= 1800 and not alive:
                continue
            thread = self._threads.get(state['uuid']) or {}
            parent_uuid = self._edges.get(state['uuid'])
            parent = owners.get(parent_uuid)
            aid = 'gpt:' + key
            if parent:
                result['relationships'].append(dict(id=f'spawn:{parent}>{aid}', kind='spawn',
                                                    source=parent, target=aid, t=state['born'] or state['mtime']))
            started = state['turn_t'] or state['started'] or state['born'] or state['mtime']
            result['agents'].append(self._agent(
                aid, 'GPT · ' + os.path.basename(state['cwd']), parent, state, now, state['mtime'],
                task=state.get('task') or thread.get('display'),
                pid=process['pid'] if process else state['pid'], alive=alive, provider=state['provider'], cwd=state['cwd'] or thread.get('cwd'),
                branch=thread.get('git_branch'), action=action, task_started=started,
                task_clock='task' if state['turn_t'] or state['started'] else 'session',
                last_evidence=state['last'] or state['mtime'], transcript_mtime=state['mtime'],
                ended_at=state['ended'] if state_name == 'finished' else None, state=state_name,
                state_reason=reason, needs_you=needs, model=state.get('model'), tokens=state.get('tokens'),
                tokens_since=state.get('born')))
        for name, job in self._jobs.items():
            if job['meta'] is None:
                continue
            key, state, alive = linked.get(name, (None, {}, False))
            receipt = job.get('receipt')
            shown = True
            ended = None
            if receipt:
                failed = receipt['level'] == 'fail'
                cancelled = receipt['outcome'] == 'Cancelled'
                state_name = 'failed' if failed else 'cancelled' if cancelled else 'finished'
                reason = action = receipt['outcome']
                needs = failed or receipt.get('needs_you', False)
                ended = receipt['t']
                shown = now - receipt['t'] < 1800
            elif job['lost_t'] is not None:
                state_name, reason, needs = 'lost', 'process gone', False
                action = (state.get('action') if state else None) or 'Stopped responding'
                shown = now - job['lost_t'] < 600
            elif state:
                state_name, reason, needs, action = self._rollout_state(state, now, True)
                if state_name in ('finished', 'ready'):  # the verdict, not the turn, settles the job
                    state_name, reason, action = 'working', 'running checks', 'Running acceptance checks'
                elif state_name == 'quiet':
                    state_name = 'working'
            else:
                state_name, reason, needs, action = 'working', 'starting', False, 'Starting Codex'
            if not shown:
                continue
            last = (state.get('last') if state else None) or job['started']
            result['agents'].append(self._agent(
                'gpt:job:' + name, 'CODER · ' + os.path.basename(job['repo']), None,
                dict(started=job['started'], last=last, target=state.get('target') if state else None,
                     last_tool=state.get('last_tool') if state else None), now, job['started'],
                task=job['title'], cwd=job['repo'], branch=None, action=action,
                task_started=job['started'], task_clock='task',
                last_evidence=max(last, ended or 0), ended_at=ended, state=state_name,
                pid=bindings[key]['pid'] if key in bindings else job.get('pid'),
                alive=not receipt and job['lost_t'] is None, provider=state.get('provider') or 'openai',
                state_reason=reason, needs_you=needs, job=name, model=state.get('model') if state else None,
                tokens=state.get('tokens') if state else None, tokens_since=state.get('born') if state else None))
            agent = result['agents'][-1]
            agent['elapsed_s'] = max(0, (ended or now) - job['started'])
