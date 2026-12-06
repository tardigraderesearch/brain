"""Read-only, incremental Claude Code activity collector (standard library only).

Each tool call is counted once (by id) and paired with its tool_result
(is_error). Titles come from display metadata only: custom-title records,
subagent meta.json / Agent descriptions, the first prompt line,
Bash descriptions and TaskCreate subjects. Only the bounded first prompt line is exposed; bodies stay local.
"""
from .processes import inventory, bind, placeholders, hermes_gateway_pids
from .tail import Tail, WINDOW
import glob
import json
import math
import os
from pathlib import Path
import re
import time
from datetime import datetime

from collectors.shell import _shell
from collectors.words import claude_action, clip, short_title

FILE_TOOLS = ('Read', 'Glob', 'Grep', 'LS', 'Edit', 'Write', 'MultiEdit', 'NotebookEdit')
# Tools that finish in well under a second unless a permission prompt is open.
FAST_TOOLS = ('Read', 'Glob', 'Grep', 'LS', 'Edit', 'Write', 'MultiEdit', 'NotebookEdit', 'WebFetch')


def _stamp(value):
    try:
        t = float(value) if isinstance(value, (int, float)) else datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None
    return t if math.isfinite(t) else None


class Collector:
    family = 'claude'
    color = '#FF8A00'

    def __init__(self, home=None):
        self.home = Path(home) if home is not None else Path.home()
        self.proc = Path('/proc')
        self._tails = {}
        self._agents = {}
        self._sources = []
        self._discovered = float('-inf')
        self._cutoff = None
        self._seen = {}      # tool_use id -> t   (dedupe repeated blocks)
        self._calls = {}     # open tool_use id -> (agent id, t, name, action)
        self._spawns = {}    # Agent/Task tool_use id -> (parent agent id, description, t)

    def _processes(self):
        if not self.proc.is_dir():
            raise FileNotFoundError(self.proc)
        gateways = hermes_gateway_pids(self.proc, self.home)
        all_live = inventory('claude', self.proc)
        self._hermes_sids = {p['sid'] for p in all_live if p['sid'] and gateways.intersection(p['ancestors'])}
        self._live = [p for p in all_live if not gateways.intersection(p['ancestors'])]
        return [(p['cwd'], p['sid'], p['telegram']) for p in self._live]

    def _discover(self, now):
        root = self.home / '.claude/projects'
        paths = set()
        for pattern in ('*/*.jsonl', '*/subagents/*.jsonl', '*/*/subagents/**/*.jsonl'):
            paths.update(glob.iglob(str(root / pattern), recursive=True))
        sources = []
        live = getattr(self, '_live', [])
        remaining = {re.sub(r'[^a-zA-Z0-9-]', '-', p['cwd']): sum(q['cwd'] == p['cwd'] for q in live) for p in live}
        explicit = {p['sid'] for p in live if p['sid']}
        opened = {f for p in live for f in p['files']}
        hermes_sids = getattr(self, '_hermes_sids', ())
        ordered = []
        for name in paths:
            path = Path(name)
            if path.name == 'journal.jsonl':
                continue
            try:
                ordered.append((path.stat().st_mtime, path))
            except OSError:
                pass
        mtime_by_path = {path: mtime for mtime, path in ordered}
        for mtime, path in sorted(ordered, key=lambda item: (item[0], str(item[1])), reverse=True):
            try:
                parts = path.relative_to(root).parts
                parent = parts[1] if 'subagents' in parts and parts.index('subagents') >= 2 else None
                if path.stem in hermes_sids or (parent and parent in hermes_sids):
                    continue
                candidate = not parent and remaining.get(parts[0], 0) > 0
                if candidate:
                    remaining[parts[0]] -= 1
                if now - mtime >= 1800 and not candidate and path.stem not in explicit and str(path) not in opened:
                    continue
                sources.append((path, parts[0], parent))
            except (OSError, ValueError):
                continue
        seen_paths = {s[0] for s in sources}
        for path, project, parent in list(sources):
            if not parent or parent in hermes_sids:
                continue
            parent_path = root / project / f'{parent}.jsonl'
            if parent_path in seen_paths:
                continue
            try:
                if parent_path not in mtime_by_path:
                    mtime_by_path[parent_path] = parent_path.stat().st_mtime
                seen_paths.add(parent_path)
                sources.append((parent_path, project, None))
            except OSError:
                continue
        self._sources = sorted(sources, key=lambda s: (s[2] is not None, -mtime_by_path.get(s[0], 0), str(s[0])))
        active = {path for path, _, _ in self._sources}
        self._tails = {path: tail for path, tail in self._tails.items() if path in active}
        self._discovered = now

    def _agent(self, sid, project, cwd='', parent=None):
        aid = 'claude:' + sid
        a = self._agents.get(aid)
        if a is None:
            a = self._agents[aid] = dict(
                id=aid, project=project, cwd=cwd, parent=parent, intervals=[], last=0,
                target=None, last_tool=None, first=None, prompt_t=None, task=None, task_rank=0,
                branch=None, action=None, action_t=0, ended_t=None, asks=set(),
                error=None, error_t=0, model=None, usage_id=None, usage_last=None,
                tokens_done={}, tokens_since=None)
        if cwd:
            a['cwd'] = cwd
        if parent:
            a['parent'] = parent
        return a

    @staticmethod
    def _title(a, text, rank):
        if text and rank >= a['task_rank']:
            a['task'], a['task_rank'] = text, rank

    @staticmethod
    def _activity(a, t):
        intervals = sorted(a['intervals'] + [(t, t)])
        merged = []
        for start, end in intervals:
            if merged and start - merged[-1][1] <= 1800:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        a['intervals'] = merged[-64:]
        a['last'] = max(a['last'], t)

    def _path(self, value, cwd=''):
        if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
            return None
        if value.startswith('~/'):
            value = str(self.home / value[2:])
        if not os.path.isabs(value):
            if not cwd:
                return None
            value = os.path.join(cwd, value)
        return os.path.normpath(value)

    def _bash(self, command, cwd=''):
        try:
            return _shell(command, cwd, self.home)
        except ValueError:
            return []

    def _tools(self, name, args, cwd):
        if name == 'Bash':
            return self._bash(args.get('command'), cwd)
        if name not in FILE_TOOLS:
            return []
        write = name in ('Edit', 'Write', 'MultiEdit', 'NotebookEdit')
        value = args.get('file_path') or args.get('path') or args.get('notebook_path')
        if not value and name == 'Glob':
            pattern = args.get('pattern', '')
            if isinstance(pattern, str):
                prefix = re.split(r'[*?\[]', pattern, maxsplit=1)[0]
                value = prefix if prefix.endswith('/') else os.path.dirname(prefix)
        if not value and name in ('Glob', 'Grep', 'LS'):
            value = cwd
        path = self._path(value, cwd)
        return [('write' if write else 'read', path)] if path else []

    def _subagent_meta(self, a, path):
        if a.get('meta_read'):
            return
        a['meta_read'] = True
        try:
            meta = json.loads(path.with_name(path.stem + '.meta.json').read_text()[:65536])
            self._title(a, short_title(meta.get('description')), 2)
            a['kind'] = clip(meta.get('agentType'), 30)
        except (OSError, ValueError, AttributeError):
            pass

    def _line(self, d, path, project, parent_sid, now, processes, events, results):
        if not isinstance(d, dict):
            return
        kind = d.get('type')
        if kind == 'custom-title' and isinstance(d.get('sessionId'), str) and not parent_sid:
            self._title(self._agent(d['sessionId'], project), clip(d.get('customTitle'), 72), 3)
            return
        if kind == 'progress' and isinstance(d.get('data'), dict) and d['data'].get('type') == 'agent_progress':
            msg_wrapper = d['data'].get('message')
            child_id = d['data'].get('agentId')
            outer_sid = d.get('sessionId') or parent_sid or path.stem
            if isinstance(child_id, str) and isinstance(msg_wrapper, dict) and isinstance(outer_sid, str):
                inner_msg = msg_wrapper.get('message')
                synth = {
                    'timestamp': msg_wrapper.get('timestamp') or d.get('timestamp'),
                    'cwd': msg_wrapper.get('cwd') or d.get('cwd'),
                    'sessionId': outer_sid,
                    'parentSessionId': outer_sid,
                    'agentId': child_id,
                    'isSidechain': True,
                    'type': msg_wrapper.get('type') or (inner_msg.get('role') if isinstance(inner_msg, dict) else None),
                    'message': inner_msg,
                }
                self._line(synth, path, project, outer_sid, now, processes, events, results)
            return
        t = _stamp(d.get('timestamp'))
        if t is None or t > now + 60:
            return
        sid = d.get('sessionId') or parent_sid or path.stem
        if not isinstance(sid, str):
            return
        cwd = d.get('cwd', '')
        if not isinstance(cwd, str):
            cwd = ''
        matches = [p for p in processes if p[1] == sid or re.sub(r'[^a-zA-Z0-9-]', '-', p[0]) == project]
        if matches:
            cwd = next((p[0] for p in matches if p[1] == sid), matches[0][0])
        parent = None
        in_subagents = 'subagents' in path.parts
        if parent_sid or in_subagents or d.get('isSidechain') is True:
            parent_sid = parent_sid or d.get('parentSessionId') or sid
            parent = self._agent(parent_sid, project, cwd)['id']
            child = d.get('agentId') or (path.stem.removeprefix('agent-') if in_subagents else 'sidechain')
            if not isinstance(child, str):
                return
            sid = parent_sid + ':agent:' + child
        a = self._agent(sid, project, cwd, parent)
        if not parent or in_subagents or not a.get('path'):
            a['path'] = str(path)
        if in_subagents:
            self._subagent_meta(a, path)
        if not cwd:
            if parent and parent in self._agents:
                cwd = self._agents[parent]['cwd']
            if not cwd:
                cwd = a['cwd']
            if cwd and not a['cwd']:
                a['cwd'] = cwd
        if a['first'] is None or t < a['first']:
            a['first'] = t
        branch = d.get('gitBranch')
        if isinstance(branch, str) and branch and branch != 'HEAD':
            a['branch'] = branch[:60]
        message = d.get('message', {})
        role = message.get('role', kind) if isinstance(message, dict) else None
        if role not in ('assistant', 'user'):
            return
        content = message.get('content', [])
        if role == 'user':
            blocks = content if isinstance(content, list) else []
            if isinstance(content, str) or (blocks and not any(
                    isinstance(b, dict) and b.get('type') == 'tool_result' for b in blocks)):
                text = content if isinstance(content, str) else next(
                    (b.get('text') for b in blocks if isinstance(b, dict) and b.get('type') == 'text'), '')
                # A real prompt (not tool output, injected metadata or tags).
                if not d.get('isMeta') and isinstance(text, str) and not text.lstrip().startswith('<'):
                    a['prompt_t'] = max(a['prompt_t'] or t, t)
                    a['ended_t'] = None
                    if not a['task']:
                        self._title(a, short_title(text), 1)
        self._activity(a, t)
        if role == 'assistant' and isinstance(message.get('model'), str):
            a['model'] = message['model'][:48]
        if t < self._cutoff:
            return
        if role == 'assistant':
            self._usage(a, message, d, t)
        if not isinstance(content, list):
            return
        if role == 'user':
            spawned = d.get('toolUseResult')
            for b in content:
                if not isinstance(b, dict) or b.get('type') != 'tool_result':
                    continue
                call = b.get('tool_use_id')
                if not isinstance(call, str):
                    continue
                ok = b.get('is_error') is not True
                opened = self._calls.pop(call, None)
                a['asks'].discard(call)
                owner = self._agents.get(opened[0]) if opened else None
                if owner is not None:
                    owner['asks'].discard(call)
                    if not ok:
                        owner['error'], owner['error_t'] = clip('Failed: ' + (opened[3] or opened[2]), 70), t
                    elif owner['error_t'] <= opened[1]:
                        owner['error'] = None
                results.append(dict(agent_id=opened[0] if opened else a['id'], call=call, ok=ok, t=t))
                spawn = self._spawns.pop(call, None)
                if spawn and isinstance(spawned, dict) and isinstance(spawned.get('agentId'), str):
                    # The real child transcript identity, not the tool call id.
                    parent_id, description, _ = spawn
                    child = self._agent(parent_id[7:] + ':agent:' + spawned['agentId'], project, cwd, parent_id)
                    self._title(child, short_title(description), 2)
            return
        stop = message.get('stop_reason')
        if stop == 'end_turn':
            a['ended_t'] = t
            # A finished turn has no calls still running.
            for call in [k for k, v in self._calls.items() if v[0] == a['id']]:
                del self._calls[call]
            a['asks'].clear()
        for b in content:
            if not isinstance(b, dict) or b.get('type') != 'tool_use':
                continue
            name, args, call = b.get('name'), b.get('input', {}), b.get('id')
            if not isinstance(name, str) or not isinstance(args, dict):
                continue
            if isinstance(call, str):
                if call in self._seen:
                    continue
                self._seen[call] = t
            a['ended_t'] = None
            action = claude_action(name, args)
            if t >= a['action_t']:
                a['last_tool'], a['action'], a['action_t'] = name, action, t
                a['command'] = clip('Bash ' + str(args.get('command', '')), 160) if name == 'Bash' else clip(name + ' ' + str(args.get('file_path') or args.get('path') or args.get('pattern') or action or ''), 160)
            if isinstance(call, str):
                self._calls[call] = (a['id'], t, name, action)
            if name in ('Task', 'Agent') and isinstance(call, str):
                self._spawns[call] = (a['id'], args.get('description'), t)
            if name == 'AskUserQuestion' and isinstance(call, str):
                a['asks'].add(call)
            direct = name in ('Edit', 'Write', 'MultiEdit', 'NotebookEdit')
            for n, (op, target) in enumerate(self._tools(name, args, cwd) or [('tool', cwd or None)]):
                event = dict(t=t, agent_id=a['id'], op=op, path=target,
                             activity_only=op not in ('read', 'write'),
                             evidence='attempt' if direct else 'inferred')
                event['id'] = f"{a['id']}:{call if isinstance(call, str) else t}:{n}"
                if isinstance(call, str):
                    event['call'] = call
                events.append(event)
                if t >= a['last']:
                    a['target'] = target

    @staticmethod
    def _usage(a, message, d, t):
        """Token counts from message.usage; one message spans several lines, count it once."""
        model = message.get('model')
        if isinstance(model, str) and model and not model.startswith('<'):
            a['model'] = model[:48]
        usage = message.get('usage')
        if not isinstance(usage, dict):
            return
        mid = message.get('id') or d.get('requestId') or t
        if mid != a['usage_id']:
            for k, v in (a['usage_last'] or {}).items():
                a['tokens_done'][k] = a['tokens_done'].get(k, 0) + v
            a['usage_id'] = mid
        def n(key):
            v = usage.get(key)
            return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 else 0
        a['usage_last'] = {'in': n('input_tokens'), 'out': n('output_tokens'),
                           'cache_read': n('cache_read_input_tokens'), 'cache_write': n('cache_creation_input_tokens')}
        if a['tokens_since'] is None:
            a['tokens_since'] = t

    @staticmethod
    def _tokens(a):
        if a['usage_last'] is None:
            return None
        total = dict(a['tokens_done'])
        for k, v in a['usage_last'].items():
            total[k] = total.get(k, 0) + v
        return total

    def _state(self, a, now, alive):
        """(state, reason, needs_you, current action)."""
        opened = [c for c in self._calls.values() if c[0] == a['id']]
        newest = max(opened, key=lambda c: c[1]) if opened else None
        if a['asks']:
            return 'waiting', 'asked you a question', True, 'Asking you a question'
        if newest and newest[2] in FAST_TOOLS and now - newest[1] > 30:
            # Silence is not an approval request: say so, never pin it.
            return 'working', f'no update for {int((now - newest[1]) // 60)}m', False, newest[3]
        if newest:
            return 'working', None, False, newest[3]
        if a['ended_t'] is not None and a['ended_t'] >= a['action_t']:
            if a['parent']:
                return 'finished', 'reported back', False, 'Finished'
            if not alive:
                return 'finished', 'session closed', False, 'Session closed'
            return 'ready', 'turn ended', False, 'Waiting for you'
        if not alive and now - a['last'] > 120:
            return 'lost', 'process gone', False, a['action']
        if a['error'] and now - a['error_t'] < 600:
            return 'working', 'last command failed', False, a['error']
        return 'working', None, False, a['action']

    def _prune(self, now):
        for table in (self._seen,):
            for key in [k for k, t in table.items() if now - t > 10800]:
                del table[key]
        for table in (self._calls, self._spawns):
            for key in [k for k, v in table.items() if now - v[1 if table is self._calls else 2] > 3600]:
                del table[key]

    def _root_id(self, aid):
        seen = set()
        cur = aid
        while cur and cur not in seen:
            seen.add(cur)
            agent = self._agents.get(cur)
            if not agent or not agent['parent']:
                return cur
            cur = agent['parent']
        return aid

    def poll(self, now):
        result = dict(agents=[], events=[], errors=[], results=[])
        try:
            first = self._cutoff is None
            self._cutoff = now - 7200
            processes = self._processes()
            if now - self._discovered >= 2:
                self._discover(now)
                self._prune(now)
            deadline = float('inf') if first else time.monotonic() + .20
            # Rotate the start so a busy early transcript cannot starve later ones.
            sources = self._sources
            shift = 0
            if sources and not first:
                shift = getattr(self, '_rotation', 0) % len(sources)
                sources = sources[shift:] + sources[:shift]
            mtimes = {}
            processed = 0
            for path, project, parent in sources:
                if time.monotonic() >= deadline:
                    break
                processed += 1
                try:
                    stat = path.stat()
                    mtimes[str(path)] = stat.st_mtime
                    tail = self._tails.setdefault(path, Tail())
                    if not tail.identity and stat.st_size > WINDOW:
                        with path.open('rb') as stream:
                            head = stream.read(65536)
                        for raw in head.splitlines()[:-1]:
                            try:
                                d = json.loads(raw)
                                if isinstance(d, dict) and d.get('type') in ('user', 'custom-title'):
                                    self._line(d, path, project, parent, now, processes, [], [])
                            except (ValueError, TypeError, KeyError):
                                continue
                    for raw in tail.lines(path):
                        if raw is None:
                            result['errors'].append(dict(collector=self.family, error='OversizedRecord'))
                            continue
                        try:
                            self._line(json.loads(raw), path, project, parent, now, processes,
                                       result['events'], result['results'])
                        except (ValueError, TypeError, KeyError, OverflowError):
                            continue
                except OSError:
                    continue
            if sources and not first:
                self._rotation = (shift + processed) % len(sources)
            for a in self._agents.values():
                a['_mtime'] = mtimes.get(a.get('path'), a.get('_mtime', a['last']))
            for a in list(self._agents.values()):
                if not a['parent'] or not a['intervals']:
                    continue
                latest = a['intervals'][-1][1]
                seen = {a['id']}
                cur_id = a['parent']
                while cur_id and cur_id not in seen:
                    seen.add(cur_id)
                    p = self._agents.get(cur_id)
                    if p is None:
                        break
                    if not p['intervals']:
                        self._activity(p, latest)
                        if p['first'] is None:
                            p['first'] = a['first'] if a['first'] is not None else latest
                        p['_mtime'] = max(p.get('_mtime', 0), a.get('_mtime', latest))
                    cur_id = p['parent']
            eff_mtimes = {aid: a['_mtime'] for aid, a in self._agents.items() if not a['parent']}
            for aid, a in self._agents.items():
                if a['parent']:
                    root_id = self._root_id(aid)
                    if root_id in eff_mtimes:
                        eff_mtimes[root_id] = max(eff_mtimes[root_id], a['_mtime'])
            bindings = bind(getattr(self, '_live', []), {
                aid: dict(cwd=a['cwd'], path=a.get('path'), sid=aid[7:],
                          mtime=eff_mtimes.get(aid, a['_mtime']))
                for aid, a in self._agents.items() if not a['parent']})
            for a in self._agents.values():
                root_id = self._root_id(a['id'])
                process = bindings.get(a['id']) or bindings.get(root_id)
                matches = [(process['cwd'], process['sid'], process['telegram'])] if process else []
                if not a['intervals']:
                    continue
                alive = bool(matches)
                state, reason, needs, action = self._state(a, now, alive)
                quiet = now - a['_mtime']
                # Completed and disconnected sessions remain for thirty minutes.
                if a['parent']:
                    if state == 'finished' and quiet >= 1800:
                        continue
                    if not alive and state != 'finished' and quiet > 300:
                        if quiet >= 1800:
                            continue
                        state, reason = 'lost', 'no update'
                elif not matches and quiet > 120:
                    if quiet >= 1800:
                        continue
                    if state not in ('finished', 'quiet'):   # a clean close is not lost contact
                        state, reason = 'lost', 'process gone'
                cwd = matches[0][0] if matches else a['cwd']
                label = 'CLAUDE · ' + (os.path.basename(cwd.rstrip('/')) or a['project'])
                if any(p[2] for p in matches):
                    label += ' (telegram)'
                start, end = a['intervals'][-1]
                task_started = a['first'] if a['parent'] else (a['prompt_t'] or start)
                if a['parent'] and task_started is not None and task_started < self._cutoff:
                    task_started = start
                stop = end if state in ('finished', 'lost') or now - end > 1800 else now
                elapsed = max(0, min(stop - task_started, 7 * 86400))
                result['agents'].append(dict(
                    id=a['id'], family=self.family, pid=process['pid'] if process else None, alive=alive, provider='anthropic', color=self.color, label=label, parent=a['parent'],
                    status='working' if state == 'working' and quiet < 90 else 'idle',
                    started=task_started, elapsed_s=elapsed, target=a['target'], last_tool=a['last_tool'],
                    task=a['task'], cwd=cwd or None, branch=a['branch'], action=action, command=a.get('command'),
                    session_started=a['first'], task_started=task_started, last_evidence=a['last'], transcript_mtime=now - quiet, state=state,
                    ended_at=a['ended_t'],
                    state_reason=reason, needs_you=needs, model=a['model'], tokens=self._tokens(a),
                    tokens_since=a['tokens_since']))
            placeholders(getattr(self, '_live', []), result['agents'], 'claude', now)
            result['events'].sort(key=lambda e: e['t'])
        except Exception as exc:
            # Exception messages can contain transcript text; expose only the type.
            result['errors'].append(dict(collector=self.family, error=type(exc).__name__))
        return result
