#!/usr/bin/env python3
"""Agent Atlas: loopback-only, read-only agent observability."""
from __future__ import annotations
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import signal
import sqlite3
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from brain_config import HOME, PROJECTS, WORKTREES, enabled
SENSITIVE = re.compile(r'key|token|secret|password', re.I)

def sanitize(text):
    text = str(text)
    # Environment assignments and named credentials, including quoted values.
    text = re.sub(r'\b[A-Z_][A-Z0-9_]*=(?:"[^"\n]*"|\'[^\'\n]*\'|[^\s]+)', '[env redacted]', text)
    text = re.sub(r'(?i)([\w.-]*(?:key|token|secret|password)[\w.-]*["\']?\s*(?:=|:|\s)\s*)(?:"[^"\n]*"|\'[^\'\n]*\'|[^\s,;}]+)', r'\1[redacted]', text)
    text = re.sub(r'(?i)\bBearer\s+\S+', 'Bearer [redacted]', text)
    text = re.sub(r'\b(?:sk-[\w-]+|gh[pousr]_[\w]+|github_pat_[\w]+|\d{7,}:[A-Za-z0-9_-]{20,})\b', '[redacted]', text)
    text = re.sub(r'(https?://)[^/\s:@]+:[^/\s@]+@', r'\1[redacted]@', text)
    return text

def safe_args(args):
    result, skip = [], False
    for arg in args:
        if skip:
            skip = False
            continue
        if SENSITIVE.search(arg):
            result.append('[credential redacted]')
            skip = '=' not in arg
        elif re.match(r'^\w+=', arg):
            result.append('[env redacted]')
        else:
            result.append(sanitize(arg))
    return ' '.join(result)[:600]

def clean(value):
    if isinstance(value, dict):
        return {sanitize(k): '[redacted]' if SENSITIVE.search(str(k)) else clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return sanitize(value) if isinstance(value, str) else value

def parse_subagent_line(line):
    match = re.search(r'([●✓○])\s*Agent\(([^:()]+):\s*(.*?)\)\s+(.+?)\s*·\s*(\S+)\s*$', line)
    if not match:
        return None
    marker, role, label, activity, elapsed = match.groups()
    lane_match = re.search(r'\s+\(([^()]*)\)$', label)
    lane = lane_match[1] if lane_match else None
    if lane_match:
        label = label[:lane_match.start()]
    status = 'stopped' if marker == '✓' or re.search(r'done|complete|stopped', activity, re.I) else 'idle' if marker == '○' or re.search(r'idle|wait', activity, re.I) else 'active'
    return dict(role=role.strip(), label=label.strip(), lane=lane, status=status, activity=activity.strip(), elapsed=elapsed)

def parse_subagents(text) -> list[dict]:
    return [sub for line in text.splitlines() if (sub := parse_subagent_line(line))]

def parse_agy_footer(text):
    matches = re.findall(r'([^·\n]+)·\s*([^·\n]+)·\s*([^·\n]+)·\s*(\d+) subagents?(?:\(s\))?', text)
    if not matches:
        return {}
    mode, model, effort, count = matches[-1]
    # Footer keyboard hints are separated from the mode by multiple spaces.
    mode = re.split(r'\s{2,}', mode.strip())[-1]
    return dict(mode=mode, model=model.strip(), effort=effort.strip(), subagent_count=int(count))

def parse_plan_line(line):
    match = re.match(r'^\s*(?:⎿\s*)?([✓●○])\s+(.+?)\s*$', line)
    if not match or re.search(r'Agent\([^:]+:', line):
        return None
    return dict(text=match[2], status={'✓': 'done', '●': 'active', '○': 'pending'}[match[1]])

def parse_agy_plan(text):
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if re.search(r'\d+/\d+ steps', line) or '⎿' in line and parse_plan_line(line)]
    if not starts:
        return []
    steps = []
    for line in lines[starts[-1]:]:
        step = parse_plan_line(line)
        if step:
            steps.append(step)
        elif steps:
            break
    return steps

def agy_detail(text):
    """Last indented prose paragraph before the current step list/tool output."""
    paragraphs, current = [], []
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if re.search(r'\d+/\d+ steps', line)]
    if not starts:
        starts = [i for i, line in enumerate(lines) if '⎿' in line and parse_plan_line(line)]
    for line in lines[:starts[-1] if starts else len(lines)]:
        prose = line.startswith('  ') and line.strip() and not re.match(r'[●✓○▸⎿─>…]', line.strip()) and not parse_agy_footer(line)
        if prose:
            current.append(line.strip())
        elif current:
            paragraphs.append(' '.join(current))
            current = []
    if current:
        paragraphs.append(' '.join(current))
    return paragraphs[-1] if paragraphs else ''

def node(id, kind, label, status='idle', detail='', started=None, cwd='', **extra):
    return dict(id=str(id), kind=kind, label=label, status=status, detail=detail, started=started, cwd=cwd, extra=extra)

def edge(source, target, kind, **extra):
    return dict(source=source, target=target, kind=kind, **extra)

def run(args, timeout=2):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0')
    result = subprocess.run(args, capture_output=True, text=True, errors='replace', timeout=timeout, env=env)
    if result.returncode:
        raise RuntimeError(sanitize(result.stderr.strip()[:250] or f'{args[0]} exited {result.returncode}'))
    return result.stdout

def processes(graph):
    records = {}
    uptime = float(Path('/proc/uptime').read_text().split()[0])
    ticks = os.sysconf('SC_CLK_TCK')
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            args = [a.decode(errors='replace') for a in (path / 'cmdline').read_bytes().split(b'\0') if a]
            stat = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            records[int(path.name)] = (int(stat[1]), args, stat, path)
        except (OSError, ValueError, IndexError):
            continue
    graph['_parents'] = {pid: r[0] for pid, r in records.items()}
    for pid, (_, args, stat, path) in records.items():
        if not args:
            continue
        # Only executable/script slots count, never arbitrary prompt text.
        names = [Path(a).name.lower() for a in args[:3] if not a.startswith('-')]
        kind = next((kind for name, kind in [('claude','claude'), ('codex','codex'), ('agy','antigravity'), ('gemini','gemini'), ('unrealeditor','unreal'), ('build.sh','unreal'), ('unrealtraceserver','unreal')] if name in names or name + '.js' in names), None)
        if 'python' in names[0] and any('hermes' in a.lower() for a in args[:4]) and 'gateway' in args and 'run' in args:
            kind = 'hermes'
        if not kind:
            continue
        age = max(.01, uptime - int(stat[19]) / ticks)
        try:
            cwd = str((path / 'cwd').resolve(strict=True))
        except OSError:
            cwd = ''
        paths = [cwd]
        for i, arg in enumerate(args):
            if arg in ('--add-dir', '--cd', '-C') and i + 1 < len(args):
                paths.append(os.path.abspath(os.path.join(cwd, args[i+1])))
            elif arg.startswith(('--add-dir=', '--cd=')):
                paths.append(os.path.abspath(os.path.join(cwd, arg.split('=',1)[1])))
        for arg in args:
            value = arg.split('=', 1)[-1]
            if value.startswith(('/', './', '../', '~/')):
                paths.append(os.path.abspath(os.path.join(cwd, os.path.expanduser(value))))
            elif '/' in value and not any(c.isspace() for c in value) and Path(cwd, value).exists():
                paths.append(os.path.abspath(os.path.join(cwd, value)))
            elif arg.startswith('-C') and len(arg) > 2:
                paths.append(os.path.abspath(os.path.join(cwd, arg[2:])))
        cpu = round((int(stat[11]) + int(stat[12])) / ticks / age * 100, 2)
        graph['nodes'].append(node(f'pid:{pid}', kind, f'{kind} · {pid}', 'stopped' if stat[0] == 'Z' else 'active', safe_args(args), time.time()-age, cwd, pid=pid, ppid=records[pid][0], uptime=round(age), cpu_percent=cpu, cpu_basis='lifetime average', rss_bytes=int(stat[21])*os.sysconf('SC_PAGE_SIZE'), args=safe_args(args), paths=paths, telegram=('--channels' in args and 'plugin:telegram' in args) or '--channels=plugin:telegram' in args))
    agents = {n['extra']['pid']: n['id'] for n in graph['nodes'] if 'pid' in n['extra']}
    for pid, id in agents.items():
        parent, seen = records[pid][0], {pid}
        while parent in records and parent not in seen:
            if parent in agents:
                graph['edges'].append(edge(agents[parent], id, 'spawned'))
                break
            seen.add(parent)
            parent = records[parent][0]

def descendant(pid, ancestor, parents):
    seen = set()
    while pid and pid not in seen:
        if pid == ancestor:
            return True
        seen.add(pid)
        pid = parents.get(pid)
    return False

def tmux(graph):
    servers = tuple(s for s in os.environ.get('BRAIN_TMUX_SERVERS', 'default').split(',') if s)
    for server in servers:
        command = ['tmux'] + (['-L', server] if server != 'default' else [])
        try:
            panes = run(command + ['list-panes', '-a', '-F', '#{session_name}\t#{pane_id}\t#{pane_pid}'])
            for line in panes.splitlines():
                session, pane, pid = line.split('\t')
                output = run(command + ['capture-pane', '-p', '-t', pane, '-S', '-200'])
                recent = '\n'.join([s for s in output.splitlines() if s.strip()][-15:])
                matches = [n for n in graph['nodes'] if descendant(n['extra'].get('pid'), int(pid), graph.get('_parents', {}))]
                plan = [p for s in output.splitlines() if (p := parse_plan_line(s))]
                session_id = f'tmux:{server}:{session}:{pane}'
                graph['nodes'].append(node(session_id, 'tmux', f'{session} {pane}', 'active' if matches else 'idle', recent.splitlines()[-1] if recent else '', server=server, session=session, pane=pane, pane_pid=int(pid), agent_pids=[n['extra']['pid'] for n in matches], recent_output=recent, plan=plan))
                for agent in matches:
                    graph['edges'].append(edge(session_id, agent['id'], 'hosts'))
                    agent['extra'].setdefault('panes', []).append(dict(server=server, session=session, pane=pane, pane_pid=int(pid), recent_output=output if agent['kind']=='antigravity' else recent))
                    agent['extra']['plan'] = plan
                    if plan:
                        agent['detail'] = next((p['text'] for p in plan if p['status']=='active'), plan[-1]['text'])
                    if agent['kind'] == 'antigravity':
                        plan = parse_agy_plan(output)
                        agent['extra']['plan'] = plan
                        agent['extra'].update(parse_agy_footer(output))
                        agent['detail'] = agy_detail(output) or agent['detail']
                        for sub in parse_subagents(output):
                            if sub:
                                sid = f"sub:{agent['id']}:{sub['lane']}:{sub['label']}"
                                graph['nodes'].append(node(sid, 'subagent', sub['label'], sub['status'], sub['activity'], role=sub['role'], lane=sub['lane'], elapsed=sub['elapsed'], plan=plan, recent_output=recent))
                                graph['edges'].append(edge(agent['id'], sid, 'delegates'))
                graph.setdefault('_sessions', []).append(dict(server=server, session=session, pane=pane, agents=[n['id'] for n in matches]))
        except Exception as exc:
            graph['errors'].append(dict(collector=f'tmux:{server}', error=sanitize(str(exc))))

def discover_checkouts(root=None, extra=None):
    base = Path(root) if root is not None else PROJECTS
    candidates = []
    if root is None and WORKTREES and WORKTREES.is_dir():
        candidates.extend(WORKTREES.iterdir())
    if (base / 'worktrees').is_dir():
        candidates.extend((base / 'worktrees').iterdir())
    if base.is_dir():
        candidates.extend(base.iterdir())
    candidates.extend([base / 'review', base / 'main'])
    if extra is not None:
        candidates.append(Path(extra))
    expanded = []
    seen_candidates = set()
    for path in candidates:
        if path not in seen_candidates:
            seen_candidates.add(path)
            expanded.append(path)
    for path in list(expanded):
        if not path.is_dir():
            continue
        try:
            lines = run(['git', '-C', str(path), 'worktree', 'list', '--porcelain']).splitlines()
            expanded.extend(Path(line[9:]) for line in lines if line.startswith('worktree '))
        except RuntimeError:
            pass
    paths = set()
    for path in expanded:
        if not path.is_dir():
            continue
        try:
            # Reject ordinary directories nested inside a parent work tree.
            top = Path(run(['git', '-C', str(path), 'rev-parse', '--show-toplevel']).strip()).resolve()
            if top == path.resolve():
                paths.add(str(top))
        except RuntimeError:
            continue
    return sorted(paths)

def checkouts(graph):
    for path in discover_checkouts():
        try:
            branch = run(['git','-C',path,'symbolic-ref','--short','-q','HEAD']).strip()
        except Exception:
            branch = '(detached)'
        try:
            try:
                head = run(['git','-C',path,'log','-1','--format=%h %s (%ar)']).strip()
                committed = int(run(['git','-C',path,'log','-1','--format=%ct']).strip())
            except RuntimeError:
                head, committed = '(no commits)', 0
            index = Path(run(['git','-C',path,'rev-parse','--git-path','index']).strip())
            if not index.is_absolute():
                index = Path(path) / index
            changed = max(committed, index.stat().st_mtime if index.exists() else 0)
            for name in run(['git','-C',path,'ls-files','-z','--','Source/']).split('\0'):
                if name:
                    try:
                        changed = max(changed, (Path(path)/name).stat().st_mtime)
                    except FileNotFoundError:
                        pass
            dirty = len(run(['git','-C',path,'status','--porcelain','--untracked-files=normal']).splitlines())
            graph['nodes'].append(node('checkout:'+path, 'checkout', Path(path).name, 'active' if time.time()-changed < 900 else 'idle', detail=head, cwd=path, branch=branch, head=head, dirty_files=dirty))
        except Exception as exc:
            graph['errors'].append(dict(collector='git:'+path, error=sanitize(str(exc))))

def coder_jobs(graph):
    root = HOME / '.hermes/state/coder-jobs'
    if not root.is_dir():
        return
    for job in sorted(root.iterdir()):
        if not job.is_dir():
            continue
        try:
            if not (job/'status').exists() or (job/'status').read_text().strip() != 'running':
                continue
            meta = json.loads((job/'meta.json').read_text())
            with (job/'task.txt').open() as task:
                detail = task.readline(2000).strip()
            repo = meta.get('repo', '')
            jid = 'coder-job:' + job.name
            graph['nodes'].append(node(jid, 'coder-job', job.name, 'active', detail, cwd=repo, repo=repo))
            for parent in [n for n in graph['nodes'] if n['kind']=='hermes']:
                graph['edges'].append(edge(parent['id'], jid, 'delegates'))
        except (OSError, ValueError, TypeError) as exc:
            graph['errors'].append(dict(collector='coder-job:'+job.name, error=sanitize(str(exc))))

def database(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=.5)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    deadline = time.monotonic()+2
    db.set_progress_handler(lambda: int(time.monotonic()>deadline), 1000)
    return db

def tables(db):
    return [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]

def quote(name):
    return '"'+name.replace('"','""')+'"'

def kanban(graph):
    path = HOME/'.hermes/kanban.db'
    if not path.exists():
        return
    with closing(database(path)) as db:
        table = next((t for t in tables(db) if t.lower() in ('tasks','task','cards')), None)
        if not table:
            raise ValueError('No recognized task table')
        for index, row in enumerate(db.execute('SELECT * FROM '+quote(table)+' LIMIT 1000')):
            r = dict(row)
            status = str(r.get('status', r.get('state','unknown')))
            if r.get('archived') or r.get('is_archived') or r.get('archived_at') or status.lower()=='archived':
                continue
            title = str(r.get('title',r.get('name','Untitled task')))
            graph['nodes'].append(node('task:'+str(r.get('id',index)), 'task', title, 'active' if status.lower() in ('doing','in_progress','in progress','active') else 'stopped' if status.lower() in ('done','completed') else 'idle', status, assignee=r.get('assignee', r.get('assigned_to')), task_status=status))

def hermes_log(graph):
    path = HOME/'.hermes/logs/agent.log'
    if not path.exists():
        return
    with path.open('rb') as handle:
        handle.seek(max(0,path.stat().st_size-65536))
        lines = handle.read(65536).decode(errors='replace').splitlines()
    turns = [s[:600] for s in lines if re.search(r'session|conversation|platform|model|user.*message',s,re.I)][-15:]
    for n in graph['nodes']:
        if n['kind']=='hermes':
            n['extra']['recent_activity'] = turns
            activity = {}
            for line in turns:
                for field, pattern in {
                    'session': r'session(?:_id)?[\s=:]+([\w.-]+)',
                    'model': r'model[\s=:]+([\w./:-]+)',
                    'platform': r'platform[\s=:]+([\w.-]+)',
                    'message_preview': r'(?:message|msg|preview)[\s=:]+(.+)',
                }.items():
                    match = re.search(pattern, line, re.I)
                    if match:
                        activity[field] = match[1][:240]
            n['extra']['last_conversation'] = activity
            if turns:
                n['detail'] = turns[-1][:180]

def timestamp(value):
    try:
        number = float(value)
        while number > 1e11:
            number /= 1000
        return number
    except (ValueError, TypeError):
        from datetime import datetime
        try:
            return datetime.fromisoformat(str(value).replace('Z','+00:00')).timestamp()
        except ValueError:
            return 0

def codex_threads(graph):
    path = HOME/'.codex/logs_2.sqlite'
    if not path.exists():
        return
    with closing(database(path)) as db:
        found = False
        for table in tables(db):
            cols = [r[1] for r in db.execute('PRAGMA table_info('+quote(table)+')')]
            tid = next((c for c in ('thread_id','thread_uuid') if c in cols), None)
            ts = next((c for c in ('ts','timestamp','created_at','updated_at','time') if c in cols), None)
            if not tid or not ts:
                continue
            found = True
            cwd = ', MAX(cwd) AS cwd' if 'cwd' in cols else ''
            query = f'SELECT {quote(tid)} AS thread, MAX({quote(ts)}) AS activity{cwd} FROM {quote(table)} WHERE {quote(tid)} IS NOT NULL GROUP BY {quote(tid)} ORDER BY activity DESC LIMIT 30'
            for row in db.execute(query):
                active = timestamp(row['activity'])
                graph['nodes'].append(node('thread:'+str(row['thread']), 'codex-thread', str(row['thread'])[:16], 'active' if time.time()-active<600 else 'idle', 'Recent Codex thread', cwd=row['cwd'] or '' if cwd else '', last_activity=active, thread_id=row['thread']))
        if not found:
            raise ValueError('No recognized thread/activity columns')

def relationships(graph):
    nodes = graph['nodes']
    graph['nodes'].append(node('human:user','human',os.environ.get('BRAIN_USER_LABEL', 'User'),'active'))
    for job in list(nodes):
        if job['kind']=='coder-job' and job['cwd'] and not any(n['cwd']==job['cwd'] and n['kind'] in ('checkout','repository') for n in nodes):
            nodes.append(node('repo:'+job['cwd'], 'repository', Path(job['cwd']).name, cwd=job['cwd'], detail='Coder job repository from meta.json'))
    agents = [n for n in nodes if n['kind'] in ('claude','codex','antigravity','gemini','hermes','unreal','subagent','coder-job','codex-thread')]
    for n in agents:
        if n['kind']=='hermes' or (n['kind']=='claude' and n['extra'].get('telegram')):
            graph['edges'].append(edge('human:user',n['id'],'talks_to', platform='Telegram'))
        for checkout in [c for c in nodes if c['kind'] in ('checkout','repository')]:
            paths = n['extra'].get('paths',[n['cwd']])
            inside = any(p and (p == checkout['cwd'] or p.startswith(checkout['cwd']+'/')) for p in paths)
            text = '\n'.join(p['recent_output'] for p in n['extra'].get('panes',[])) if n['kind']=='antigravity' else ''
            match = n['extra'].get('lane') == checkout['label'] or bool(re.search(r'(?<![\w-])'+re.escape(checkout['label'])+r'(?![\w-])',text))
            if inside or match:
                graph['edges'].append(edge(n['id'],checkout['id'],'works_in', evidence='path' if inside else 'lane/pane text'))
    for n in nodes:
        if n['kind']=='task' and n['extra'].get('assignee'):
            name = str(n['extra']['assignee']).lower()
            targets = [a for a in agents + [nodes[-1]] if name in (a['id'].lower(),a['label'].lower(),a['kind'].lower(),str(a['extra'].get('pid','')))]
            for a in targets:
                graph['edges'].append(edge(a['id'],n['id'],'assigned'))
        if n['kind']=='codex-thread':
            candidates = [a for a in agents if a['kind']=='codex']
            matches = [a for a in candidates if n['extra']['thread_id'] in a['extra'].get('args','') or n['cwd'] and n['cwd']==a['cwd']]
            if not matches and len(candidates)==1:
                matches = candidates
            for a in matches:
                graph['edges'].append(edge(a['id'],n['id'],'activity', evidence='thread/cwd match' if len(candidates)>1 else 'sole Codex process; inferred'))

def antigravity_app(graph):
    if not enabled("agy"):
        return
    from collectors.antigravity_app import collect
    agents = [dict(id=n['id'], family='agy', pid=n['extra'].get('pid'), cwd=n.get('cwd'))
              for n in graph['nodes'] if n['kind'] == 'antigravity']
    for row in collect(HOME, '/proc', graph['ts'], agents):
        graph['nodes'].append(node(row['id'], row['kind'], row['label'],
                                   'active' if row['status'] == 'working' else 'idle',
                                   started=row['started'], cwd=row.get('cwd') or '',
                                   model=row.get('model')))
        if row.get('parent'):
            graph['edges'].append(edge(row['parent'], row['id'], 'spawned'))


class CollectorTimeout(BaseException):
    pass


COLLECTORS = [processes, antigravity_app, tmux, coder_jobs, checkouts, kanban, hermes_log, codex_threads, relationships]

def build_graph(collectors=None, timeout=8):
    """Inject collectors(graph); isolate failures and enforce a per-source deadline.

    Uses SIGALRM in the main collection thread, never background worker threads.
    """
    graph = dict(nodes=[], edges=[], errors=[], ts=time.time())
    def expired(*_):
        raise CollectorTimeout('collector deadline exceeded')
    for collector in COLLECTORS if collectors is None else collectors:
        previous = signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, timeout * 2 if collector is checkouts else timeout)
        try:
            collector(graph)
        except (Exception, CollectorTimeout) as exc:
            graph['errors'].append(dict(collector=collector.__name__, error=sanitize(str(exc))))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
    graph['nodes'] = list({n['id']: n for n in graph['nodes']}.values())
    ids = {n['id'] for n in graph['nodes']}
    graph['edges'] = list({(e['source'],e['target'],e['kind']):e for e in graph['edges'] if e['source'] in ids and e['target'] in ids}.values())
    return clean({k:v for k,v in graph.items() if not k.startswith('_')})

SNAPSHOT = json.dumps(dict(nodes=[],edges=[],errors=[],ts=0)).encode()
INDEX = Path(__file__).parent/'static/index.html'
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        if path not in ('/', '/index.html','/api/graph'):
            self.send_error(404)
            return
        payload = SNAPSHOT if path=='/api/graph' else INDEX.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type','application/json' if path=='/api/graph' else 'text/html; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)
    def log_message(self, *_):
        pass

def main():
    global SNAPSHOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8790)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1',args.port), Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(f'Agent Atlas: http://127.0.0.1:{args.port}',flush=True)
    try:
        # Publish live processes promptly while slower Git/database queries run.
        SNAPSHOT = json.dumps(build_graph([processes, relationships])).encode()
        while True:
            start = time.monotonic()
            SNAPSHOT = json.dumps(build_graph()).encode()
            time.sleep(max(.1,5-(time.monotonic()-start)))
    except KeyboardInterrupt:
        server.shutdown()
        server.server_close()

if __name__=='__main__':
    main()
