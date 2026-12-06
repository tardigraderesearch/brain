"""Mission Control data: worktrees board, admission gate, needs-you, activity log, cost.

Read-only everywhere. Slow probes (git, admission status, btrfs du) run on background
threads and are cached; ``snapshot`` only composes cached values with the live
agents/receipts, so the 2-second poll never waits on a subprocess.

Sources
- Worktrees: dirs under WORKTREES (+ optional trunk dir as the trunk card).
  Task title: newest <command_dir>/worktrees/briefs-<worktree>-*.md, first heading.
  Git (GIT_OPTIONAL_LOCKS=0, 60 s cache): branch, commits in review..HEAD, last commit,
  whether the worktree ever committed (branch reflog).
  Hand-back: <command_dir>/questions/q-<worktree>.md (heading, first line,
  "Questions for ..." / "Fork for ..." / "Decision" items).
  Verdict: questions/gpt-lane-review.md summary lines "Name — **VERDICT**: reason".
  Exclusive disk: opt-in BRAIN_SCAN_DISK=1; recursive btrfs du is expensive on reflink worktrees.
- Machine: configured admission command status (10 s), /proc/meminfo, disk_usage.
- Needs you: worktree verdicts that block a merge, failed jobs / asks (server pins),
  hand-back questions, blocked Hermes kanban tasks (sqlite, mode=ro).
- Log: receipts, worktree commits and trunk landings from the git cache, hand-backs
  written, the review file, and the configured watch log.
- Cost: burn per hour from ~/.hermes/state/claude-usage.jsonl history; tokens per
  agent come from the collectors (``tokens``/``model`` on agent rows).
"""
from schedules import Schedules
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import threading
import time

from brain_config import ADMIT_CMD, COMMAND_DIR, DATA_DISK, HOME, TRUNK, WATCH_LOG, WORKTREES

COLUMNS = ('queued', 'working', 'waiting')
COLUMN_TITLE = {'queued': 'QUEUED', 'working': 'WORKING', 'waiting': 'WAITING',
                'review': 'REVIEW', 'merge-ready': 'MERGE-READY', 'merged': 'MERGED'}
GIT_TTL, DISK_TTL, MACHINE_TTL, DOC_TTL = 60, 600, 10, 15
VERDICT = re.compile(r'^\s*\**([A-Za-z][\w-]*)\**\s*[—–-]+\s*\*\*(DO NOT MERGE|MERGE AFTER FIXES|MERGE)\*\*:?\s*(.*)$')
SECTION = re.compile(r'^##\s+([A-Za-z][\w-]*)\s*[—–-]+\s*(DO NOT MERGE|MERGE AFTER FIXES|MERGE)\s*$')
ASK_HEADING = re.compile(r'^#+\s*(questions? for|fork for|for user|decisions? (needed|for)|needs you|ask user)', re.I)
ADMIT = re.compile(r'^(RUN|WAIT)\s+(\S+)\s+(\S+)\s+prio\s+(-?\d+)\s+res\s+([\d.]+)/\s*([\d.]+)V\s*(.*)$')
WATCH = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d)\s+(.*)$')


def _run(argv, timeout=10, cwd=None):
    out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                         env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    return out.returncode, out.stdout


def clip(text, limit=140):
    text = ' '.join(str(text or '').split())
    text = re.sub(r'\*\*|`', '', text)
    return text if len(text) <= limit else text[:limit - 1].rstrip() + '…'


def read_head(path, limit=16384):
    try:
        with open(path, 'rb') as stream:
            return stream.read(limit).decode('utf-8', 'replace')
    except OSError:
        return ''


def read_tail(path, limit=16384):
    try:
        with open(path, 'rb') as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - limit))
            data = stream.read(limit)
        if size > limit:
            data = data.partition(b'\n')[2]
        return data.decode('utf-8', 'replace')
    except OSError:
        return ''


def first_heading(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in lines:
        if line.startswith('#'):
            return clip(line.lstrip('#').strip(), 120)
    # Headless briefs open with boilerplate; the job line is the title.
    skip = ('read ', 'read first', 'rules', 'command note', 'owner order', 'you are the sole writer', 'writer:')
    body = [l for l in lines if not l.lower().startswith(skip)] or lines
    if not body:
        return None
    return clip(re.sub(r'^(YOUR JOB|JOB)[^:]{0,40}:\s*', '', body[0].lstrip('-*> ')), 120)


def parse_handback(text):
    """(heading, first prose line, [items needing user], worktree-done flag)."""
    heading, line, asks = None, None, []
    lines = text.splitlines()
    collecting = False
    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith('#'):
            heading = heading or clip(stripped.lstrip('#').strip(), 120)
            collecting = bool(ASK_HEADING.match(stripped))
            continue
        if not stripped:
            continue
        if line is None and not stripped.startswith(('|', '```', '---')):
            line = clip(stripped.lstrip('-* '), 160)
        if collecting and re.match(r'^(\d+[.)]|[-*])\s+', stripped) and len(asks) < 4:
            asks.append(clip(re.sub(r'^(\d+[.)]|[-*])\s+', '', stripped), 160))
    done = bool(re.search(r'\bLANE_DONE\b', text))
    return heading, line, asks, done


def parse_verdicts(text):
    """{lane(lower): dict(word, reason, blockers)} from the lane-review summary and sections."""
    out, current = {}, None
    for raw in text.splitlines():
        match = VERDICT.match(raw)
        if match and not raw.lstrip().startswith('#'):
            lane, word, reason = match.groups()
            out.setdefault(lane.lower(), dict(word=word, reason=clip(reason, 200), blockers=0))
            continue
        match = SECTION.match(raw.strip())
        if match:
            current = match[1].lower()
            out.setdefault(current, dict(word=match[2], reason='', blockers=0))
            continue
        if raw.startswith('## '):
            current = None
        elif current and '**BLOCKER' in raw:
            out[current]['blockers'] += 1
    return out


def parse_admit(text):
    budget, rows = {}, []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith('budget '):
            try:
                budget = json.loads(line[7:])
            except ValueError:
                pass
            continue
        match = ADMIT.match(line)
        if not match:
            continue
        state, name, kind, prio, ram, vram, rest = match.groups()
        row = dict(state=state, name=name, kind=kind, prio=int(prio), ram_gb=float(ram), vram_gb=float(vram))
        if state == 'RUN':
            m = re.match(r'cap\s+([\d.]+)\s+now\s+([\d.]+)\s+peak\s+([\d.]+)\s+(\d+)s\s*(.*)$', rest)
            if m:
                row.update(cap_gb=float(m[1]), now_gb=float(m[2]), peak_gb=float(m[3]),
                           seconds=int(m[4]), command=clip(m[5], 160))
        else:
            m = re.match(r'(\d+)s\s*(.*)$', rest)
            if m:
                row.update(seconds=int(m[1]), reason=clip(m[2], 160))
        rows.append(row)
    return budget, rows


def burn_rates(lines, now):
    """Week-percent burn per hour over the last 6 h of sweeps (within one reset window)."""
    rows = []
    for line in lines:
        try:
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row.get('t'), (int, float)):
                rows.append(row)
        except ValueError:
            continue
    rows = [r for r in rows if now - r['t'] <= 6 * 3600]
    out = {}
    for key, prefix in (('claude', ''), ('codex', 'codex_')):
        points = [(r['t'], r.get(prefix + 'week_used')) for r in rows
                  if isinstance(r.get(prefix + 'week_used'), (int, float))]
        # A reset (usage dropping) starts a new window: keep only the run after it.
        start = 0
        for i in range(1, len(points)):
            if points[i][1] < points[i - 1][1] - 1:
                start = i
        points = points[start:]
        if len(points) >= 2 and points[-1][0] - points[0][0] >= 600:
            hours = (points[-1][0] - points[0][0]) / 3600
            out[key] = dict(per_hour=round((points[-1][1] - points[0][1]) / hours, 2),
                            window_h=round(hours, 1))
        else:
            out[key] = dict(per_hour=None, window_h=None)
    return out


class Mission:
    def __init__(self, home=None, run=_run, disk_run=None, proc=Path('/proc'), worktrees_dir=None,
                 review_dir=None, command_dir=None, watch_log=None, admit_cmd=None, data_disk=None):
        if home is None:
            self.home = HOME
            self.worktrees_dir = Path(worktrees_dir) if worktrees_dir is not None else WORKTREES
            self.review_dir = Path(review_dir) if review_dir is not None else TRUNK
            self.command = Path(command_dir) if command_dir is not None else COMMAND_DIR
            self.watch_log = Path(watch_log) if watch_log is not None else WATCH_LOG
            self.admit_cmd = Path(admit_cmd) if admit_cmd is not None else ADMIT_CMD
            self.data_disk = Path(data_disk) if data_disk is not None else DATA_DISK
        else:
            self.home = Path(home)
            self.worktrees_dir = Path(worktrees_dir) if worktrees_dir is not None else self.home / 'Projects/worktrees'
            self.review_dir = Path(review_dir) if review_dir is not None else self.home / 'Projects/trunk'
            self.command = Path(command_dir) if command_dir is not None else self.home / 'Projects/command'
            self.watch_log = Path(watch_log) if watch_log is not None else self.home / 'Documents/notes/state/watch.log'
            self.admit_cmd = Path(admit_cmd) if admit_cmd is not None else None
            self.data_disk = Path(data_disk) if data_disk is not None else None
        self.run = run
        self.disk_run = disk_run or run
        self.proc = proc
        self.lock = threading.Lock()
        self.git = {}          # path -> (t, info)
        self.disk = {}         # path -> (t, bytes or None)
        self.docs = {}         # path -> (mtime, size, parsed)
        self.machine = dict(budget={}, rows=[], error='not polled yet', t=None)
        self.machine_t = self.docs_t = -1e18
        self.briefs = {}
        self.worktree_paths = []
        self.verdicts, self.verdict_t = {}, None
        self.handbacks = {}
        self.watch = []
        self.kanban = dict(counts={}, blocked=[])
        self.history = []
        self.stop = threading.Event()
        self.schedules = Schedules(self.home, run)

    # ---- discovery and documents -------------------------------------------------
    def worktrees(self):
        if self.worktrees_dir is None:
            return []
        try:
            names = sorted(n for n in os.listdir(self.worktrees_dir)
                           if (self.worktrees_dir / n).is_dir() and 'backup' not in n and not n.startswith('.'))
        except OSError:
            names = []
        return [self.worktrees_dir / n for n in names]

    def doc(self, path, parse, reader=read_head):
        try:
            stat = os.stat(path)
        except OSError:
            self.docs.pop(str(path), None)
            return None, None
        cached = self.docs.get(str(path))
        if cached and cached[0] == stat.st_mtime and cached[1] == stat.st_size:
            return cached[2], stat.st_mtime
        parsed = parse(reader(path))
        self.docs[str(path)] = (stat.st_mtime, stat.st_size, parsed)
        return parsed, stat.st_mtime

    def refresh_docs(self, now):
        worktrees = self.worktrees()
        briefs = {}
        handbacks = {}
        verdicts, verdict_t = {}, None
        if self.command is not None:
            briefs_dir = self.command / 'worktrees'
            try:
                names = os.listdir(briefs_dir)
            except OSError:
                names = []
            for wt in worktrees:
                prefix = f'briefs-{wt.name}-'
                best = None
                for name in names:
                    if (name.startswith(prefix) or name == f'briefs-{wt.name}.md') and name.endswith('.md'):
                        try:
                            mtime = os.stat(briefs_dir / name).st_mtime
                        except OSError:
                            continue
                        if best is None or mtime > best[0]:
                            best = (mtime, name)
                if best:
                    title, _ = self.doc(briefs_dir / best[1], first_heading)
                    briefs[wt.name] = dict(file=best[1], t=best[0], title=title)
            questions = self.command / 'questions'
            for wt in worktrees:
                parsed, mtime = self.doc(questions / f'q-{wt.name}.md', parse_handback)
                if parsed is not None:
                    heading, line, asks, done = parsed
                    handbacks[wt.name] = dict(file=f'q-{wt.name}.md', t=mtime, title=heading, line=line,
                                              asks=asks, done=done, empty=not (heading or line))
            verdicts, verdict_t = self.doc(questions / 'gpt-lane-review.md', parse_verdicts)
        watch_text = None
        if self.watch_log is not None:
            watch_text, _ = self.doc(self.watch_log, lambda t: t, read_tail)
        watch = []
        for raw in (watch_text or '').splitlines()[-30:]:
            match = WATCH.match(raw.strip())
            if match:
                try:
                    t = datetime.strptime(match[1], '%Y-%m-%d %H:%M').timestamp()
                except ValueError:
                    continue
                watch.append(dict(t=t, text=clip(match[2], 300)))
        history, _ = self.doc(self.home / '.hermes/state/claude-usage.jsonl',
                              lambda t: t.splitlines(), lambda p: read_tail(p, 65536))
        kanban = dict(counts={}, blocked=[])
        try:
            db = sqlite3.connect(f"file:{self.home / '.hermes/kanban.db'}?mode=ro", uri=True, timeout=.5)
            try:
                kanban['counts'] = dict(db.execute('select status, count(*) from tasks group by status'))
                kanban['blocked'] = [dict(id=i, title=clip(t, 120), assignee=a, t=c) for i, t, a, c in db.execute(
                    "select id, title, assignee, created_at from tasks where status in ('blocked', 'needs_input', 'review') "
                    "order by created_at desc limit 8")]
            finally:
                db.close()
        except (sqlite3.Error, OSError):
            pass
        with self.lock:
            self.worktree_paths, self.briefs, self.handbacks = worktrees, briefs, handbacks
            self.verdicts, self.verdict_t = verdicts or {}, verdict_t
            self.watch, self.history, self.kanban = watch, history or [], kanban
        self.docs_t = now

    # ---- git ---------------------------------------------------------------------
    def git_info(self, path, base):
        def git(*args):
            rc, out = self.run(['git', '-C', str(path), *args], timeout=5)
            if rc:
                raise RuntimeError(rc)
            return out
        info = dict(branch=None, ahead=0, commits=[], last=None, committed=False, error=None)
        try:
            info['branch'] = git('rev-parse', '--abbrev-ref', 'HEAD').strip()
            rows = git('log', '-n', '50', '--format=%H%x1f%ct%x1f%s', f'{base}..HEAD').splitlines()
            commits = []
            for row in rows:
                parts = row.split('\x1f')
                if len(parts) == 3:
                    commits.append(dict(sha=parts[0], short=parts[0][:10], t=float(parts[1]), subject=clip(parts[2], 140)))
            info['ahead'], info['commits'] = len(commits), commits[:8]
            parts = git('log', '-1', '--format=%H%x1f%ct%x1f%s', 'HEAD').strip().split('\x1f')
            if len(parts) == 3:
                info['last'] = dict(sha=parts[0], short=parts[0][:10], t=float(parts[1]), subject=clip(parts[2], 140))
            if info['branch'] and info['branch'] != 'HEAD':
                rc, out = self.run(['git', '-C', str(path), 'reflog', 'show', '-n', '300', '--format=%gs',
                                    'refs/heads/' + info['branch']], timeout=5)
                info['committed'] = rc == 0 and any(l.startswith(('commit', 'merge', 'cherry-pick', 'rebase'))
                                                    for l in out.splitlines())
        except (RuntimeError, OSError, subprocess.SubprocessError, ValueError) as exc:
            info['error'] = type(exc).__name__
        return info

    def refresh_git(self, now):
        targets = [(p, 'review') for p in self.worktree_paths]
        if self.review_dir is not None:
            targets.append((self.review_dir, 'main'))
        for path, base in targets:
            if self.stop.is_set():
                return
            cached = self.git.get(str(path))
            if cached and now - cached[0] < GIT_TTL:
                continue
            info = self.git_info(path, base)
            with self.lock:
                self.git[str(path)] = (now, info)

    # ---- machine -----------------------------------------------------------------
    def refresh_machine(self, now):
        machine = dict(budget={}, rows=[], error=None, t=now)
        if self.admit_cmd is not None:
            try:
                rc, out = self.run([str(self.admit_cmd), 'status'], timeout=10)
                machine['budget'], machine['rows'] = parse_admit(out)
                if rc:
                    machine['error'] = f'exit {rc}'
            except (OSError, subprocess.SubprocessError) as exc:
                machine['error'] = type(exc).__name__
        try:
            for line in (self.proc / 'meminfo').read_text().splitlines():
                if line.startswith('MemAvailable:'):
                    machine['mem_available_gb'] = round(int(line.split()[1]) / 1048576, 1)
                elif line.startswith('MemTotal:'):
                    machine['mem_total_gb'] = round(int(line.split()[1]) / 1048576, 1)
        except (OSError, ValueError, IndexError):
            pass
        disks = {}
        disk_targets = [('home', self.home)]
        if self.data_disk is not None:
            disk_targets.append(('data', self.data_disk))
        for label, path in disk_targets:
            try:
                usage = shutil.disk_usage(path)
                disks[label] = dict(free_gb=round(usage.free / 1e9), total_gb=round(usage.total / 1e9))
            except OSError:
                disks[label] = None
        machine['disk'] = disks
        with self.lock:
            self.machine = machine
        self.machine_t = now

    # ---- exclusive disk (slow; one worktree per call) -----------------------------
    def refresh_disk_once(self, now):
        targets = list(self.worktree_paths)
        if self.review_dir is not None:
            targets.append(self.review_dir)
        stale = [p for p in targets
                 if now - self.disk.get(str(p), (-1e18, None))[0] >= DISK_TTL]
        if not stale:
            return False
        path = min(stale, key=lambda p: self.disk.get(str(p), (-1e18, None))[0])
        value = None
        try:
            rc, out = self.disk_run(['nice', '-n', '19', 'ionice', '-c', '3', 'btrfs', 'filesystem', 'du', '-s',
                                     '--raw', str(path)], timeout=600)
            for line in out.splitlines()[1:]:
                parts = line.split()
                if len(parts) >= 4 and parts[1].isdigit():
                    value = int(parts[1])
        except (OSError, subprocess.SubprocessError):
            value = None
        with self.lock:
            self.disk[str(path)] = (now, value)
        return True

    def refresh(self, now=None):
        """Everything except btrfs du; tests call this synchronously."""
        now = time.time() if now is None else now
        if now - self.docs_t >= DOC_TTL:
            self.refresh_docs(now)
        if now - self.machine_t >= MACHINE_TTL:
            self.refresh_machine(now)
        self.refresh_git(now)
        self.schedules.refresh(now)

    def start(self):
        def loop():
            while not self.stop.is_set():
                try:
                    self.refresh()
                except Exception:
                    pass
                self.stop.wait(5)
        def disk_loop():
            self.stop.wait(20)          # let the first map build finish first
            while not self.stop.is_set():
                try:
                    busy = self.refresh_disk_once(time.time())
                except Exception:
                    busy = False
                self.stop.wait(2 if busy else 30)
        threading.Thread(target=loop, daemon=True, name='mission').start()
        # btrfs du walks every extent in every reflink worktree and retains extent
        # accounting in its subprocess. Never launch that unbounded tree scan
        # as part of normal telemetry startup. Unknown disk values stay null.
        if os.environ.get('BRAIN_SCAN_DISK') == '1':
            threading.Thread(target=disk_loop, daemon=True, name='mission-disk').start()

    # ---- compose -----------------------------------------------------------------
    def card(self, path, agents, admit, now):
        name = path.name
        git = (self.git.get(str(path)) or (None, {}))[1]
        brief = self.briefs.get(name) or {}
        handback = self.handbacks.get(name)
        verdict = dict(self.verdicts.get(name.lower()) or {}) or None
        disk = self.disk.get(str(path))
        workers = [a for a in agents if a.get('lane_id') == str(path) or (a.get('alive') and a.get('cwd') and Path(a['cwd']).is_relative_to(path))]
        active = [a for a in workers if a.get('state') in ('working', 'waiting')]
        lead = sorted(active or workers, key=lambda a: (a.get('parent') is not None,
                                                        -(a.get('last_evidence') or 0)))
        lead = lead[0] if lead else None
        run = [r for r in admit if r['name'] == name]
        wait = next((r for r in run if r['state'] == 'WAIT'), None)
        running = next((r for r in run if r['state'] == 'RUN'), None)
        ahead = git.get('ahead') or 0
        last_commit_t = (git.get('commits') or [{}])[0].get('t') if ahead else None
        if verdict and self.verdict_t and last_commit_t and last_commit_t > self.verdict_t:
            verdict['stale'] = True
        live_workers = [a for a in workers if a.get('alive') and a.get('family') in ('gpt', 'agy', 'claude', 'hermes')]
        if live_workers:
            column, why = 'working', (live_workers[0].get('action') or 'agent process running')
        elif wait:
            column, why = 'queued', f"{wait['kind']} waiting · {wait.get('reason') or 'admission'}"
        elif active or running:
            bits = []
            if running:
                bits.append(f"{running['kind']} running {running.get('seconds', 0) // 60}m")
            if active:
                bits.append(lead.get('action') or 'working')
            column, why = ('working' if running or any(a.get('state') == 'working' for a in active) else 'waiting'), ' · '.join(bits)
        elif ahead == 0 and git.get('committed'):
            column, why = 'merged', 'no commits ahead of review'
        elif ahead and verdict and verdict['word'] == 'MERGE' and not verdict.get('stale'):
            column, why = 'merge-ready', 'review says MERGE'
        elif ahead or (handback and not handback.get('empty')):
            column = 'waiting'
            why = (f"review: {verdict['word']}" + (' (older than last commit)' if verdict.get('stale') else '')
                   if verdict else 'hand-back written, not reviewed' if handback else 'commits, no hand-back yet')
        else:
            column, why = 'queued', 'no worker, no commits'
        model = (lead or {}).get('model')
        family = (lead or {}).get('family')
        return dict(id=name, path=str(path), column=column, why=why,
                    task=brief.get('title'), brief=brief.get('file'), brief_t=brief.get('t'),
                    agent=dict(id=lead['id'], family=family, model=model, label=lead.get('label'),
                               action=lead.get('action'), state=lead.get('state')) if lead else None,
                    workers=len(workers), branch=git.get('branch'), ahead=ahead,
                    commits=git.get('commits') or [], last=git.get('last'), git_error=git.get('error'),
                    handback=handback, verdict=verdict,
                    disk_gb=round(disk[1] / 2 ** 30, 1) if disk and disk[1] is not None else None,
                    disk_t=disk[0] if disk else None,
                    admit=[dict(r) for r in run])

    def snapshot(self, now, agents=(), receipts=(), pins=(), usage=None):
        with self.lock:
            agents = list(agents)
            machine = dict(self.machine)
            admit = machine.get('rows') or []
            cards = [self.card(p, agents, admit, now) for p in self.worktree_paths]
            # Admission jobs are distinct from worktrees: a worktree may have several jobs.
            counters = {'RUN': 0, 'WAIT': 0}
            for order, row in enumerate(admit):
                counters[row['state']] += 1
                existing = next((c for c in cards if c.get('id') == row['name'] and not c.get('admission')), None)
                if existing is not None:
                    cards.remove(existing)
                cards.append(dict(**{k: v for k, v in (existing or {}).items()
                                     if k not in ('id', 'name', 'column', 'admit')},
                                  id=existing['id'] if existing else f"admit:{order}:{row['name']}", name=row['name'],
                                  column='working' if row['state'] == 'RUN' else 'queued',
                                  admission=dict(row, position=counters[row['state']], order=order,
                                                 sampled_at=machine.get('t'), budget=machine.get('budget') or {}),
                                  admit=[dict(row)]))
            trunk = None
            if self.review_dir and self.review_dir.exists():
                git = (self.git.get(str(self.review_dir)) or (None, {}))[1]
                disk = self.disk.get(str(self.review_dir))
                trunk = dict(id='review', path=str(self.review_dir), ahead_main=git.get('ahead') or 0,
                             commits=git.get('commits') or [], last=git.get('last'), branch=git.get('branch'),
                             disk_gb=round(disk[1] / 2 ** 30, 1) if disk and disk[1] is not None else None)
            needs = self.needs(cards, pins, now)
            log = self.log(cards, trunk, receipts, now)
            cost = self.cost(agents, usage or {}, now)
            crons = dict(self.schedules.data, rows=[dict(r) for r in self.schedules.data['rows']])
            for job in crons['rows']:
                if job['id'].startswith('agy:'):
                    sid = job['id'].split(':')[1]
                    owner = next((a for a in agents if a.get('id') == 'agy:' + sid), None)
                    if owner:
                        job['model'] = owner.get('model') or 'gemini?'
            return dict(columns=[dict(id=c, title=COLUMN_TITLE[c]) for c in COLUMNS], worktrees=cards, trunk=trunk,
                        machine=machine, crons=crons, needs=needs, log=log, cost=cost, kanban=self.kanban,
                        verdict_t=self.verdict_t)

    def needs(self, cards, pins, now):
        out = []
        for card in cards:
            verdict = card.get('verdict')
            if verdict and verdict['word'] in ('DO NOT MERGE', 'MERGE AFTER FIXES') and card['column'] != 'merged':
                blockers = f" · {verdict['blockers']} blocker{'s' if verdict['blockers'] != 1 else ''}" if verdict['blockers'] else ''
                out.append(dict(id=f"verdict:{card['id']}:{verdict['word']}", t=self.verdict_t, kind='verdict',
                                level='fail' if verdict['word'] == 'DO NOT MERGE' else 'warn', lane=card['id'],
                                text=f"{card['id']}: {verdict['word']}{blockers}" + (' (older than last commit)' if verdict.get('stale') else ''),
                                detail=verdict.get('reason')))
            handback = card.get('handback')
            if handback and handback.get('asks') and now - (handback.get('t') or 0) < 3 * 86400:
                for i, ask in enumerate(handback['asks']):
                    out.append(dict(id=f"ask:{card['id']}:{i}:{int(handback['t'])}", t=handback['t'], kind='handback',
                                    level='warn', lane=card['id'], text=f"{card['id']} asks: {ask}",
                                    detail=handback['file']))
        for pin in pins:
            out.append(dict(id=pin.get('id'), t=pin.get('t'), kind=pin.get('kind') or 'pin',
                            level='warn' if pin.get('kind') == 'ask' else 'fail',
                            lane=pin.get('lane_id') and Path(pin['lane_id']).name, text=pin.get('text') or pin.get('id'),
                            agent_id=pin.get('agent_id')))
        for task in self.kanban.get('blocked') or []:
            out.append(dict(id=f"kanban:{task['id']}", t=task.get('t'), kind='kanban', level='warn',
                            text=f"Kanban blocked: {task['title']}", detail=task.get('assignee')))
        rank = {'fail': 0, 'warn': 1}
        return sorted(out, key=lambda n: (rank.get(n['level'], 2), -(n.get('t') or 0)))

    def log(self, cards, trunk, receipts, now, horizon=86400):
        out, seen = [], set()
        for r in receipts:
            if not isinstance(r, dict) or now - (r.get('t') or 0) > horizon:
                continue
            if r.get('new'):
                seen.add(r['new'])
            out.append(dict(t=r.get('t'), kind=r.get('kind') or 'receipt', level=r.get('level') or 'ok',
                            lane=r.get('lane'), text=r.get('text') or r.get('id'), agent_id=r.get('agent_id')))
        for card in cards:
            for c in card.get('commits') or []:
                if c['sha'] not in seen and now - c['t'] <= horizon:
                    seen.add(c['sha'])
                    out.append(dict(t=c['t'], kind='commit', level='ok', lane=card['id'],
                                    text=f"Committed on {card['id']} · {c['subject']}"))
            hb = card.get('handback')
            if hb and hb.get('t') and now - hb['t'] <= horizon and not hb.get('empty'):
                out.append(dict(t=hb['t'], kind='handback', level='ok', lane=card['id'],
                                text=f"Hand-back {hb['file']} updated" + (' · LANE_DONE' if hb.get('done') else '')
                                     + (f" · {hb['title']}" if hb.get('title') else '')))
        if trunk:
            for c in trunk.get('commits') or []:
                if c['sha'] not in seen and now - c['t'] <= horizon:
                    out.append(dict(t=c['t'], kind='landed', level='ok', lane='review',
                                    text=f"On review (not on main) · {c['subject']}"))
        if self.verdict_t and now - self.verdict_t <= horizon:
            words = ', '.join(f"{k} {v['word']}" for k, v in self.verdicts.items())
            out.append(dict(t=self.verdict_t, kind='verdict', level='warn', lane=None,
                            text=f'Lane review written · {words}' if words else 'Lane review written'))
        for w in self.watch[-12:]:
            if now - w['t'] <= horizon:
                out.append(dict(t=w['t'], kind='watch', level='info', lane=None, text='Command watch · ' + w['text']))
        out.sort(key=lambda e: -(e.get('t') or 0))
        return out[:80]

    def cost(self, agents, usage, now):
        rates = burn_rates(self.history, now)
        plans = []
        for key, label in (('claude', 'Claude'), ('codex', 'Codex'), ('agy', 'Antigravity')):
            plan = dict(usage.get(key) or {})
            rate = (rates.get(key) or {}).get('per_hour')
            if key == 'agy':
                plan.update((plan.get('pools') or {}).get('gemini') or {})
                age = plan.get('age_s')
                plan['note'] = ('as of %.1fh ago' % (age / 3600)) if isinstance(age, (int, float)) else 'no local data'
            weekly = plan.get('weekly') or {}
            left = weekly.get('left')
            used = 100 - left if isinstance(left, (int, float)) else plan.get('week_used')
            resets_at = weekly.get('resets_at')
            reset = max(0, (resets_at - now) / 3600) if isinstance(resets_at, (int, float)) else plan.get('reset_in_h')
            runs_out = None
            if isinstance(rate, (int, float)) and rate > 0 and isinstance(used, (int, float)):
                runs_out = round((100 - used) / rate, 1)
            plans.append(dict(id=key, label=label, week_used=used, reset_in_h=reset, per_hour=rate,
                              window_h=(rates.get(key) or {}).get('window_h'), hours_left=runs_out,
                              before_reset=runs_out is not None and isinstance(reset, (int, float)) and runs_out < reset,
                              note=plan.get('note'), pools=plan.get('pools'), age_s=plan.get('age_s')))
        tokens = []
        for a in agents:
            t = a.get('tokens')
            if isinstance(t, dict) and any(isinstance(v, (int, float)) and v for v in t.values()):
                tokens.append(dict(id=a['id'], family=a.get('family'), model=a.get('model'), lane=a.get('lane'),
                                   task=a.get('task') or a.get('label'), state=a.get('state'), tokens=t,
                                   since=a.get('tokens_since')))
        tokens.sort(key=lambda r: -sum(v for v in r['tokens'].values() if isinstance(v, (int, float))))
        return dict(plans=plans, tokens=tokens[:20])
