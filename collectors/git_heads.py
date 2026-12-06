"""Read-only Git HEAD receipts for configured worktrees, checkouts, review and main.

"Committed on move1" (a worktree advanced), "Landed on review", "Landed on main".
Startup and rediscovery baseline quietly. Full object ids are compared; an
advance on the same ref is verified with merge-base --is-ancestor. A branch
switch or detached HEAD re-baselines quietly; a non-fast-forward move is its
own "Reset on <x>" receipt, never a landing. Commits are never attributed to an
agent from a shared cwd. Git runs only when the checkout's HEAD reflog changed,
on a background thread, so a slow or failing probe cannot delay the merge loop.
"""
import os
from pathlib import Path
import subprocess
import threading
import time

from brain_config import WORKTREES, TRUNK, MAIN_REPO
import graphdata
from collectors.words import clip


def _git(path, *args, timeout=3):
    out = subprocess.run(['git', '-C', str(path), *args], capture_output=True, text=True,
                         timeout=timeout, env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'))
    if out.returncode:
        raise RuntimeError(out.returncode)
    return out.stdout.strip()


def _gitdir(path):
    dot = Path(path) / '.git'
    if dot.is_dir():
        return dot
    try:
        text = dot.read_text()
    except OSError:
        return None
    if text.startswith('gitdir:'):
        target = Path(text[7:].strip())
        return target if target.is_absolute() else (Path(path) / target).resolve()
    return None


def label_for(path, root=None, review_dir=None, main_dir=None):
    path = Path(path)
    if (review_dir and path == Path(review_dir)) or (root and path == Path(root) / 'review'):
        return 'review', 'Landed on review'
    if (main_dir and path == Path(main_dir)) or (root and path == Path(root) / 'main'):
        return 'main', 'Landed on main'
    return path.name, 'Committed on ' + path.name


class GitHeads:
    def __init__(self, root=None, interval=5.0, git=_git, background=True):
        self.root = Path(root) if root is not None else None
        self.interval = interval
        self.git = git
        self.background = background
        self.state = {}        # checkout -> dict(oid, ref, stamp)
        self.queue = []
        self.lock = threading.Lock()
        self.thread = None
        self.last = float('-inf')
        self.discovered = float('-inf')
        self.paths = []

    def discover(self):
        if self.root is not None:
            worktrees = self.root / 'worktrees'
            candidates = sorted(worktrees.iterdir()) if worktrees.is_dir() else []
            candidates += [self.root / 'review', self.root / 'main']
            if not any(p.is_dir() and (p / '.git').exists() for p in candidates) and self.root.is_dir():
                candidates = sorted(self.root.iterdir())
        else:
            raw = []
            if WORKTREES:
                worktrees = Path(WORKTREES)
                if worktrees.is_dir():
                    raw.extend(sorted(worktrees.iterdir()))
            raw.extend(Path(p) for p in (TRUNK, MAIN_REPO) if p)
            raw.extend(Path(p) for p in graphdata.discover_checkouts())
            candidates = list(dict.fromkeys(raw))
        return [str(p) for p in candidates if p.is_dir() and (p / '.git').exists()]

    def poll(self, now):
        """Receipts noticed since the last call; sampling runs at most every `interval` s."""
        if now - self.last >= self.interval and not (self.thread and self.thread.is_alive()):
            self.last = now
            if self.background:
                self.thread = threading.Thread(target=self._sample_safely, args=(now,), daemon=True)
                self.thread.start()
            else:
                self._sample_safely(now)
        with self.lock:
            out, self.queue = self.queue, []
        return out

    def _sample_safely(self, now):
        try:
            receipts = self.sample(now)
        except Exception:
            receipts = []
        with self.lock:
            self.queue.extend(receipts)

    def _stamp(self, path):
        gitdir = _gitdir(path)
        if gitdir is None:
            return None
        stamps = []
        for name in ('logs/HEAD', 'HEAD'):
            try:
                st = (gitdir / name).stat()
                stamps.append((st.st_mtime_ns, st.st_size))
            except OSError:
                stamps.append(None)
        return tuple(stamps)

    def sample(self, now):
        if now - self.discovered >= 60:
            self.paths = self.discover()
            self.discovered = now
            for gone in [p for p in self.state if p not in self.paths]:
                del self.state[gone]   # rediscovery baselines quietly
        receipts = []
        for path in self.paths:
            stamp = self._stamp(path)
            old = self.state.get(path)
            if old is not None and stamp == old['stamp']:
                continue
            try:
                oid, ref = self.git(path, 'rev-parse', 'HEAD', '--symbolic-full-name', 'HEAD').split('\n')[:2]
            except Exception:
                continue           # keep the last good baseline on a temporary error
            if old is None or ref != old['ref'] or ref == 'HEAD':
                self.state[path] = dict(oid=oid, ref=ref, stamp=stamp)   # baseline / switch / detached
                continue
            self.state[path] = dict(oid=oid, ref=ref, stamp=stamp)
            if oid == old['oid']:
                continue
            receipt = self._receipt(path, ref, old['oid'], oid, now)
            if receipt:
                receipts.append(receipt)
        return receipts

    def _receipt(self, path, ref, old, new, now):
        short_ref = ref.removeprefix('refs/heads/')
        lane, landed = label_for(
            path,
            self.root,
            review_dir=TRUNK if self.root is None else None,
            main_dir=MAIN_REPO if self.root is None else None,
        )
        try:
            forward = True
            try:
                self.git(path, 'merge-base', '--is-ancestor', old, new)
            except RuntimeError:
                forward = False
            short, subject, commit_t = self.git(path, 'log', '-1', '--format=%h%x00%s%x00%ct', new).split('\x00')
            count = int(self.git(path, 'rev-list', '--count', f'{old}..{new}')) if forward else 0
        except Exception:
            return None
        subject = clip(subject, 72) or short
        if forward:
            level, outcome = 'ok', landed
            text = f'{landed} · {subject}' if count <= 1 else f'{landed} · {count} commits, tip: {subject}'
        else:
            level, outcome = 'warn', f'Reset on {lane}'
            text = f'Reset on {lane} · now at {short} {subject}'
        return dict(id=f'git:{path}:{new}', t=now, kind='git', level=level, outcome=outcome, text=text,
                    lane=lane, lane_id=path, cwd=path, ref=short_ref, old=old, new=new, short=short,
                    subject=subject, commit_t=float(commit_t), count=count, agent_id=None)


if __name__ == '__main__':
    heads = GitHeads(background=False)
    print(heads.poll(time.time()), heads.state)
