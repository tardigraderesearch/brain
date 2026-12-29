"""Cheap filesystem notifications for the brain graph (standard library only).

Changes are absolute paths, deduplicated by their latest operation. On queue
 overflow the oldest pending path is dropped. Polling fallback covers source
files; inotify covers all non-excluded files. Call stop() on shutdown.
"""
from collections import OrderedDict
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from startup_metrics import stage

EXCLUDED = {'.git', 'Intermediate', 'Binaries', 'Saved', 'DerivedDataCache',
            '__pycache__', 'node_modules', '.venv', 'venv', '.lane', 'Content', 'Engine',
            '.obsidian', '.trash'}
SUFFIXES = {'.c', '.cc', '.cpp', '.cxx', '.h', '.hh', '.hpp', '.hxx', '.py',
            '.md', '.txt', '.ini', '.json', '.yaml', '.yml', '.toml', '.js',
            '.jsx', '.ts', '.tsx', '.html', '.css', '.sh', '.cs', '.usf',
            '.ush', '.uproject', '.uplugin', '.qml', '.cmake', '.xml'}
INOTIFYWAIT = shutil.which('inotifywait') or 'inotifywait'
SCAN_INTERVAL = 10.0
CACHE_TTL = 2.0
MAX_PENDING = 10_000


def _default_roots():
    import graphdata
    return [graphdata.VAULT, *graphdata.discover_checkouts()]


class GraphWatch:
    def __init__(self, roots=None, recursive=True):
        candidates = sorted({os.path.abspath(p) for p in
                             (_default_roots() if roots is None else roots)}, key=len)
        self.recursive = recursive
        self.roots = tuple(p for i, p in enumerate(candidates)
                           if not recursive or not any(p.startswith(parent + os.sep) for parent in candidates[:i]))
        self._lock = threading.Lock()
        self._lifecycle = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._process = None
        self._pending = OrderedDict()
        self._exists = OrderedDict()
        self._snapshot = {}
        self._restart = False

    def add_roots(self, roots):
        """Extend shallow source watches when graph discovery finds new folders."""
        if self.recursive:
            return
        with self._lock:
            updated = set(self.roots) | {os.path.abspath(p) for p in roots}
            if updated == set(self.roots):
                return
            self.roots = tuple(sorted(updated))
            self._restart = True
            if self._process is not None:
                self._process.terminate()

    def start(self):
        """Start once; existing files form the baseline, not added events."""
        with self._lifecycle:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            # inotify supplies deltas directly; a full baseline duplicates its
            # recursive watch setup and can traverse gigabytes of asset trees.
            self._snapshot = {}
            self._thread = threading.Thread(target=self._run, name='graphwatch', daemon=True)
            self._thread.start()

    def stop(self):
        """Stop the reader and reap its subprocess; safe to call repeatedly."""
        with self._lifecycle:
            self._stop.set()
            with self._lock:
                process = self._process
            if process is not None:
                self._terminate(process)
            if self._thread is not None:
                self._thread.join()
            self._thread = None

    @staticmethod
    def _terminate(process):
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def changes(self):
        """Drain pending changes as sorted, deduplicated path lists."""
        result = {'added': [], 'removed': [], 'modified': []}
        with self._lock:
            for path, kind in self._pending.items():
                result[kind].append(path)
            self._pending.clear()
        return {kind: sorted(paths) for kind, paths in result.items()}

    def exists(self, path):
        """Bounded, two-second cache, invalidated immediately by notifications."""
        path = os.path.abspath(path)
        now = time.monotonic()
        with self._lock:
            cached = self._exists.get(path)
            if cached is not None and now - cached[0] < CACHE_TTL:
                return cached[1]
            value = os.path.exists(path)
            self._exists[path] = (now, value)
            self._exists.move_to_end(path)
            if len(self._exists) > MAX_PENDING:
                self._exists.popitem(last=False)
            return value

    def _record(self, path, kind):
        with self._lock:
            # A write closing a newly created file should remain an addition.
            if kind == 'modified' and self._pending.get(path) == 'added':
                kind = 'added'
            self._pending[path] = kind
            self._pending.move_to_end(path)
            if len(self._pending) > MAX_PENDING:
                self._pending.popitem(last=False)
            self._exists.pop(path, None)

    def _scan(self):
        with stage('graphwatch_scan'):
            return self._scan_sources()

    def _scan_sources(self):
        snapshot = {}
        for root in self.roots:
            for directory, dirs, files in os.walk(root):
                if self._stop.is_set():
                    return snapshot
                dirs[:] = [d for d in dirs if d not in EXCLUDED
                           and not os.path.islink(os.path.join(directory, d))]
                for name in files:
                    if Path(name).suffix.lower() not in SUFFIXES and name not in {'Makefile', 'CMakeLists.txt'}:
                        continue
                    path = os.path.join(directory, name)
                    try:
                        stat = os.stat(path)
                    except OSError:
                        continue
                    snapshot[path] = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                if not self.recursive:
                    break
        return snapshot

    def _reconcile(self):
        snapshot = self._scan()
        if self._stop.is_set():
            return
        for path in self._snapshot.keys() - snapshot.keys():
            self._record(path, 'removed')
        for path, stamp in snapshot.items():
            if path not in self._snapshot:
                self._record(path, 'added')
            elif stamp != self._snapshot[path]:
                self._record(path, 'modified')
        self._snapshot = snapshot
        with self._lock:
            self._exists.clear()

    def _event(self, line):
        event, sep, path = line.rstrip('\n').partition(' ')
        if not sep:
            return
        path = os.path.abspath(path)
        if any(part in EXCLUDED for part in Path(path).parts):
            return
        flags = set(event.split(','))
        if 'ISDIR' in flags:
            if flags & {'DELETE', 'MOVED_FROM'}:
                self._record(path, 'removed')
                for child in list(self._snapshot):
                    if child.startswith(path + os.sep):
                        self._snapshot.pop(child, None)
                        self._record(child, 'removed')
            else:
                new_roots = set(self.roots)
                for directory, dirs, files in os.walk(path):
                    new_roots.add(directory)
                    dirs[:] = [d for d in dirs if d not in EXCLUDED
                               and not os.path.islink(os.path.join(directory, d))]
                    if not self.recursive:
                        dirs[:] = []
                    for name in files:
                        if Path(name).suffix.lower() in SUFFIXES:
                            self._record(os.path.join(directory, name), 'added')
                if not self.recursive and new_roots != set(self.roots):
                    self.roots = tuple(sorted(new_roots))
                    self._restart = True
                    if self._process is not None:
                        self._process.terminate()
            return
        if flags & {'DELETE', 'MOVED_FROM'}:
            self._snapshot.pop(path, None)
            self._record(path, 'removed')
        elif flags & {'CREATE', 'MOVED_TO', 'CLOSE_WRITE'}:
            kind = 'added' if flags & {'CREATE', 'MOVED_TO'} else 'modified'
            try:
                stat = os.stat(path)
                if Path(path).suffix.lower() in SUFFIXES:
                    self._snapshot[path] = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
            except OSError:
                pass
            self._record(path, kind)

    def _run(self):
        while not self._stop.is_set():
            self._restart = False
            self._watch_once()
            if not self._restart:
                break

    def _watch_once(self):
        process = None
        try:
            roots = [p for p in self.roots if os.path.isdir(p)]
            if roots and not self._stop.is_set():
                exclude = r'(^|/)(' + '|'.join(re.escape(p) for p in sorted(EXCLUDED)) + r')(/|$)'
                process = subprocess.Popen(
                    [INOTIFYWAIT, '-m', *(['-r'] if self.recursive else []), '-q', '--format', '%e %w%f',
                     '-e', 'create,close_write,moved_to,moved_from,delete',
                     '--exclude', exclude, '--', *roots],
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, errors='replace', bufsize=1)
                with self._lock:
                    self._process = process
                if not self._stop.is_set():
                    for line in process.stdout:
                        if self._stop.is_set():
                            break
                        self._event(line)
        except (OSError, ValueError):
            pass  # Missing binary, inaccessible roots, or watch limit: poll.
        finally:
            if process is not None:
                self._terminate(process)
                process.stdout.close()
            with self._lock:
                self._process = None
        if self._restart:
            return
        if not self._stop.is_set():
            self._snapshot = self._scan()
        while not self._stop.wait(SCAN_INTERVAL):
            self._reconcile()
