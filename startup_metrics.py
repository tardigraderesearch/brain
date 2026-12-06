"""Opt-in startup timing and allocation snapshots (BRAIN_STARTUP_PROFILE=directory).

Each process writes its own JSONL and snapshots; graph subprocess allocations
are measured separately from the HTTP server. Disabled in normal operation.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import resource
import time
import tracemalloc

_seen = set()


@contextmanager
def stage(name):
    directory = os.environ.get('BRAIN_STARTUP_PROFILE')
    if not directory or name in _seen:
        yield
        return
    _seen.add(name)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    start = time.monotonic()
    before = tracemalloc.take_snapshot()
    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        current, peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
        snapshot.dump(str(root / f'{os.getpid()}-{name}.snap'))
        rss = int(Path('/proc/self/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        row = dict(stage=name, seconds=elapsed, rss_mib=rss / 2**20,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                   heap_mib=current / 2**20, peak_heap_mib=peak / 2**20,
                   allocations=[str(s) for s in snapshot.compare_to(before, 'lineno')[:10]])
        with (root / f'{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
