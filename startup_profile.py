"""Opt-in first-stage timings and allocation snapshots, without transcript data.

Set BRAIN_STARTUP_PROFILE to an output directory (also via --profile-startup).
Each process writes its own JSONL and tracemalloc snapshots.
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
    destination = os.environ.get('BRAIN_STARTUP_PROFILE')
    if not destination or name in _seen:
        yield
        return
    _seen.add(name)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    if not tracemalloc.is_tracing():
        tracemalloc.start()
    started = time.monotonic()
    def log(row):
        with (root / f'{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(stage=name, pid=os.getpid(), **row)) + '\n')
    log(dict(event='begin'))
    try:
        yield
    finally:
        elapsed = time.monotonic() - started
        current, peak = tracemalloc.get_traced_memory()
        snapshot = tracemalloc.take_snapshot()
        snapshot.dump(str(root / f'{os.getpid()}-{name}.snap'))
        log(dict(event='end', seconds=elapsed,
                 max_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                 traced_mb=current / 1048576, traced_peak_mb=peak / 1048576,
                 top=[str(s) for s in snapshot.statistics('lineno')[:10]]))
