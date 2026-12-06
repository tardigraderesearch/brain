"""Filesystem watcher regression tests; all writes stay in temporary roots."""
import os
from pathlib import Path
import time

import pytest

import graphwatch


def wait_changes(watcher, **expected):
    seen = {kind: set() for kind in ('added', 'removed', 'modified')}
    deadline = time.monotonic() + 4
    while time.monotonic() < deadline:
        for kind, paths in watcher.changes().items():
            seen[kind].update(paths)
        if all(str(path) in seen[kind] for kind, path in expected.items()):
            return seen
        time.sleep(0.02)
    pytest.fail(f'Expected {expected}, received {seen}')


@pytest.mark.parametrize('backend', ['inotify', 'missing', 'watch_limit'])
def test_file_lifecycle(tmp_path, monkeypatch, backend):
    if backend == 'inotify':
        if not os.access(graphwatch.INOTIFYWAIT, os.X_OK):
            pytest.skip('inotifywait is not installed')
    else:
        monkeypatch.setattr(graphwatch, 'SCAN_INTERVAL', 0.05)
        if backend == 'missing':
            monkeypatch.setattr(graphwatch, 'INOTIFYWAIT', str(tmp_path / 'absent'))
        else:
            # A watch-limit failure exits without producing event output.
            binary = tmp_path / 'inotifywait'
            binary.write_text('#!/bin/sh\necho "No space left on device" >&2\nexit 1\n')
            binary.chmod(0o700)
            monkeypatch.setattr(graphwatch, 'INOTIFYWAIT', str(binary))
    baseline = tmp_path / 'existing.md'
    baseline.write_text('baseline')
    watcher = graphwatch.GraphWatch([tmp_path])
    watcher.start()
    try:
        watcher.start()  # Idempotent.
        time.sleep(0.2)
        assert watcher.changes() == {'added': [], 'removed': [], 'modified': []}
        path = tmp_path / 'a file.md'
        assert not watcher.exists(path)
        path.write_text('one')
        wait_changes(watcher, added=path)
        assert watcher.exists(path)
        path.write_text('modified contents')
        wait_changes(watcher, modified=path)
        moved = tmp_path / 'renamed.md'
        path.rename(moved)
        wait_changes(watcher, removed=path, added=moved)
        assert not watcher.exists(path)
        moved.unlink()
        wait_changes(watcher, removed=moved)
        assert not watcher.exists(moved)
    finally:
        watcher.stop()
        watcher.stop()
    assert watcher._process is None
    assert watcher._thread is None


def test_excluded_subtrees_and_source_scan(tmp_path):
    for name in graphwatch.EXCLUDED:
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'ignored.py').write_text('pass')
    source = tmp_path / 'visible.py'
    source.write_text('pass')
    (tmp_path / 'asset.bin').write_bytes(b'asset')
    watcher = graphwatch.GraphWatch([tmp_path])
    assert set(watcher._scan()) == {str(source)}
    for name in graphwatch.EXCLUDED:
        watcher._event(f'CREATE {tmp_path / name / "ignored.py"}\n')
    assert not any(watcher.changes().values())


def test_deduplication_queue_cap_and_drain(tmp_path):
    watcher = graphwatch.GraphWatch([tmp_path])
    path = str(tmp_path / 'new.md')
    watcher._event(f'CREATE {path}\n')
    watcher._event(f'CLOSE_WRITE,CLOSE {path}\n')
    assert watcher.changes() == {'added': [path], 'removed': [], 'modified': []}
    assert not any(watcher.changes().values())
    for index in range(10_010):
        watcher._record(str(tmp_path / f'{index}.md'), 'added')
    changes = watcher.changes()
    assert len(changes['added']) == 10_000
    assert str(tmp_path / '0.md') not in changes['added']


def test_exists_cache_expiry(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(graphwatch.time, 'monotonic', lambda: now[0])
    watcher = graphwatch.GraphWatch([tmp_path])
    path = tmp_path / 'cached.md'
    assert not watcher.exists(path)
    path.write_text('new')
    assert not watcher.exists(path)
    now[0] += 2.1
    assert watcher.exists(path)


def test_default_discovery(tmp_path, monkeypatch):
    import graphdata
    vault, checkout = tmp_path / 'vault', tmp_path / 'checkout'
    monkeypatch.setattr(graphdata, 'VAULT', vault)
    monkeypatch.setattr(graphdata, 'discover_checkouts', lambda: [checkout], raising=False)
    assert set(graphwatch.GraphWatch().roots) == {str(vault), str(checkout)}


def test_shallow_watch_new_directory(tmp_path):
    watcher = graphwatch.GraphWatch([tmp_path], recursive=False)
    watcher.start()
    try:
        time.sleep(.2)
        child = tmp_path / 'new'
        child.mkdir()
        path = child / 'new.py'
        path.write_text('pass')
        wait_changes(watcher, added=path)
        time.sleep(.2)
        path.write_text('changed')
        wait_changes(watcher, modified=path)
        path.unlink()
        wait_changes(watcher, removed=path)
    finally:
        watcher.stop()


def test_shallow_move_never_walks_nested_lane(tmp_path, monkeypatch):
    lane = tmp_path / 'new-lane'
    source = lane / 'Source'
    source.mkdir(parents=True)
    (source / 'nested.py').write_text('pass')
    (lane / 'root.py').write_text('pass')
    watcher = graphwatch.GraphWatch([tmp_path], recursive=False)
    walked = []
    real_walk = os.walk
    def walk(path):
        for entry in real_walk(path):
            walked.append(entry[0])
            yield entry
    monkeypatch.setattr(graphwatch.os, 'walk', walk)
    watcher._event(f'MOVED_TO,ISDIR {lane}\n')
    assert walked == [str(lane)]
    assert watcher.changes()['added'] == [str(lane / 'root.py')]


def test_start_never_waits_for_fallback_scan(tmp_path, monkeypatch):
    import threading
    entered, release = threading.Event(), threading.Event()
    monkeypatch.setattr(graphwatch, 'INOTIFYWAIT', str(tmp_path / 'missing'))
    watcher = graphwatch.GraphWatch([tmp_path])
    def slow_scan():
        entered.set()
        release.wait(2)
        return {}
    monkeypatch.setattr(watcher, '_scan', slow_scan)
    started = time.monotonic()
    watcher.start()
    try:
        assert time.monotonic() - started < .5
        assert entered.wait(1)
    finally:
        release.set()
        watcher.stop()
