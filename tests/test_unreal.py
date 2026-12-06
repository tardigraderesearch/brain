"""Unreal detection uses fake proc directories, never real editor processes."""
import pytest

import unreal


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    unreal._cache.clear()
    monkeypatch.setattr(unreal, 'LIVE_EDITOR', tmp_path / 'LIVE_EDITOR')
    yield
    unreal._cache.clear()


def process(root, pid, *args):
    directory = root / str(pid)
    directory.mkdir(parents=True)
    (directory / 'cmdline').write_bytes(b'\0'.join(arg.encode() for arg in args) + b'\0')


@pytest.mark.parametrize('args', [
    ('/engine/UnrealEditor', '-game'),
    ('/engine/UnrealEditor-Cmd', '-ExecCmds=Automation RunTests Smoke'),
    ('UnrealEditor', '-PIE'),
    ('UnrealEditor', 'offscreen_pie'),
    ('UnrealEditor-Cmd', 'playtest_smoke'),
    ('/bin/bash', '/tools/offscreen_pie.sh'),
    ('/tools/playtest_smoke.sh',),
])
def test_running(tmp_path, args):
    process(tmp_path, 123, *args)
    assert unreal.unreal_test_running(tmp_path) is True


@pytest.mark.parametrize('args', [
    ('UnrealEditor', '/project/game.uproject'),
    ('python3', '-game'),
    ('UnrealEditor', '-gameplay'),
    ('OtherUnrealEditor', '-PIE'),
    (),
])
def test_not_running(tmp_path, args):
    process(tmp_path, 123, *args)
    assert unreal.unreal_test_running(tmp_path) is False


def test_missing_and_unreadable_processes(tmp_path):
    (tmp_path / '123').mkdir()
    process(tmp_path, 'not-a-pid', 'UnrealEditor', '-game')
    assert unreal.unreal_test_running(tmp_path) is False
    assert unreal.unreal_test_running(tmp_path / 'absent') is False


def test_live_editor(tmp_path):
    unreal.LIVE_EDITOR.touch()
    assert unreal.unreal_test_running(tmp_path / 'absent') is True


def test_cache_expiry_and_root_isolation(tmp_path, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(unreal.time, 'monotonic', lambda: now[0])
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    assert unreal.unreal_test_running(first) is False
    process(first, 123, 'UnrealEditor', '-game')
    process(second, 456, 'UnrealEditor-Cmd', '-PIE')
    assert unreal.unreal_test_running(first) is False
    assert unreal.unreal_test_running(second) is True
    now[0] += 2.1
    assert unreal.unreal_test_running(first) is True
