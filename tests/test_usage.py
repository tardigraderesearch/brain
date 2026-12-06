import json
from unittest.mock import patch
from usage import Usage, tail
from tools.agy_usage_parse import parse


def sweep(home):
    path = home / '.hermes/state/claude-usage.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(t=1000, week_used=74, reset_in_h=9.2, five_hour=22,
                                    five_hour_resets_at=5000, codex_week_used=80,
                                    codex_reset_in_h=117.5, codex_age_min=35)) + '\n')
    return path


def test_windows_and_fresh_codex(tmp_path):
    sweep(tmp_path)
    path = tmp_path / '.codex/sessions/2026/11/30/rollout-test.jsonl'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(timestamp=1100, payload=dict(rate_limits=dict(
        primary=dict(used_percent=85, resets_at=4700, window_minutes=300),
        secondary=dict(used_percent=40, resets_at=9000, window_minutes=10080))))) + '\n')
    result = Usage(tmp_path).poll(1100)
    assert result['claude'] == {'weekly': {'left': 26, 'resets_at': 34120}, 'five_hour': {'left': 78, 'resets_at': 5000}}
    assert result['codex'] == {'weekly': {'left': 60, 'resets_at': 9000}, 'five_hour': {'left': 15, 'resets_at': 4700}}
    assert result['updated_s_ago'] == 100


def test_cache_and_partial_write(tmp_path):
    path = sweep(tmp_path)
    reader = Usage(tmp_path)
    with patch('usage.time.monotonic', return_value=0):
        assert reader.poll(1000)['claude']['weekly']['left'] == 26
    with path.open('a') as stream:
        stream.write('{"t": 1010, "week_used": 91}\n{"t":')
    with patch('usage.time.monotonic', return_value=29):
        assert reader.poll(1010)['claude']['weekly']['left'] == 26
    with patch('usage.time.monotonic', return_value=30):
        assert reader.poll(1010)['claude']['weekly']['left'] == 9


def test_capture_fixture_and_panel_data(tmp_path):
    fixture = '''GEMINI MODELS
Weekly Limit Remaining
 [██░░] 13.93%
 Refreshes in 5d 7h 58m
 Five Hour Limit Remaining
 [███] 99.99%
 Refreshes in 4h 58m
CLAUDE AND GPT MODELS
Weekly Limit Remaining
 [██] 50.00%
 Refreshes in 6d 20h 17m
 Five Hour Limit Remaining
 [░░] 0.00%
 Refreshes in 1h 17m'''
    data = parse(fixture, 1000)
    assert data['pools']['gemini'] == dict(weekly_left=13.93, weekly_resets_at=1000+5*86400+7*3600+58*60, five_hour_left=99.99, five_hour_resets_at=1000+4*3600+58*60)
    assert data['pools']['claude_gpt'] == dict(weekly_left=50, weekly_resets_at=1000+6*86400+20*3600+17*60, five_hour_left=0, five_hour_resets_at=1000+3600+17*60)
    path = tmp_path / '.hermes/state/agy-usage.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))
    agy = Usage(tmp_path).poll(9000)['agy']
    assert agy['age_s'] == 8000
    assert agy['pools']['gemini']['weekly'] == {'left': 13.93, 'resets_at': data['pools']['gemini']['weekly_resets_at']}
    assert agy['pools']['claude_gpt']['five_hour']['left'] == 0


def test_bounded_tail(tmp_path):
    path = tmp_path / 'tail'
    path.write_text('x' * 1000 + '\n{"ok": true}\n')
    assert tail(path, 32) == ['{"ok": true}']


def test_capture_skips_busy_pane(tmp_path, monkeypatch):
    import os
    import subprocess
    from pathlib import Path
    fake = tmp_path / 'tmux'
    log = tmp_path / 'calls'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$CALLS"\nprintf "working\\nesc to cancel\\n"\n')
    fake.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    monkeypatch.setenv('CALLS', str(log))
    monkeypatch.setenv('BRAIN_AGY_TMUX_SESSION', 'demo-agy')
    subprocess.run([str(Path(__file__).resolve().parents[1] / 'tools/agy_usage_capture.sh')], check=True)
    assert log.read_text().splitlines() == ['capture-pane -p -t demo-agy']
