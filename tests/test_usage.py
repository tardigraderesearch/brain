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


def test_available_windows_never_borrow_reset():
    fixture = """GEMINI MODELS
Weekly Limit Remaining 72.34%
Refreshes in 3d 2h 11m
Five Hour Limit Remaining 100%
Quota available
CLAUDE AND GPT MODELS
Weekly Limit Remaining 65.21%
Refreshes in 2d 4h 8m
Five Hour Limit Remaining 100%
Quota available"""
    data = parse(fixture, 1000)
    assert data['pools']['gemini'] == dict(weekly_left=72.34, weekly_resets_at=1000+3*86400+2*3600+11*60, five_hour_left=100, five_hour_resets_at=None)
    assert data['pools']['claude_gpt']['five_hour_resets_at'] is None
    import pytest
    with pytest.raises(ValueError):
        parse(fixture.replace('Refreshes in 3d 2h 11m',''),1000)
    with pytest.raises(ValueError):
        parse(fixture.replace('100%', '99%'),1000)


def native_receipt():
    return dict(status='SUCCESS', num_turns=0,
                usage=dict(input_tokens=0,output_tokens=0,thinking_tokens=0,cache_read_tokens=0,total_tokens=0),
                command=dict(name='usage',data=dict(groups=[
                    dict(name='Gemini Models',buckets=[
                        dict(id='gemini-weekly',name='Weekly Limit Remaining',window='weekly',remaining_fraction=.723456789,reset_time='2030-01-02T12:00:00Z'),
                        dict(id='gemini-5h',name='Five Hour Limit Remaining',window='5h',remaining_fraction=1,reset_time='2030-01-01T14:00:00Z')]),
                    dict(name='Claude and GPT models',buckets=[
                        dict(id='3p-weekly',name='Weekly Limit Remaining',window='weekly',remaining_fraction=.65212345,reset_time='2030-01-03T10:00:00Z'),
                        dict(id='3p-5h',name='Five Hour Limit Remaining',window='5h',remaining_fraction=1)])])))


def test_native_exact_values_and_null():
    from tools.agy_usage_refresh import parse_native
    data = parse_native(native_receipt(),1000)
    p = data['pools']
    assert p['gemini']['weekly_left'] == .723456789*100
    assert p['gemini']['five_hour_left'] == 100
    assert p['gemini']['five_hour_resets_at'] is not None
    assert p['claude_gpt']['weekly_left'] == .65212345*100
    assert p['claude_gpt']['five_hour_resets_at'] is None


def test_native_rejects_inference_and_partial_data():
    import pytest
    from tools.agy_usage_refresh import parse_native
    for change in ('tokens','turns','missing','duplicate','badreset'):
        data=native_receipt()
        if change=='tokens': data['usage']['input_tokens']=1
        if change=='turns': data['num_turns']=1
        buckets=data['command']['data']['groups'][0]['buckets']
        if change=='missing': buckets.pop()
        if change=='duplicate': buckets.append(buckets[0])
        if change=='badreset': buckets[0]['reset_time']=None
        with pytest.raises(ValueError): parse_native(data,1000)


def test_native_atomic_refresh_preserves_previous_on_failure(tmp_path):
    import subprocess
    from unittest.mock import Mock
    import pytest
    from tools.agy_usage_refresh import refresh
    run=Mock(return_value=subprocess.CompletedProcess([],0,json.dumps(native_receipt()),''))
    assert refresh(tmp_path,run,1000)
    run.assert_called_once_with(['agy','usage','--json'],check=True,capture_output=True,text=True,timeout=20)
    path=tmp_path/'.hermes/state/agy-usage.json'
    before=path.read_bytes()
    assert json.loads(before)['set_at']==1000
    run.return_value=subprocess.CompletedProcess([],0,'{"status":"SUCCESS"}','')
    with pytest.raises(ValueError): refresh(tmp_path,run,1100)
    assert path.read_bytes()==before
    run.side_effect=subprocess.TimeoutExpired('agy',20)
    with pytest.raises(subprocess.TimeoutExpired): refresh(tmp_path,run,1200)
    assert path.read_bytes()==before


def test_shell_capture_rejects_pane_argument(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path
    monkeypatch.setenv('HOME', str(tmp_path))
    script=str(Path(__file__).resolve().parents[1]/'tools/agy_usage_capture.sh')
    assert subprocess.run([script,'--pane','%11']).returncode==2
    assert not (tmp_path/'.hermes').exists()
