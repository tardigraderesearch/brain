import json
from datetime import datetime
from zoneinfo import ZoneInfo
from unittest.mock import Mock
import pytest
from tools.claude_usage_refresh import parse, refresh, idle
from usage import Usage

NOW=int(datetime(2030,1,1,7,16,tzinfo=ZoneInfo('UTC')).timestamp())
RESET=int(datetime(2030,1,8,4,tzinfo=ZoneInfo('UTC')).timestamp())
FIXTURE="""Settings  Status   Config   Usage   Stats

  Current week (all models) · Up to 2x
  ┃                                                  0% used
  Resets Jan 8, 2030, 4am (UTC) · day 1 of 7

  Current week (Fable)
  ┃                                                  0% used
  Resets Jan 8, 2030, 4am (UTC)

  What's contributing to your usage?"""


def test_ui_current_exact_weekly_and_unknown_session():
    data=parse(FIXTURE,NOW)
    assert data==dict(set_at=NOW,source='claude_usage_ui',windows={
        'weekly':dict(left=100,resets_at=RESET),'fable':dict(left=100,resets_at=RESET)})
    with pytest.raises(ValueError):
        parse(FIXTURE.replace('Resets Jan 8, 2030, 4am (UTC) · day 1 of 7',''),NOW)
    with pytest.raises(ValueError):
        parse(FIXTURE.replace('Settings  Status   Config   Usage   Stats',''),NOW)


def test_direct_receipt_keeps_history_and_other_telemetry(tmp_path):
    state=tmp_path/'.hermes/state';state.mkdir(parents=True)
    history=state/'claude-usage.jsonl'
    old=dict(t=NOW-100,week_used=64,reset_in_h=89,five_hour=80,five_hour_resets_at=NOW+100,
             codex_week_used=20,codex_reset_in_h=8,free_home_gb=42,free_data_gb=60)
    history.write_text(json.dumps(old)+'\n')
    before=history.read_bytes()
    assert refresh(tmp_path,Mock(return_value=parse(FIXTURE,NOW)))
    result=Usage(tmp_path).poll(NOW+1)
    assert result['claude']['weekly']==dict(left=100,resets_at=RESET)
    assert result['claude']['five_hour']==dict(left=None,resets_at=None)
    assert result['claude']['fable']==dict(left=100,resets_at=RESET)
    assert result['claude_direct']['age_s']==1
    assert result['codex']['weekly']['left']==80
    assert result['disk']==dict(home_gb=42,data_gb=60)
    assert result['updated_s_ago']==101 and history.read_bytes()==before
    with pytest.raises(ValueError):
        refresh(tmp_path,Mock(side_effect=ValueError()))
    assert Usage(tmp_path).poll(NOW+1)['claude']['weekly']['left']==100
    history.write_text(json.dumps(dict(old,t=NOW+2,week_used=5))+'\n')
    assert Usage(tmp_path).poll(NOW+3)['claude']['weekly']['left']==95


def test_idle_rejects_pending_input_and_other_worker(monkeypatch):
    import tools.claude_usage_refresh as m
    monkeypatch.setattr(m,'pane_info',lambda p:'demo-quota %50 claude 0 0')
    assert idle('────\n❯ \n────\n  auto mode on\n','%50','demo-quota')
    assert not idle('────\n❯ pending\n────\n  auto mode on\n','%50','demo-quota')
    monkeypatch.setattr(m,'pane_info',lambda p:'other-worker %50 claude 0 0')
    assert not idle('────\n❯ \n────\n  auto mode on\n','%50','demo-quota')


def test_busy_or_changed_reserved_pane_never_sends_keys(monkeypatch):
    import tools.claude_usage_refresh as m
    monkeypatch.setattr(m,'target',lambda session:'%50')
    monkeypatch.setattr(m,'pane_info',lambda p:'demo-quota %50 claude 0 0')
    command=Mock()
    monkeypatch.setattr(m,'tmux',command)
    monkeypatch.setattr(m,'capture',lambda p:'────\n❯ pending\n────\n  auto mode on\n')
    with pytest.raises(ValueError): m.read_overlay('demo-quota')
    command.assert_not_called()
    monkeypatch.setattr(m,'capture',Mock(side_effect=['────\n❯ \n────\n  auto mode on\n',
                                                     '────\n❯ pending\n────\n  auto mode on\n']))
    monkeypatch.setattr(m.time,'sleep',lambda n:None)
    with pytest.raises(ValueError): m.read_overlay('demo-quota')
    command.assert_not_called()


def test_invalid_session_never_reads_tmux_or_writes(tmp_path, monkeypatch):
    import tools.claude_usage_refresh as m
    command=Mock()
    monkeypatch.setattr(m,'tmux',command)
    with pytest.raises(ValueError): m.refresh(tmp_path,session='unsafe session')
    command.assert_not_called()
    assert not (tmp_path/'.hermes').exists()
