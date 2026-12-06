import json
import sqlite3
from schedules import Schedules, simple_next, schedule_label
from mission import Mission


def test_cache_and_hermes(tmp_path):
    path = tmp_path / '.hermes/cron'
    path.mkdir(parents=True)
    (path / 'jobs.json').write_text(json.dumps({'jobs': [dict(id='a', name='Report', enabled=True,
        schedule={'expr': '0 6 * * *'}, next_run_at='2026-12-01T06:00:00-07:00', last_status='failed'),
        dict(id='b', enabled=False, schedule={'expr': '*/15 * * * *'}, next_run_at='2026-12-01T06:00:00-07:00')]}))
    calls = []
    def run(args, **kw):
        calls.append(args)
        return (0, '[]') if 'list-timers' in args else (1, '')
    s = Schedules(tmp_path, run)
    s.refresh(100)
    s.refresh(129)
    assert len(calls) == 2
    assert s.data['rows'][0]['schedule'] == '06:00'
    assert s.data['rows'][0]['status'] == 'failed'
    assert s.data['rows'][1]['next'] is None
    s.refresh(130)
    assert len(calls) == 3
    s.refresh(160)
    assert len(calls) == 5


def test_system_status_and_filter(tmp_path):
    def run(args, **kw):
        if 'list-timers' in args:
            return 0, json.dumps([dict(unit='brain-guard.timer', activates='brain-guard.service', next=200000000, last=100000000),
                                  dict(unit='unrelated.timer')])
        return 0, ('Id=brain-guard.timer\nTimersMonotonic={ OnUnitActiveUSec=20s ; next_elapse=1min }\n'
                   'TimersMonotonic={ OnBootUSec=1min ; next_elapse=1min }\n\n'
                   'Id=brain-guard.service\nSubState=running\nResult=exit-code\n')
    rows = Schedules(tmp_path, run).system()
    assert len(rows) == 1
    assert rows[0]['schedule'] == 'every 20s'
    assert rows[0]['running'] and rows[0]['status'] == 'failed'


def test_agy_active_cancelled_and_old_timer(tmp_path):
    root = tmp_path / '.gemini/antigravity-cli'
    (root / 'conversations').mkdir(parents=True)
    with sqlite3.connect(root / 'conversation_summaries.db') as c:
        c.execute('CREATE TABLE conversation_summaries (conversation_id, agent_name, killed, last_modified_time)')
        c.execute("INSERT INTO conversation_summaries VALUES ('abc', 'Neon', 0, 100)")
    command = b'Cron: */15 * * * *, Prompt: Watchdog'
    payload = bytes([34, len(command)]) + command
    with sqlite3.connect(root / 'conversations/abc.db') as c:
        c.execute('CREATE TABLE steps (idx INTEGER PRIMARY KEY,status,task_details)')
        c.executemany('INSERT INTO steps VALUES (?,?,?)', [(1,2,payload),(1100,3,payload),(1101,2,payload)])
    rows = Schedules(tmp_path, None).agy(100)
    assert len(rows) == 2 and rows[0]['id'].endswith(':1101')
    assert rows[1]['id'].endswith(':1')
    assert rows[0]['estimated'] and rows[0]['status'] == 'unknown'


def test_queue_every_entry_no_lane_required(tmp_path):
    m = Mission(home=tmp_path)
    m.machine = dict(t=100, budget={'free_ram': 13}, rows=[
        dict(state=state, name='same', kind='build', prio=1, ram_gb=28, vram_gb=0, seconds=12)
        for state in ['RUN', 'WAIT', 'WAIT']])
    rows = m.snapshot(110)['worktrees']
    assert [r['column'] for r in rows] == ['working', 'queued', 'queued']
    assert [r['admission']['position'] for r in rows] == [1, 1, 2]
    assert len({r['id'] for r in rows}) == 3


def test_default_model_and_execution_last(tmp_path):
    root = tmp_path / '.hermes/cron'
    root.mkdir(parents=True)
    (root.parent / 'config.yaml').write_text('model:\n  default: opus\n  provider: claude-direct\n')
    (root / 'jobs.json').write_text(json.dumps({'jobs': [dict(id='report', schedule={'expr': '0 6 * * *'})]}))
    with sqlite3.connect(root / 'executions.db') as db:
        db.execute('CREATE TABLE executions (job_id, finished_at, started_at, claimed_at, status)')
        db.execute("INSERT INTO executions VALUES ('report','2026-11-30T06:01:00-07:00',NULL,NULL,'completed')")
    row = Schedules(tmp_path, None).hermes()[0]
    assert (row['provider'], row['model']) == ('claude-direct', 'opus')
    assert row['last'] and row['status'] == 'ok'


def test_lane_admission_only_one_card(tmp_path):
    m = Mission(home=tmp_path)
    m.worktree_paths = [tmp_path / 'bodymem1']
    for state, column in [('RUN', 'working'), ('WAIT', 'queued')]:
        m.machine = dict(rows=[dict(name='bodymem1', state=state, kind='build')])
        snap = m.snapshot(100)
        assert len(snap['worktrees']) == 1
        assert snap['worktrees'][0]['column'] == column
        assert [c['id'] for c in snap['columns']] == ['queued', 'working', 'waiting']
