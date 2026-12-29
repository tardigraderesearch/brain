import os
import sqlite3
from datetime import datetime, timezone

from collectors.antigravity_app import collect
from collectors.agy import Collector


def test_desktop_swarm(tmp_path):
    now = 1796755200
    root = tmp_path / '.gemini/antigravity'
    root.mkdir(parents=True)
    proc = tmp_path / 'proc'
    for pid, parent, args in [(100, 1, ['/opt/antigravity --ozone-platform=wayland']),
                              (101, 100, ['/opt/resources/bin/language_server', '--standalone', '--override_ide_name', 'antigravity'])]:
        path = proc / str(pid)
        path.mkdir(parents=True)
        (path / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in args) + b'\0')
        (path / 'stat').write_text(f'{pid} (process) S {parent} 0 0')
    db = sqlite3.connect(root / 'conversation_summaries.db')
    db.execute('CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT, agent_name TEXT, parent_conversation_id TEXT, last_modified_time TEXT, status TEXT, not_fully_idle INTEGER, killed INTEGER, workspace_uris TEXT, model TEXT, source TEXT)')
    stamp = datetime.fromtimestamp(now - 10, timezone.utc).isoformat()
    db.executemany('INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?,?)', [
        ('main', 'Orchestrator', '', '', stamp, 'CASCADE_RUN_STATUS_RUNNING', 1, 0, '[]', 'Gemini', ''),
        ('worker1', '', 'fitter', 'main', stamp, 'CASCADE_RUN_STATUS_IDLE', 0, 0, '[]', '', ''),
        ('worker2', '', 'monitor', 'main', stamp, 'CASCADE_RUN_STATUS_RUNNING', 1, 0, '[]', '', ''),
        ('old', 'Old', '', '', '2020-01-01T00:00:00+00:00', 'CASCADE_RUN_STATUS_IDLE', 0, 0, '[]', '', ''),
        ('cli', 'CLI', '', '', stamp, 'CASCADE_RUN_STATUS_RUNNING', 1, 0, '[]', '', 'CORTEX_TRAJECTORY_SOURCE_CLI'),
    ])
    db.commit()
    db.close()
    rows = collect(tmp_path, proc, now)
    agents = {r['id']: r for r in rows if r['kind'] == 'antigravity'}
    assert len(agents) == 4
    assert agents['antigravity-app:main']['parent'] == 'antigravity-app'
    assert agents['antigravity-app:main']['label'] == 'Orchestrator'
    assert agents['antigravity-app:main']['model'] == 'Gemini'
    assert agents['antigravity-app:worker1']['parent'] == 'antigravity-app:main'
    assert agents['antigravity-app:worker2']['parent'] == 'antigravity-app:main'
    assert agents['antigravity-app:worker1']['status'] == 'working'
    assert agents['antigravity-app:worker2']['status'] == 'working'
    collector = Collector(tmp_path)
    collector.proc = proc
    assert len([r for r in collector.poll(now)['agents'] if r.get('kind') == 'antigravity']) == 4
    os.remove(proc / '101/cmdline')
    assert collect(tmp_path, proc, now) == []


def test_cli_swarm_tree_and_process_match(tmp_path):
    now = 1796755200
    root = tmp_path / '.gemini/antigravity'
    root.mkdir(parents=True)
    proc = tmp_path / 'proc'
    for pid, parent, args in [(100, 1, ['/opt/antigravity']),
                              (101, 100, ['/opt/language_server', '--override_ide_name', 'antigravity'])]:
        path = proc / str(pid)
        path.mkdir(parents=True)
        (path / 'cmdline').write_bytes(b'\0'.join(a.encode() for a in args) + b'\0')
        (path / 'stat').write_text(f'{pid} (process) S {parent} 0 0')
    db = sqlite3.connect(root / 'conversation_summaries.db')
    db.execute('CREATE TABLE conversation_summaries (conversation_id TEXT, preview TEXT, agent_name TEXT, parent_conversation_id TEXT, last_modified_time TEXT, status TEXT, not_fully_idle INTEGER, killed INTEGER, workspace_uris TEXT, source TEXT)')
    stamp = lambda age: datetime.fromtimestamp(now - age, timezone.utc).isoformat()
    source = 'CORTEX_TRAJECTORY_SOURCE_CLI'
    db.executemany('INSERT INTO conversation_summaries VALUES (?,?,?,?,?,?,?,?,?,?)', [
        ('root', 'You are demo coordinator\nOther text', '', '', stamp(8000), 'CASCADE_RUN_STATUS_IDLE', 0, 0, '["file:///work"]', source),
        ('worker', '', 'harness', 'root', stamp(30), 'CASCADE_RUN_STATUS_IDLE', 0, 0, '[]', source),
        ('quiet', '', 'fitter', 'root', stamp(2000), 'CASCADE_RUN_STATUS_IDLE', 0, 0, '[]', source),
        ('old', '', 'old', '', stamp(7300), 'CASCADE_RUN_STATUS_RUNNING', 1, 0, '[]', source),
    ])
    db.commit()
    db.close()
    agents = [dict(id='agy:pid:42', family='agy', pid=42, cwd='/work')]
    rows = {r['id']: r for r in collect(tmp_path, proc, now, agents)}
    assert rows['antigravity-app:root']['label'] == 'demo coordinator'
    assert rows['antigravity-app:root']['parent'] == 'agy:pid:42'
    assert rows['antigravity-app:worker']['parent'] == 'antigravity-app:root'
    assert rows['antigravity-app:worker']['label'] == 'harness'
    assert rows['antigravity-app:worker']['status'] == 'working'
    assert rows['antigravity-app:quiet']['status'] == 'idle'
    assert 'antigravity-app:old' not in rows
    assert {r['id']: r for r in collect(tmp_path, proc, now)}['antigravity-app:root']['parent'] == 'antigravity-app'
