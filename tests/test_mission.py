import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mission  # noqa: E402

NOW = 1796101000.
ADMIT = """budget {"total": 91.9, "reserved": 56.0, "free_ram": 11.3, "vram_used": 4.9, "vram_reserved": 23.0, "free_vram": 1.4}
RUN  move1       render-worker      prio 0  res   40/23.0V cap  50  now  14.2 peak  14.2    59s  /x/worktrees/move1/tools/sim_run.sh /Game/D
WAIT talk1       build              prio 2  res   16/ 0.0V     50s  need 16 GB RAM/0 GB VRAM, free 11.3/1.4
"""
REVIEW = """Terrain1 — **MERGE AFTER FIXES**: the gate can hide stalls.
Move1 — **MERGE**: fine.
Talk1 — **DO NOT MERGE**: no commits or hand-back are present.

## Terrain1 — MERGE AFTER FIXES

**BLOCKER — The smoke gate discards the first second.**
**SHOULD-FIX — not mandatory.**
"""


def home(tmp_path):
    worktrees = tmp_path / 'Projects/worktrees'
    for name in ('move1', 'terrain1', 'talk1', 'quiet1', 'done1', 'tools0-pre-review-backup-1'):
        (worktrees / name).mkdir(parents=True)
    (tmp_path / 'Projects/trunk').mkdir(parents=True)
    briefs = tmp_path / 'Projects/command/worktrees'
    briefs.mkdir(parents=True)
    (briefs / 'briefs-move1-1.md').write_text('# move1 — step 1: aim facing\n\nbody\n')
    (briefs / 'briefs-terrain1-2.md').write_text('Read common-rules first.\nYOUR JOB in this lane (terrain1): stop the 4K stutter.\n')
    (briefs / 'briefs-terrain1-1.md').write_text('# older\n')
    os.utime(briefs / 'briefs-terrain1-1.md', (NOW - 9000, NOW - 9000))
    questions = tmp_path / 'Projects/command/questions'
    questions.mkdir(parents=True)
    (questions / 'gpt-lane-review.md').write_text(REVIEW)
    os.utime(questions / 'gpt-lane-review.md', (NOW - 3600, NOW - 3600))
    (questions / 'q-terrain1.md').write_text('# terrain1 — causes of the stutter\n\nFirst finding here.\n\n'
                                              '## Fork for user\n1. **Hand control** over early?\n2. Keep ecology?\n\n## Numbers\n- not an ask\n')
    os.utime(questions / 'q-terrain1.md', (NOW - 1800, NOW - 1800))
    (questions / 'q-talk1.md').write_text('')
    watch = tmp_path / 'Documents/notes/state'
    watch.mkdir(parents=True)
    (watch / 'watch.log').write_text('2026-11-30 21:48 sound1 LANE_DONE; move1 render running\ngarbage\n')
    state = tmp_path / '.hermes/state'
    state.mkdir(parents=True)
    rows = [dict(t=NOW - 3 * 3600, week_used=70.0, codex_week_used=50.0),
            dict(t=NOW - 3600, week_used=74.0, codex_week_used=51.0),
            dict(t=NOW - 600, week_used=76.0, codex_week_used=51.5)]
    (state / 'claude-usage.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    return tmp_path


def fake_run(tmp_path):
    worktrees = tmp_path / 'Projects/worktrees'
    calls = []
    def run(argv, timeout=10, cwd=None):
        calls.append(argv)
        if argv[0].endswith('admit'):
            return 0, ADMIT
        if argv[:2] == ['git', '-C']:
            path, args = Path(argv[2]), argv[3:]
            name = path.name
            if args[0] == 'rev-parse':
                return 0, f'lane/{name}\n' if path.parent == worktrees else 'review\n'
            if args[0] == 'log' and args[1] == '-n':
                if name == 'terrain1':
                    return 0, f'{"a" * 40}\x1f{NOW - 600:.0f}\x1fContinent: covers on a worker\n{"b" * 40}\x1f{NOW - 7200:.0f}\x1fSmoke receipts\n'
                if name == 'move1':
                    return 0, f'{"c" * 40}\x1f{NOW - 9000:.0f}\x1fmove1: aim\n'
                return 0, ''
            if args[0] == 'log':
                return 0, f'{"d" * 40}\x1f{NOW - 99999:.0f}\x1fROADMAP polish\n'
            if args[0] == 'reflog':
                return 0, ('commit: done1 work\nbranch: Created from review\n' if name == 'done1'
                           else 'branch: Created from review\n')
        if 'btrfs' in argv:
            return 0, 'Total   Exclusive  Set shared  Filename\n687000000000 1803886264 581000000000 ' + argv[-1] + '\n'
        return 1, ''
    return run, calls


def build(tmp_path):
    root = home(tmp_path)
    run, calls = fake_run(root)
    m = mission.Mission(home=root, run=run, proc=root / 'proc', admit_cmd=root / 'bin/admit')
    m.refresh(NOW)
    return m, calls


def test_board_columns_verdicts_and_backup_worktrees_skipped(tmp_path):
    m, _calls = build(tmp_path)
    worktrees = tmp_path / 'Projects/worktrees'
    agents = [dict(id='claude:x', family='claude', model='claude-opus-5-5', lane_id=str(worktrees / 'move1'),
                   state='working', action='Editing aim.cpp', last_evidence=NOW - 5, parent=None)]
    snap = m.snapshot(NOW, agents, [], [], {})
    cards = {c['id']: c for c in snap['worktrees']}
    assert 'tools0-pre-review-backup-1' not in cards
    assert [c['id'] for c in snap['columns']] == list(mission.COLUMNS)
    assert cards['move1']['column'] == 'working'                    # worker beats a MERGE verdict
    assert cards['move1']['agent']['model'] == 'claude-opus-5-5'
    assert cards['move1']['task'] == 'move1 — step 1: aim facing'
    assert cards['talk1']['column'] == 'queued' and 'need 16 GB' in cards['talk1']['why']
    assert cards['terrain1']['column'] == 'waiting'
    assert cards['terrain1']['task'] == 'stop the 4K stutter.'       # newest brief, boilerplate skipped
    assert cards['terrain1']['verdict']['blockers'] == 1
    assert cards['terrain1']['verdict']['stale']                     # a commit landed after the review
    assert cards['terrain1']['ahead'] == 2
    assert cards['terrain1']['handback']['asks'] == ['Hand control over early?', 'Keep ecology?']
    assert cards['done1']['column'] == 'merged'
    assert cards['quiet1']['column'] == 'queued'
    assert cards['talk1']['handback']['empty']


def test_merge_ready_needs_and_log(tmp_path):
    m, _calls = build(tmp_path)
    pins = [dict(id='job:1', t=NOW - 60, kind='job', text='Native viewer · Acceptance failed', agent_id='gpt:job:1',
                 lane_id='/workspace/brain')]
    receipts = [dict(id='git:x', t=NOW - 30, kind='git', level='ok', text='Landed on review · tip', new='e' * 40)]
    m.machine = dict(m.machine, rows=[])          # no gate job: the MERGE verdict decides
    snap = m.snapshot(NOW, [], receipts, pins, {})
    cards = {c['id']: c for c in snap['worktrees']}
    assert cards['move1']['column'] == 'merge-ready'
    texts = [n['text'] for n in snap['needs']]
    assert texts[0].startswith(('talk1: DO NOT MERGE', 'Native viewer'))       # failures first
    assert 'terrain1: MERGE AFTER FIXES · 1 blocker (older than last commit)' in texts
    assert 'terrain1 asks: Hand control over early?' in texts
    assert not any(t.startswith('move1') for t in texts)
    log = [e['text'] for e in snap['log']]
    assert log[0] == 'Landed on review · tip'
    assert 'Committed on terrain1 · Continent: covers on a worker' in log
    assert any(e.startswith('Command watch · sound1 LANE_DONE') for e in log)
    assert any(e.startswith('Lane review written') for e in log)
    assert [e['t'] for e in snap['log']] == sorted((e['t'] for e in snap['log']), reverse=True)


def test_machine_cost_and_tokens(tmp_path):
    m, _calls = build(tmp_path)
    agents = [dict(id='gpt:a', family='gpt', model='gpt-6-astra', tokens={'in': 100, 'out': 5, 'cache_read': 900}),
              dict(id='claude:b', family='claude', tokens=None)]
    usage = dict(claude=dict(week_used=76.0, reset_in_h=4.0), codex=dict(week_used=51.5, reset_in_h=100.0))
    snap = m.snapshot(NOW, agents, [], [], usage)
    machine = snap['machine']
    assert machine['budget']['free_ram'] == 11.3
    assert [(r['state'], r['name']) for r in machine['rows']] == [('RUN', 'move1'), ('WAIT', 'talk1')]
    assert machine['rows'][0]['now_gb'] == 14.2 and machine['rows'][1]['reason'].startswith('need 16 GB')
    plans = {p['id']: p for p in snap['cost']['plans']}
    assert plans['claude']['per_hour'] == round(6 / (2.8333), 2) or abs(plans['claude']['per_hour'] - 2.12) < .02
    assert plans['claude']['hours_left'] > plans['claude']['reset_in_h'] and not plans['claude']['before_reset']
    assert plans['agy']['per_hour'] is None
    assert [t['id'] for t in snap['cost']['tokens']] == ['gpt:a']


def test_burn_rate_resets_and_disk(tmp_path):
    lines = [json.dumps(dict(t=NOW - 7200, week_used=95.0)), json.dumps(dict(t=NOW - 3600, week_used=2.0)),
             json.dumps(dict(t=NOW, week_used=6.0)), '{broken']
    rates = mission.burn_rates(lines, NOW)
    assert rates['claude']['per_hour'] == 4.0                          # the reset starts a new window
    assert rates['codex']['per_hour'] is None
    m, calls = build(tmp_path)
    assert m.refresh_disk_once(NOW)
    btrfs = [c for c in calls if 'btrfs' in c]
    assert btrfs and btrfs[0][:5] == ['nice', '-n', '19', 'ionice', '-c']
    path = btrfs[0][-1]
    assert m.disk[path][1] == 1803886264
    snap = m.snapshot(NOW, [], [], [], {})
    measured = [c for c in snap['worktrees'] + [snap['trunk']] if c.get('disk_gb') is not None]
    assert measured and measured[0]['disk_gb'] == 1.7


def test_git_cache_and_missing_sources(tmp_path):
    m, calls = build(tmp_path)
    count = sum(1 for c in calls if c[:2] == ['git', '-C'])
    m.refresh(NOW + 30)
    assert sum(1 for c in calls if c[:2] == ['git', '-C']) == count     # 60 s cache
    m.refresh(NOW + 61)
    assert sum(1 for c in calls if c[:2] == ['git', '-C']) > count
    empty = mission.Mission(home=tmp_path / 'nowhere', run=lambda *a, **k: (1, ''), proc=tmp_path / 'noproc',
                            admit_cmd=tmp_path / 'missing-admit')
    empty.refresh(NOW)
    snap = empty.snapshot(NOW, [], [], [], {})
    assert snap['worktrees'] == [] and snap['needs'] == [] and snap['machine']['error'] == 'exit 1'
    no_admit = mission.Mission(home=tmp_path / 'nowhere', run=lambda *a, **k: (1, ''), proc=tmp_path / 'noproc')
    no_admit.refresh(NOW)
    assert no_admit.snapshot(NOW, [], [], [], {})['machine']['error'] is None


def test_recursive_disk_scan_is_opt_in(monkeypatch):
    import mission
    started = []
    class Thread:
        def __init__(self, **kwargs):
            self.name = kwargs['name']
        def start(self):
            started.append(self.name)
    monkeypatch.setattr(mission.threading, 'Thread', Thread)
    monkeypatch.delenv('BRAIN_SCAN_DISK', raising=False)
    mission.Mission().start()
    assert started == ['mission']
    monkeypatch.setenv('BRAIN_SCAN_DISK', '1')
    started.clear()
    mission.Mission().start()
    assert started == ['mission', 'mission-disk']


def test_live_agent_cwd_inside_lane_counts_as_working(tmp_path):
    m = mission.Mission(home(tmp_path))
    lane = tmp_path / 'Projects/worktrees/move1'
    agent = dict(id='agy:pid:1', family='agy', cwd=str(lane / 'subdir'), alive=True, state='waiting')
    assert m.card(lane, [agent], [], NOW)['column'] == 'working'
    agent['alive'] = False
    assert m.card(lane, [agent], [], NOW)['column'] != 'working'


def test_antigravity_cost_uses_local_pools_and_reports_missing(tmp_path):
    m = mission.Mission(home(tmp_path))
    pools = {'gemini': {'weekly': {'left': 13.93, 'resets_at': NOW + 3600}}, 'claude_gpt': {'weekly': {'left': 50}}}
    plan = m.cost([], {'agy': {'pools': pools, 'age_s': 10800}}, NOW)['plans'][2]
    assert round(plan['week_used'], 2) == 86.07 and plan['pools'] == pools
    assert plan['note'] == 'as of 3.0h ago'
    assert m.cost([], {}, NOW)['plans'][2]['note'] == 'no local data'
