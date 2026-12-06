import time
import pytest
import atlas


def test_subagent():
    assert atlas.parse_subagent_line('● Agent(self: Play-Start Load Engineer (body-takes))  Generating · 22m50s') == dict(role='self',label='Play-Start Load Engineer',lane='body-takes',status='active',elapsed='22m50s',activity='Generating')
    assert atlas.parse_subagent_line('✓ Agent(self: Engineer (lane)) Complete · 2m')['status']=='stopped'
    assert atlas.parse_subagent_line('○ Agent(self: Engineer (lane)) Waiting · 2m')['status']=='idle'
    assert atlas.parse_subagent_line('unrelated') is None


@pytest.mark.parametrize('line,status', [('✓ Read code','done'),('● Build the fix','active'),('○ Run tests','pending')])
def test_plan(line,status):
    assert atlas.parse_plan_line(line)==dict(text=line[2:],status=status)
    assert atlas.parse_plan_line('● Agent(self: Engineer (lane)) Generating · 2m') is None
    assert atlas.parse_plan_line('ordinary output') is None


def test_secrets():
    args=['claude','--model','opus','--api-key','hidden-value','--token=other-value','FOO=env-value','--resume','thread-1']
    result=atlas.safe_args(args)
    for secret in ('hidden-value','other-value','env-value'):
        assert secret not in result
    assert '--model opus' in result and '--resume thread-1' in result
    result=atlas.sanitize('password="two words" token: abc Bearer abcdef sk-abcdefghijkl GH_TOKEN=hello https://user:pass@example.com')
    for secret in ('two words','abcdef','sk-abcdefghijkl','hello','user:pass'):
        assert secret not in result
    assert atlas.clean({'api_key':'hidden'})['api_key']=='[redacted]'


def test_schema_without_proc():
    def fake(g):
        g['nodes'].append(atlas.node('fake','codex','Fake',detail='testing'))
    g=atlas.build_graph([fake])
    assert set(g)=={'nodes','edges','errors','ts'}
    assert set(g['nodes'][0])=={'id','kind','label','status','detail','started','cwd','extra'}
    assert not g['errors']


def test_failure_and_timeout_do_not_break_later_collectors():
    def broken(g):
        raise ValueError('password=hidden')
    def slow(g):
        time.sleep(.2)
    def good(g):
        g['nodes'].append(atlas.node('good','human','Good'))
    g=atlas.build_graph([broken,slow,good],timeout=.02)
    assert len(g['errors'])==2
    assert 'hidden' not in str(g)
    assert g['nodes'][0]['id']=='good'


def test_ancestry():
    assert atlas.descendant(5,1,{5:4,4:1})
    assert not atlas.descendant(5,2,{5:4,4:5})


def test_deadline_escapes_nested_exception_handlers():
    def nested(g):
        try:
            time.sleep(.2)
        except Exception:
            g['nodes'].append(atlas.node('incorrect','task','Swallowed deadline'))
    g=atlas.build_graph([nested],timeout=.01)
    assert not g['nodes']
    assert g['errors'][0]['error']=='collector deadline exceeded'


def test_subagents_real_formats():
    subs = atlas.parse_subagents('''  ● Agent(research: FPS Round-2 Deep Profiler)  Reading file · 14m19s
  ● Agent(self: Play-Start Load Engineer (body-takes))  Generating · 22m50s''')
    assert subs == [dict(role='research', label='FPS Round-2 Deep Profiler', lane=None, activity='Reading file', elapsed='14m19s', status='active'), dict(role='self', label='Play-Start Load Engineer', lane='body-takes', activity='Generating', elapsed='22m50s', status='active')]
    assert atlas.parse_plan_line('  ● Agent(research: Profiler) Reading file · 2m') is None
    assert atlas.parse_plan_line('  ⎿  ✓ Reclaim disk space')['status'] == 'done'


@pytest.mark.parametrize('prefix', ['', 'esc to cancel                        '])
def test_footer(prefix):
    assert atlas.parse_agy_footer(prefix + 'plan · Gemini 4 Neon · high · 1 subagent(s)') == dict(mode='plan', model='Gemini 4 Neon', effort='high', subagent_count=1)
    assert atlas.parse_agy_footer('ordinary output') == {}


def test_assistant_paragraph():
    text = '''  Previous update.

● Ran a command
  Waiting on demo-review and wperf
  to finish the build.

● Edited 3 files
⣻  4/6 steps · Reading file...
  ⎿  ✓ Reclaim disk space
     ● Merge fixes
  ● Agent(research: Profiler) Reading file · 2m
plan · Gemini 4 Neon · high · 1 subagent(s)'''
    assert atlas.agy_detail(text) == 'Waiting on demo-review and wperf to finish the build.'


def init_repo(path):
    path.mkdir(parents=True)
    atlas.run(['git', 'init', '-q', str(path)])
    return path


def test_checkout_discovery(tmp_path):
    root = tmp_path/'projects'
    wt = init_repo(root/'worktrees/wperf')
    review = init_repo(root/'review')
    main = init_repo(root/'main')
    extra = init_repo(tmp_path/'extra-repo')
    (root/'worktrees/not-a-repo').mkdir()
    atlas.run(['git', '-C', str(review), '-c', 'user.name=Test', '-c', 'user.email=test@example.test', 'commit', '--allow-empty', '-qm', 'init'])
    other = tmp_path/'other'
    atlas.run(['git', '-C', str(review), 'worktree', 'add', '-qb', 'other', str(other)])
    assert set(atlas.discover_checkouts(root, extra)) == {str(p) for p in (wt, review, main, extra, other)}
    assert atlas.discover_checkouts(tmp_path/'missing', tmp_path/'absent') == []


def test_checkout_activity(tmp_path, monkeypatch):
    import os
    repo = init_repo(tmp_path/'repo')
    source = repo/'Source/main.cpp'
    source.parent.mkdir()
    source.write_text('// test\n')
    atlas.run(['git', '-C', str(repo), 'add', 'Source/main.cpp'])
    monkeypatch.setattr(atlas, 'discover_checkouts', lambda: [str(repo)])
    old = time.time()-3600
    for path in (source, repo/'.git/index'):
        os.utime(path, (old, old))
    assert atlas.build_graph([atlas.checkouts])['nodes'][0]['status'] == 'idle'
    source.touch()
    assert atlas.build_graph([atlas.checkouts])['nodes'][0]['status'] == 'active'


def test_works_in_evidence():
    def fixtures(g):
        g['nodes'].extend([
            atlas.node('repo', 'checkout', 'wperf', cwd='/repo/wperf'),
            atlas.node('cli', 'codex', 'CLI', paths=['/repo/wperf/Source']),
            atlas.node('wrong', 'codex', 'Wrong prefix', cwd='/repo/wperf-other'),
            atlas.node('sub', 'subagent', 'Sub', lane='wperf'),
            atlas.node('agy', 'antigravity', 'Neon', panes=[dict(recent_output='Built wperf successfully')]),
            atlas.node('thread', 'codex-thread', 'Thread', cwd='/repo/wperf/Source', thread_id='abc'),
            atlas.node('job', 'coder-job', 'Job', cwd='/repo/wperf'),
        ])
    g = atlas.build_graph([fixtures, atlas.relationships])
    assert {e['source'] for e in g['edges'] if e['kind']=='works_in'} == {'cli','sub','agy','thread','job'}


def test_coder_jobs(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(atlas, 'HOME', tmp_path)
    root = tmp_path/'.hermes/state/coder-jobs'
    for name, status in [('one','running'), ('two','done')]:
        job = root/name
        job.mkdir(parents=True)
        (job/'status').write_text(status)
        (job/'meta.json').write_text(json.dumps({'repo':'/repo/wperf'}))
        (job/'task.txt').write_text('Fix build\nDo not show second line\n')
    def hermes(g):
        g['nodes'].append(atlas.node('hermes', 'hermes', 'Hermes'))
    g = atlas.build_graph([hermes, atlas.coder_jobs])
    assert not g['errors']
    jobs = [n for n in g['nodes'] if n['kind']=='coder-job']
    assert len(jobs)==1 and jobs[0]['detail']=='Fix build' and jobs[0]['cwd']=='/repo/wperf'
    assert g['edges']==[atlas.edge('hermes','coder-job:one','delegates')]


def test_agy_plan_excludes_tool_activity():
    assert atlas.parse_agy_plan('''● Ran 2 commands
○ Thought for 5s
⣻  1/2 steps · Reading file...
  ⎿  ✓ Read code
     ● Verify fixes
──────────────────
  ● Agent(research: Profiler) Reading · 2m''') == [dict(text='Read code',status='done'),dict(text='Verify fixes',status='active')]


def test_tmux_integration(monkeypatch):
    output = '''  Waiting on wperf to build.

⣻  1/2 steps · Reading file...
  ⎿  ✓ Read code
     ● Verify fixes
──────────────────
  ● Agent(research: Profiler) Reading file · 14m19s
  ● Agent(self: Engineer (wperf)) Generating · 22m50s
esc to cancel                        plan · Gemini 4 Neon · high · 2 subagent(s)'''
    monkeypatch.setattr(atlas, 'run', lambda args: 'neon\t%0\t10' if 'list-panes' in args else output)
    def process(g):
        g['nodes'].append(atlas.node('agy','antigravity','Neon',pid=11))
        g['_parents'] = {11:10}
    g = atlas.build_graph([process, atlas.tmux])
    agy = next(n for n in g['nodes'] if n['id']=='agy')
    assert agy['detail']=='Waiting on wperf to build.'
    assert agy['extra']['subagent_count']==2
    assert len(agy['extra']['plan'])==2
    assert len([n for n in g['nodes'] if n['kind']=='subagent'])==2
    assert len([e for e in g['edges'] if e['kind']=='delegates'])==2
