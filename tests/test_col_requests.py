import json
from unittest.mock import Mock
import time

from collectors.requests import Collector
from brain import Brain

def test_request_lifecycle_fixture(tmp_path):
    directory = tmp_path/'.cache/brain/llm-requests'
    directory.mkdir(parents=True)
    collector = Collector(tmp_path)
    now = time.time()
    record = dict(version=1,id='a'*32,family='claude',kind='lookup',
                  model='claude-haiku-5-5',state='running',started=now,updated=now,pid=123)
    path = directory/(record['id']+'.json')
    path.write_text(json.dumps(record))
    first = collector.poll(now)
    assert len(first['agents']) == 1
    assert first['agents'][0]['family'] == 'claude'
    assert first['agents'][0]['model'] == 'claude-haiku-5-5'
    assert first['agents'][0]['pid'] == 123
    record.update(state='finished', updated=now+1)
    path.write_text(json.dumps(record))
    done = collector.poll(now+1)
    assert not done['agents'] and done['receipts'][0]['outcome'] == 'Finished'
    assert not collector.poll(now+1)['receipts']
    record.update(id='b'*32, family='gpt', kind='call', model='gpt-6.3-astra',state='failed',updated=now+2)
    (directory/(record['id']+'.json')).write_text(json.dumps(record))
    failed = collector.poll(now+2)
    assert failed['receipts'][0]['outcome'] == 'Failed'

def test_dedup_exact_pid(tmp_path):
    b = Brain({},Mock(),lambda:dict(clusters=[],nodes=[],links=[]))
    now=time.time()
    a=dict(id='claude:pid:123',family='claude',pid=123,started=now,parent=None,status='working',last_evidence=now)
    r=dict(a,id='listen:explicit')
    other=dict(a,id='claude:pid:456',pid=456)
    b.merge_agents(now, {'claude':dict(agents=[a,other],events=[],errors=[]),'requests':dict(agents=[r],events=[],errors=[])})
    assert set(b.agents) == {'listen:explicit','claude:pid:456'}


def test_cli_v2_providers_and_no_heartbeat_activity(tmp_path):
    from brain import visible_agents
    directory=tmp_path/'.cache/brain/llm-requests'
    directory.mkdir(parents=True)
    now=time.time()
    record=dict(version=2,id='c'*32,family='agy',kind='cli',provider='google',
                label='Review public workflow',model='test-model',state='running',
                started=now-3000,updated=now,pid=445,exit_code=None)
    path=directory/(record['id']+'.json')
    path.write_text(json.dumps(record))
    col=Collector(tmp_path)
    a=col.poll(now)['agents'][0]
    assert a['last_evidence']==now-3000 and a['liveness_at']==now
    assert visible_agents([a],now)[0]['state']=='working'
    assert a['family']=='agy' and a['provider']=='google'
    record.update(state='failed',exit_code=7,updated=now+1)
    path.write_text(json.dumps(record))
    r=col.poll(now+1)['receipts'][0]
    assert r['outcome']=='Failed' and r['exit_code']==7 and r['provider']=='google'


def test_explicit_does_not_hide_real_provider_session():
    b=Brain({},Mock(),lambda:dict(clusters=[],nodes=[],links=[]))
    now=time.time()
    a=dict(id='claude:real-session',family='claude',pid=123,started=now,parent=None,
           status='working',last_evidence=now,alive=True)
    r=dict(a,id='cli:explicit')
    b.merge_agents(now,{'claude':dict(agents=[a],events=[],errors=[]),
                       'requests':dict(agents=[r],events=[],errors=[])})
    assert set(b.agents)=={'claude:real-session'}


def test_stale_provider_session_cannot_hide_exact_active_cli():
    from brain import visible_agents
    b=Brain({},Mock(),lambda:dict(clusters=[],nodes=[],links=[]))
    now=time.time()
    old=dict(id='claude:old',family='claude',pid=123,started=now-33000,
             status='working',last_evidence=now-33000,alive=True)
    explicit=dict(id='cli:explicit',family='claude',pid=123,started=now-90,
                  status='working',last_evidence=now-90,liveness_at=now)
    b.merge_agents(now,{'claude':dict(agents=[old]),'requests':dict(agents=[explicit])})
    assert [a['id'] for a in visible_agents(b.agents.values(),now)]==['cli:explicit']
    placeholder=dict(old,id='claude:pid:123',cwd='/project/actual')
    b.merge_agents(now+1,{'claude':dict(agents=[placeholder]),'requests':dict(agents=[explicit])})
    assert list(b.agents)==['cli:explicit']
    assert b.agents['cli:explicit']['cwd']=='/project/actual'


def test_no_persistence_never_guesses_cwd_transcript():
    from collectors.processes import bind
    proc=dict(pid=123,sid=None,cwd='/same',files=set(),no_session_persistence=True)
    old=dict(cwd='/same',path='/old.jsonl',mtime=1,sid='old')
    assert bind([proc],{'claude:old':old})=={}
    # An actual open transcript is still exact evidence, not a CWD guess.
    proc['files']={'/old.jsonl'}
    assert bind([proc],{'claude:old':old})['claude:old']['pid']==123


def test_stream_progress_only_matching_tool_results_and_no_replay(tmp_path, monkeypatch):
    import os
    from collectors import requests
    proc=tmp_path/'42'; (proc/'fd').mkdir(parents=True)
    stream=tmp_path/'stream.jsonl'
    (proc/'fd/1').symlink_to(stream)
    monkeypatch.setattr(requests,'_process_started',lambda p:1000.)
    def line(t,content):
        return json.dumps(dict(type=t,message=dict(content=content)))+'\n'
    req=dict(pid=42,started=1000.)
    progress=requests.StreamProgress()
    use=dict(type='tool_use',name='Read',id='tool-one',input={'file_path':'secret-not-emitted'})
    result=dict(type='tool_result',tool_use_id='tool-one',content='secret-output')
    stream.write_text(line('assistant',[dict(type='text',text='private'),use]))
    progress.observe(req,1001.,tmp_path)
    assert progress.count==0 and progress.last_evidence is None
    with stream.open('a') as f:f.write(line('user',[result]))
    progress.observe(req,1002.,tmp_path)
    assert (progress.count,progress.last_tool,progress.last_evidence)==(1,'Read',1002.)
    progress.observe(req,1003.,tmp_path)
    assert progress.count==1 and progress.last_evidence==1002.
    with stream.open('a') as f:
        f.write(line('assistant',[use])+line('user',[result]))
        f.write(line('user',[dict(type='tool_result',tool_use_id='unknown',content='private')]))
    progress.observe(req,1004.,tmp_path)
    assert progress.count==1 and progress.last_evidence==1002.
    assert 'secret' not in repr(progress.__dict__) and 'private' not in repr(progress.__dict__)


def test_live_collector_clock_accepts_heartbeat_after_slow_poll(tmp_path, monkeypatch):
    directory=tmp_path/'.cache/brain/llm-requests'
    directory.mkdir(parents=True)
    r=dict(version=1,id='d'*32,family='claude',kind='lookup',model='claude-haiku-5-5',
           state='running',started=1000.,updated=1060.,pid=42)
    (directory/(r['id']+'.json')).write_text(json.dumps(r))
    col=Collector(tmp_path)
    assert col.poll(1000.)['errors']  # old poll-start time rejects a real future-relative heartbeat
    b=Brain({'requests':col},Mock(),lambda:dict(clusters=[],nodes=[],links=[]))
    monkeypatch.setattr('brain.time.time',lambda:1061.)
    errors=[]
    reports, *_=b.collect(1000.,errors,live_clock=True)
    assert not errors and reports['requests']['agents'][0]['id']=='listen:'+r['id']
    errors=[]
    b.collect(1000.,errors)
    assert errors  # deterministic explicit clocks retain the future-record rejection
