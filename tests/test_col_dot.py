from collectors.dot import Collector, TTL, filename
from tools.dot_status import publish
from brain import Brain, visible_agents
from unittest.mock import Mock
import json


def test_real_lifecycle_and_expiry(tmp_path):
    path = tmp_path / '.cache/brain/dot-status'
    publish(path, '/root', 'running', 'Coordinate jobs', now=100)
    publish(path, '/root/worker', 'running', 'Prepare model', '/root', '/workspace/brain', now=101)
    col = Collector(tmp_path)
    report = col.poll(102)
    assert not report['errors'] and not report['events']
    assert len(report['agents']) == 2
    worker = next(a for a in report['agents'] if a['id'] == 'dot:/root/worker')
    assert worker['parent'] == 'dot:/root'
    assert report['relationships'][0]['source'] == 'dot:/root'
    assert worker['started'] == 101 and worker['last_evidence'] == 101
    publish(path, '/root/worker', 'waiting', 'Prepare model', '/root', now=110)
    worker = next(a for a in col.poll(111)['agents'] if a['id'] == 'dot:/root/worker')
    assert worker['started'] == 101 and worker['last_evidence'] == 110
    assert worker['state'] == 'waiting'
    assert col.poll(112)['agents'] != []
    publish(path, '/root/worker', 'finished', 'Prepare model', '/root', now=120)
    report = col.poll(121)
    assert len(visible_agents(report['agents'], 121)) == 1
    assert col.poll(120 + TTL)['agents'] == []


def test_malformed_or_unknown_fields_stay_private(tmp_path):
    path = tmp_path / '.cache/brain/dot-status'
    publish(path, '/root', 'running', 'Public label', now=100)
    fn = path / filename('/root')
    data = json.loads(fn.read_text())
    data['prompt'] = 'private prompt must not be surfaced'
    fn.write_text(json.dumps(data))
    (path / 'bad.json').write_text('private malformed content')
    report = Collector(tmp_path).poll(101)
    assert len(report['agents']) == 1
    assert 'private' not in json.dumps(report)
    assert report['errors'] == [{'collector': 'dot', 'error': 'invalid status record'}]


def test_brain_merge_retains_existing_provider(tmp_path):
    path = tmp_path / '.cache/brain/dot-status'
    publish(path, '/root', 'running', 'Coordinate jobs', now=100)
    col = Collector(tmp_path)
    watch = Mock()
    b = Brain({'dot': col}, watch, lambda: dict(clusters=[], nodes=[], links=[]))
    hermes = dict(id='hermes:s', family='hermes', label='Hermes', parent=None,
                  status='working', started=98, last_evidence=99)
    b.merge_agents(102, {'dot': col.poll(102), 'hermes':dict(agents=[hermes], events=[], errors=[])})
    assert set(b.agents) == {'dot:/root','hermes:s'}
    assert b.agents['dot:/root']['family'] == 'dot'
    b.merge_agents(800, {'dot':col.poll(800), 'hermes':dict(agents=[hermes], events=[], errors=[])})
    assert set(b.agents) == {'hermes:s'}
