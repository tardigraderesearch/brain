import io
import json
import queue
import threading
from urllib.parse import parse_qs, urlsplit

from source import Poller


def test_poller_reuses_topology_and_recovers_unknown_version(monkeypatch):
    poller = Poller.__new__(Poller)
    poller.url, poller.fixture = 'http://localhost/api/brain?other=1', None
    poller.messages = queue.Queue(maxsize=1)
    poller.stop = threading.Event()
    poller.topology, poller.topology_version = None, ''
    topology = dict(nodes=[dict(id='/a')], clusters=[dict(id='vault')], links=[])
    dynamic = dict(agents=[], events=[], built=[], errors=[])
    replies = [dict(topology, **dynamic, topology_version='v1'),
               dict(dynamic, topology_version='v1'),
               dict(dynamic, topology_version='unknown'),
               dict(topology, **dynamic, topology_version='v2')]
    requests, messages = [], []
    def request(url, timeout):
        requests.append(parse_qs(urlsplit(url).query, keep_blank_values=True))
        return io.StringIO(json.dumps(replies[len(requests)-1]))
    def wait(_):
        messages.append(poller.messages.get_nowait())
        if len(messages) == 4:
            poller.stop.set()
    monkeypatch.setattr('source.urllib.request.urlopen', request)
    monkeypatch.setattr(poller.stop, 'wait', wait)
    poller.run()
    assert [r['topology'] for r in requests] == [[''], ['v1'], ['v1'], ['']]
    assert all(r['other'] == ['1'] for r in requests)
    assert messages[0][0]['nodes'] is messages[1][0]['nodes']
    assert messages[1][1] is None
    assert messages[2][0] is None and 'Missing brain topology' in messages[2][1]
    assert messages[3][0]['nodes'] == topology['nodes']
