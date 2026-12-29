import json
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.request import urlopen

from brain import make_handler


def test_topology_is_only_omitted_when_version_matches(tmp_path):
    data = dict(clusters=[{'id': 'vault'}], nodes=[{'id': '/a'}], links=[],
                agents=[], events=[], built=[], errors=[], ts=1)
    brain = SimpleNamespace(snapshot=json.dumps(data).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(brain, tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f'http://127.0.0.1:{server.server_port}/api/brain'
        def fetch(suffix):
            with urlopen(url + suffix) as response:
                return json.load(response)
        first = fetch('?topology=')
        version = first['topology_version']
        assert first['nodes'] == data['nodes']
        compact = fetch('?topology=' + version)
        assert all(key not in compact for key in ('clusters', 'nodes', 'links'))
        assert compact['agents'] == []
        data['nodes'].append({'id': '/b'})
        brain.snapshot = json.dumps(data).encode()
        changed = fetch('?topology=' + version)
        assert changed['nodes'] == data['nodes']
        assert changed['topology_version'] != version
        assert fetch('') == data
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
