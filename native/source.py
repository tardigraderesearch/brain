"""Single-slot background poller; slow or failed requests never block drawing."""
import json
import queue
import threading
import time
import urllib.request
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def load(url, fixture=None):
    if fixture:
        with open(fixture) as stream:
            data = json.load(stream)
    else:
        with urllib.request.urlopen(url, timeout=1.8) as response:
            data = json.load(response)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), list) for k in ('clusters', 'nodes', 'links', 'agents', 'events', 'built', 'errors')):
        raise ValueError('Invalid brain contract')
    return data


class Poller:
    def __init__(self, url, fixture=None):
        self.messages = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.url, self.fixture = url, fixture
        self.topology = None
        self.topology_version = ''
        self.thread = threading.Thread(target=self.run, daemon=True, name='brain-poll')
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                if self.fixture:
                    data = load(self.url, self.fixture)
                else:
                    parts = urlsplit(self.url)
                    query = [(k, v) for k, v in parse_qsl(parts.query) if k != 'topology']
                    query.append(('topology', self.topology_version))
                    url = urlunsplit(parts._replace(query=urlencode(query)))
                    with urllib.request.urlopen(url, timeout=1.8) as response:
                        data = json.load(response)
                    if not isinstance(data, dict):
                        raise ValueError('Invalid brain contract')
                    keys = ('clusters', 'nodes', 'links')
                    if all(isinstance(data.get(k), list) for k in keys):
                        self.topology = {k: data[k] for k in keys}
                        self.topology_version = data.get('topology_version', '')
                    elif self.topology is not None and data.get('topology_version') == self.topology_version:
                        data.update(self.topology)
                    else:
                        self.topology = None
                        self.topology_version = ''
                        raise ValueError('Missing brain topology')
                    if not all(isinstance(data.get(k), list) for k in ('agents', 'events', 'built', 'errors')):
                        raise ValueError('Invalid brain contract')
                message = (data, None)
                interval = 2.
            except Exception as exc:
                message = (None, ('fixture error: ' if self.fixture else 'server offline: ') + str(exc))
                interval = 2.
            try:
                self.messages.get_nowait()
            except queue.Empty:
                pass
            self.messages.put_nowait(message)
            self.stop.wait(max(0, interval - (time.monotonic() - started)))
