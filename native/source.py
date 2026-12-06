"""Single-slot background poller; slow or failed requests never block drawing."""
import json
import queue
import threading
import time
import urllib.request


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
        self.thread = threading.Thread(target=self.run, daemon=True, name='brain-poll')
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                message = (load(self.url, self.fixture), None)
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
