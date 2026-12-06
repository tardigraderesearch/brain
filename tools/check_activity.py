#!/usr/bin/env python3
"""Measure isolated live-data polling, tool visibility and process-tree RSS on 8804.

Creates only its own temporary Claude transcript; removes it and the test server.
Never touches the installed services. Includes a forced graph rebuild.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tempfile
import urllib.request
import uuid
from check_startup import rss_tree


def main():
    root = Path(__file__).resolve().parents[1]
    sid = 'brain-probe-' + uuid.uuid4().hex
    temporary = tempfile.TemporaryDirectory(prefix='brain-activity-')
    directory = Path(temporary.name) / '.claude/projects' / ('-tmp-' + sid)
    directory.mkdir(parents=True)
    transcript = directory / (sid + '.jsonl')
    def append(call, large=False):
        row = dict(timestamp=time.time(), sessionId=sid, cwd=str(root), type='assistant',
                   message=dict(content=[dict(type='text', text='x' * (3 * 1024 * 1024) if large else ''),
                                         dict(type='tool_use', id=call, name='Bash', input={'command':'pytest -q'})]))
        with transcript.open('a') as f:
            f.write(json.dumps(row) + '\n')
        return time.monotonic()
    # Schedule a rebuild during the observation, without changing live-service code.
    code = "import brain,time,os; init=brain.Brain.__init__\ndef setup(self,*a,**kw):\n init(self,*a,**kw)\n self.collectors['probe']=brain.claude.Collector(home=os.environ['BRAIN_PROBE_HOME'])\nbrain.Brain.__init__=setup\noriginal=brain.Brain.poll\ndef poll(self,*a,**kw):\n original(self,*a,**kw)\n if self.map_at is not None and not getattr(self,'probe_rebuilt',False):\n  self.map_at-=601; self.probe_rebuilt=True\nbrain.Brain.poll=poll\nbrain.main()"
    process = subprocess.Popen([sys.executable, '-u', '-c', code, '--port', '8804'], cwd=root, start_new_session=True,
                               env={**os.environ, "BRAIN_PROBE_HOME": temporary.name})
    peak = 0; ages = []; latencies = []; data = {}; first_graph = None
    start = time.monotonic(); sent = None; call = None
    try:
        while time.monotonic() - start < 80:
            assert process.poll() is None
            peak = max(peak, rss_tree(process.pid))
            try:
                data = json.load(urllib.request.urlopen('http://127.0.0.1:8804/api/brain', timeout=1))
            except OSError:
                time.sleep(.2); continue
            if len(data['nodes']) > 1000 and first_graph is None:
                first_graph = time.monotonic() - start
            ages.append(time.time() - data['ts'])
            if sent is None and time.monotonic()-start > 8 and len(latencies) < 8:
                call = sid + '-' + str(len(latencies))
                sent = append(call, large=len(latencies) % 2 == 0)
            if sent is not None:
                if any(e.get('call') == call for e in data['events']):
                    latencies.append(round(time.monotonic()-sent, 3)); sent = None
                else:
                    assert time.monotonic()-sent < 5, 'tool visibility exceeded 5 seconds'
            time.sleep(.2)
        report = dict(first_graph_s=round(first_graph or 0, 2), max_snapshot_age_s=round(max(ages), 3),
                      tool_latency_s=latencies, tree_peak_rss_mib=round(peak/2**20, 1),
                      events_last60=sum(time.time()-e['t']<60 for e in data['events']), errors=data['errors'])
        print(json.dumps(report), flush=True)
        assert len(latencies) == 8 and max(ages) < 5 and peak < 800*2**20 and first_graph
        assert not data['errors']
    finally:
        os.killpg(process.pid, signal.SIGTERM); process.wait()
        temporary.cleanup()


if __name__ == '__main__':
    main()
