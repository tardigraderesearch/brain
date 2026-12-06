"""Executable live acceptance: real feed, drawable traffic, native window capture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import Scene
from source import load

scene = Scene()
deadline = time.monotonic() + 60
while time.monotonic() < deadline:
    data = load('http://127.0.0.1:8791/api/brain')
    assert all(not a.get('stale') and a.get('state') not in
               ('done', 'dead', 'finished', 'failed', 'cancelled', 'lost') for a in data['agents'])
    scene.update(data)
    scene.step(.5)
    working = {a['id'] for a in data['agents'] if a['state'] == 'working'}
    fresh = [e for e in data['events'] if e['agent_id'] in working and e['path'] in scene.layout.ids
             and e['op'] in ('read', 'write') and not e.get('activity_only') and e.get('ok') is not False
             and 0 <= data['ts'] - e['t'] < 10]
    if fresh and len(scene.bead_vertices()):
        break
    time.sleep(2)
else:
    raise AssertionError('No fresh drawable working-agent traffic within 60 seconds')
# Allow the desktop's two-second poll and arrival fade to consume this snapshot.
time.sleep(3)
for line in subprocess.check_output(['systemctl', '--user', 'show-environment'], text=True).splitlines():
    key, _, value = line.partition('=')
    if key in ('XDG_RUNTIME_DIR', 'WAYLAND_DISPLAY', 'HYPRLAND_INSTANCE_SIGNATURE'):
        os.environ[key] = value
clients = json.loads(subprocess.check_output(['hyprctl', 'clients', '-j']))
window = next(c for c in clients if c['title'] == 'Brain — native')
x, y = window['at']
w, h = window['size']
subprocess.run(['grim', '-g', f'{x},{y} {w}x{h}', '/tmp/brain-native-shuttles.png'], check=True)
print(f'Live feed: {len(data["agents"])} active nodes, {len(fresh)} fresh file events, '
      f'{len(scene.bead_vertices())} shuttle vertices; grim: /tmp/brain-native-shuttles.png')
