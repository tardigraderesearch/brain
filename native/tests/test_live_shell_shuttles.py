"""A real rollout read must survive collector -> contract -> GPU ingestion."""
import json
import os
from pathlib import Path

import moderngl
import numpy as np
import pytest

from collectors.codex import Collector
from model import Scene
from render import Camera2D, Renderer


@pytest.mark.parametrize('completed', [False, True])
def test_live_shell_file_read_reaches_shuttle_pixels(tmp_path, gl, completed):
    repo = Path('/project')
    target = repo / 'file.py'
    rollout = tmp_path / '.codex/sessions/2026/12/02/rollout-test.jsonl'
    rollout.parent.mkdir(parents=True)
    rows = [dict(type='session_meta', payload=dict(cwd=str(repo), pid=os.getpid()))]
    if completed:
        rows.append(dict(type='event_msg', timestamp=1000, payload=dict(
            type='item_completed', item=dict(type='CommandExecution', id='read',
            command='cat file.py', cwd=str(repo), exit_code=0))))
    else:
        rows.append(dict(type='response_item', timestamp=1000, payload=dict(
            type='function_call', name='exec_command', call_id='read',
            arguments=json.dumps(dict(cmd='cat file.py')))))
    rollout.write_text('\n'.join(map(json.dumps, rows)) + '\n')
    os.utime(rollout, (1000, 1000))
    collector = Collector(tmp_path)
    collector.proc = tmp_path / 'proc'
    collector.proc.mkdir()
    report = collector.poll(1001)
    assert report['events'], 'live rollout supplied no events'
    scene = Scene()
    data = dict(ts=1001, nodes=[dict(id=str(target), cluster='vault', deg=0)],
                agents=report['agents'], events=report['events'])
    scene.update(data)
    scene.time = 1
    scene.rotation_time = 0
    scene.layout.pos[:] = [[2, 0, 0]]
    scene.layout.settled = True
    assert scene.web_count == 1
    assert len(scene.particle_vertices(flat=True)) > 0
    renderer, camera = Renderer(gl), Camera2D()
    camera.distance = 4
    fb = gl.simple_framebuffer((256, 256))
    fb.use()
    renderer.draw(scene, camera, 256, 256)
    fb.clear()
    renderer.bead_vao.render(moderngl.POINTS, vertices=renderer._bead_count)
    assert np.frombuffer(fb.read(components=3), dtype=np.uint8).max() > 200
    scene.update(data)
    assert scene.web_count == 1, 'poll replayed the event'
    scene.update(dict(data, events=[dict(report['events'][0], id='failed', ok=False)]))
    assert scene.web_count == 1, 'failed read animated'
    renderer.release()
    fb.release()
