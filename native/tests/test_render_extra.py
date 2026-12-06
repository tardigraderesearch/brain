"""Real GL shader/link and framebuffer regression checks (Mesa EGL supported)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'native'))
from model import Scene
from render import Camera2D, Renderer


def test_shader_compile(gl):
    renderer = Renderer(gl)
    assert renderer.points.glo and renderer.lines.glo
    assert gl.error == 'GL_NO_ERROR'


def test_snapshot_not_blank(gl):
    scene = Scene()
    fixture = Path(__file__).resolve().parents[2] / 'tests/fixtures/brain_v2_sample.json'
    scene.update(json.loads(fixture.read_text()))
    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.5)
    framebuffer = gl.simple_framebuffer((600, 400))
    framebuffer.use()
    for _ in range(12):
        scene.step(1 / 30)
        framebuffer.clear(.018, .026, .045, 1)
        renderer.draw(scene, camera, 600, 400)
    pixels = np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).reshape(400, 600, 3)
    assert np.count_nonzero(pixels.max(axis=2) > 40) > 300
    assert pixels.max() > 180
    assert gl.error == 'GL_NO_ERROR'
    assert renderer._bead_count == len(scene.bead_vertices())
    framebuffer.release()


def test_2d_zoom_pan_fit_and_picking():
    from hud import project_points, pick_point
    camera = Camera2D()
    points = np.array([[2., 10000., -1.], [-3., -10000., 4.]])
    camera.fit(points, .7)
    screen, valid = project_points(points, camera.matrix(.7), 700, 1000)
    assert valid.all()  # Height is discarded by the flat projection.
    x, y = screen[0]
    camera.zoom(x, y, 3, 700, 1000)
    after, _ = project_points(points, camera.matrix(.7), 700, 1000)
    np.testing.assert_allclose(after[0], [x, y])
    camera.pan(20, -30, 1000)
    after, _ = project_points(points, camera.matrix(.7), 700, 1000)
    np.testing.assert_allclose(after[0], [x + 20, y - 30])
    assert pick_point(points, camera.matrix(.7), 700, 1000, *after[0]) == 0


def test_rotation_clock_independent():
    from brain_native import rotated
    points = [[2, 0, 1]]
    np.testing.assert_allclose(rotated(points, 10, rotation_time=2),
                               rotated(points, 20, rotation_time=2))
    assert not np.allclose(rotated(points, 10, rotation_time=2),
                           rotated(points, 10, rotation_time=3))
