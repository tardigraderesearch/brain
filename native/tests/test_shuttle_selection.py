"""Exercise the desktop selection path, not just the standalone bead shader."""
import moderngl
import numpy as np

from brain_native import selected_scene
from model import Scene
from render import Camera2D, Renderer


def test_inactive_details_do_not_hide_live_shuttles(gl):
    scene = Scene()
    scene.update(dict(ts=1000, nodes=[dict(id='file', cluster='vault', deg=0)],
                      agents=[dict(id='live', family='agy', state='working'),
                              dict(id='done', family='gpt', state='done')],
                      events=[dict(id='read', t=999, agent_id='live', op='read', path='file')]))
    scene.time = 1
    scene.rotation_time = 0
    scene.layout.pos[:] = [[2, 0, 0]]
    scene.layout.settled = True
    renderer, camera = Renderer(gl), Camera2D()
    camera.distance = 4
    framebuffer = gl.simple_framebuffer((256, 256))
    framebuffer.use()

    def pixels(selected):
        renderer.draw(selected_scene(scene, selected), camera, 256, 256)
        framebuffer.clear()
        renderer.bead_vao.render(moderngl.POINTS, vertices=renderer._bead_count)
        return np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).copy()

    normal = pixels(None)
    assert normal.max() > 200
    np.testing.assert_array_equal(pixels('done'), normal)
    assert selected_scene(scene, 'live').selection == 'live'
    # Once that worker's traffic expires, its details must not dim other work.
    scene.time = 121
    assert selected_scene(scene, 'live') is scene
    assert gl.error == 'GL_NO_ERROR'
    renderer.release()
    framebuffer.release()
