"""Pixel raster and persistent activity regressions."""
import numpy as np
import moderngl
import pytest
from model import Scene
from render import Renderer, Camera2D
from brain_native import rotated


def payload(events=()):
    return dict(nodes=[dict(id='a', cluster='vault', deg=100), dict(id='b', cluster='vault', deg=0)],
                agents=[dict(id='agent', family='hermes', target='a', status='working'),
                        dict(id='helper', family='claude', target='b', parent='agent', status='working')],
                events=list(events), links=[dict(s='a', t='b')])


def event(t, op='read', path='a'):
    return dict(t=t, agent_id='agent', op=op, path=path)


def test_ring_persists_deduplicates_wraps_and_expires():
    scene = Scene(); data = payload([event(1), event(2, 'write', 'b')])
    scene.update(data)
    assert scene.web_count == 2
    assert scene.web[0, 0, 6] < scene.web[1, 0, 6]
    assert 'b' in scene.flashes
    scene.step(4)
    assert not scene.flashes and not scene.particles
    scene.update(data)
    assert scene.web_count == 2
    scene.update(payload())
    assert scene.web_count == 2
    scene.update(payload([event(i) for i in range(3, 1603)]))
    assert scene.web_count == 1500 and scene.web_cursor == 102
    assert scene.web_vertices().shape == (3000, 9)
    scene.step(601)
    assert np.all(scene.time - scene.web[:, 0, 7] >= 600)


def test_centroid_easing_and_straight_particles():
    scene = Scene(); scene.update(payload([event(1), event(2, 'write', 'b')]))
    scene.layout.pos[:] = [[-2, 0, 0], [2, 0, 0]]
    scene.layout.settled = True
    scene.agent_points[:] = [0, 0, 2]
    scene.step(.5)
    pos = scene.agent_points[scene.agent_slots['agent']]
    assert 0 < pos[2] < 2 and pos[0] == 0
    scene.flat_agent_positions = lambda: {a['id']: scene.agent_points[scene.agent_slots[a['id']]] for a in scene.data['agents']}
    particles = scene.particle_vertices(flat=True)
    assert np.all(particles[:, 7] == 2)
    assert np.all(particles[:, 1] == 0)
    np.testing.assert_allclose(rotated([[1, 100, 0], [2, -100, 0]], 12)[1],
                               rotated([[1, 100, 0]], 12)[0] * 2)


def test_squares_scale_with_zoom_and_clamp(gl):
    framebuffer = gl.simple_framebuffer((128, 128)); framebuffer.use()
    scene = Scene(); data = payload(); data['agents'] = []
    scene.update(data); scene.layout.pos[:] = 0
    scene.layout.settled = True
    renderer, camera = Renderer(gl), Camera2D()
    for zoom, expected in ((.1, 1), (1, 2), (3, 6), (20, 14)):
        camera.distance = camera.fit_distance / zoom
        renderer.draw(scene, camera, 128, 128)
        framebuffer.clear()
        renderer.points['size_limits'].value = (1., 14.)
        renderer.nodes.draw()
        pixels = np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
        assert np.count_nonzero(pixels.max(axis=2) > 100) == expected ** 2
        assert not hasattr(renderer, 'links') and not hasattr(renderer, 'dust')
    assert gl.error == 'GL_NO_ERROR'


def test_web_shader_fades_and_selection_dims_other_agents(gl):
    ctx = gl
    framebuffer = ctx.simple_framebuffer((128, 128)); framebuffer.use()
    scene = Scene(); scene.update(payload([event(1)]))
    scene.layout.pos[:] = [[2, 0, 0], [2, 0, 1]]
    scene.agent_points[:] = [[-2, 0, 0], [-2, 0, 1]]
    scene.flat_agent_positions = lambda: {a['id']: scene.agent_points[scene.agent_slots[a['id']]] for a in scene.data['agents']}
    scene.time = 1
    scene.rotation_time = 0
    scene.particles.clear()
    scene.layout.settled = True
    renderer, camera = Renderer(ctx), Camera2D()
    camera.distance = 4
    def brightness():
        framebuffer.clear(0, 0, 0, 1)
        renderer.draw(scene, camera, 128, 128)
        framebuffer.clear(0, 0, 0, 1)
        renderer.web_vao.render(moderngl.LINES, vertices=3000)
        pixels = np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
        return pixels[62:66, 62:66].max()
    full = brightness()
    scene.selection = 'helper'
    dim = brightness()
    assert 0 < dim < full / 4
    scene.selection = 'agent'
    assert brightness() == full
    scene.time = 300
    assert 0 < brightness() < full * .6
    scene.time = 601
    assert brightness() == 0
    renderer.release()
    framebuffer.release()


def test_bead_metadata_counts_direction_expiry_and_cap():
    scene = Scene()
    scene.update(payload([event(1), event(2), event(3, 'write')]))
    beads = scene.bead_vertices()
    assert beads.shape == (3, 8)
    assert np.all(beads[:, 4] == 1)  # newest event sets dominant direction
    np.testing.assert_allclose(beads[:, 5:], [[1, 212 / 255, 0]] * 3)
    assert np.all(scene.web[:3, :, 3:6] == 1)
    scene.time = 120
    assert len(scene.bead_vertices()) == 0
    scene.update(payload([event(4)]))
    assert scene.bead_vertices().shape == (1, 8)
    assert scene.bead_vertices()[0, 4] == 0
    scene.web_count = 1500
    scene.web[:, :, 7] = scene.time
    scene.web_targets[:] = 0
    scene.web_paths = [str(i // 3) for i in range(1500)]
    assert len(scene.bead_vertices()) == 1500


def test_beads_move_return_and_expire_on_gpu(gl):
    ctx = gl
    framebuffer = ctx.simple_framebuffer((128, 128)); framebuffer.use()
    scene = Scene(); scene.update(payload([event(1, 'write')]))
    scene.layout.pos[:] = [[2, 0, 0], [2, 0, 1]]
    scene.agent_points[:] = [[-2, 0, 0], [-2, 0, 1]]
    scene.flat_agent_positions = lambda: {a['id']: scene.agent_points[scene.agent_slots[a['id']]] for a in scene.data['agents']}
    renderer, camera = Renderer(ctx), Camera2D(); camera.distance = 4
    renderer.draw(scene, camera, 128, 128)
    metadata = renderer.bead_buffer.read()
    def bead_x(t):
        scene.time = t
        renderer.draw(scene, camera, 128, 128)
        framebuffer.clear(0, 0, 0, 1)
        renderer.bead_vao.render(moderngl.POINTS, vertices=renderer._bead_count)
        pixels = np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
        yy, xx = np.where((pixels[:, :, 0] > 200) & (pixels[:, :, 1] > 150))
        return xx.mean() if len(xx) else None
    assert bead_x(.5) < bead_x(1.5) < bead_x(3)
    assert bead_x(3.1) > bead_x(3.8)
    assert bead_x(120) is None
    assert renderer.bead_buffer.read() == metadata
    assert ctx.error == 'GL_NO_ERROR'
    renderer.release()
    framebuffer.release()


def test_gpt_bead_is_smooth_round_glowing_bead_not_pixel_square(gl):
    ctx = gl
    framebuffer = ctx.simple_framebuffer((64, 64)); framebuffer.use()
    scene = Scene(); data = payload([event(1)])
    data['agents'][0]['family'] = 'gpt'; scene.update(data)
    scene.time = 1
    scene.layout.pos[:] = 0; scene.agent_points[:] = 0
    scene.flat_agent_positions = lambda: {a['id']: scene.agent_points[scene.agent_slots[a['id']]] for a in scene.data['agents']}
    renderer, camera = Renderer(ctx), Camera2D()
    renderer.draw(scene, camera, 64, 64)
    framebuffer.clear(0, 0, 0, 1)
    renderer.bead_vao.render(moderngl.POINTS, vertices=1)
    pixels = np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).reshape(64, 64, 3)
    lum = pixels[:, :, 0]
    lit = lum > 5
    ys, xs = np.where(lit)
    assert len(xs) > 20
    # Bright white-hot core, smooth anti-aliased radial aura (intermediate values), circular (corners unlit).
    assert int(lum.max()) >= 245
    assert int(np.count_nonzero((lum > 20) & (lum < 220))) >= 12
    bbox_area = (int(xs.max()) - int(xs.min()) + 1) * (int(ys.max()) - int(ys.min()) + 1)
    assert int(np.count_nonzero(lit)) < bbox_area
    assert int(lum[int(ys.min()), int(xs.min())]) == 0
    assert int(lum[int(ys.max()), int(xs.max())]) == 0
    renderer.release()
    framebuffer.release()


def test_outer_ring_grouping_spacing_fixed_rotation_and_fades():
    scene = Scene(); data = payload()
    data['agents'].extend([dict(id='other', family='gpt'),
                           dict(id='grandchild', family='agy', parent='helper')])
    scene.update(data)
    scene.layout.pos[:] = [[-8, 0, 0], [8, 0, 0]]
    scene.layout.settled = True
    positions = scene.flat_agent_positions()
    assert list(positions) == ['agent', 'helper', 'grandchild', 'other']
    scene.step(1.01)   # settle the interpolation onto the slots
    points = np.array(list(scene.flat_agent_positions().values()))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 8.65)
    # One lane: neighbouring persistent slots, parent first, helpers beside their parent.
    slots = [scene.slots[k][1] for k in ('agent', 'helper', 'grandchild', 'other')]
    spread = max(min(abs(a - b), 72 - abs(a - b)) for a in slots for b in slots)
    assert len(set(slots)) == 4 and spread <= 4
    scene.time = 0
    assert scene.ring_opacity('agent') == 0
    scene.step(.2)
    assert scene.ring_opacity('agent') == pytest.approx(.5)
    scene.rotation_time = 100
    np.testing.assert_allclose(list(scene.flat_agent_positions().values()), points)
    scene.step(.2)
    scene.update(dict(data, agents=[a for a in data['agents'] if a['id'] != 'helper']))
    assert 'helper' in scene.flat_agent_positions()
    scene.step(.2)
    assert scene.ring_opacity('helper') == pytest.approx(1 - .2 / 1.5)
    scene.step(1.31)
    assert 'helper' not in scene.flat_agent_positions()


def test_ring_web_and_bead_endpoints_rotate_only_at_file(gl):
    scene = Scene(); scene.update(payload([event(1, 'write')]))
    scene.layout.pos[:] = [[2, 0, 0], [1, 0, 1]]
    scene.layout.settled = True
    renderer, camera = Renderer(gl), Camera2D()
    framebuffer = gl.simple_framebuffer((256, 256)); framebuffer.use()
    camera.fit(scene.layout.pos, 1)
    scene.time = 4  # start of the write bead's second cycle, fully faded in
    def bead_pixels(rotation):
        scene.rotation_time = rotation
        renderer.draw(scene, camera, 256, 256)
        framebuffer.clear()
        renderer.bead_vao.render(moderngl.POINTS, vertices=1)
        return np.frombuffer(framebuffer.read(components=3), dtype=np.uint8).copy()
    first = bead_pixels(0)
    assert first.max() > 200
    np.testing.assert_array_equal(bead_pixels(np.pi / .012), first)
    scene.time = 3  # destination of the slow outward trip
    assert not np.array_equal(bead_pixels(0), bead_pixels(np.pi / .012))
    endpoints = np.frombuffer(renderer.endpoints.read(), dtype='f4').reshape(1500, 2, 4)
    np.testing.assert_allclose(endpoints[0, 0, :3], scene.flat_agent_positions()['agent'])
    np.testing.assert_allclose(endpoints[0, 1, :3], scene.layout.pos[0])
    scene.update(dict(payload(), agents=[])); scene.time += 1.51
    renderer.draw(scene, camera, 256, 256)
    assert np.frombuffer(renderer.endpoints.read(), dtype='f4').reshape(1500, 2, 4)[0, 0, 3] == 0
    assert gl.error == 'GL_NO_ERROR'


def test_vbo_layout_and_upload_errors_are_rejected(gl):
    from render import upload
    renderer = Renderer(gl)
    with pytest.raises(ValueError, match='N x 8'):
        renderer.nodes.draw(np.zeros((2, 7)))
    with pytest.raises(ValueError, match='one phase'):
        renderer.nodes.draw(np.zeros((2, 8)), np.zeros(1))
    with pytest.raises(ValueError, match='exceeds capacity'):
        upload(gl, renderer.bead_buffer, bytes(renderer.bead_buffer.size + 1))
    class FailedDriver:
        error = 'GL_OUT_OF_MEMORY'
    with pytest.raises(RuntimeError, match='GL_OUT_OF_MEMORY'):
        upload(FailedDriver(), renderer.bead_buffer, bytes(32))


def finished(agent):
    return dict(agent, state='finished', status='idle')


def test_lane_slots_stay_put_under_shuffle_removal_new_workspaces_and_crowding():
    import random
    workspaces = ['/w/wt/alpha', '/w/wt/beta', '/w/review', '/w/main', '/w/brain', None]
    agents = [dict(id=f'w{i:02}', family='claude', lane_id=workspaces[i % 6], status='working') for i in range(70)]
    agents += [dict(id='w00-helper', family='gpt', lane_id=workspaces[0], parent='w00', status='working')]
    scene = Scene(); data = dict(payload(), agents=agents)
    scene.update(data); scene.layout.settled = True
    scene.flat_agent_positions()
    before = dict(scene.slots)
    assert len(set(before.values())) == len(before)                     # nobody shares a slot
    helper, parent = before['w00-helper'], before['w00']
    assert helper[0] == parent[0] and min(abs(helper[1] - parent[1]), 72 - abs(helper[1] - parent[1])) <= 2
    shuffled = agents[:]
    random.Random(4).shuffle(shuffled)
    scene.update(dict(data, agents=shuffled)); scene.flat_agent_positions()
    assert scene.slots == before                                        # feed order is irrelevant
    without = [a for a in shuffled if a['id'] != 'w07']
    scene.update(dict(data, agents=without + [dict(id='new', family='agy', lane_id='/w/wt/gamma')]))
    scene.flat_agent_positions()
    assert {k: v for k, v in scene.slots.items() if k not in ('new', 'w07')} == \
        {k: v for k, v in before.items() if k != 'w07'}                # a new lane moves nobody
    scene.time += 10
    scene.update(dict(data, agents=shuffled)); scene.flat_agent_positions()
    assert scene.slots['w07'] == before['w07']                         # the returning id keeps its slot
    ids = scene._ring_ids
    angles = np.arctan2(scene._ring_xyz[:, 2], scene._ring_xyz[:, 0])
    assert len(ids) == len(angles)


def test_departure_acceleration_shrink_arrival_and_slots_hold():
    scene = Scene(); data = payload()
    scene.update(data); scene.layout.settled = True
    scene.flat_agent_positions()
    start = scene.ring_motion(100)[0].copy()
    scene.time = .8
    np.testing.assert_allclose(scene.ring_motion(100)[0], scene._ring_xyz)
    assert np.linalg.norm(start[0]) > np.linalg.norm(scene._ring_xyz[0]) + 99
    scene.time = 1.2; scene.flat_agent_positions()
    old = scene.flat_agent_positions()['helper'].copy()
    scene.update(dict(data, agents=[finished(data['agents'][0]), data['agents'][1]]))   # confirmed finish
    scene.update(dict(data, agents=[data['agents'][1]]))
    np.testing.assert_allclose(scene.flat_agent_positions()['helper'], old)
    scene.time += .5; scene.flat_agent_positions()
    xyz, alpha, size, direction, progress = scene.ring_motion(100)
    gone = scene._ring_ids.index('agent')
    d1 = np.linalg.norm(xyz[gone] - scene._ring_xyz[gone])
    assert 0 < size[gone] < 1 and alpha[gone] == pytest.approx(2/3)
    scene.time += .5; scene.flat_agent_positions()
    xyz = scene.ring_motion(100)[0]
    assert np.linalg.norm(xyz[gone] - scene._ring_xyz[gone]) == pytest.approx(4 * d1)
    np.testing.assert_allclose(scene.flat_agent_positions()['helper'], old)   # no slot closure
    scene.time += .501
    assert list(scene.flat_agent_positions()) == ['helper']


def test_unexplained_absence_fades_in_place():
    scene = Scene(); data = payload()
    scene.update(data); scene.layout.settled = True
    scene.time = 1.2; scene.flat_agent_positions()
    scene.update(dict(data, agents=[data['agents'][1]]))     # no finish evidence
    scene.time += .75; scene.flat_agent_positions()
    xyz, alpha, size, direction, progress = scene.ring_motion(100)
    gone = scene._ring_ids.index('agent')
    np.testing.assert_allclose(xyz[gone], scene._ring_xyz[gone])
    assert progress[gone] == 0 and size[gone] == 1 and alpha[gone] == pytest.approx(.5)


def test_history_and_missed_last_row():
    scene = Scene(); data = payload()
    old = dict(id='finish:agent', kind='finish', agent_id='agent', t=1)
    scene.update(dict(data, receipts=[old]))                 # history at first sight
    assert not scene.finished
    scene.update(dict(data, agents=[data['agents'][1]], receipts=[old]))
    assert 'agent' not in scene.flying
    fresh = Scene(); fresh.update(data)
    fresh.update(dict(data, agents=[data['agents'][1]]))     # missed the 'finished' row...
    assert 'agent' not in fresh.flying
    fresh.update(dict(data, agents=[data['agents'][1]],
                      receipts=[dict(id='finish:agent', kind='finish', agent_id='agent', t=5)]))
    assert 'agent' in fresh.flying                           # ...but the receipt still lands it


def test_departure_cap_and_reappearance():
    scene = Scene(); data = payload()
    data['agents'] = [dict(id=str(i), family='claude') for i in range(80)]
    scene.update(data); scene.flat_agent_positions(); scene.time = 2
    scene.update(dict(data, agents=[])); scene.flat_agent_positions()
    assert len(scene.ring_agents) == 40
    aid = next(iter(scene.ring_agents))
    scene.update(dict(data, agents=[dict(id=aid, family='claude')]))
    scene.flat_agent_positions()
    assert scene.ring_agents[aid][2] is None
    scene.time += 1.6
    assert list(scene.flat_agent_positions()) == [aid]


def test_departure_gpu_streak_and_web_fade(gl):
    scene = Scene(); data = payload([event(1)])
    scene.update(data); scene.layout.settled = True; scene.time = 2
    renderer, camera = Renderer(gl), Camera2D()
    fb = gl.simple_framebuffer((256, 256)); fb.use()
    renderer.draw(scene, camera, 256, 256)
    scene.update(dict(data, agents=[finished(data['agents'][0]), data['agents'][1]], events=[]))
    scene.update(dict(data, agents=[data['agents'][1]], events=[]))
    scene.time += .3
    fb.clear(); renderer.draw(scene, camera, 256, 256)
    tails = np.frombuffer(renderer.streaks.buffer.read(), dtype='f4')[:18].reshape(2, 9)
    assert renderer.streaks.count == 2
    assert tails[0, 6] == 0 and tails[1, 6] > 0
    np.testing.assert_allclose(tails[:, 3:6], [[1, 212/255, 0]] * 2)
    endpoints = np.frombuffer(renderer.endpoints.read(), dtype='f4').reshape(1500, 2, 4)
    assert endpoints[0, 0, 3] == pytest.approx(.8)
    fb.clear(); renderer.streaks.draw()
    assert np.frombuffer(fb.read(components=3), dtype=np.uint8).max() > 0
    scene.time += 1.21
    renderer.draw(scene, camera, 256, 256)
    assert renderer.streaks.count == 0
    assert np.frombuffer(renderer.endpoints.read(), dtype='f4').reshape(1500, 2, 4)[0, 0, 3] == 0
    assert gl.error == 'GL_NO_ERROR'


def test_missing_id_without_finish_draws_zero_streak_vertices(gl):
    scene = Scene(); data = payload([event(1)])
    scene.update(data); scene.layout.settled = True; scene.time = 2
    renderer, camera = Renderer(gl), Camera2D()
    fb = gl.simple_framebuffer((256, 256)); fb.use()
    renderer.draw(scene, camera, 256, 256)
    scene.update(dict(data, agents=[data['agents'][1]], events=[]))
    scene.time += .3
    renderer.draw(scene, camera, 256, 256)
    assert renderer.streaks.count == 0
    assert gl.error == 'GL_NO_ERROR'


def test_old_events_age_from_source_time_not_arrival():
    scene = Scene()
    old = dict(id='e1', t=1000., agent_id='agent', op='write', path='b')
    scene.update(dict(payload([old]), ts=1000. + 7200))       # two hours old: no flash, no beads
    assert not scene.flashes and not scene.particles and scene.web_count == 0
    recent = dict(id='e2', t=8195., agent_id='agent', op='write', path='b')
    scene.update(dict(payload([old, recent]), ts=8200.))
    assert scene.web_count == 1 and scene.web[0, 0, 7] == pytest.approx(scene.time - 5)
    assert 'b' in scene.flashes


def test_fresh_file_flight_survives_two_poll_hops():
    scene = Scene()
    event = dict(id='delayed', t=95., agent_id='agent', op='read', path='b')
    scene.update(dict(payload([event]), ts=100.))
    scene.time += .5
    assert len(scene.particle_vertices(flat=True)) > 0
    scene.update(dict(payload([event]), ts=102.))
    assert len(scene.particles) == 5  # repeated snapshots never replay the train
    scene.step(5)
    assert not len(scene.particle_vertices(flat=True))
    old = dict(event, id='backlog', t=80.)
    scene.update(dict(payload([old]), ts=102.))
    assert not len(scene.particle_vertices(flat=True))


def test_shell_file_operand_is_tile_activity_not_a_shuttle():
    scene = Scene()
    event = dict(id='bash-read', t=100., agent_id='agent', op='read', path='b', activity_only=True)
    scene.update(dict(payload([event]), ts=100.))
    assert not scene.particles and not scene.web_count


def test_confirmed_edit_glow_fades_on_gpu_without_upload(gl):
    scene = Scene()
    data = dict(payload([dict(event(7200, 'write'), evidence='confirmed'),
                         dict(event(3600, 'write', 'b'), evidence='confirmed')]),
                ts=7200, agents=[])
    scene.update(data)
    scene.layout.pos[:] = [[-2, 0, 0], [2, 0, 0]]
    scene.layout.settled = True
    scene.rotation_time = 0
    renderer, camera = Renderer(gl), Camera2D()
    fb = gl.simple_framebuffer((128, 128)); fb.use()
    def pixels():
        renderer.draw(scene, camera, 128, 128)
        fb.clear()
        renderer.points['halo'].value = 1.
        renderer.nodes.draw()
        renderer.points['halo'].value = 0.
        renderer.nodes.draw()
        return np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(128, 128, 3)
    fresh = pixels()
    assert fresh[:, :64].max() > fresh[:, 64:].max() > 100
    assert np.count_nonzero(fresh[:, :64]) > np.count_nonzero(fresh[:, 64:])
    cached = renderer.nodes.buffer.read()
    scene.time = 750
    halfway = pixels()
    assert fresh[:, :64].max() > halfway[:, :64].max() > halfway[:, 64:].max()
    scene.time = 1500
    faded = pixels()
    assert faded[:, :64].max() == faded[:, 64:].max()
    assert renderer.nodes.buffer.read() == cached
    assert gl.error == 'GL_NO_ERROR'


def test_only_confirmed_edits_refresh_timestamp_and_late_confirmation_works():
    scene = Scene()
    attempt = dict(event(100, 'write'), id='edit', evidence='attempt')
    scene.update(dict(payload([attempt, event(100, 'read', 'b')]), ts=100))
    assert not scene.last_edits
    scene.time = 5
    confirmed = dict(attempt, evidence='confirmed', ok=True)
    scene.update(dict(payload([confirmed]), ts=105))
    assert scene.last_edits == {'a': 0}
    revision = scene.edit_revision
    scene.time = 10
    scene.update(dict(payload([confirmed, event(110)]), ts=110))
    assert scene.last_edits == {'a': 0} and scene.edit_revision == revision
    scene.update(dict(payload([dict(confirmed, id='failed', t=110, ok=False)]), ts=110))
    assert scene.last_edits == {'a': 0}


def test_confirmed_built_history_keeps_source_age():
    scene = Scene()
    built = dict(path='a', last_t=4000, exists=True, evidence='confirmed')
    scene.update(dict(payload(), ts=4600, built=[built]))
    assert scene.last_edits == {'a': -600}
    scene.time = 20
    scene.update(dict(payload(), ts=4620, built=[built]))
    assert scene.last_edits == {'a': -600}


def test_file_decay_runs_in_shader_without_topology_poll(gl):
    frame = gl.simple_framebuffer((128, 128)); frame.use()
    data = payload(); data['agents'] = []; data['ts'] = 10000
    data['nodes'] = [dict(id='a', cluster='vault', deg=0, last_touch=4600)]
    scene = Scene(); scene.update(data)
    scene.layout.pos[:] = 0; scene.layout.settled = True
    renderer, camera = Renderer(gl), Camera2D()
    def brightness(t):
        scene.time = t
        renderer.draw(scene, camera, 128, 128)
        frame.clear()
        renderer.nodes.draw()
        return np.frombuffer(frame.read(components=3), dtype=np.uint8).sum()
    full = brightness(0)
    vbo = renderer.nodes.buffer.read()
    half = brightness(900)
    gone = brightness(1800)
    assert full > half > gone == 0
    assert renderer.nodes.buffer.read() == vbo
