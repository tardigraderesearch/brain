"""Tests for enlarged top HUD bar, Cord-mode smooth glowing bead shuttles, and rescaled ring/rope wiggle."""
import math

import moderngl
import numpy as np

from agent_ring import (
    AgentRing,
    ring_radius,
    ring_wiggle_amplitude,
    ring_wiggle_speed,
    rope_wiggle_amp_scale,
    rope_wiggle_speed,
    ship_radius,
    wiggle_curve,
)
from hud import HUD
from model import Scene
from render import Camera2D, Renderer


def _agent(aid, family='claude', lane='native', status='working', state='working', **extra):
    row = dict(
        id=aid,
        family=family,
        lane=lane,
        lane_id=lane,
        cwd=f'/p/{lane}',
        task=f'Task {aid}',
        action=f'Editing {aid}.py',
        target=f'/p/{lane}/a.py',
        status=status,
        state=state,
        task_started=1000.0,
        last_evidence=1719.0,
    )
    row.update(extra)
    return row


def _payload(agents=None, events=None, ts=1720.0):
    clusters = [
        dict(id='vault', label='Vault', kind='vault', anchor=[0.0, 0.0, 0.0]),
        dict(id='native', label='native', kind='project', anchor=[-2.4, 0.0, 1.3]),
        dict(id='collectors', label='collectors', kind='project', anchor=[2.3, 0.0, -1.4]),
    ]
    nodes = [
        dict(id='/p/vault/README.md', cluster='vault', label='README.md', deg=2),
        dict(id='/p/native/a.py', cluster='native', label='a.py', deg=3),
        dict(id='/p/native/b.py', cluster='native', label='b.py', deg=2),
        dict(id='/p/collectors/c.py', cluster='collectors', label='c.py', deg=3),
        dict(id='/p/collectors/d.py', cluster='collectors', label='d.py', deg=2),
    ]
    links = [
        dict(s='/p/native/a.py', t='/p/native/b.py'),
        dict(s='/p/collectors/c.py', t='/p/collectors/d.py'),
    ]
    if agents is None:
        agents = [
            _agent('a_read', family='claude', lane='native', target='/p/native/a.py'),
            _agent('a_write', family='agy', lane='collectors', target='/p/collectors/c.py'),
            _agent('a_idle', family='gpt', lane='native', status='idle', state='waiting', target=None),
        ]
    return dict(
        ts=ts,
        clusters=clusters,
        nodes=nodes,
        links=links,
        agents=agents,
        events=list(events or ()),
        built=[],
        errors=[],
        receipts=[],
        needs_you=[],
    )


def _top_bar_hits(hits):
    """Return top-bar interactive boxes, merging the two halves of agents_per_temp into one pill."""
    kinds = {'retrieve', 'toggle', 'activity_mode', 'galaxy_skin', 'labels', 'agents_per_temp'}
    out = []
    apt = [h for h in hits if h[4] == 'agents_per_temp']
    if apt:
        out.append((
            min(h[0] for h in apt),
            min(h[1] for h in apt),
            max(h[2] for h in apt),
            max(h[3] for h in apt),
            'agents_per_temp',
            None,
        ))
    for h in hits:
        if h[4] in kinds and h[4] != 'agents_per_temp':
            out.append(h)
    return out


def _boxes_overlap(a, b, eps=1e-4):
    return (a[0] < b[2] - eps and b[0] < a[2] - eps and a[1] < b[3] - eps and b[1] < a[3] - eps)


def test_top_bar_text_height_scaling_and_no_overlap_at_1920_and_2560(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    data = _payload()

    # 1) Default hud_font_size (18) AND compact ui.json font_size (13) both have text height >= 22 px.
    for font_size in (18.0, 13.0):
        hud = HUD()
        hud.font_size = font_size
        hud.update(data, 100.0)
        scale = hud.font_scale
        texts, _rects, hits = hud.layout(1920.0 / scale, 1080.0 / scale, 100.0)
        top_labels = [
            t for t in texts
            if t[0] in ('Retrieve', 'Ring: on', 'Activity:', 'Shuttles', 'Galaxy:', 'Classic', 'Cord', 'Labels:', 'On', 'Off')
            or t[0].startswith(('Agents per temp:', 'Temp:', 'Cords:', 'Lane cords:'))
        ]
        assert len(top_labels) >= 13
        for label_text, _x, _y, sz, _color in top_labels:
            px_h = sz * scale
            assert px_h >= 22.0, f'{label_text!r} at font_size={font_size} was {px_h:.2f} px (< 22)'
        # Click target heights are roughly 1.8-2x bigger than legacy 17*scale (at font_size=13: ~50 px vs 24.5 px).
        bar_hits = _top_bar_hits(hits)
        for box in bar_hits:
            pill_h_px = (box[3] - box[1]) * scale
            assert pill_h_px >= 48.0

    # 2) Scales smoothly with hud_font_size (+/-) while keeping a large minimum even at font_size=9.
    hud_scale = HUD()
    sizes_px = []
    for fs in (9.0, 12.0, 13.0, 18.0, 24.0):
        hud_scale.font_size = fs
        sizes_px.append(hud_scale.top_bar_font_px())
    assert sizes_px[0] >= 19.0
    assert all(a < b for a, b in zip(sizes_px, sizes_px[1:]))

    # 3) Zero overlap and zero clipping at 1920 and 2560 across panel and font configurations.
    for width_px, height_px in ((1920, 1080), (2560, 1440)):
        for font_size in (13.0, 18.0, 24.0):
            for left_on in (True, False):
                hud = HUD()
                hud.font_size = font_size
                hud.panels['left'] = left_on
                hud.update(data, 100.0)
                scale = hud.font_scale
                w, h = width_px / scale, height_px / scale
                texts, rects, hits = hud.layout(w, h, 100.0)
                hud.hit_rows = hits
                geo = hud.geometry(width_px, height_px)
                mx, my, mw, mhh = (v / scale for v in geo['map'])

                # Collect ALL top-bar pill rects (including non-clickable Temp readout pill).
                bar_hits = _top_bar_hits(hits)
                assert len(bar_hits) == 11  # 12 controls minus the read-only Temp readout
                pill_h = bar_hits[0][3] - bar_hits[0][1]
                bar_rects = [
                    (rx, ry, rx + rw, ry + rh)
                    for rx, ry, rw, rh, _c in rects
                    if abs(rh - pill_h) < 1e-3 and ry >= my and ry + rh <= h + 1e-3
                ]
                assert len(bar_rects) == 12

                # No two pills overlap, and every pill stays strictly inside the map viewport.
                for i, box in enumerate(bar_rects):
                    assert box[0] >= mx - 1e-3, f'clipped left at {width_px} fs={font_size} left={left_on}'
                    assert box[2] <= mx + mw + 1e-3, f'clipped right at {width_px} fs={font_size} left={left_on}'
                    assert box[1] >= my - 1e-3 and box[3] <= h + 1e-3
                    for j in range(i + 1, len(bar_rects)):
                        assert not _boxes_overlap(box, bar_rects[j]), (
                            f'overlap between pills {i} and {j} at {width_px} fs={font_size} left={left_on}: '
                            f'{box} vs {bar_rects[j]}'
                        )

                # Every interactive top-bar pill hit-tests cleanly at its center.
                for box in bar_hits:
                    cx = (box[0] + box[2]) * 0.5 * scale
                    cy = (box[1] + box[3]) * 0.5 * scale
                    if box[4] == 'agents_per_temp':
                        lx = (box[0] + (box[2] - box[0]) * 0.25) * scale
                        rx = (box[0] + (box[2] - box[0]) * 0.75) * scale
                        assert hud.item_at(lx, cy) == ('agents_per_temp', -1)
                        assert hud.item_at(rx, cy) == ('agents_per_temp', 1)
                    else:
                        assert hud.item_at(cx, cy) == (box[4], box[5])


def test_cord_mode_draws_smooth_glowing_beads_on_read_write_riding_wiggle(gl):
    file_r = '/p/native/a.py'
    file_w = '/p/collectors/c.py'
    scene = Scene(
        ring_enabled=True,
        ring_cords_enabled=False,
        lane_cords_enabled=True,
        activity_mode='cord',
        ring_temp=2.5,
    )
    scene.update(_payload(events=[], ts=1720.0))
    scene.layout.pos[:] = [
        [0.0, 0.0, 0.0],
        [-2.5, 0.0, 1.3],
        [-2.1, 0.0, 1.7],
        [2.4, 0.0, -1.4],
        [2.8, 0.0, -1.8],
    ]
    scene.layout.settled = True
    scene.rotation_time = 0.0
    scene.time = 5.0

    # Before any read/write events, Cord mode emits zero cord shuttle beads.
    bubbles_xz = {aid: pos[[0, 2]] for aid, pos in scene.flat_agent_positions().items()}
    targets = scene.cord_targets(rotation_time=0.0)
    assert len(scene.agent_ring.cord_mode_shuttles(
        bubbles_xz, targets, scene._live_agents_map(), now_time=scene.time,
    )) == 0

    # Ingest fresh read & write events -> spawns Cord-mode beads riding each agent's live magnetic cord.
    scene.update(_payload(
        events=[
            dict(id='cord_r1', t=1720.8, agent_id='a_read', op='read', path=file_r),
            dict(id='cord_w1', t=1720.9, agent_id='a_write', op='write', path=file_w),
        ],
        ts=1721.0,
    ))
    scene.layout.settled = True
    bubbles_xz = {aid: pos[[0, 2]] for aid, pos in scene.flat_agent_positions().items()}
    targets = scene.cord_targets(rotation_time=0.0)
    assert targets['a_read']['mode'] == 'work' and targets['a_read']['target_path'] == file_r
    assert targets['a_write']['mode'] == 'work' and targets['a_write']['target_path'] == file_w

    def _dist_to_polyline(pt, poly):
        best = float('inf')
        for i in range(len(poly) - 1):
            a, b = poly[i], poly[i + 1]
            ab = b - a
            denom = float(ab[0] * ab[0] + ab[1] * ab[1])
            u = 0.0 if denom < 1e-12 else max(0.0, min(1.0, float(np.dot(pt - a, ab) / denom)))
            best = min(best, float(np.linalg.norm(pt - (a + u * ab))))
        return best

    t_early, t_late = 5.3, 6.4
    beads_early = scene.agent_ring.cord_mode_shuttles(
        bubbles_xz, targets, scene._live_agents_map(), now_time=t_early,
    )
    beads_late = scene.agent_ring.cord_mode_shuttles(
        bubbles_xz, targets, scene._live_agents_map(), now_time=t_late,
    )
    assert len(beads_early) >= 8 and len(beads_late) >= 8
    assert not np.allclose(beads_early[:, :2], beads_late[:, :2])

    # Every read/write bead rides directly on the live wiggly cord curve (not a straight line).
    for aid, t_check, beads in (('a_read', t_early, beads_early), ('a_write', t_late, beads_late)):
        p0 = bubbles_xz[aid]
        p3 = targets[aid]['target_xz']
        wb = targets[aid]['work_blend']
        dist = float(np.linalg.norm(p3 - p0))
        samples = max(20, min(36, int(round(18 + dist * 3.5))))
        poly = scene.agent_ring.lane_cord_points(aid, p0, p3, now_time=t_check, samples=samples, work_blend=wb)
        dists = [_dist_to_polyline(row[:2], poly) for row in beads]
        assert sum(1 for d in dists if d < 1e-3) >= 4

    # OpenGL render in Cord mode draws cord beads visibly (and keeps straight-line Shuttles off).
    scene.time = t_early
    renderer, camera = Renderer(gl), Camera2D()
    camera.fit(scene.layout.pos, 1.0, padding=2.25)
    fb = gl.simple_framebuffer((360, 360))
    fb.use()
    try:
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 360, 360)
        assert renderer._last_shuttles_drawn is False
        assert renderer._last_cord_shuttle_count >= 8
        assert renderer._last_lane_cord_verts > 0

        # Isolate cord bead draw call to verify smooth glowing round orbs appear on the framebuffer.
        fb.clear(0.0, 0.0, 0.0, 1.0)
        renderer.rope_bead_vao.render(moderngl.POINTS, vertices=renderer._last_cord_shuttle_count)
        pix = np.frombuffer(fb.read(components=3), dtype=np.uint8).reshape(360, 360, 3)
        lum = pix.max(axis=2)
        assert int(np.count_nonzero(lum > 20)) > 40
        assert int(lum.max()) >= 220
        assert int(np.count_nonzero((lum > 20) & (lum < 210))) >= 20  # smooth radial aura

        # Shuttles mode remains unchanged: draws straight-line shuttles and zero cord-mode beads.
        scene.activity_mode = 'shuttles'
        fb.clear(0.018, 0.026, 0.045, 1.0)
        renderer.draw(scene, camera, 360, 360)
        assert renderer._last_shuttles_drawn is True
        assert renderer._last_cord_shuttle_count == 0
        assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()


def test_ring_rope_and_beads_wiggle_amp_decreases_speed_increases_and_bounded():
    g_r = 3.0
    r_ring = ring_radius(g_r)
    r_ship = ship_radius(g_r)

    temps = (0.0, 0.5, 1.0, 1.3, 2.0, 3.0, 5.0, 7.0, 8.5, 10.0)
    ring_amps = [ring_wiggle_amplitude(t, g_r) for t in temps]
    rope_scales = [rope_wiggle_amp_scale(t) for t in temps]
    curves = [wiggle_curve(t) for t in temps]
    ring_speeds = [ring_wiggle_speed(t) for t in temps]
    rope_speeds = [rope_wiggle_speed(t) for t in temps]

    # 1) Amplitude is strictly monotonically DECREASING with temp, visible at every temp (no flat ring at 10), and bounded.
    assert all(a > b for a, b in zip(ring_amps, ring_amps[1:]))
    assert all(a > b for a, b in zip(rope_scales, rope_scales[1:]))
    assert all(a > b for a, b in zip(curves, curves[1:]))
    assert ring_amps[0] >= 0.35          # big, clearly visible wave at temp 0
    assert ring_amps[-1] >= 0.08         # tight ripple, still clearly visible at temp 10 (never flat)
    assert curves[0] == 1.0
    assert 0.20 <= curves[-1] <= 0.35
    assert ring_wiggle_amplitude(-5.0, g_r) == ring_wiggle_amplitude(0.0, g_r)
    assert ring_wiggle_amplitude(10.0, g_r) == ring_wiggle_amplitude(50.0, g_r)
    assert rope_wiggle_amp_scale(-5.0) == rope_wiggle_amp_scale(0.0)
    assert rope_wiggle_amp_scale(10.0) == rope_wiggle_amp_scale(50.0)
    assert (ring_wiggle_amplitude(0.0, g_r) - ring_wiggle_amplitude(3.0, g_r)) > (
        ring_wiggle_amplitude(7.0, g_r) - ring_wiggle_amplitude(10.0, g_r)
    )

    # 2) Wave speed is strictly monotonically INCREASING with temp (slow lazy at 0 -> fast shimmer at 10) and bounded.
    assert all(a < b for a, b in zip(ring_speeds, ring_speeds[1:]))
    assert all(a < b for a, b in zip(rope_speeds, rope_speeds[1:]))
    assert ring_speeds == rope_speeds
    assert 0.25 <= ring_speeds[0] <= 0.70   # genuinely slow, lazy undulation at temp 0
    assert 3.0 <= ring_speeds[-1] <= 5.5    # fast shimmering ripple at temp 10, bounded
    assert rope_wiggle_speed(-5.0) == rope_wiggle_speed(0.0)
    assert rope_wiggle_speed(10.0) == rope_wiggle_speed(50.0)

    # 3) Actual ring geometry: amplitude monotonically decreases, wave angular speed monotonically increases,
    #    bounded strictly clear of inner bubbles, galaxy, and HUD at every temp.
    times = np.linspace(0.0, 8.0, 161)
    dt = float(times[1] - times[0])
    measured_amp = {}
    measured_omega = {}
    for temp in (0.0, 1.0, 3.0, 6.0, 10.0):
        ring = AgentRing(seed=7, temp=temp)
        ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes')])
        seg = ring.layout()[0]
        angles = np.linspace(seg.start_angle, seg.end_angle, 33)
        dr_t = np.stack([ring.ring_cord_radial_offset(angles, seg, g_r, now_time=float(t)) for t in times], axis=0)
        radii_t = r_ring + dr_t
        measured_amp[temp] = float(np.max(np.abs(dr_t)))
        dr_c = dr_t - dr_t.mean(axis=0, keepdims=True)
        rms_dr = float(np.sqrt(np.mean(dr_c ** 2)))
        rms_v = float(np.sqrt(np.mean((np.diff(dr_t, axis=0) / dt) ** 2)))
        measured_omega[temp] = rms_v / max(1e-9, rms_dr)
        min_r = float(radii_t.min())
        max_r = float(radii_t.max())
        assert min_r > r_ship + 0.05, f'ring came too close to inner bubbles at temp={temp}: min_r={min_r}'
        assert min_r > g_r + 0.35, f'ring came too close to galaxy at temp={temp}: min_r={min_r}'
        assert max_r < g_r + 1.75, f'ring came too close to HUD at temp={temp}: max_r={max_r}'

    assert measured_amp[0.0] > measured_amp[1.0] > measured_amp[3.0] > measured_amp[6.0] > measured_amp[10.0]
    assert measured_amp[0.0] >= 0.30
    assert measured_amp[10.0] >= 0.07   # clearly visible ripple, never flat at 10
    assert measured_omega[0.0] < measured_omega[1.0] < measured_omega[3.0] < measured_omega[6.0] < measured_omega[10.0]

    # 4) Sub-shuttle ropes follow the exact same normalized amplitude ratio & speed as the ring.
    ratio_ring = ring_wiggle_amplitude(1.0, g_r) / ring_wiggle_amplitude(10.0, g_r)
    ratio_rope = rope_wiggle_amp_scale(1.0) / rope_wiggle_amp_scale(10.0)
    assert math.isclose(ratio_ring, ratio_rope, rel_tol=1e-9)

    # 5) Rope/cord beads ride the wiggly curves and obey the same rule:
    #    amplitude monotonically decreases (still visible at 10) and wave speed monotonically increases.
    p0 = np.array([3.5, 0.0])
    p3 = np.array([0.8, 1.2])
    chord = p3 - p0
    perp = np.array([-chord[1], chord[0]]) / float(np.linalg.norm(chord))
    bead_times = np.linspace(0.0, 16.0, 321)
    bead_dt = float(bead_times[1] - bead_times[0])
    cord_bead_span, cord_bead_omega = {}, {}
    lane_bead_span, lane_bead_omega = {}, {}
    umb_bead_span, umb_bead_omega = {}, {}
    for temp in (0.0, 4.0, 10.0):
        ring = AgentRing(seed=7, temp=temp)
        a1 = _agent('a1', 'claude', target='/p/native/a.py')
        ring.sync([a1])
        ring.spin.angle = 1.4
        cord_lat, lane_lat, umb_pts_list = [], [], []
        for t in bead_times:
            ft = float(t)
            ring._entries['a1'].cord_shuttles = [(ft - 1.2, 'write')]
            c_beads = ring.cord_mode_shuttles(
                {'a1': p0},
                {'a1': dict(target_xz=p3, work_blend=1.0, alpha_scale=1.0)},
                {'a1': a1},
                now_time=ft,
            )
            assert len(c_beads) == 4
            cord_lat.append(float(np.dot(c_beads[0, :2] - p0, perp)))

            ring._entries['a1'].rope_shuttles = [(ft - 0.7, 'write')]
            l_beads = ring.lane_cord_shuttles(
                {'a1': p0},
                {'a1': dict(target_xz=p3, work_blend=0.0, alpha_scale=1.0)},
                {'a1': a1},
                now_time=ft,
            )
            assert len(l_beads) == 4
            lane_lat.append(float(np.dot(l_beads[0, :2] - p0, perp)))

            u_beads = ring.umbilicus_shuttles(g_r, now_time=ft, world_per_px=0.02)
            assert len(u_beads) == 4
            umb_pts_list.append(u_beads[0, :2])

        c_arr = np.asarray(cord_lat, dtype=float)
        c_c = c_arr - c_arr.mean()
        cord_bead_span[temp] = float(c_arr.max() - c_arr.min())
        cord_bead_omega[temp] = float(np.sqrt(np.mean((np.diff(c_arr) / bead_dt) ** 2)) / max(1e-9, np.sqrt(np.mean(c_c ** 2))))

        l_arr = np.asarray(lane_lat, dtype=float)
        l_c = l_arr - l_arr.mean()
        lane_bead_span[temp] = float(l_arr.max() - l_arr.min())
        lane_bead_omega[temp] = float(np.sqrt(np.mean((np.diff(l_arr) / bead_dt) ** 2)) / max(1e-9, np.sqrt(np.mean(l_c ** 2))))

        u_arr = np.asarray(umb_pts_list, dtype=float)
        u_c = u_arr - u_arr.mean(axis=0, keepdims=True)
        umb_bead_span[temp] = float(np.linalg.norm(u_c, axis=1).max())
        umb_bead_omega[temp] = float(
            np.sqrt(np.mean(np.sum((np.diff(u_arr, axis=0) / bead_dt) ** 2, axis=1)))
            / max(1e-9, np.sqrt(np.mean(np.sum(u_c ** 2, axis=1))))
        )

    assert cord_bead_span[0.0] > cord_bead_span[4.0] > cord_bead_span[10.0] > 0.05
    assert cord_bead_omega[0.0] < cord_bead_omega[4.0] < cord_bead_omega[10.0]
    assert lane_bead_span[0.0] > lane_bead_span[4.0] > lane_bead_span[10.0] > 0.04
    assert lane_bead_omega[0.0] < lane_bead_omega[4.0] < lane_bead_omega[10.0]
    assert umb_bead_span[0.0] > umb_bead_span[4.0] > umb_bead_span[10.0] > 0.04
    assert umb_bead_omega[0.0] < umb_bead_omega[4.0] < umb_bead_omega[10.0]
