"""Tests for activity-driven Ring temp, Agents per temp (1-10) control, easing, and ui.json migration."""
import json
import math
import queue
import threading
from types import SimpleNamespace

import numpy as np
import pyglet
from pyglet.window import mouse

import brain_native
from agent_ring import (
    AGENTS_PER_TEMP_MAX,
    AGENTS_PER_TEMP_MIN,
    AgentRing,
    DEFAULT_AGENTS_PER_TEMP,
    DEFAULT_RING_TEMP,
    RingSpin,
    compute_target_ring_temp,
    count_active_agents,
    ring_radius,
    wave_height,
)
from hud import AGENTS_PER_TEMP_VERSION, GALAXY_SKIN_VERSION, HUD
from model import Scene
from render import Camera2D, Renderer


def _agent(aid, family='claude', status='working', state='working', **extra):
    row = dict(
        id=aid,
        family=family,
        lane='Brain',
        task=f'Task {aid}',
        action=f'Editing {aid}.py',
        target=f'/p/{aid}.py',
        status=status,
        state=state,
        task_started=1000.0,
        last_evidence=1712.0,
        activity=dict(start=1600.0, step=4.0, values=[1, 3, 6, 2, 9] + [4] * 25),
    )
    row.update(extra)
    return row


def _payload(agents=None, events=None, ts=1720.0):
    if agents is None:
        agents = [_agent('a1', 'claude'), _agent('a2', 'hermes'), _agent('a3', 'agy')]
    return dict(
        ts=ts,
        clusters=[dict(id='vault', label='Vault', kind='vault', anchor=[0.0, 0.0, 0.0])],
        nodes=[
            dict(id='/p/a1.py', cluster='vault', deg=2),
            dict(id='/p/a2.py', cluster='vault', deg=2),
        ],
        links=[dict(s='/p/a1.py', t='/p/a2.py')],
        agents=agents,
        events=list(events or ()),
        built=[],
        errors=[],
        receipts=[],
        needs_you=[],
    )


def test_activity_ring_temp_defaults_everywhere(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    assert DEFAULT_AGENTS_PER_TEMP == 1
    assert AGENTS_PER_TEMP_MIN == 1
    assert AGENTS_PER_TEMP_MAX == 10
    assert DEFAULT_RING_TEMP == 0.0
    assert HUD().agents_per_temp == 1
    assert HUD().ring_temp == 0.0
    assert Scene().agents_per_temp == 1
    assert Scene().ring_temp == 0.0
    assert AgentRing().agents_per_temp == 1
    assert AgentRing().temp == 0.0
    assert RingSpin().temp == 0.0


def test_ring_temp_from_active_count_and_n_including_fractions():
    assert compute_target_ring_temp(0, 1) == 0.0
    assert compute_target_ring_temp(3, 1) == 3.0
    assert compute_target_ring_temp(3, 2) == 1.5
    assert compute_target_ring_temp(5, 4) == 1.25
    assert math.isclose(compute_target_ring_temp(1, 3), 1.0 / 3.0, rel_tol=1e-9)

    agents = [
        _agent('a1', 'claude', status='working', state='working', action='Editing a1.py'),
        _agent('a2', 'hermes', status='working', state='thinking', action='Thinking...'),
        _agent('a3', 'agy', status='working', state='working', action='Running pytest'),
    ]
    scene = Scene(ring_enabled=True, agents_per_temp=2)
    scene.update(_payload(agents=agents))
    assert scene.active_agent_count == 3
    assert scene.target_ring_temp == 1.5

    scene.agents_per_temp = 1
    assert scene.target_ring_temp == 3.0

    scene.agents_per_temp = 4
    assert scene.target_ring_temp == 0.75


def test_idle_and_departing_agents_ignored_matching_v6_segmented_bars():
    thinking_a = _agent('th1', 'hermes', status='working', state='thinking', action='Thinking...')
    working_b = _agent('wk1', 'claude', status='working', state='working', action='Editing model.py')
    idle_agents = [
        _agent('id_status', 'gpt', status='idle', state='working'),
        _agent('id_idle', 'gpt', status='working', state='idle'),
        _agent('id_wait', 'gpt', status='working', state='waiting'),
        _agent('id_wait_needs', 'gpt', status='working', state='waiting', needs_you=True),
        _agent('id_ready', 'gpt', status='working', state='ready'),
        _agent('id_quiet', 'gpt', status='working', state='quiet'),
        _agent('id_lost', 'gpt', status='working', state='lost'),
        _agent('id_failed', 'gpt', status='working', state='failed'),
        _agent('id_finished', 'gpt', status='working', state='finished'),
        _agent('id_cancelled', 'gpt', status='working', state='cancelled'),
        _agent('id_done', 'gpt', status='working', state='done'),
        _agent('id_dead', 'gpt', status='working', state='dead'),
    ]
    all_agents = [thinking_a, working_b, *idle_agents]
    assert count_active_agents(all_agents) == 2

    ring = AgentRing(seed=3, agents_per_temp=1)
    ring.sync(all_agents, epoch=1720.0)
    assert ring.active_agent_count == 2
    assert ring.target_temp == 2.0

    # Exact parity with v6 segmented bars: active agents have bars, ignored idle agents have none.
    g_r = 3.0
    segs_with_bars = {
        seg.aid
        for seg in ring.layout()
        if len(ring.waveform_bars(seg, g_r, epoch=1720.0, now_time=0.5)['a0']) > 0
    }
    assert segs_with_bars == {'th1', 'wk1'}

    # Removing an active agent immediately drops it from active_agent_count even while its segment fades out.
    ring.sync([thinking_a, *idle_agents], epoch=1721.0)
    assert ring.active_agent_count == 1
    assert ring.target_temp == 1.0

    # When all agents are idle, target_temp drops to 0.0.
    ring.sync(idle_agents, epoch=1722.0)
    assert ring.active_agent_count == 0
    assert ring.target_temp == 0.0


def test_ring_temp_caps_at_10():
    assert compute_target_ring_temp(10, 1) == 10.0
    assert compute_target_ring_temp(15, 1) == 10.0
    assert compute_target_ring_temp(25, 2) == 10.0
    assert compute_target_ring_temp(15, 2) == 7.5
    assert compute_target_ring_temp(15, 10) == 1.5

    many = [_agent(f'a{i}', 'claude', status='working', state='working') for i in range(14)]
    scene = Scene(ring_enabled=True, agents_per_temp=1)
    scene.update(_payload(agents=many))
    assert scene.active_agent_count == 14
    assert scene.target_ring_temp == 10.0

    for _ in range(220):
        scene.step(0.1)
    assert scene.ring_temp == 10.0
    assert scene.agent_ring.cordness == 0.0

    scene.agents_per_temp = 2
    assert scene.target_ring_temp == 7.0


def test_ring_temp_eases_smoothly_up_down_and_on_n_change_never_snaps():
    active4 = [
        _agent(f'w{i}', 'claude', status='working', state='working' if i % 2 == 0 else 'thinking')
        for i in range(4)
    ]
    idle4 = [_agent(f'w{i}', 'claude', status='idle', state='waiting') for i in range(4)]

    scene = Scene(ring_enabled=True, agents_per_temp=1)
    scene.update(_payload(agents=active4))
    assert scene.target_ring_temp == 4.0
    # Never snaps on update.
    assert scene.ring_temp == 0.0

    # Ramp up over several seconds: smooth, strictly monotonic, small single-frame steps.
    temps_up = [scene.ring_temp]
    cordness_up = [scene.agent_ring.cordness]
    for _ in range(150):  # 15 seconds at 10 Hz
        scene.step(0.1)
        temps_up.append(scene.ring_temp)
        cordness_up.append(scene.agent_ring.cordness)

    assert temps_up[1] > 0.0 and temps_up[1] < 0.5        # first 0.1s does not snap
    assert 1.5 < temps_up[15] < 3.2                       # ~1.5s: partway ramped up
    assert 3.4 < temps_up[40] < 4.0                       # ~4s: mostly settled
    assert math.isclose(temps_up[-1], 4.0, abs_tol=0.01)  # settled at target
    assert all(b >= a for a, b in zip(temps_up, temps_up[1:]))
    assert all(b <= a for a, b in zip(cordness_up, cordness_up[1:]))
    assert max(b - a for a, b in zip(temps_up, temps_up[1:])) < 0.35

    # Changing N mid-run eases smoothly to new fractional target (4 / 3 = 1.333...) without snapping.
    before_n_change = scene.ring_temp
    scene.agents_per_temp = 3
    assert math.isclose(scene.target_ring_temp, 4.0 / 3.0, rel_tol=1e-9)
    assert scene.ring_temp == before_n_change  # never snaps on N change

    temps_n = [scene.ring_temp]
    for _ in range(150):
        scene.step(0.1)
        temps_n.append(scene.ring_temp)
    assert temps_n[1] < before_n_change and temps_n[1] > 3.5
    assert math.isclose(temps_n[-1], 4.0 / 3.0, abs_tol=0.01)
    assert all(b <= a for a, b in zip(temps_n, temps_n[1:]))

    # Settling back down to 0 when agents go idle never snaps and restores cordness smoothly.
    before_idle = scene.ring_temp
    scene.update(_payload(agents=idle4))
    assert scene.target_ring_temp == 0.0
    assert scene.ring_temp == before_idle

    temps_down = [scene.ring_temp]
    for _ in range(150):
        scene.step(0.1)
        temps_down.append(scene.ring_temp)
    assert temps_down[1] < before_idle and temps_down[1] > 1.0
    assert temps_down[-1] < 0.01
    assert scene.agent_ring.cordness > 0.999
    assert all(b <= a for a, b in zip(temps_down, temps_down[1:]))

    # Smooth ramp all the way to cap 10 never causes an angle snap mid-turn.
    many = [_agent(f'm{i}', 'claude', status='working', state='working') for i in range(12)]
    scene2 = Scene(ring_enabled=True, agents_per_temp=1)
    scene2.update(_payload(agents=many))
    angles = [scene2.agent_ring.spin.angle]
    for _ in range(250):
        scene2.step(0.1, spin=True)
        angles.append(scene2.agent_ring.spin.angle)
    assert scene2.ring_temp == 10.0
    max_step_rad = float(np.max(np.abs(np.diff(angles))))
    assert max_step_rad < 0.5


def test_temp_0_has_no_direction_reversals_and_bounded_angular_acceleration():
    dt = 0.05
    for seed in (1, 7, 42):
        spin = RingSpin(seed=seed, temp=0)
        angles = [spin.angle]
        vels = [spin.velocity]
        phases = set()
        for _ in range(1600):
            spin.step(dt, enabled=True, tamed=False)
            angles.append(spin.angle)
            vels.append(spin.velocity)
            phases.add(spin.phase)
        d_angles = np.diff(angles)
        step_vels = d_angles / dt
        accels = np.diff(step_vels) / dt
        vel_accels = np.diff(vels) / dt

        # Continuous flowing drift in one direction: zero reversals, zero pauses.
        assert np.all(d_angles > 0.0)
        assert np.all(step_vels > 0.02)
        assert np.all(step_vels < 0.12)
        assert 'pause' not in phases
        # Smooth, tightly bounded angular acceleration.
        assert float(np.max(np.abs(accels))) < 0.05
        assert float(np.max(np.abs(vel_accels))) < 0.05

    # Hover-tame at temp 0 stops completely and resumes smoothly with no reversals & bounded accel.
    spin = RingSpin(seed=9, temp=0)
    for _ in range(30):
        spin.step(dt, enabled=True, tamed=False)
    for _ in range(30):
        spin.step(dt, enabled=True, tamed=True)
    assert spin.velocity == 0.0
    stopped = spin.angle
    for _ in range(20):
        assert spin.step(dt, enabled=True, tamed=True) == stopped

    resume_angles = [stopped]
    resume_vels = [0.0]
    for _ in range(60):
        spin.step(dt, enabled=True, tamed=False)
        resume_angles.append(spin.angle)
        resume_vels.append(spin.velocity)
    assert np.all(np.diff(resume_angles) > 0.0)
    assert float(np.max(np.abs(np.diff(resume_vels) / dt))) < 0.25


def test_temp_10_matches_erratic_behavior_and_intermediate_temps_blend_continuously():
    dt = 0.05
    metrics = {}
    for temp in (0, 2, 3, 5, 8, 10):
        spin = RingSpin(seed=42, temp=temp)
        angles = [spin.angle]
        pauses = 0
        dirs = set()
        turns = []
        for _ in range(2400):
            spin.step(dt, enabled=True)
            angles.append(spin.angle)
            dirs.add(spin.direction)
            turns.append(spin.last_delta_deg)
            if spin.phase == 'pause':
                pauses += 1
        v = np.diff(angles) / dt
        a = np.diff(v) / dt
        j = np.diff(a) / dt
        metrics[temp] = dict(
            dirs=dirs,
            max_deg=max(turns),
            min_deg=min(turns),
            unique_turns=len(set(turns)),
            pause_frac=pauses / 2400.0,
            mean_speed=float(np.mean(np.abs(v))),
            max_speed=float(np.max(np.abs(v))),
            max_accel=float(np.max(np.abs(a))),
            max_jerk=float(np.max(np.abs(j))),
        )

    # Temp 10 matches erratic behaviour: both directions, 5-360 deg turns, pauses, high speed/jerk.
    m10 = metrics[10]
    assert m10['dirs'] == {-1, 1}
    assert 5.0 <= m10['min_deg'] and m10['max_deg'] <= 360.0
    assert m10['max_deg'] > 220.0
    assert m10['unique_turns'] > 8
    assert m10['pause_frac'] > 0.08
    assert m10['max_speed'] > 0.8

    # Turn size range, speed, pause frequency, acceleration, and jerk scale up with temp.
    assert metrics[0]['max_deg'] < metrics[3]['max_deg'] < metrics[5]['max_deg'] < metrics[10]['max_deg']
    assert metrics[0]['max_speed'] < metrics[3]['max_speed'] < metrics[5]['max_speed'] < metrics[10]['max_speed']
    assert metrics[0]['pause_frac'] < metrics[3]['pause_frac'] < metrics[10]['pause_frac']
    assert metrics[0]['max_accel'] < metrics[3]['max_accel'] < metrics[5]['max_accel'] < metrics[10]['max_accel']
    assert metrics[0]['max_jerk'] < metrics[3]['max_jerk'] < metrics[5]['max_jerk'] < metrics[10]['max_jerk']


def test_cord_ring_waviness_scales_down_and_speeds_up_with_temp_and_reuses_umbilicus_style():
    g_r = 3.0
    r_ring = ring_radius(g_r)
    times = np.linspace(0.0, 8.0, 161)
    dt = float(times[1] - times[0])
    waviness = {}
    wave_omega = {}
    for temp in (0, 1, 3, 5, 8, 10):
        ring = AgentRing(seed=5, temp=temp)
        ring.sync([_agent('a1', 'claude'), _agent('a2', 'hermes')])
        seg = ring.layout()[0]
        angles = np.linspace(seg.start_angle, seg.end_angle, 33)
        dr_t = np.stack([ring.ring_cord_radial_offset(angles, seg, g_r, now_time=float(t)) for t in times], axis=0)
        waviness[temp] = float(np.max(dr_t.max(axis=1) - dr_t.min(axis=1)))
        dr_c = dr_t - dr_t.mean(axis=0, keepdims=True)
        rms_dr = float(np.sqrt(np.mean(dr_c ** 2)))
        rms_v = float(np.sqrt(np.mean((np.diff(dr_t, axis=0) / dt) ** 2)))
        wave_omega[temp] = rms_v / max(1e-9, rms_dr)

    # Higher temp -> less wiggle amplitude, more wave speed; lower temp -> big, slow, lazy wave.
    assert waviness[0] > waviness[1] > waviness[3] > waviness[5] > waviness[8] > waviness[10]
    assert 0.45 < waviness[0] < 0.90     # big, clearly visible lazy wave at temp 0 (bounded)
    assert waviness[10] > 0.12           # tight ripple, still clearly visible at temp 10 (no flat ring)
    assert wave_omega[0] < wave_omega[1] < wave_omega[3] < wave_omega[5] < wave_omega[8] < wave_omega[10]
    assert wave_omega[10] > wave_omega[0] * 5.0

    # At temp 0 and temp 1, the ring cord visibly sways over time, welds seamlessly to the umbilicus tip,
    # and ripples with read/write pulses just like the umbilicus.
    for t_chk in (0, 1):
        ring_chk = AgentRing(seed=5, temp=t_chk)
        ring_chk.sync([_agent('a1', 'claude'), _agent('a2', 'hermes')])
        seg_chk = ring_chk.layout()[0]
        pts_t0 = ring_chk.ring_cord_points(seg_chk, g_r, now_time=0.0)
        pts_t1 = ring_chk.ring_cord_points(seg_chk, g_r, now_time=1.0)
        assert float(np.linalg.norm(pts_t1 - pts_t0, axis=1).max()) > 0.12

        seg_t = 0.05
        umb_pts = ring_chk.umbilicus_points(seg_chk, g_r, now_time=1.0, seg_t=seg_t)
        dr_mid = float(ring_chk.ring_cord_radial_offset(np.array([seg_chk.mid_angle]), seg_chk, g_r, now_time=1.0)[0])
        expected_tip = np.array([
            (r_ring + dr_mid - seg_t * 0.5) * math.cos(seg_chk.mid_angle),
            (r_ring + dr_mid - seg_t * 0.5) * math.sin(seg_chk.mid_angle),
        ])
        np.testing.assert_allclose(umb_pts[-1], expected_tip, atol=1e-4)

    # Read pulse brightens and swells the ring cord (shared pulse & halo glow style).
    ring1 = AgentRing(seed=5, temp=1)
    ring1.sync([_agent('a1', 'claude'), _agent('a2', 'hermes')])
    base_mesh = ring1.build_mesh(g_r, epoch=1716.0, now_time=10.4, world_per_px=0.02, show_cords=False)
    assert ring1.trigger_pulse('a1', op='read', now_time=10.0)
    pulsed_mesh = ring1.build_mesh(g_r, epoch=1716.0, now_time=10.4, world_per_px=0.02, show_cords=False)
    delta_alpha = pulsed_mesh[:, 5] - base_mesh[:, 5]
    assert float(delta_alpha.max()) > 0.15
    assert float(pulsed_mesh[:, 5].mean()) > float(base_mesh[:, 5].mean())
    assert float(pulsed_mesh[:, 2:5].mean()) > float(base_mesh[:, 2:5].mean())


def test_hover_waveforms_cords_and_activity_modes_work_at_every_temp(gl):
    g_r = 3.0
    renderer = Renderer(gl)
    camera = Camera2D()
    fb = gl.simple_framebuffer((360, 240))
    fb.use()
    try:
        for temp in (0, 3, 10):
            for mode in ('shuttles', 'cord'):
                scene = Scene(ring_enabled=True, ring_cords_enabled=True, lane_cords_enabled=True,
                              activity_mode=mode, ring_temp=temp)
                scene.update(_payload(
                    events=[dict(id='ev1', t=1719.0, agent_id='a1', op='write', path='/p/a1.py')],
                ))
                scene.layout.pos[:] = [[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]]
                camera.fit(scene.layout.pos, 360 / 240, padding=2.25)

                # Step untamed -> angle moves.
                for _ in range(8):
                    scene.step(0.1, spin=True)
                assert scene.agent_ring.spin.angle != 0.0

                # Hover-tame + hover-enlarge works at every temp.
                scene.ring_hover = 'a1'
                for _ in range(20):
                    scene.step(0.1, spin=True)
                stopped = scene.agent_ring.spin.angle
                for _ in range(5):
                    scene.step(0.1, spin=True)
                assert scene.agent_ring.spin.angle == stopped
                segs = {s.aid: s for s in scene.agent_ring.layout()}
                assert segs['a1'].hover > 0.99
                assert segs['a1'].span > segs['a2'].span * 1.25

                # Waveforms, cords, and full GL draw succeed with no errors.
                bars = scene.agent_ring.waveform_bars(segs['a1'], g_r, epoch=1716.0, now_time=scene.time)
                assert len(bars['a0']) >= 16
                assert float(bars['heights'].max()) > 0.12

                fb.clear(0.018, 0.026, 0.045, 1.0)
                renderer.draw(scene, camera, 360, 240)
                assert renderer._last_ring_mesh_verts > 0
                assert renderer._last_shuttles_drawn is (mode == 'shuttles')
                assert gl.error == 'GL_NO_ERROR'
    finally:
        renderer.release()
        fb.release()


def test_agents_per_temp_hud_control_display_persistence_and_migration(tmp_path, monkeypatch):
    ui_file = tmp_path / 'ui.json'
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: ui_file))
    hud = HUD()
    assert hud.agents_per_temp == 1
    agents = [
        _agent('a1', 'claude', status='working', state='working'),
        _agent('a2', 'hermes', status='working', state='thinking'),
        _agent('a3', 'agy', status='working', state='working'),
        _agent('a4', 'gpt', status='idle', state='waiting'),
    ]
    hud.update(_payload(agents=agents), 100.0)

    scale = hud.font_scale
    w, h = 1920 / scale, 1080 / scale
    texts, _rects, hits = hud.layout(w, h, 100.0)
    hud.hit_rows = hits
    assert any(t[0] == 'Agents per temp: 1' for t in texts)
    assert any(t[0] == 'Temp: 3.0 (3 active)' for t in texts)

    apt_hits = [hit for hit in hits if hit[4] == 'agents_per_temp']
    assert len(apt_hits) == 2
    left_box = next(hit for hit in apt_hits if hit[5] == -1)
    right_box = next(hit for hit in apt_hits if hit[5] == 1)
    assert left_box[2] == right_box[0]

    lx = (left_box[0] + left_box[2]) * 0.5 * scale
    ly = (left_box[1] + left_box[3]) * 0.5 * scale
    rx = (right_box[0] + right_box[2]) * 0.5 * scale
    ry = (right_box[1] + right_box[3]) * 0.5 * scale
    assert hud.item_at(lx, ly) == ('agents_per_temp', -1)
    assert hud.item_at(rx, ry) == ('agents_per_temp', 1)
    assert hud.agents_per_temp_at(lx, ly) == -1
    assert hud.agents_per_temp_at(rx, ry) == 1

    # Fractional display when N = 2 and 3 active agents -> Temp: 1.5 (3 active).
    hud.set_agents_per_temp(2)
    texts_f, _, _ = hud.layout(w, h, 101.0)
    assert any(t[0] == 'Agents per temp: 2' for t in texts_f)
    assert any(t[0] == 'Temp: 1.5 (3 active)' for t in texts_f)

    # Clamping & versioned persistence via HUD methods (range 1-10).
    for _ in range(12):
        hud.change_agents_per_temp(1)
    assert hud.agents_per_temp == 10
    saved = json.loads(ui_file.read_text())
    assert saved['agents_per_temp'] == 10
    assert saved['agents_per_temp_version'] == AGENTS_PER_TEMP_VERSION
    assert 'ring_temp' not in saved
    assert HUD().agents_per_temp == 10

    # Max-width strings never truncate in the HUD pill.
    hud.sync_ring_temp(10.0, 12)
    texts_max, _, _ = hud.layout(w, h, 102.0)
    assert any(t[0] == 'Agents per temp: 10' for t in texts_max)
    assert any(t[0] == 'Temp: 10.0 (12 active)' for t in texts_max)

    for _ in range(15):
        hud.change_agents_per_temp(-1)
    assert hud.agents_per_temp == 1
    assert HUD().agents_per_temp == 1

    # Version gating & invalid / out-of-range saved values recover cleanly.
    ui_file.write_text(json.dumps({'agents_per_temp': 5}))  # missing version
    assert HUD().agents_per_temp == 1
    ui_file.write_text(json.dumps({'agents_per_temp': 5, 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION - 1}))
    assert HUD().agents_per_temp == 1
    ui_file.write_text(json.dumps({'agents_per_temp': 99, 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION}))
    assert HUD().agents_per_temp == 10
    ui_file.write_text(json.dumps({'agents_per_temp': 0, 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION}))
    assert HUD().agents_per_temp == 1
    ui_file.write_text(json.dumps({'agents_per_temp': -4, 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION}))
    assert HUD().agents_per_temp == 1
    ui_file.write_text(json.dumps({'agents_per_temp': 'hot', 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION}))
    assert HUD().agents_per_temp == 1
    ui_file.write_text(json.dumps({'agents_per_temp': True, 'agents_per_temp_version': AGENTS_PER_TEMP_VERSION}))
    assert HUD().agents_per_temp == 1

    # Legacy ui.json migration: old ring_temp is ignored (not copied into N), removed from ui.json,
    # and all other preferences are preserved intact.
    ui_file.write_text(json.dumps({
        'hud_font_size': 15.0,
        'galaxy_skin': 'cord',
        'galaxy_skin_version': GALAXY_SKIN_VERSION,
        'ring_temp': 7,
    }))
    migrated_hud = HUD()
    assert migrated_hud.agents_per_temp == 1
    assert migrated_hud.font_size == 15.0
    assert migrated_hud.galaxy_skin == 'cord'
    migrated_disk = json.loads(ui_file.read_text())
    assert 'ring_temp' not in migrated_disk
    assert migrated_disk['agents_per_temp'] == 1
    assert migrated_disk['agents_per_temp_version'] == AGENTS_PER_TEMP_VERSION
    assert migrated_disk['hud_font_size'] == 15.0
    assert migrated_disk['galaxy_skin'] == 'cord'


def test_desktop_agents_per_temp_clicks_wheel_easing_and_live_hud_readout(tmp_path, monkeypatch):
    monkeypatch.setattr(HUD, 'ui_path', staticmethod(lambda: tmp_path / 'ui.json'))
    payload = _payload(agents=[
        _agent('a1', 'claude', status='working', state='working'),
        _agent('a2', 'hermes', status='working', state='thinking'),
        _agent('a3', 'agy', status='working', state='working'),
        _agent('a4', 'gpt', status='idle', state='waiting'),
    ])
    captured = {}

    class FakeWindow:
        CURSOR_SIZE_LEFT_RIGHT = 'lr'
        CURSOR_SIZE_UP_DOWN = 'ud'

        def __init__(self, width, height, **kwargs):
            self.width, self.height = 1920, 1080
            self.has_exit = False
            self.handlers = {}
            captured['window'] = self

        def event(self, fn):
            self.handlers[fn.__name__] = fn
            return fn

        def get_pixel_ratio(self): return 1.0
        def get_framebuffer_size(self): return (self.width, self.height)
        def get_system_mouse_cursor(self, cursor): return cursor
        def set_mouse_cursor(self, cursor): pass
        def switch_to(self): pass
        def flip(self): pass
        def close(self): self.has_exit = True

    class FakeCtx:
        screen = SimpleNamespace(use=lambda: None)
        viewport = (0, 0, 1920, 1080)
        blend_func = None
        scissor = None
        def clear(self, *args): pass
        def enable_only(self, *args): pass

    class FakeRenderer:
        pixel_ratio = 1.0
        def __init__(self, ctx): pass
        def draw(self, *args, **kwargs): pass
        def release(self): pass

    class FakeHUDCache:
        def __init__(self, ctx):
            self.updated = -float('inf')
        def draw(self, *args, **kwargs): pass

    class FakeMapLabels:
        def update(self, *args, **kwargs): pass
        def draw(self): pass

    class FakePoller:
        def __init__(self, url, fixture):
            self.messages = queue.Queue()
            self.stop = threading.Event()
            captured['poller'] = self

    scheduled = {}
    def make_scene():
        s = Scene()
        captured['scene'] = s
        return s
    def make_hud():
        h = HUD()
        captured['hud'] = h
        return h
    def make_camera():
        c = Camera2D()
        captured['camera'] = c
        return c

    def fake_run(interval=None):
        window = captured['window']
        hud = captured['hud']
        scene = captured['scene']
        camera = captured['camera']
        poller = captured['poller']

        poller.messages.put((payload, None))
        scheduled['poll_tick'](0.1)

        assert hud.agents_per_temp == 1
        assert scene.agents_per_temp == 1
        assert scene.active_agent_count == 3
        assert scene.target_ring_temp == 3.0
        assert scene.ring_temp == 0.0  # eases smoothly, never snaps on poll

        texts0, _, hits = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 100.0)
        hud.hit_rows = hits
        assert any(t[0] == 'Agents per temp: 1' for t in texts0)
        assert any(t[0] == 'Temp: 0.0 (3 active)' for t in texts0)

        left_box = next(h for h in hits if h[4] == 'agents_per_temp' and h[5] == -1)
        right_box = next(h for h in hits if h[4] == 'agents_per_temp' and h[5] == 1)
        lx = (left_box[0] + left_box[2]) * 0.5 * hud.font_scale
        ly = (left_box[1] + left_box[3]) * 0.5 * hud.font_scale
        rx = (right_box[0] + right_box[2]) * 0.5 * hud.font_scale
        ry = (right_box[1] + right_box[3]) * 0.5 * hud.font_scale

        # Left-half click clamps at 1.
        window.handlers['on_mouse_press'](lx, ly, mouse.LEFT, 0)
        assert hud.agents_per_temp == 1 and scene.agents_per_temp == 1

        # Right-half clicks increment up to 10 and clamp there.
        for expected in (2, 3, 4, 5, 6, 7, 8, 9, 10, 10):
            window.handlers['on_mouse_press'](rx, ry, mouse.LEFT, 0)
            assert hud.agents_per_temp == expected
            assert scene.agents_per_temp == expected

        # Mouse wheel over the control changes N within 1-10 and does NOT zoom camera.
        cam_dist_before = camera.distance
        window.handlers['on_mouse_scroll'](rx, ry, 0, 1)
        assert hud.agents_per_temp == 10 and scene.agents_per_temp == 10
        assert camera.distance == cam_dist_before

        for expected in (9, 8, 7, 6, 5, 4, 3, 2):
            window.handlers['on_mouse_scroll'](lx, ly, 0, -1)
            assert hud.agents_per_temp == expected and scene.agents_per_temp == expected
            assert camera.distance == cam_dist_before

        # With N = 2 and 3 active agents, target temp = 1.5; stepping draw() eases temp smoothly to 1.5.
        assert scene.target_ring_temp == 1.5
        for _ in range(140):
            scheduled['draw'](0.1)
        assert math.isclose(scene.ring_temp, 1.5, abs_tol=0.02)

        # Persisted value survives reload & HUD shows live fractional temp and active count.
        assert HUD().agents_per_temp == 2
        texts, _, _ = hud.layout(window.width / hud.font_scale, window.height / hud.font_scale, 120.0)
        assert any(t[0] == 'Agents per temp: 2' for t in texts)
        assert any(t[0] == 'Temp: 1.5 (3 active)' for t in texts)

    monkeypatch.setattr(pyglet.gl, 'Config', lambda **kwargs: object())
    monkeypatch.setattr(pyglet.window, 'Window', FakeWindow)
    monkeypatch.setattr(pyglet.clock, 'schedule_interval', lambda cb, iv: scheduled.__setitem__(cb.__name__, cb))
    monkeypatch.setattr(pyglet.clock, 'unschedule', lambda cb: scheduled.pop(cb.__name__, None))
    monkeypatch.setattr(pyglet.app, 'run', fake_run)
    monkeypatch.setattr(brain_native.moderngl, 'create_context', lambda **kwargs: FakeCtx())
    monkeypatch.setattr(brain_native, 'Renderer', FakeRenderer)
    monkeypatch.setattr(brain_native, 'HUDCache', FakeHUDCache)
    monkeypatch.setattr(brain_native, 'MapLabels', FakeMapLabels)
    monkeypatch.setattr(brain_native, 'Poller', FakePoller)
    monkeypatch.setattr(brain_native, 'Scene', make_scene)
    monkeypatch.setattr(brain_native, 'HUD', make_hud)
    monkeypatch.setattr(brain_native, 'Camera2D', make_camera)

    brain_native.desktop(SimpleNamespace(url='', fixture=None))
