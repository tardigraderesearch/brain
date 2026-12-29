#!/usr/bin/env python3
"""Read-only native Brain viewer. See README.md for isolated uv commands."""
import argparse
import copy
import os
import queue
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_editor import open_agent_async, lane_agent

import moderngl
import numpy as np
from model import Scene
from hud import HUD, pick_point
from map_labels import MapLabels
from render import Camera2D, Renderer, HUDCache, save_png
from source import Poller, load


def snapshot(args):
    kwargs = {'backend': 'egl'} if not os.environ.get('DISPLAY') else {}
    try:
        ctx = moderngl.create_standalone_context(require=330, **kwargs)
    except Exception:
        ctx = moderngl.create_standalone_context(require=330, backend='egl')
    renderer = framebuffer = None
    try:
        scene = Scene(ring_enabled=True); scene.update(load(args.url, args.fixture))
        camera = Camera2D(); camera.fit(scene.layout.pos, 1280 / 800, padding=2.25)
        renderer = Renderer(ctx)
        framebuffer = ctx.simple_framebuffer((1280, 800)); framebuffer.use()
        for frame in range(args.frames):
            if frame % 3 == 0:
                scene.step(1 / 10)
            framebuffer.clear(.018, .026, .045, 1)
            renderer.draw(scene, camera, 1280, 800)
        save_png(args.snapshot, 1280, 800, framebuffer.read(components=3, alignment=1))
        print(f'Saved {args.snapshot}: {args.frames} frames, {len(scene.layout.pos)} nodes, {len(scene.data["links"])} links, {len(scene.particle_vertices())} particles')
    finally:
        if renderer is not None:
            renderer.release()
        if framebuffer is not None:
            framebuffer.release()
        ctx.release()


def rotated(points, seconds, rotation_time=None):
    """Shader-equivalent coordinates, evaluated only for mouse picking/focus."""
    points = np.asarray(points, dtype=float).reshape(-1, 3).copy()
    angle = (seconds if rotation_time is None else rotation_time) * -.0075  # clockwise, matches shader
    x, z = points[:, 0].copy(), points[:, 2].copy()
    points[:, 0] = np.cos(angle) * x - np.sin(angle) * z
    points[:, 2] = np.sin(angle) * x + np.cos(angle) * z
    points[:, 1] = 0
    return points


def selected_scene(scene, agent_id):
    if not agent_id:
        return scene
    if getattr(scene, 'activity_mode', 'shuttles') == 'cord':
        if agent_id in scene.ring_agents or agent_id in scene.agent_slots:
            view = copy.copy(scene)
            view.selection = agent_id
            return view
        return scene
    # Details remain selectable after a worker stops. Only focus traffic when
    # that worker has a drawable, unexpired shuttle; otherwise every live
    # worker would be dimmed to 8% with nothing highlighted in return.
    owner = scene.agent_slots.get(agent_id)
    if owner is None or not np.any(
        (scene.web[:, 0, 8] == owner) & (scene.web_targets >= 0)
        & (scene.time >= scene.web[:, 0, 7])
        & (scene.time - scene.web[:, 0, 7] < 120)
    ):
        return scene
    view = copy.copy(scene)
    view.selection = agent_id
    return view


def desktop(args):
    import pyglet
    from pyglet.window import key, mouse
    config = pyglet.gl.Config(major_version=3, minor_version=3, forward_compatible=True, double_buffer=True)
    window = pyglet.window.Window(1280, 800, caption='Brain — native', config=config, resizable=True, vsync=not getattr(args, 'profile_seconds', 0), visible=not getattr(args, 'profile_seconds', 0))
    ctx = moderngl.create_context(require=330)
    renderer, camera, scene, hud = Renderer(ctx), Camera2D(), Scene(), HUD()
    hud.window = window
    scene.ring_enabled = hud.panels.get('ring', True)
    scene.ring_cords_enabled = hud.panels.get('ring_cords', True)
    scene.lane_cords_enabled = hud.panels.get('lane_cords', True)
    scene.activity_mode = hud.activity_mode
    scene.galaxy_skin = hud.galaxy_skin
    scene.labels_enabled = hud.labels_enabled
    scene.agents_per_temp = hud.agents_per_temp
    hud.sync_ring_temp(scene.ring_temp, scene.active_agent_count)
    scene.rotation_time = 0.
    hud_cache = HUDCache(ctx)
    map_labels = MapLabels()
    hud.pixel_ratio = window.get_pixel_ratio()
    poller = Poller(args.url, args.fixture)
    state = dict(minimized=False, focused=True, unreal=False, error=None,
                 click=0., click_item=None, accumulator=0., rotate=True, selected=None, frames=0)
    hover = dict(agent=None, focus=None, node=None)
    resizing = dict(edge=None, offset=0)
    cursors = {name: window.get_system_mouse_cursor(cursor) for name, cursor in (
        ('left', window.CURSOR_SIZE_LEFT_RIGHT), ('right', window.CURSOR_SIZE_LEFT_RIGHT),
        ('board', window.CURSOR_SIZE_UP_DOWN))}

    def viewport():
        # The same boxes draw the panels, route hits, clip the map and fit the camera.
        x, y, w, h = hud.map_rect(window.width, window.height)
        return max(1, int(w)), max(1, int(h))

    def origin():
        x, y, w, h = hud.map_rect(window.width, window.height)
        return x, y

    def in_map(x, y):
        return hud.in_map(x, y, window.width, window.height)

    def local(x, y):
        ox, oy = origin()
        return x - ox, y - oy

    def fit_camera():
        if not scene.data:
            return
        state.pop('focus', None)
        vw, vh = viewport()
        camera.fit(scene.layout.pos, vw / vh, padding=2.25 if hud.panels.get('ring', True) else 1.6)

    def _update_map_agent_hover(lx, ly, vw, vh):
        matrix = camera.matrix(vw / vh)
        positions = scene.flat_agent_positions()
        ids = list(positions)
        points = np.asarray(list(positions.values())).reshape(-1, 3)
        pick_r = 22
        if scene.ring_enabled and camera.distance > 0:
            pick_r = min(22.0, max(6.0, 0.35 * vh / (2.0 * camera.distance)))
        index = pick_point(points, matrix, vw, vh, lx, ly, pick_r) if len(points) else None
        if index is not None:
            aid = ids[index]
            hover.update(agent=aid, focus=('agent', aid, points[index].copy()))
            ring_hit = aid if scene.ring_enabled else None
        elif scene.ring_enabled:
            ring_hit = scene.agent_ring.hit_test(lx, ly, vw, vh, camera, scene.galaxy_radius())
            if ring_hit is not None:
                pos = positions.get(ring_hit)
                focus_pos = pos.copy() if pos is not None else np.zeros(3)
                hover.update(agent=ring_hit, focus=('agent', ring_hit, focus_pos))
        else:
            ring_hit = None
        if ring_hit != hud.ring_hover or ring_hit != scene.ring_hover:
            hud.ring_hover = scene.ring_hover = ring_hit
            hud._draw_at = hud_cache.updated = -float('inf')

    def paused():
        return state['minimized'] or (hud.pause_during_unreal_tests and state['unreal'])

    def present(scene_enabled):
        if state['minimized']:
            return
        window.switch_to()
        fw, fh = window.get_framebuffer_size()
        ctx.screen.use(); ctx.viewport = (0, 0, fw, fh)
        ctx.clear(.018, .026, .045, 1)
        if scene_enabled and scene.data and viewport()[0] > 1:
            vw, vh = viewport()
            scene.highlight_node = state.get('node')
            renderer.pixel_ratio = window.get_pixel_ratio()
            ox, oy = origin()
            sx, sy = fw / window.width, fh / max(1, window.height)
            renderer.draw(selected_scene(scene, state['selected']), camera,
                          max(1, int(fw * vw / window.width)), max(1, int(fh * vh / window.height)),
                          origin=(ox * sx, oy * sy))
        hud.pixel_ratio = window.get_pixel_ratio()
        if scene.data:
            vw, vh = viewport()
            map_labels.update(scene, camera, vw, vh, hud.pixel_ratio, time.monotonic(),
                              scene_enabled and vw > 1 and hud.labels_enabled,
                              selected=state['selected'], origin=origin(), acked=hud.acked,
                              text_scale=hud.font_size / 12.)
        ctx.viewport = (0, 0, fw, fh)
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        if hud.labels_enabled:
            ox, oy = origin()
            vw, vh = viewport()
            sx, sy = fw / window.width, fh / max(1, window.height)
            ctx.scissor = (int(ox * sx), int(oy * sy), int(vw * sx), int(vh * sy))
            map_labels.draw()
            ctx.scissor = None
        ctx.viewport = (0, 0, fw, fh)
        hud_cache.draw((fw, fh), time.monotonic(),
                       lambda: hud.draw(window.width, window.height, state, state['selected']))
        window.flip()

    def hud_tick(dt):
        present(False)

    def draw(dt):
        if paused():
            return
        if scene.data:
            if 'focus' in state:
                camera.target += (state['focus'] - camera.target) * min(1, dt * 6)
                camera.distance += (4. - camera.distance) * min(1, dt * 6)
                if np.linalg.norm(state['focus'] - camera.target) < .01 and abs(camera.distance - 4) < .01:
                    state.pop('focus')
            state['accumulator'] += dt
            if state['accumulator'] >= 1 / 10:
                if state['rotate']:
                    scene.rotation_time += state['accumulator']
                scene.step(state['accumulator'], spin=state['rotate']); state['accumulator'] = 0
                if hud.sync_ring_temp(scene.ring_temp, scene.active_agent_count):
                    hud._draw_at = hud_cache.updated = -float('inf')
                scene.epoch = hud.epoch(time.monotonic())
                if scene.ring_enabled and in_map(*hud.mouse):
                    hover['agent'] = None
                    if hover['focus'] and hover['focus'][0] == 'agent':
                        hover['focus'] = None
                    _update_map_agent_hover(*local(*hud.mouse), *viewport())
            else:
                scene.epoch = hud.epoch(time.monotonic())
        present(True)
        if scene.data:
            state['frames'] += 1

    def reschedule():
        pyglet.clock.unschedule(draw)
        pyglet.clock.unschedule(hud_tick)
        state['accumulator'] = 0
        hud.tooltip = None
        hover.update(agent=None, focus=None, node=None)
        if state['minimized']:
            return
        if paused():
            pyglet.clock.schedule_interval(hud_tick, 1.)
            present(False)
        else:
            pyglet.clock.schedule_interval(draw, 1 / (10 if state['focused'] else 5))

    def poll_tick(dt):
        try:
            data, error = poller.messages.get_nowait()
        except queue.Empty:
            return
        prev_error = state['error']
        state['error'] = error
        if data is None:
            if state['error'] != prev_error:
                hud._draw_at = hud_cache.updated = -float('inf')
            return
        if state['error'] != prev_error:
            hud._draw_at = hud_cache.updated = -float('inf')
        # The pause flag takes effect even if the scene payload is malformed.
        previous = state['unreal']
        state['unreal'] = bool(data.get('unreal_test_running', False)) and not getattr(args, 'profile_seconds', 0)
        try:
            changed = scene.update(data)
            hud.update(scene.data)
            if hud.sync_ring_temp(scene.ring_temp, scene.active_agent_count):
                hud._draw_at = hud_cache.updated = -float('inf')
            hover.update(agent=None, focus=None, node=None); hud.tooltip = None
            if state['selected'] not in {a['id'] for a in scene.data['agents']}:
                state['selected'] = None
            if changed:
                fit_camera()
        except (ValueError, KeyError, TypeError) as exc:
            state['error'] = str(exc)
        if previous != state['unreal']:
            hud_cache.updated = hud._draw_at = -float('inf')
            reschedule()

    @window.event
    def on_draw():
        # Only scheduled callbacks render and swap; expose events cost no frames.
        pass

    @window.event
    def on_mouse_motion(x, y, dx, dy):
        edge = hud.resize_edge_at(x, y, window.width, window.height)
        window.set_mouse_cursor(cursors.get(edge))
        hud.mouse = (x, y)
        hud.tooltip = None
        hover.update(agent=None, focus=None, node=None)
        if not in_map(x, y):
            if hud.ring_hover is not None or scene.ring_hover is not None:
                hud.ring_hover = scene.ring_hover = None
                hud._draw_at = hud_cache.updated = -float('inf')
            # Panel hover is cheap and wins; the map picker never runs over the panel.
            before = hud.hover
            if hud.set_hover(x, y) != before:
                hud_cache.updated = -float('inf')   # re-rasterize the panel once, now
            return
        if hud.hover is not None:
            hud.hover = None
            hud._draw_at = hud_cache.updated = -float('inf')
        if paused() or not scene.data:
            return
        vw, vh = viewport()
        matrix = camera.matrix(vw / vh)
        x, y = local(x, y)
        index = pick_point(rotated(scene.layout.pos, scene.time, rotation_time=scene.rotation_time), matrix, vw, vh, x, y)
        if index is not None:
            node_id = scene.data['nodes'][index]['id']
            hover['node'] = node_id
            hud.tooltip = node_id if hud.labels_enabled else None
        _update_map_agent_hover(x, y, vw, vh)
        if hover['agent'] is None:
            clusters = scene.data['clusters']
            cluster_points = rotated([c['anchor'] for c in clusters], scene.time, rotation_time=scene.rotation_time)
            index = pick_point(cluster_points, matrix, vw, vh, x, y, 65)
            if index is not None:
                c = clusters[index]
                hover['focus'] = ('cluster', c['id'], cluster_points[index])

    @window.event
    def on_mouse_leave(x, y):
        hud.mouse = (-1, -1)
        hud.tooltip = None
        if hud.ring_hover is not None or scene.ring_hover is not None:
            hud.ring_hover = scene.ring_hover = None
            hud._draw_at = hud_cache.updated = -float('inf')
        window.set_mouse_cursor(None)
        hover.update(agent=None, focus=None, node=None)

    @window.event
    def on_mouse_drag(x, y, dx, dy, buttons, modifiers):
        if resizing['edge']:
            edge = resizing['edge']
            hud.resize_panel(edge, x - resizing['offset'], y - resizing['offset'], window.width, window.height)
            hud_cache.updated = -float('inf')
            return
        state.pop('focus', None)
        hud.tooltip = None
        if hud.ring_hover is not None or scene.ring_hover is not None:
            hud.ring_hover = scene.ring_hover = None
            hud._draw_at = hud_cache.updated = -float('inf')
        hover.update(agent=None, focus=None, node=None)
        if not in_map(x, y):
            return
        camera.pan(dx, dy, viewport()[1])

    @window.event
    def on_mouse_scroll(x, y, sx, sy):
        item = hud.item_at(x, y)
        if item and item[0] == 'agents_per_temp':
            step = 1 if sy > 0 else (-1 if sy < 0 else 0)
            if step:
                hud.change_agents_per_temp(step)
                scene.agents_per_temp = hud.agents_per_temp
                hud._draw_at = hud_cache.updated = -float('inf')
            return
        if not in_map(x, y):
            geo = hud.geometry(window.width, window.height)
            scale = hud.font_scale
            step = -int(sy) if sy else 0
            if x >= geo['right'] and y / scale < getattr(hud, 'cron_top', 0):
                hud.cron_offset = max(0, getattr(hud, 'cron_offset', 0) + step)
            elif x >= geo['right']:
                hud.offset = max(0, hud.offset + step)
            elif geo['board'] is not None and y < geo['board'][3]:
                column = next((c[4] for c in hud.board_columns if c[0] <= x / scale <= c[2]), None)
                if column:
                    hud.board_offsets[column] = max(0, hud.board_offsets.get(column, 0) + step)
            elif geo['left'] is not None:
                hud.log_offset = max(0, hud.log_offset + 3 * step)
            hud._draw_at = hud_cache.updated = -float('inf')
            return
        state.pop('focus', None)
        camera.zoom(*local(x, y), sy, *viewport())

    @window.event
    def on_mouse_press(x, y, button, modifiers):
        if button != mouse.LEFT:
            return
        edge = hud.resize_edge_at(x, y, window.width, window.height)
        if edge:
            geo = hud.geometry(window.width, window.height)
            boundary = geo['left'][2] if edge == 'left' else (geo['right'] if edge == 'right' else geo['board'][3])
            resizing.update(edge=edge, offset=(y if edge == 'board' else x) - boundary)
            return
        if hud.pause_at(x, y, window.height):
            on_key_press(key.U, 0)
            return
        item = hud.item_at(x, y)
        if item and item[0] == 'changed':
            hud.changed_expanded = not hud.changed_expanded
            hud._draw_at = hud_cache.updated = -float('inf')
            return
        if item and item[0] == 'toggle':
            toggle(item[1])
            return
        if item and item[0] == 'agents_per_temp':
            hud.change_agents_per_temp(item[1])
            scene.agents_per_temp = hud.agents_per_temp
            hud._draw_at = hud_cache.updated = -float('inf')
            return
        if item and item[0] == 'activity_mode':
            hud.toggle_activity_mode()
            scene.activity_mode = hud.activity_mode
            hud._draw_at = hud_cache.updated = -float('inf')
            return
        if item and item[0] == 'galaxy_skin':
            hud.toggle_galaxy_skin()
            scene.galaxy_skin = hud.galaxy_skin
            hud._draw_at = hud_cache.updated = -float('inf')
            return
        if item and item[0] == 'labels':
            toggle_labels()
            return
        if item and item[0] == 'retrieve':
            fit_camera()
            return
        if not in_map(x, y):
            if item and item[0] == 'ack':
                hud.acked.add(item[1])          # viewer-local: clears this pin on this screen only
                hud._draw_at = hud_cache.updated = -float('inf')
                return
            if item and item[0] == 'lane':
                agent = lane_agent(scene.data or {}, item[1])
                if agent:
                    open_agent_async(agent)
                # Preserve lane details alongside the editor.
                hud.selected_lane = None if hud.selected_lane == item[1] else item[1]
                state['selected'] = None
                hud._draw_at = hud_cache.updated = -float('inf')
                return
        on_mouse_motion(x, y, 0, 0)
        now = time.monotonic()
        mapped = in_map(x, y)
        state['node'] = hover['node'] if mapped else None
        aid = hud.agent_at(x, y) if not mapped else hover['agent']
        focus = hover['focus'] if mapped else None
        if aid and scene.data:
            agent = next((a for a in scene.data['agents'] if a['id'] == aid), None)
            if agent:
                open_agent_async(agent)
            position = scene.flat_agent_positions().get(aid)
            if position is not None:
                focus = ('agent', aid, position.copy())
            state['selected'] = aid
            hud.selected_lane = None
            hud._draw_at = hud_cache.updated = -float('inf')
        elif focus is None and mapped:
            state['selected'] = None
            hud._draw_at = hud_cache.updated = -float('inf')
        item = focus[:2] if focus else None
        if item and item == state['click_item'] and now - state['click'] < .35:
            state['focus'] = focus[2].copy()
        state.update(click=now, click_item=item)

    @window.event
    def on_mouse_release(x, y, button, modifiers):
        if button == mouse.LEFT and resizing['edge']:
            resizing['edge'] = None
            hud.save_preferences()
            on_mouse_motion(x, y, 0, 0)

    def toggle_labels():
        hud.toggle_labels()
        scene.labels_enabled = hud.labels_enabled
        hud._draw_at = hud_cache.updated = -float('inf')
        map_labels.updated = -float('inf')

    def toggle(name):
        hud.toggle_panel(name)
        scene.ring_enabled = hud.panels.get('ring', True)
        scene.ring_cords_enabled = hud.panels.get('ring_cords', True)
        scene.lane_cords_enabled = hud.panels.get('lane_cords', True)
        if not scene.ring_enabled:
            hud.ring_hover = scene.ring_hover = None
        hud._draw_at = hud_cache.updated = -float('inf')
        if name in ('ring', 'left', 'board', 'right'):
            fit_camera()

    @window.event
    def on_resize(width, height):
        hud._draw_at = hud_cache.updated = -float('inf')

    @window.event
    def on_key_press(symbol, modifiers):
        if symbol == key.BRACKETLEFT:
            toggle('left')
        elif symbol == key.BRACKETRIGHT:
            toggle('right')
        elif symbol == key.B:
            toggle('board')
        elif symbol == key.R:
            toggle('ring')
        elif symbol == key.L:
            toggle_labels()
        elif symbol == key.U:
            hud.toggle_unreal_pause()
            hud_cache.updated = -float('inf')
            reschedule()
        elif symbol == key.F:
            fit_camera()
        elif symbol in (key.PLUS, key.EQUAL, key.NUM_ADD, key.MINUS, key.NUM_SUBTRACT):
            hud.change_font(1 if symbol in (key.PLUS, key.EQUAL, key.NUM_ADD) else -1)
            hud_cache.updated = -float('inf')
        elif symbol == key.SPACE:
            state['rotate'] = not state['rotate']
        elif symbol in (key.Q, key.ESCAPE):
            window.close()

    @window.event
    def on_activate():
        state['focused'] = True
        reschedule()

    @window.event
    def on_deactivate():
        state['focused'] = False
        reschedule()

    @window.event
    def on_hide():
        state['minimized'] = True
        reschedule()

    @window.event
    def on_show():
        state['minimized'] = False
        reschedule()

    @window.event
    def on_close():
        poller.stop.set()
        window.switch_to()
        renderer.release()
        for callback in (draw, hud_tick, poll_tick):
            pyglet.clock.unschedule(callback)

    pyglet.clock.schedule_interval(poll_tick, .1)
    reschedule()
    if getattr(args, 'profile_seconds', 0):
        # Use exactly the desktop draw/poll/HUD path, including initial layout.
        from profile_native import cpu_seconds
        start_cpu, start_wall = cpu_seconds(), time.monotonic()
        samples = []
        warmup = getattr(args, 'warmup', 0.)
        def sample(dt):
            nonlocal start_cpu, start_wall
            if warmup and not samples and time.monotonic() - start_wall >= warmup:
                start_cpu, start_wall = cpu_seconds(), time.monotonic()
                samples.append(True)
                state['frames'] = 0
        def finish(dt):
            elapsed = time.monotonic() - start_wall
            args.mean_cpu = 100 * (cpu_seconds() - start_cpu) / elapsed
            args.profile_frames = state['frames']
            window.close()
        pyglet.clock.schedule_interval(sample, 1.)
        pyglet.clock.schedule_once(finish, args.profile_seconds + warmup)
    try:
        pyglet.app.run(interval=None)
    finally:
        poller.stop.set()
        # The window owns the native context; only our GL resources are released.
        if not window.has_exit:
            window.switch_to()
            renderer.release()
            window.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8791/api/brain')
    parser.add_argument('--fixture')
    parser.add_argument('--snapshot')
    parser.add_argument('--frames', type=int, default=30)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error('--frames must be positive')
    if args.snapshot:
        snapshot(args)
    else:
        desktop(args)


if __name__ == '__main__':
    main()
