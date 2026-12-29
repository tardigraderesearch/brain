"""Bounded, retained map text; projection/label updates run at most twice a second."""
from pathlib import PurePosixPath
import numpy as np
from hud import project_points


class MapLabels:
    def __init__(self):
        import pyglet
        self.batch = pyglet.graphics.Batch()
        self.labels = []
        self.signature = None
        self.updated = -float('inf')
        self._active_count = 0

    def update(self, scene, camera, width, height, ratio, now, enabled=True, selected=None, origin=(0, 0), acked=(), text_scale=1.):
        active = bool(enabled) and (scene is None or bool(getattr(scene, 'labels_enabled', True)))
        exceptions = self.exceptions(scene) if scene is not None and active else ()
        ring_enabled = bool(getattr(scene, 'ring_enabled', False)) if scene is not None else False
        ring_sig = (
            ring_enabled,
            round(scene.agent_ring.spin.angle, 4) if ring_enabled and hasattr(scene, 'agent_ring') else 0.,
            getattr(scene, 'ring_hover', None) if ring_enabled else None,
            scene.agent_ring.revision if ring_enabled and hasattr(scene, 'agent_ring') else 0,
        )
        # Selection or exception changes invalidate the retained labels immediately.
        signature = (active, width, height, ratio, camera.distance, getattr(camera, 'fit_distance', None),
                     tuple(camera.target), selected, exceptions, tuple(origin), tuple(sorted(acked)), text_scale, ring_sig)
        if signature == self.signature and now - self.updated < .5:
            return False
        self.signature, self.updated = signature, now
        rows = self.rows(scene, camera, width, height, ratio, selected, acked, text_scale) if active else []
        import pyglet
        ox, oy = origin
        normalized = []
        for row in rows:
            if len(row) == 6:
                text, x, y, size, color, anchor_x = row
                anchor_y, rotation = 'baseline', 0.0
            else:
                text, x, y, size, color, anchor_x, anchor_y, rotation = row
            normalized.append((text, x + ox, y + oy, size, color, anchor_x, anchor_y, rotation))
        for i, (text, x, y, size, color, anchor_x, anchor_y, rotation) in enumerate(normalized):
            if i == len(self.labels):
                self.labels.append(pyglet.text.Label('', batch=self.batch))
            label = self.labels[i]
            for attr, value in zip(('text', 'x', 'y', 'font_size', 'color', 'anchor_x', 'anchor_y', 'rotation'),
                                   (text, x, y, size, color, anchor_x, anchor_y, rotation)):
                if getattr(label, attr) != value:
                    setattr(label, attr, value)
        for label in self.labels[len(normalized):]:
            label.text = ''
        self._active_count = len(normalized)
        return True

    @staticmethod
    def exceptions(scene):
        out = []
        for aid, (agent, _born, gone) in getattr(scene, 'ring_agents', {}).items():
            if gone is None:
                word = MapLabels.word(agent)
                if word:
                    out.append((aid, word))
        return tuple(sorted(out))

    @staticmethod
    def word(agent):
        if agent.get('needs_you'):
            return 'NEEDS YOU'
        if agent.get('state') == 'failed':
            return 'FAILED'
        if agent.get('state') == 'lost':
            return 'LOST CONTACT'
        return None

    @staticmethod
    def rows(scene, camera, width, height, ratio, selected=None, acked=(), text_scale=1.):
        if not getattr(scene, 'labels_enabled', True):
            return []
        from brain_native import rotated
        zoom = camera.zoom_factor
        # Pyglet uses logical coordinates; the framebuffer already applies ratio.
        # This physical-size floor avoids tiny text on high-resolution displays.
        size = float(np.clip(12 * zoom, 9, 28)) * text_scale
        matrix = camera.matrix(width / height)
        rows = []
        from mission_hud import visible_needs, fit
        mission_mode = bool(scene.data.get('mission'))
        if mission_mode:
            needs = visible_needs(scene.data, acked)
            value = f'NEEDS YOU · {len(needs)}' if needs else 'NEEDS YOU · nothing'
            rows.append((fit(value, width - 32, 12), 16., height - 24. * text_scale, 12. * text_scale,
                         (255, 170, 140, 255), 'left'))
        positions = scene.flat_agent_positions()
        points = list(positions.values())
        if hasattr(scene, '_ring_xyz'):
            reach = 3 * (camera.distance * max(1, width / height) + np.linalg.norm(camera.target))
            points = scene.ring_motion(reach)[0]
        screen, visible = project_points(points, matrix, width, height)
        # Worker labels: the selected worker first, then explicit exceptions (with a
        # state word, not just colour). Ordinary workers stay unlabeled but pickable.
        occupied = []
        ranked = []
        for aid, xy, live in zip(positions, screen, visible):
            agent = scene.ring_agents[aid][0]
            word = MapLabels.word(agent)
            if mission_mode and word == 'NEEDS YOU':
                word = None
            if not live or (aid != selected and not word):
                continue
            rank = 0 if aid == selected else 1 if word == 'NEEDS YOU' else 2 if word == 'FAILED' else 3
            ranked.append((rank, aid, xy, agent, word))
        for rank, aid, xy, agent, word in sorted(ranked, key=lambda r: (r[0], r[1])):
            title = agent.get('task') or agent.get('label', aid)
            value = f'{word} · {title}' if word else title
            if len(value) > 48:
                value = value[:47] + '…'
            value = fit(value, width - 32, size)
            x = max(16., min(float(xy[0] + 14), width - 16 - len(value) * size * 1.05))
            y = max(16., min(float(xy[1] + 24), height - 48))
            box = (x, y - 4, x + len(value) * size * .6, y + size * 1.5)
            if rank and any(box[0] < o[2] and box[2] > o[0] and box[1] < o[3] and box[3] > o[1] for o in occupied):
                continue
            occupied.append(box)
            color = (255, 245, 210) if rank == 0 else (255, 160, 140) if word != 'LOST CONTACT' else (190, 190, 200)
            rows.append((value, x, y, size, (*color, int(255 * scene.ring_opacity(aid))), 'left'))
        if getattr(scene, 'ring_enabled', False) and hasattr(scene, 'agent_ring'):
            rows.extend(scene.agent_ring.label_specs(
                scene.galaxy_radius(),
                camera,
                width,
                height,
                selected=selected,
                hovered=getattr(scene, 'ring_hover', None),
                text_scale=text_scale,
            ))
        if zoom < 1.35:
            return rows
        points = rotated(scene.layout.pos, scene.time, rotation_time=scene.rotation_time)
        screen, visible = project_points(points, matrix, width, height)
        groups = {}
        for i, node in enumerate(scene.data['nodes']):
            groups.setdefault(node['cluster'], []).append(i)
        eligible = np.zeros(len(points), dtype=bool)
        for cluster in scene.data['clusters']:
            indices = groups.get(cluster['id'], [])
            if not indices:
                continue
            center = points[indices].mean(axis=0)
            xy, live = project_points([center], matrix, width, height)
            if live[0] and zoom < 5:
                rows.append((cluster.get('label', cluster['id']), float(xy[0, 0]), float(xy[0, 1]),
                             14., (170, 195, 225, 210), 'center'))
            extent = np.ptp(screen[indices], axis=0).max() * ratio
            if extent >= 220 * ratio and zoom > 2:
                eligible[indices] = True
        candidates = np.flatnonzero(visible & eligible)
        distance = np.sum((screen - [width / 2, height / 2]) ** 2, axis=1)
        activity = {}
        for event in scene.data['events']:
            activity[event['path']] = max(activity.get(event['path'], -1e9), event['t'])
        candidates = sorted(candidates, key=lambda i: (-activity.get(scene.data['nodes'][i]['id'], -1e9), distance[i]))[:150]
        alpha = int(255 * np.clip((zoom - 2) / 1.5, 0, 1))
        file_size = float(np.clip(10 * zoom / 2, 10, 18)) * text_scale
        for i in candidates:
            name = PurePosixPath(scene.data['nodes'][i]['id']).name
            x, y = float(screen[i, 0] + 8), float(screen[i, 1] + 4)
            box = (x, y - 4, x + len(name) * file_size * .85, y + file_size * 1.5)
            if any(box[0] < other[2] and box[2] > other[0] and
                   box[1] < other[3] and box[3] > other[1] for other in occupied):
                continue
            occupied.append(box)
            rows.append((name, x, y, file_size, (200, 215, 235, alpha), 'left'))
        return rows

    def draw(self):
        if getattr(self, '_active_count', len(self.labels)):
            self.batch.draw()
