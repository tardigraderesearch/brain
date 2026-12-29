"""OpenGL 3.3 batches shared by the desktop and standalone snapshot paths."""
import math
import struct
import time
import zlib

import moderngl
import numpy as np
from model import rgb


def upload(ctx, buffer, data):
    """Never submit an out-of-bounds VBO or draw after a failed driver upload."""
    if len(data) > buffer.size:
        raise ValueError(f'VBO upload {len(data)} exceeds capacity {buffer.size}')
    buffer.write(data)
    error = ctx.error
    if error != 'GL_NO_ERROR':
        raise RuntimeError(f'OpenGL buffer upload failed: {error}')


class Camera2D:
    """Disc coordinates only; distance is the vertical half extent."""
    def __init__(self):
        self.target = np.zeros(3)
        self.distance = self.fit_distance = 6.

    def fit(self, positions, aspect=1.4, padding=1.6):
        radius = max(.5, float(np.linalg.norm(positions[:, [0, 2]], axis=1).max()) if len(positions) else 0)
        self.target[:] = 0
        self.distance = self.fit_distance = (radius + padding) / min(1., aspect)

    @property
    def zoom_factor(self):
        return self.fit_distance / self.distance

    def matrix(self, aspect):
        matrix = np.zeros((4, 4))
        matrix[0, 0] = 1 / (self.distance * aspect)
        matrix[1, 2] = 1 / self.distance
        matrix[0, 3] = -self.target[0] * matrix[0, 0]
        matrix[1, 3] = -self.target[2] * matrix[1, 2]
        matrix[3, 3] = 1
        return matrix

    def pan(self, dx, dy, height):
        self.target[[0, 2]] -= np.array([dx, dy]) * (2 * self.distance / max(height, 1))

    def zoom(self, x, y, scroll, width, height):
        before = self.distance
        self.distance = float(np.clip(before * math.exp(-scroll * .12), .1, 150))
        self.target[[0, 2]] += np.array([x - width / 2, y - height / 2]) * (2 * (before - self.distance) / max(height, 1))


class Batch:
    def __init__(self, ctx, program, mode):
        self.ctx, self.program, self.mode = ctx, program, mode
        self.buffer = ctx.buffer(reserve=36, dynamic=True)
        self.vao = ctx.vertex_array(program, [(self.buffer, '3f 4f 1f 1f', 'position', 'color', 'size', 'phase')])

    def draw(self, data=None, phases=None):
        if data is None:
            if getattr(self, "count", 0):
                self.vao.render(self.mode, vertices=self.count)
            return
        data = np.asarray(data)
        if data.ndim != 2 or data.shape[1] != 8:
            raise ValueError('point batch requires N x 8 values (plus one phase)')
        self.count = len(data)
        if not len(data):
            return
        if phases is None:
            phases = np.zeros(len(data), dtype='f4')
        if np.shape(phases) != (len(data),):
            raise ValueError('one phase per vertex required')
        data = np.column_stack((data, phases)).astype('f4')
        if data.nbytes > self.buffer.size:
            self.buffer.orphan(max(data.nbytes, self.buffer.size * 2))
        upload(self.ctx, self.buffer, data.tobytes())
        self.vao.render(self.mode, vertices=len(data))


class HUDCache:
    """Rasterize text at 2 Hz; composite one cached texture on other frames."""
    def __init__(self, ctx):
        self.ctx, self.size, self.updated = ctx, None, -float('inf')
        self.program = ctx.program(vertex_shader='''#version 330
            out vec2 uv;
            void main() {
                vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
                uv = p; gl_Position = vec4(p * 2. - 1., 0., 1.);
            }''', fragment_shader='''#version 330
            uniform sampler2D image; in vec2 uv; out vec4 color;
            void main() { color = texture(image, uv); }
            ''')
        self.vao = ctx.vertex_array(self.program, [])

    def draw(self, size, now, callback):
        ctx = self.ctx
        resized = size != self.size
        if resized:
            if self.size is not None:
                self.framebuffer.release(); self.texture.release()
            self.texture = ctx.texture(size, 4)
            self.framebuffer = ctx.framebuffer([self.texture])
            self.size = size
        if resized or now - self.updated >= 1.:
            self.framebuffer.use()
            ctx.viewport = (0, 0, *size)
            self.framebuffer.clear(0, 0, 0, 0)
            callback()
            self.updated = now
        ctx.screen.use()
        ctx.viewport = (0, 0, *size)
        ctx.enable_only(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE_MINUS_SRC_ALPHA
        self.texture.use(0)
        self.vao.render(moderngl.TRIANGLES, vertices=3)


def save_png(path, width, height, pixels):
    """Write framebuffer RGB without adding an imaging dependency."""
    rows = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width * 3)[::-1]
    raw = b''.join(b'\0' + row.tobytes() for row in rows)
    def chunk(name, payload):
        return struct.pack('!I', len(payload)) + name + payload + struct.pack('!I', zlib.crc32(name + payload) & 0xffffffff)
    with open(path, 'wb') as out:
        out.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', width, height, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


class Renderer:
    def release(self):
        # Release VAOs before buffers/programs, while the context is still current.
        for value in vars(self).values():
            if isinstance(value, Batch):
                value.vao.release()
                value.buffer.release()
        resources = [v for v in vars(self).values() if isinstance(v,
                     (moderngl.VertexArray, moderngl.Buffer, moderngl.Texture, moderngl.Program))]
        for resource in sorted(resources, key=lambda v: not isinstance(v, moderngl.VertexArray)):
            resource.release()
    def __init__(self, ctx):
        self.ctx = ctx
        vertex = '''#version 330
            uniform vec2 center, scale;
            uniform float rotation_time, time, zoom;
            uniform vec2 size_limits;
            in vec3 position; in vec4 color; in float size, phase;
            out vec4 tint;
            void main() {
                float a = rotation_time * -.0075;  // clockwise
                vec2 p = mat2(cos(a), sin(a), -sin(a), cos(a)) * position.xz;
                gl_Position = vec4((p - center) * scale, 0., 1.);
                gl_PointSize = clamp(size * zoom, size_limits.x, size_limits.y);
                float flash = max(0., 1. - (time - phase) / 1.2);
                tint = vec4(mix(color.rgb, vec3(1.), flash), color.a);
            }'''
        fragment = '''#version 330
            in vec4 tint; out vec4 frag; void main() { frag = tint; }'''
        # One cached edit timestamp per file; only the time uniform changes
        # while fading. Both passes share the same VBO (no per-frame node loop).
        file_vertex = vertex.replace('out vec4 tint;',
            'out vec4 tint; uniform float halo, skin_cord;')
        file_vertex = file_vertex[:file_vertex.index('                gl_PointSize')] + '''
                float opacity = clamp((color.a - time) / 1800., 0., 1.);
                float age = max(0., time - phase);
                float recent = 1. - smoothstep(0., 1500., age);
                if (skin_cord > .5) {
                    float core_size = clamp(size * 1.85 * zoom * (1. + .28 * recent), max(size_limits.x, 3.0), size_limits.y);
                    gl_PointSize = halo > .5 ? core_size * 2.9 + 10. * recent : core_size;
                    vec3 lum = mix(min(color.rgb * 1.08 + .05, vec3(1.)), min(color.rgb * 1.35 + .18, vec3(1.)), recent);
                    tint = vec4(lum, opacity * (halo > .5 ? (.30 + .28 * recent) : .96));
                } else {
                    float core_size = clamp(size * zoom * (1. + .2 * recent), size_limits.x, size_limits.y);
                    gl_PointSize = halo > .5 ? core_size + 12. * recent : core_size;
                    float gray = dot(color.rgb, vec3(.299, .587, .114));
                    vec3 subdued = mix(vec3(gray), color.rgb, .90) * .82;
                    tint = vec4(mix(subdued, color.rgb * 1.25, recent),
                                opacity * (halo > .5 ? .40 * recent : 1.));
                }
            }'''
        self.points = ctx.program(vertex_shader=file_vertex, fragment_shader='''#version 330
            uniform float halo, skin_cord; in vec4 tint; out vec4 frag;
            void main() {
                float alpha = tint.a;
                vec3 rgb_out = tint.rgb;
                if (skin_cord > .5) {
                    float r = length(gl_PointCoord - .5) * 2.;
                    if (r >= 1.) discard;
                    if (halo > .5) {
                        alpha *= pow(1. - r, 2.3);
                    } else {
                        alpha *= smoothstep(1., .24, r);
                        rgb_out = mix(rgb_out, vec3(1.), .52 * pow(max(0., 1. - r), 2.4));
                    }
                } else if (halo > .5) {
                    float r = length(gl_PointCoord - .5) * 2.;
                    if (r >= 1.) discard;
                    alpha *= pow(1. - r, 2.);
                }
                frag = vec4(rgb_out, alpha);
            }''')
        web_vertex = vertex.replace('in float size, phase;', 'in float born, owner;\n uniform float selected, skin_cord;')
        web_vertex = web_vertex[:web_vertex.index('                gl_PointSize')] + '''
                float fade = clamp(1. - (time - born) / 600., 0., 1.);
                float emphasis = selected < 0. || selected == owner ? 1. : .08;
                vec3 web_rgb = skin_cord > .5 ? mix(color.rgb, vec3(.78, .88, 1.), .45) : color.rgb;
                float web_a = color.a * fade * emphasis * (skin_cord > .5 ? 1.45 : 1.);
                tint = vec4(web_rgb, min(.55, web_a));
            }'''
        web_vertex = web_vertex.replace('gl_Position = vec4((p - center)', 'if (gl_VertexID % 2 == 0) p = position.xz;\n                gl_Position = vec4((p - center)')
        self.lines = ctx.program(vertex_shader=web_vertex, fragment_shader=fragment)
        self.web_buffer = ctx.buffer(reserve=1500 * 2 * 9 * 4, dynamic=True)
        self.web_vao = ctx.vertex_array(self.lines, [(self.web_buffer, '3f 4f 1f 1f', 'position', 'color', 'born', 'owner')])
        self.nodes = Batch(ctx, self.points, moderngl.POINTS)
        self.agent_program = ctx.program(vertex_shader=vertex, fragment_shader=fragment)
        self.agents = Batch(ctx, self.agent_program, moderngl.POINTS)
        self.streaks = Batch(ctx, self.agent_program, moderngl.LINES)
        self.glow_program = ctx.program(vertex_shader=vertex, fragment_shader='''#version 330
            in vec4 tint; out vec4 frag;
            void main() {
                float r = length(gl_PointCoord - .5) * 2.;
                if (r >= 1.) discard;
                frag = vec4(tint.rgb, tint.a * pow(1. - r, 2.));
            }''')
        self.glows = Batch(ctx, self.glow_program, moderngl.POINTS)
        self.core = Batch(ctx, self.glow_program, moderngl.POINTS)
        self.beads = ctx.program(vertex_shader='''#version 330
            uniform vec2 center, scale;
            uniform float rotation_time, time, selected, zoom, skin_cord;
            uniform sampler2D endpoints;
            in float slot, phase, born, owner, writing;
            in vec3 color;
            out vec4 tint;
            flat out float outlined;
            void main() {
                vec4 source = texelFetch(endpoints, ivec2(0, int(slot)), 0);
                vec3 start = source.xyz;
                vec3 end = texelFetch(endpoints, ivec2(1, int(slot)), 0).xyz;
                float trail = float(gl_InstanceID);
                float cycle = fract((time - born) / 4. + phase - trail * .009);
                // Spend 75% of the cycle moving in the event's direction.
                float t = cycle < .75 ? cycle / .75 : (1. - cycle) / .25;
                if (writing < .5) t = 1. - t;
                float a = rotation_time * -.0075;  // clockwise
                vec2 target = mat2(cos(a), sin(a), -sin(a), cos(a)) * end.xz;
                vec2 p = mix(start.xz, target, t);
                gl_Position = vec4((p - center) * scale, 0., 1.);
                outlined = all(greaterThan(color, vec3(.99))) ? 1. : 0.;
                float base_pt = skin_cord > .5 ? clamp(13. * zoom, 8., 19.) : clamp(12. * zoom, 8., 18.);
                gl_PointSize = base_pt * (1. - trail * .12);
                float live = time >= born && time - born < 120. ? 1. : 0.;
                float emphasis = selected < 0. || selected == owner ? 1. : .08;
                tint = vec4(min(color * 1.2, vec3(1.)), live * emphasis * source.w * pow(.48, trail));
            }''', fragment_shader='''#version 330
            uniform float skin_cord;
            in vec4 tint; flat in float outlined; out vec4 frag;
            void main() {
                float r = length(gl_PointCoord - .5) * 2.;
                if (r >= 1.) discard;
                float aura = pow(1. - r, 1.9);
                float core = smoothstep(.62, .16, r);
                vec3 c = mix(tint.rgb, vec3(1.), .58 * core);
                frag = vec4(c, tint.a * clamp(aura * .72 + core * .65, 0., 1.));
            }''')
        self.endpoints = ctx.texture((2, 1500), 4, dtype='f4')
        self.endpoints.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.beads['endpoints'].value = 0
        self.bead_buffer = ctx.buffer(reserve=2000 * 8 * 4, dynamic=True)
        self.bead_vao = ctx.vertex_array(self.beads, [(self.bead_buffer,
            '1f 1f 1f 1f 1f 3f', 'slot', 'phase', 'born', 'owner', 'writing', 'color')])
        self.galaxy_cord_program = ctx.program(
            vertex_shader='''#version 330
                uniform vec2 center, scale;
                uniform float rotation_time, time;
                in vec2 pos_xz;
                in vec4 color;
                out vec4 tint;
                void main() {
                    float a = rotation_time * -.0075;  // clockwise, matches file nodes
                    vec2 p = mat2(cos(a), sin(a), -sin(a), cos(a)) * pos_xz;
                    gl_Position = vec4((p - center) * scale, 0., 1.);
                    float shimmer = .90 + .10 * sin(time * 1.7 + pos_xz.x * 1.9 + pos_xz.y * 1.3);
                    tint = vec4(color.rgb, color.a * shimmer);
                }''',
            fragment_shader='''#version 330
                in vec4 tint;
                out vec4 frag;
                void main() { frag = tint; }''',
        )
        self.galaxy_cord_buffer = ctx.buffer(reserve=4096 * 6 * 4, dynamic=True)
        self.galaxy_cord_vao = ctx.vertex_array(
            self.galaxy_cord_program, [(self.galaxy_cord_buffer, '2f 4f', 'pos_xz', 'color')]
        )
        self.ring_program = ctx.program(
            vertex_shader='''#version 330
                uniform vec2 center, scale;
                in vec2 pos_xz;
                in vec4 color;
                out vec4 tint;
                void main() {
                    gl_Position = vec4((pos_xz - center) * scale, 0., 1.);
                    tint = color;
                }''',
            fragment_shader='''#version 330
                in vec4 tint;
                out vec4 frag;
                void main() { frag = tint; }''',
        )
        self.ring_buffer = ctx.buffer(reserve=4096 * 6 * 4, dynamic=True)
        self.ring_vao = ctx.vertex_array(self.ring_program, [(self.ring_buffer, '2f 4f', 'pos_xz', 'color')])
        self.rope_bead_program = ctx.program(
            vertex_shader='''#version 330
                uniform vec2 center, scale;
                uniform float zoom;
                in vec2 pos_xz;
                in vec4 color;
                in float size;
                out vec4 tint;
                void main() {
                    gl_Position = vec4((pos_xz - center) * scale, 0., 1.);
                    gl_PointSize = clamp(size * zoom, 6.5, 22.);
                    tint = color;
                }''',
            fragment_shader='''#version 330
                in vec4 tint;
                out vec4 frag;
                void main() {
                    float r = length(gl_PointCoord - .5) * 2.;
                    if (r >= 1.) discard;
                    float aura = pow(1. - r, 1.9);
                    float core = smoothstep(.62, .16, r);
                    vec3 c = mix(tint.rgb, vec3(1.), .58 * core);
                    frag = vec4(c, tint.a * clamp(aura * .72 + core * .65, 0., 1.));
                }''',
        )
        self.rope_bead_buffer = ctx.buffer(reserve=512 * 7 * 4, dynamic=True)
        self.rope_bead_vao = ctx.vertex_array(
            self.rope_bead_program, [(self.rope_bead_buffer, '2f 4f 1f', 'pos_xz', 'color', 'size')]
        )
        self._bead_data = None
        self._bead_count = 0
        self._data = self._uploaded = self._web_uploaded = None
        self._galaxy_cord_stamp = None
        self._galaxy_cord_count = 0
        self._last_galaxy_skin = 'classic'
        self._last_galaxy_cord_verts = 0
        self._last_shuttles_drawn = False
        self._last_ring_mesh_verts = 0
        self._last_lane_cord_verts = 0
        self._last_rope_shuttle_count = 0
        self._last_cord_shuttle_count = 0

    def _styles(self, scene):
        """Convert contract dictionaries only on poll, never per rendered node."""
        if self._data is scene.data:
            return
        self._data = scene.data
        key = (scene.data['nodes'], dict(scene.built),
               [(a['id'], a['family']) for a in scene.data['agents']])
        if getattr(self, '_style_key', None) == key:
            return
        self._style_key = key
        palette = np.array([[.56, .72, .69], [.73, .60, .54],
                            [.53, .65, .79], [.72, .65, .46],
                            [.70, .56, .70], [.61, .72, .52]])
        # Ring-matched luminous cord palette (sky blue, warm amber, solar gold, pearl white, teal, coral-gold).
        cord_palette = np.array([
            [.31, .64, 1.00],  # Antigravity sky blue
            [1.00, .64, .22],  # Claude warm amber
            [1.00, .88, .28],  # Hermes solar gold
            [.86, .93, 1.00],  # Codex pearl white
            [.34, .88, .84],   # Luminous teal
            [1.00, .75, .42],  # Warm golden coral
        ])
        projects = sorted(c['id'] for c in scene.data['clusters'] if c['kind'] != 'vault')
        colors = {name: palette[i % len(palette)] for i, name in enumerate(projects)}
        colors.update({c['id']: np.array([184, 176, 216]) / 255.
                       for c in scene.data['clusters'] if c['kind'] == 'vault'})
        cord_colors = {name: cord_palette[i % len(cord_palette)] for i, name in enumerate(projects)}
        cord_colors.update({c['id']: np.array([.82, .78, 1.00])
                            for c in scene.data['clusters'] if c['kind'] == 'vault'})
        nodes = scene.data['nodes']
        self._node_data = np.zeros((len(nodes), 8), dtype='f4')
        self._base = np.asarray([colors[n['cluster']] for n in nodes], dtype='f4').reshape(-1, 3)
        self._cord_base = np.asarray([cord_colors[n['cluster']] for n in nodes], dtype='f4').reshape(-1, 3)
        epoch = scene.epoch if getattr(scene, 'epoch', None) is not None else time.time()
        self._node_expiry = np.asarray([1e9 if n.get('pinned') or n.get('last_touch') is None
                                        else scene.time + n['last_touch'] + 7200 - epoch
                                        for n in nodes], dtype='f4')
        self._node_clusters = [n['cluster'] for n in nodes]
        degs = np.asarray([max(0, int(n.get('deg', 0))) for n in nodes], dtype='f4')
        self._cord_sizes = (2.1 + np.minimum(2.2, np.log1p(degs) * 0.72)).astype('f4')

    def _build_galaxy_cord_edges(self, scene, world_per_px):
        """Build (V, 6) TRIANGLES of soft gently-curved glowing cord edges for the 'cord' galaxy skin."""
        edges = scene.layout.edges
        pos = scene.layout.pos
        if not len(edges) or not len(pos) or not len(self._cord_base):
            return np.empty((0, 6), dtype='f4')
        if len(edges) > 2400:
            step = max(1, len(edges) // 2400)
            edges = edges[::step][:2400]
        s = edges[:, 0]
        t = edges[:, 1]
        p0 = pos[s][:, [0, 2]].astype('f4')
        p2 = pos[t][:, [0, 2]].astype('f4')
        chord = p2 - p0
        dist = np.hypot(chord[:, 0], chord[:, 1])
        valid = dist > 1e-4
        if not np.any(valid):
            return np.empty((0, 6), dtype='f4')
        s, t, p0, p2, chord, dist = s[valid], t[valid], p0[valid], p2[valid], chord[valid], dist[valid]

        perp = np.column_stack((-chord[:, 1], chord[:, 0])) / dist[:, None]
        sign = np.where(((s * 31 + t * 17) & 1) == 0, 1.0, -1.0).astype('f4')
        bow = sign * (0.09 + 0.06 * np.sin(s.astype('f4') * 1.7 + t.astype('f4') * 2.3)) * np.minimum(dist, 1.8)
        p1 = 0.5 * (p0 + p2) + perp * bow[:, None]

        # Quadratic Bezier sampled at 5 points (4 smooth curved segments per edge).
        u = np.linspace(0.0, 1.0, 5, dtype='f4')  # (5,)
        mu = 1.0 - u
        pts = (
            (mu * mu)[None, :, None] * p0[:, None, :]
            + (2.0 * mu * u)[None, :, None] * p1[:, None, :]
            + (u * u)[None, :, None] * p2[:, None, :]
        )  # (E, 5, 2)

        col_s = self._cord_base[s]  # (E, 3)
        col_t = self._cord_base[t]  # (E, 3)
        cols = (mu[None, :, None] * col_s[:, None, :] + u[None, :, None] * col_t[:, None, :]).astype('f4')
        core_cols = np.minimum(1.0, cols * 1.16 + 0.10).astype('f4')

        clusters = np.asarray(self._node_clusters)
        same_cluster = (clusters[s] == clusters[t]).astype('f4')  # (E,)
        px = max(0.004, float(world_per_px))
        core_hw = (px * (0.50 + 0.22 * same_cluster))[:, None, None].astype('f4')
        halo_hw = (px * (1.55 + 0.65 * same_cluster))[:, None, None].astype('f4')
        u_taper = (0.82 + 0.18 * np.sin(math.pi * u))[None, :, None].astype('f4')
        core_a = ((0.18 + 0.20 * same_cluster)[:, None, None] * u_taper).astype('f4')
        halo_a = ((0.055 + 0.075 * same_cluster)[:, None, None] * u_taper).astype('f4')

        diffs = pts[:, 1:, :] - pts[:, :-1, :]
        seg_len = np.hypot(diffs[..., 0], diffs[..., 1])
        seg_t = np.zeros_like(diffs)
        good = seg_len > 1e-6
        seg_t[good] = diffs[good] / seg_len[good, None]
        tangents = np.zeros_like(pts)
        tangents[:, 0, :] = seg_t[:, 0, :]
        tangents[:, -1, :] = seg_t[:, -1, :]
        tangents[:, 1:-1, :] = seg_t[:, :-1, :] + seg_t[:, 1:, :]
        t_len = np.hypot(tangents[..., 0], tangents[..., 1])
        t_good = t_len > 1e-6
        tangents[t_good] /= t_len[t_good, None]
        normals = np.stack((-tangents[..., 1], tangents[..., 0]), axis=-1)

        def ribbon_tris(rgb_arr, a_arr, hw_arr):
            left = pts + normals * hw_arr
            right = pts - normals * hw_arr
            v_l = np.concatenate((left, rgb_arr, a_arr), axis=-1)
            v_r = np.concatenate((right, rgb_arr, a_arr), axis=-1)
            q00, q10 = v_l[:, :-1, :], v_r[:, :-1, :]
            q11, q01 = v_r[:, 1:, :], v_l[:, 1:, :]
            return np.stack((q00, q10, q11, q00, q11, q01), axis=2).reshape(-1, 6).astype('f4')

        halo_tris = ribbon_tris(cols, halo_a, halo_hw)
        core_tris = ribbon_tris(core_cols, core_a, core_hw)
        return np.vstack((halo_tris, core_tris)).astype('f4')

    def draw(self, scene, camera, width, height, origin=(0, 0)):
        ctx = self.ctx
        ctx.viewport = (int(origin[0]), int(origin[1]), width, height)
        ctx.enable_only(moderngl.BLEND | moderngl.PROGRAM_POINT_SIZE)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.line_width = 1.
        galaxy_skin = 'cord' if getattr(scene, 'galaxy_skin', 'classic') == 'cord' else 'classic'
        skin_cord_f = 1. if galaxy_skin == 'cord' else 0.
        self._last_galaxy_skin = galaxy_skin
        self._last_galaxy_cord_verts = 0
        for program in (self.points, self.lines, self.beads, self.glow_program, self.agent_program):
            program['center'].value = tuple(camera.target[[0, 2]])
            program['scale'].value = (height / (camera.distance * width), 1 / camera.distance)
            program['rotation_time'].value = getattr(scene, 'rotation_time', scene.time)
            program['time'].value = scene.time
        for program in (self.points, self.glow_program, self.beads):
            program['zoom'].value = camera.zoom_factor * getattr(self, 'pixel_ratio', 1.)
        self.points['skin_cord'].value = skin_cord_f
        self.lines['skin_cord'].value = skin_cord_f
        self.beads['skin_cord'].value = skin_cord_f
        self.points['size_limits'].value = (1., 18. if galaxy_skin == 'cord' else 14.)
        self.glow_program['size_limits'].value = (4., 32. if galaxy_skin == 'cord' else 28.)
        self.lines['selected'].value = scene.agent_slots.get(getattr(scene, 'selection', None), -1)
        self.beads['selected'].value = self.lines['selected'].value
        self._styles(scene)
        world_per_px = 2.0 * camera.distance / max(1, height)
        if len(scene.layout.pos):
            if galaxy_skin == 'cord':
                self.core.draw(
                    np.array([
                        [0, 0, 0, .62, .78, 1., .42, 78.],
                        [0, 0, 0, .92, .95, 1., .95, 44.],
                    ], dtype='f4'),
                    np.array([-10000., -10000.]),
                )
            else:
                self.core.draw(np.array([[0, 0, 0, .85, .9, 1., .9, 56.]], dtype='f4'), np.array([-10000.]))
        if galaxy_skin == 'cord' and len(scene.layout.edges):
            cord_stamp = (id(scene.layout.pos), scene.layout.revision, id(self._cord_base), round(world_per_px, 4))
            if cord_stamp != self._galaxy_cord_stamp:
                cord_mesh = self._build_galaxy_cord_edges(scene, world_per_px)
                self._galaxy_cord_count = len(cord_mesh)
                if self._galaxy_cord_count:
                    data_bytes = np.ascontiguousarray(cord_mesh, dtype='f4').tobytes()
                    if len(data_bytes) > self.galaxy_cord_buffer.size:
                        self.galaxy_cord_buffer.orphan(max(len(data_bytes), self.galaxy_cord_buffer.size * 2))
                    upload(ctx, self.galaxy_cord_buffer, data_bytes)
                self._galaxy_cord_stamp = cord_stamp
            if self._galaxy_cord_count:
                self.galaxy_cord_program['center'].value = tuple(camera.target[[0, 2]])
                self.galaxy_cord_program['scale'].value = (height / (camera.distance * width), 1 / camera.distance)
                self.galaxy_cord_program['rotation_time'].value = getattr(scene, 'rotation_time', scene.time)
                self.galaxy_cord_program['time'].value = scene.time
                self.galaxy_cord_vao.render(moderngl.TRIANGLES, vertices=self._galaxy_cord_count)
                self._last_galaxy_cord_verts = self._galaxy_cord_count
        stamp = (id(scene.layout.pos), scene.layout.revision, id(self._node_data), scene.edit_revision, galaxy_skin)
        self.points['halo'].value = 1.
        if stamp != self._uploaded:
            vertices = self._node_data
            vertices[:, :3] = scene.layout.pos
            vertices[:, 3:6] = self._cord_base if galaxy_skin == 'cord' else self._base
            vertices[:, 6] = self._node_expiry
            vertices[:, 7] = self._cord_sizes if galaxy_skin == 'cord' else 2.
            phases = np.full(len(vertices), -10000., dtype='f4')
            for path, born in scene.last_edits.items():
                idx = scene.layout.ids.get(path)
                if idx is not None:
                    phases[idx] = born
            self.nodes.draw(vertices, phases)
            self._uploaded = stamp
        else:
            self.nodes.draw()
        self.points['halo'].value = 0.
        self.nodes.draw()
        positions = scene.flat_agent_positions()
        reach = 3 * (camera.distance * max(1, width / height) + np.linalg.norm(camera.target))
        if hasattr(scene, '_ring_xyz'):
            xyz, opacity, shrink, direction, progress = scene.ring_motion(reach)
            colors, agent_slots = scene._ring_colors, scene._ring_slots
        else:  # alternate fixed-position scene providers
            xyz = np.asarray(list(positions.values())).reshape(-1, 3)
            opacity = np.array([scene.ring_opacity(k) for k in positions])
            shrink = np.ones(len(xyz)); progress = np.zeros(len(xyz)); direction = xyz * 0
            colors = np.array([rgb(scene.ring_agents[k][0]['family']) for k in positions]).reshape(-1, 3)
            agent_slots = np.array([scene.agent_slots[k] for k in positions], dtype=int)
        ring_enabled = getattr(scene, 'ring_enabled', False)
        ring_cords_enabled = bool(getattr(scene, 'ring_cords_enabled', True))
        activity_mode = getattr(scene, 'activity_mode', 'shuttles')
        draw_shuttles = activity_mode != 'cord'
        self._last_shuttles_drawn = False
        if draw_shuttles:
            web_stamp = (
                scene.web_revision,
                scene._ring_key,
                scene.time,
                ring_enabled,
                scene.agent_ring.spin.angle if ring_enabled else 0.,
                scene.agent_ring.revision if ring_enabled else 0,
            )
            if self._web_uploaded != web_stamp:
                web = scene.web_vertices().reshape(1500, 2, 9).copy()
                slots = np.zeros((max(1, len(scene.agent_slots)), 3), dtype='f4')
                alive = np.zeros(len(slots), dtype='f4')
                slots[agent_slots] = xyz
                alive[agent_slots] = opacity
                owners = web[:, 0, 8].astype(int)
                web[:, 0, :3] = slots[owners]
                web[:, :, 6] *= alive[owners, None]
                assert web.nbytes == self.web_buffer.size
                upload(ctx, self.web_buffer, web.tobytes())
                endpoints = np.zeros((1500, 2, 4), dtype='f4')
                endpoints[:, :, :3] = web[:, :, :3]
                endpoints[:, 0, 3] = alive[owners]
                self.endpoints.write(endpoints.tobytes())
                self._web_uploaded = web_stamp
            # Ring slots are overwritten in place. One draw includes all 1500 slots;
            # unused/expired records have zero alpha in the shader.
            self.web_vao.render(moderngl.LINES, vertices=3000)
        world_per_px = 2.0 * camera.distance / max(1, height)
        hovered = getattr(scene, 'ring_hover', None)
        selected = getattr(scene, 'selection', None)
        lane_mesh = np.empty((0, 6), dtype='f4')
        rope_shuttles_parts = []
        cord_mode_beads = np.empty((0, 7), dtype='f4')
        if hasattr(scene, 'agent_ring') and hasattr(scene, 'cord_targets'):
            targets = scene.cord_targets(rotation_time=getattr(scene, 'rotation_time', scene.time))
            if targets:
                ids = scene._ring_ids if hasattr(scene, '_ring_ids') else list(positions.keys())
                bubbles_xz = {aid: xyz[i, [0, 2]] for i, aid in enumerate(ids)}
                alphas_map = {aid: float(opacity[i]) for i, aid in enumerate(ids)}
                agents_by_id = scene._live_agents_map()
                lane_mesh = scene.agent_ring.build_lane_cords_mesh(
                    bubbles_xz,
                    targets,
                    agents_by_id,
                    alphas=alphas_map,
                    now_time=scene.time,
                    world_per_px=world_per_px,
                    hovered=hovered,
                    selected=selected,
                    enabled=True,
                )
                if draw_shuttles:
                    if hasattr(scene.agent_ring, 'lane_cord_shuttles'):
                        lane_beads = scene.agent_ring.lane_cord_shuttles(
                            bubbles_xz,
                            targets,
                            agents_by_id,
                            alphas=alphas_map,
                            now_time=scene.time,
                            hovered=hovered,
                            selected=selected,
                            enabled=True,
                        )
                        if len(lane_beads):
                            rope_shuttles_parts.append(lane_beads)
                elif hasattr(scene.agent_ring, 'cord_mode_shuttles'):
                    cord_mode_beads = scene.agent_ring.cord_mode_shuttles(
                        bubbles_xz,
                        targets,
                        agents_by_id,
                        alphas=alphas_map,
                        now_time=scene.time,
                        hovered=hovered,
                        selected=selected,
                        enabled=True,
                        skin_cord=(galaxy_skin == 'cord'),
                    )
        ring_mesh = np.empty((0, 6), dtype='f4')
        if ring_enabled and hasattr(scene, 'agent_ring'):
            epoch = scene.epoch if getattr(scene, 'epoch', None) is not None else time.time()
            ring_mesh = scene.agent_ring.build_mesh(
                scene.galaxy_radius(),
                epoch,
                now_time=scene.time,
                world_per_px=world_per_px,
                hovered=hovered,
                selected=selected,
                show_cords=ring_cords_enabled,
            )
            if ring_cords_enabled and hasattr(scene.agent_ring, 'umbilicus_shuttles'):
                umb_beads = scene.agent_ring.umbilicus_shuttles(
                    scene.galaxy_radius(),
                    now_time=scene.time,
                    world_per_px=world_per_px,
                    hovered=hovered,
                    selected=selected,
                    enabled=True,
                )
                if len(umb_beads):
                    rope_shuttles_parts.append(umb_beads)
        self._last_lane_cord_verts = len(lane_mesh)
        self._last_ring_mesh_verts = len(ring_mesh)
        mesh_parts = [m for m in (lane_mesh, ring_mesh) if len(m)]
        if mesh_parts:
            mesh = np.vstack(mesh_parts) if len(mesh_parts) > 1 else mesh_parts[0]
            data_bytes = np.ascontiguousarray(mesh, dtype='f4').tobytes()
            if len(data_bytes) > self.ring_buffer.size:
                self.ring_buffer.orphan(max(len(data_bytes), self.ring_buffer.size * 2))
            upload(ctx, self.ring_buffer, data_bytes)
            self.ring_program['center'].value = tuple(camera.target[[0, 2]])
            self.ring_program['scale'].value = (height / (camera.distance * width), 1 / camera.distance)
            self.ring_vao.render(moderngl.TRIANGLES, vertices=len(mesh))
        self._last_rope_shuttle_count = 0
        if rope_shuttles_parts:
            rope_beads = (
                np.vstack(rope_shuttles_parts) if len(rope_shuttles_parts) > 1 else rope_shuttles_parts[0]
            )
            rope_bytes = np.ascontiguousarray(rope_beads, dtype='f4').tobytes()
            if len(rope_bytes) > self.rope_bead_buffer.size:
                self.rope_bead_buffer.orphan(max(len(rope_bytes), self.rope_bead_buffer.size * 2))
            upload(ctx, self.rope_bead_buffer, rope_bytes)
            self.rope_bead_program['center'].value = tuple(camera.target[[0, 2]])
            self.rope_bead_program['scale'].value = (height / (camera.distance * width), 1 / camera.distance)
            self.rope_bead_program['zoom'].value = camera.zoom_factor * getattr(self, 'pixel_ratio', 1.)
            self.rope_bead_vao.render(moderngl.POINTS, vertices=len(rope_beads))
            self._last_rope_shuttle_count = len(rope_beads)
        # Fixed ring: no parent chords through the galaxy. One soft sprite per agent.
        self.points['size_limits'].value = (4., 28.)
        self.points['rotation_time'].value = 0.
        self.glow_program['rotation_time'].value = 0.
        agents = np.column_stack((xyz, colors, opacity, np.full(len(xyz), 5.))).astype('f4')
        # Clamp the familiar zoom size first, then shrink it all the way down.
        zoom = camera.zoom_factor * getattr(self, 'pixel_ratio', 1.)
        self.agent_program['zoom'].value = 1.
        self.agent_program['rotation_time'].value = 0.
        self.glow_program['zoom'].value = 1.
        self.agent_program['size_limits'].value = (.1, 28.)
        self.glow_program['size_limits'].value = (.1, 28.)
        agents[:, 7] = np.clip(5 * zoom, 4, 28) * shrink
        glows = agents.copy()
        glows[:, 7] = np.clip(24 * zoom, 4, 28) * shrink
        # At most forty two-vertex coloured tails, with transparent trailing ends.
        moving = progress > 0
        tails = np.repeat(agents[moving, None, :], 2, axis=1)
        length = reach * (progress[moving] ** 2 - np.maximum(0, progress[moving] - .07) ** 2)
        tails[:, 0, :3] -= direction[moving] * length[:, None]
        tails[:, 0, 6] = 0
        tails[:, 1, 6] *= .65
        self.streaks.draw(tails.reshape(-1, 8), np.full(tails.shape[0] * 2, -10000.))
        self.glows.draw(glows, np.full(len(glows), -10000.))
        self.agents.draw(agents, np.full(len(agents), -10000.))
        self.points['zoom'].value = zoom
        self.glow_program['zoom'].value = zoom
        self._last_cord_shuttle_count = 0
        if draw_shuttles:
            if self._bead_data is not scene.data:
                beads = scene.bead_vertices()
                if beads.shape != (len(beads), 8) or beads.dtype != np.float32 or beads.nbytes > self.bead_buffer.size:
                    raise ValueError('invalid bead VBO layout or capacity')
                if len(beads) and not np.all((beads[:, 0] >= 0) & (beads[:, 0] < 1500)):
                    raise ValueError('bead endpoint slot out of range')
                self._bead_count = len(beads)
                if len(beads):
                    upload(ctx, self.bead_buffer, beads.tobytes())
                self._bead_data = scene.data
            self.endpoints.use(0)
            if self._bead_count:
                self.bead_vao.render(moderngl.POINTS, vertices=self._bead_count, instances=4)
                self._last_shuttles_drawn = True
        elif len(cord_mode_beads):
            cord_bytes = np.ascontiguousarray(cord_mode_beads, dtype='f4').tobytes()
            if len(cord_bytes) > self.rope_bead_buffer.size:
                self.rope_bead_buffer.orphan(max(len(cord_bytes), self.rope_bead_buffer.size * 2))
            upload(ctx, self.rope_bead_buffer, cord_bytes)
            self.rope_bead_program['center'].value = tuple(camera.target[[0, 2]])
            self.rope_bead_program['scale'].value = (height / (camera.distance * width), 1 / camera.distance)
            self.rope_bead_program['zoom'].value = zoom
            self.rope_bead_vao.render(moderngl.POINTS, vertices=len(cord_mode_beads))
            self._last_cord_shuttle_count = len(cord_mode_beads)
            self._last_rope_shuttle_count += len(cord_mode_beads)
