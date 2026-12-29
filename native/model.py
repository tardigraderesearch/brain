"""Contract ingestion, bounded force layout and event-driven particle state."""
from functools import lru_cache
import copy
import math
import sys
from pathlib import Path, PurePosixPath
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graphdata import project_anchors
from collections import deque

import numpy as np
from agent_ring import (
    AgentRing,
    DEFAULT_AGENTS_PER_TEMP,
    DEFAULT_RING_TEMP,
    WAITING_STATES,
    ship_radius,
)
from contract import normalize_payload

IDLE_STATES = WAITING_STATES | frozenset({'done'})


def rotate_xz(xz, rotation_time):
    """Rotate a 2D galaxy (x, z) point to match the vertex shader's clockwise galaxy spin."""
    a = float(rotation_time) * -.0075
    ca, sa = math.cos(a), math.sin(a)
    x, z = float(xz[0]), float(xz[1])
    return np.array([ca * x - sa * z, sa * x + ca * z], dtype=float)

COLORS = {'hermes': '#FFD400', 'gpt': '#FFFFFF', 'claude': '#FF8A00', 'agy': '#2F8BFF'}


def rgb(family):
    value = COLORS.get('agy' if family == 'antigravity' else family, '#FFFFFF')
    return np.array([int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)])


@lru_cache(maxsize=65536)
def drawable(path):
    return not any(part in {'.gemini', '.hermes', '.codex', '.claude'} for part in path.split('/'))


def parse_contract(raw, removed=(), graph_cache=None):
    raw = normalize_payload(raw)
    data = dict(raw)
    for key in ('agents', 'built'):
        data[key] = [dict(row) for row in raw.get(key, [])]
    for key in ('clusters', 'nodes', 'links', 'agents', 'events', 'built', 'errors',
                'relationships', 'receipts', 'needs_you'):
        data.setdefault(key, [])
    if not data['clusters']:
        data['clusters'] = [dict(id='vault', label='Vault', kind='vault', anchor=[0, 0, 0])]
    # Telemetry polls rarely change the graph. Retain validated base nodes and
    # directory lookup, but always resolve current activity/deletions below.
    graph_key = (raw.get('nodes', []), raw.get('clusters', []))
    cached = graph_cache is not None and graph_cache.get('key') == graph_key
    if cached:
        base, prefixes, fallback = graph_cache['prepared']
        data.update(base)
        data['nodes'] = list(base['nodes'])
    else:
        for key in ('nodes', 'clusters'):
            data[key] = [dict(row) for row in data[key]]
        # Always derive the native compact geometry, including flat legacy servers.
        projects = [c for c in data['clusters'] if c['kind'] != 'vault']
        anchors = project_anchors([c['id'] for c in projects], Counter(n['cluster'] for n in data['nodes']))
        for c in projects:
            c['anchor'] = anchors[c['id']]
        clusters = {c['id']: c for c in data['clusters']}
        if len(clusters) != len(data['clusters']):
            raise ValueError('duplicate cluster id')
        for c in clusters.values():
            a = np.asarray(c['anchor'], dtype=float)
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError('cluster anchor must contain three finite numbers')
            if c['kind'] == 'vault':
                c['anchor'] = [0, 0, 0]
        data['dropped_unknown_cluster_nodes'] = sum(n['cluster'] not in clusters for n in data['nodes'])
        data['nodes'] = [n for n in data['nodes'] if n['cluster'] in clusters and drawable(n['id'])]
        known = {n['id'] for n in data['nodes']}
        if len(known) != len(data['nodes']):
            raise ValueError('duplicate node id')
        for n in data['nodes']:
            n['deg'] = max(0, int(n.get('deg', 0)))
        fallback = next((c['id'] for c in clusters.values() if c['kind'] == 'vault'), next(iter(clusters)))
        # Existing file directories are the strongest path-prefix evidence.
        prefixes = {}
        for n in data['nodes']:
            if '/' in n['id']:
                parent = n['id'].rsplit('/', 1)[0]
                prefixes[parent] = max(prefixes.get(parent, ''), n['cluster'])
        if graph_cache is not None:
            graph_cache['key'] = copy.deepcopy(graph_key)
            graph_cache['prepared'] = (
                {key: data[key] for key in ('nodes', 'clusters', 'dropped_unknown_cluster_nodes')}, prefixes, fallback)
            data['nodes'] = list(data['nodes'])
    # Only the server adds drawable file nodes (verified real files under known
    # roots). Event, target and changed-file paths never invent a node here;
    # unknown paths stay visible in the panel details instead.
    if removed:
        data['nodes'] = [n for n in data['nodes'] if n['id'] not in removed]
    known = {n['id'] for n in data['nodes']}
    data['links'] = [e for e in data['links'] if e['s'] in known and e['t'] in known]
    return data


class EventDeduper:
    def __init__(self, capacity=10000):
        self.capacity, self.seen, self.order = capacity, set(), deque()

    def fresh(self, events):
        for e in events:
            key = e.get('id') or (e['t'], e['agent_id'], e['op'], e['path'])
            if key in self.seen:
                continue
            self.seen.add(key)
            self.order.append(key)
            while len(self.order) > self.capacity:
                self.seen.remove(self.order.popleft())
            yield e


class Layout:
    """NumPy force layout; grid monopoles keep even dense cells subquadratic.

    Repulsion approximates each neighboring cell by its mass and centroid,
    excluding the node itself. Work is O(n log n + links), memory O(9*n).
    Only the fixed 3 spatial axes are looped over in a simulation step.
    """
    CELL_SIZE = .5
    MAX_SPEED = 1.2
    MAX_STEP = .08
    OFFSETS = np.array([(x, z) for x in (-1, 0, 1) for z in (-1, 0, 1)])

    def __init__(self, data, previous=None):
        self.rng = np.random.default_rng(17)
        if previous is not None:
            self.rng.bit_generator.state = copy.deepcopy(previous.rng.bit_generator.state)
        self.time = previous.time if previous is not None else 0.
        self.ids = {n['id']: i for i, n in enumerate(data['nodes'])}
        anchors = {c['id']: ([0, 0, 0] if c['kind'] == 'vault' else c['anchor'])
                   for c in data['clusters']}
        self._base_anchors = np.array([anchors[n['cluster']] for n in data['nodes']],
                                      dtype=float).reshape(-1, 3)
        self.anchors = self._base_anchors.copy()
        angle = np.arctan2(self.anchors[:, 2], self.anchors[:, 0]) + math.atan(4.0)
        offset = self.rng.normal(0, 1, self.anchors.shape)
        along, across = offset[:, 0] * .38, offset[:, 2] * .12
        offset[:, 0] = along * np.cos(angle) - across * np.sin(angle)
        offset[:, 2] = along * np.sin(angle) + across * np.cos(angle)
        offset[:, 1] *= .04
        self.rest = self.anchors + offset
        self.pos = self.rest.copy()
        self.revision = 0
        self.settled = False
        self.quiet_steps = 0
        self.vel = np.zeros_like(self.pos)
        self.phase = self.rng.uniform(0, 2 * np.pi, self.pos.shape)
        if previous is not None:
            names = self.ids.keys() & previous.ids.keys()
            new = np.fromiter((self.ids[name] for name in names), dtype=int)
            old = np.fromiter((previous.ids[name] for name in names), dtype=int)
            self.pos[new] = previous.pos[old]
            self.vel[new] = previous.vel[old]
            self.phase[new] = previous.phase[old]
            stable = np.all(self._base_anchors[new] == previous._base_anchors[old], axis=1)
            # Telemetry-only additions must not reshuffle every existing star's
            # spring rest position and restart a full settling cycle.
            self.rest[new[stable]] = previous.rest[old[stable]]
            if previous.settled and stable.all() and len(new) >= .99 * max(len(self.pos), len(previous.pos)):
                self.quiet_steps = previous.quiet_steps
        self.edges = np.array([(self.ids[e['s']], self.ids[e['t']])
                               for e in data['links']
                               if e['s'] in self.ids and e['t'] in self.ids],
                              dtype=int).reshape(-1, 2)
        s, t = self.edges.T
        degree = np.bincount(self.edges.ravel(), minlength=len(self.pos))
        clusters = np.array([n['cluster'] for n in data['nodes']])
        self._spring_weight = (.22 / np.sqrt(np.maximum(1, degree[s] * degree[t]))
                               * np.where(clusters[s] == clusters[t], 1., .08))[:, None]

    def _repulsion(self):
        # Padding makes all nine neighbor keys valid without wraparound aliases.
        cells = np.floor(self.pos[:, [0, 2]] / self.CELL_SIZE).astype(np.int64)
        cells -= cells.min(axis=0) - 1
        shape = cells.max(axis=0) + 2
        strides = np.array([shape[1], 1])
        keys, inverse, counts = np.unique(cells @ strides, return_inverse=True,
                                          return_counts=True)
        centers = np.column_stack([np.bincount(inverse, weights=self.pos[:, axis])
                                   for axis in range(3)]) / counts[:, None]
        queries = (cells @ strides)[:, None] + self.OFFSETS @ strides
        indices = np.searchsorted(keys, queries)
        indices = np.minimum(indices, len(keys) - 1)
        mass = np.where(keys[indices] == queries, counts[indices], 0)
        delta = self.pos[:, None, :] - centers[indices]
        # Remove self from its own cell centroid and mass, not other cells.
        own = (indices == inverse[:, None]) & (mass > 0)
        corrected_mass = mass - own
        delta *= np.where(own, mass / np.maximum(corrected_mass, 1), 1)[:, :, None]
        d2 = np.einsum('ijk,ijk->ij', delta, delta)
        # Smooth finite-range kernel, softened at coincident positions.
        weight = .008 * corrected_mass * np.maximum(0., 1 - d2 / self.CELL_SIZE ** 2) ** 2
        weight /= (d2 + .025) ** 1.5
        # Density normalization prevents cell-centroid forces from crystallizing
        # dense Gaussian clumps into the repulsion grid.
        weight /= np.maximum(1, corrected_mass.sum(axis=1))[:, None]
        return np.einsum('ijk,ij->ik', delta, weight)

    def step(self, dt=1 / 15):
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            return
        dt = min(dt, .1)
        self.time += dt
        if self.settled or not len(self.pos):
            return
        force = (self.rest - self.pos) * 2.5 + self._repulsion()
        if len(self.edges):
            s, t = self.edges.T
            delta = self.pos[t] - self.pos[s]
            length = np.linalg.norm(delta, axis=1, keepdims=True)
            spring = delta * (self._spring_weight * (length - .35) / np.maximum(length, .01))
            for axis in range(3):
                force[:, axis] += (np.bincount(s, weights=spring[:, axis], minlength=len(self.pos))
                                  - np.bincount(t, weights=spring[:, axis], minlength=len(self.pos)))
        force[:, 1] -= (self.pos[:, 1] - self.rest[:, 1]) * 18
        self.vel = (self.vel + force * dt) * np.exp(-2.0 * dt)
        speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
        self.vel *= np.minimum(1., min(self.MAX_SPEED, self.MAX_STEP / dt)
                               / np.maximum(speed, 1e-12))
        self.pos += self.vel * dt
        self.revision += 1
        energy = float(np.mean(self.vel ** 2))
        self.quiet_steps = self.quiet_steps + 1 if energy < .0003 else 0
        self.settled = self.quiet_steps >= 12


class Scene:
    def __init__(self, ring_enabled=False, ring_cords_enabled=True, lane_cords_enabled=True,
                 activity_mode='shuttles', ring_temp=None, galaxy_skin='classic',
                 agents_per_temp=DEFAULT_AGENTS_PER_TEMP, labels_enabled=True):
        self.ring_enabled = ring_enabled
        self.ring_cords_enabled = bool(ring_cords_enabled)
        self.lane_cords_enabled = bool(lane_cords_enabled)
        self.activity_mode = 'cord' if activity_mode == 'cord' else 'shuttles'
        self.galaxy_skin = 'cord' if galaxy_skin == 'cord' else 'classic'
        self.labels_enabled = bool(labels_enabled)
        self.agent_ring = AgentRing(temp=ring_temp, agents_per_temp=agents_per_temp)
        self.ring_hover = None
        self.epoch = None
        self.data = None
        self.graph_cache = {}
        self.layout = None
        self._lane_index_key = None
        self._lane_index = None
        self._cluster_centroids_key = None
        self._cluster_centroids = {}
        self.agent_work_files = {}
        self._agent_work_event_t = {}
        self._last_agent_targets = {}
        self._agent_rw_times = {}
        self.work_cords = {}
        self.dedupe = EventDeduper()
        self.particles = deque(maxlen=600)
        self.time = 0.
        self.built = {}
        self.deleted_paths = set()
        self.received = 0.
        self.web = np.zeros((1500, 2, 9), dtype='f4')
        self.web[:, :, 7] = -10000  # birth time; unused slots stay invisible
        self.web_cursor = 0
        self.web_count = 0
        self.web_paths = [None] * 1500
        self.web_writing = np.zeros(1500, dtype=bool)
        self.web_targets = np.full(1500, -1, dtype=int)
        self.agent_slots = {}
        self.agent_points = np.zeros((0, 3))
        self.recent = {}
        self.flashes = {}
        self.last_edits = {}
        self.edit_sources = {}
        self.edit_revision = 0
        self.web_revision = 0
        self.ring_agents = {}
        self._ring_key = None
        self._ring_revision = 0
        self._ring_positions = {}
        self._ring_started = 0.
        self._ring_expiry = float("inf")
        self.observed = {}        # aid -> last state the viewer saw (only these can fly out)
        self.finished = set()     # aids with a fresh confirmed-finish receipt this session
        self.flying = set()       # departing aids that fly; every other departure fades in place
        self.receipts_seen = None # receipt ids at first sight are history: they never animate
        self.slots = {}           # aid -> (band, slot) persistent ring slot
        self.slot_kept = {}       # aid -> time its slot reservation lapses after departure
        self.lane_centers = {}    # lane key -> centre slot (van der Corput order: stable as workspaces are added)

    RING_SLOTS = 72

    @property
    def ring_temp(self):
        return self.agent_ring.temp

    @ring_temp.setter
    def ring_temp(self, value):
        self.agent_ring.temp = value

    @property
    def target_ring_temp(self):
        return self.agent_ring.target_temp

    @property
    def agents_per_temp(self):
        return self.agent_ring.agents_per_temp

    @agents_per_temp.setter
    def agents_per_temp(self, value):
        self.agent_ring.agents_per_temp = value

    @property
    def active_agent_count(self):
        return self.agent_ring.active_agent_count

    @staticmethod
    def lane_key(agent):
        return agent.get('lane_id') or agent.get('lane') or 'unknown'

    def _lane_center(self, lane):
        if lane not in self.lane_centers:
            i, value, denominator = len(self.lane_centers), 0., 1.
            while i:
                denominator *= 2
                i, bit = divmod(i, 2)
                value += bit / denominator
            self.lane_centers[lane] = int(round(value * self.RING_SLOTS)) % self.RING_SLOTS
        return self.lane_centers[lane]

    def _assign_slots(self, agents):
        """Persistent per-worker slots inside persistent lane sectors.

        New workers are placed parent-first, near a same-lane parent when there
        is room, else nearest the lane centre; a full neighbourhood spills into
        an outer band. Reordering the feed or adding a lane moves nobody.
        """
        from hud import ordered_agents
        for aid in [a for a, t in self.slot_kept.items() if t <= self.time]:
            self.slot_kept.pop(aid)
            if aid not in self.ring_agents:
                self.slots.pop(aid, None)
        fresh = [a for a in agents if a['id'] not in self.slots]
        if not fresh:
            return
        for lane in sorted({self.lane_key(a) for a in fresh}, key=str):
            self._lane_center(lane)
        taken = {v for v in self.slots.values()}
        width = self.RING_SLOTS // 8
        for agent, _depth in ordered_agents(sorted(fresh, key=lambda a: (str(self.lane_key(a)), a['id']))):
            if agent['id'] in self.slots:
                continue
            parent = self.slots.get(agent.get('parent'))
            start = parent[1] if parent and self.lane_key(self.ring_agents.get(agent.get('parent'), ({},))[0]) == self.lane_key(agent) \
                else self._lane_center(self.lane_key(agent))
            choice = None
            for band in range(4):
                for k in range(width + 1):
                    for slot in ((start + k) % self.RING_SLOTS, (start - k) % self.RING_SLOTS):
                        if (band, slot) not in taken:
                            choice = (band, slot)
                            break
                    if choice:
                        break
                if choice:
                    break
            choice = choice or (4, start)
            self.slots[agent['id']] = choice
            taken.add(choice)

    def galaxy_radius(self):
        return max(.5, float(np.linalg.norm(self.layout.pos[:, [0, 2]], axis=1).max())
                   if self.layout is not None and len(self.layout.pos) else 0.)

    def update(self, raw):
        if self.data is not None and isinstance(raw, dict) and any(
            isinstance(e, dict) and e.get('error') == 'initializing' for e in (raw.get('errors') or [])
        ):
            raw = dict(raw)
            if not raw.get('nodes') and self.data.get('nodes'):
                raw['clusters'] = self.data['clusters']
                raw['nodes'] = self.data['nodes']
                raw['links'] = self.data['links']
            if not raw.get('agents') and self.data.get('agents'):
                raw['agents'] = self.data['agents']
        for b in raw.get('built', []):
            if b['exists']:
                self.deleted_paths.discard(b['path'])
            else:
                self.deleted_paths.add(b['path'])
        for n in raw.get('nodes', []):
            self.deleted_paths.discard(n['id'])
        data = parse_contract(raw, self.deleted_paths, self.graph_cache)
        signature = [(c['id'], c['anchor']) for c in data['clusters']]
        changed = self.data is None or signature != [(c['id'], c['anchor']) for c in self.data['clusters']]
        topology = lambda d: ([(n['id'], n['cluster']) for n in d['nodes']],
                              d['links'], d['clusters'])
        if self.data is None or topology(data) != topology(self.data):
            self.layout = Layout(data, self.layout)
        if self.data is not None:
            self.flat_agent_positions()  # capture interpolated slots before a poll
        # Confirmed finishes: a fresh 'finish:' receipt (history at first sight never animates).
        receipts = {r.get('id'): r for r in data.get('receipts', []) if isinstance(r, dict)}
        if self.receipts_seen is None:
            self.receipts_seen = set(receipts)
        for rid, receipt in receipts.items():
            if rid in self.receipts_seen:
                continue
            self.receipts_seen.add(rid)
            if receipt.get('kind') == 'finish' and receipt.get('agent_id') and not receipt.get('historical'):
                self.finished.add(receipt['agent_id'])
        present = {a['id'] for a in data['agents']}
        for aid, (agent, born, gone) in list(self.ring_agents.items()):
            if aid not in present and gone is None:
                self.ring_agents[aid] = (agent, born, self.time)
                self.slot_kept[aid] = self.time + 300   # a returning id gets its slot back
                seen = self.observed.get(aid)
                if seen is not None and (agent.get('state') == 'finished' or aid in self.finished):
                    self.flying.add(aid)
        for aid in self.finished & set(self.ring_agents):
            if self.ring_agents[aid][2] is not None and aid in self.observed:
                self.flying.add(aid)   # the viewer missed the last live row
        for agent in data['agents']:
            old = self.ring_agents.get(agent['id'])
            born = old[1] if old and old[2] is None else self.time
            self.ring_agents[agent['id']] = (agent, born, None)
            self.flying.discard(agent['id'])
            self.slot_kept.pop(agent['id'], None)
            if agent.get('state') not in ('finished', 'failed', 'cancelled'):
                self.observed[agent['id']] = agent.get('state') or agent.get('status') or 'seen'
        departing = sorted((k for k, v in self.ring_agents.items() if v[2] is not None),
                           key=lambda k: self.ring_agents[k][2], reverse=True)
        for aid in departing[40:]:
            del self.ring_agents[aid]
        self._assign_slots(data['agents'])
        self._ring_expiry = min((v[2] + 1.5 for v in self.ring_agents.values() if v[2] is not None), default=float("inf"))
        self._ring_revision += 1
        self.data = data
        self.received = self.time
        server_now = data.get('ts')
        try:
            self.agent_ring.sync(data['agents'], epoch=server_now)
        except TypeError:
            self.agent_ring.sync(data['agents'])
        self.epoch = server_now
        if hasattr(self.agent_ring, 'record_tool_event'):
            latest_tool = {}
            unsettled_aids = set()
            for e in data['events']:
                aid = e.get('agent_id')
                op = e.get('op')
                if not aid or op not in ('read', 'write', 'tool'):
                    continue
                try:
                    ev_t = float(e.get('t', 0.0))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(ev_t):
                    continue
                prev = latest_tool.get(aid)
                if prev is None or ev_t >= prev[0]:
                    latest_tool[aid] = (ev_t, op)
                if e.get('evidence') == 'attempt' and e.get('ok') is None:
                    if server_now is None or (isinstance(server_now, (int, float)) and server_now - ev_t <= 60.0):
                        unsettled_aids.add(aid)
            if hasattr(self.agent_ring, 'clear_unsettled_tool'):
                for a in data['agents']:
                    if a['id'] not in unsettled_aids:
                        self.agent_ring.clear_unsettled_tool(a['id'])
            for aid, (ev_t, op) in latest_tool.items():
                age = max(0., float(server_now) - ev_t) if isinstance(server_now, (int, float)) else 0.
                self.agent_ring.record_tool_event(
                    aid,
                    op=op,
                    event_epoch=ev_t,
                    now_time=self.time - age,
                    unsettled=(aid in unsettled_aids),
                )
            # Re-evaluate phase/gain with updated event timestamps & unsettled state.
            try:
                self.agent_ring.sync(data['agents'], epoch=server_now)
            except TypeError:
                pass
        live_built = {b['path'] for b in data['built']}
        self.built = {p:b for p,b in self.built.items() if p in live_built}
        for b in data['built']:
            old = self.built.get(b['path'])
            fade = None if b['exists'] else (old[1] if old and old[1] is not None else self.time)
            self.built[b['path']] = (b, fade)
        for a in data['agents']:
            aid = a['id']
            if aid not in self.agent_slots:
                self.agent_slots[aid] = len(self.agent_points)
                idx = self.layout.ids.get(a.get('target'))
                base = self.layout.pos[idx].copy() if idx is not None else np.zeros(3)
                self.agent_points = np.vstack((self.agent_points, base))
            tgt = a.get('target')
            prev_tgt = self._last_agent_targets.get(aid)
            if tgt != prev_tgt:
                self._last_agent_targets[aid] = tgt
                if tgt in self.layout.ids:
                    self.agent_work_files[aid] = tgt
            elif aid not in self.agent_work_files and tgt in self.layout.ids:
                self.agent_work_files[aid] = tgt
        # Poll-time only. Revisit confirmations: an attempt can settle under the
        # same event id after the animation deduper has already seen it.
        edits = [(e['path'], e.get('t')) for e in data['events']
                 if e.get('op') == 'write' and e.get('evidence') == 'confirmed'
                 and e.get('ok') is not False and not e.get('activity_only')]
        edits += [(b['path'], b.get('last_t')) for b in data['built']
                  if b.get('exists') and b.get('evidence') == 'confirmed']
        for path, timestamp in edits:
            if path not in self.layout.ids:
                continue
            try:
                source, now = float(timestamp), float(server_now)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(source) or not math.isfinite(now):
                continue
            if source > self.edit_sources.get(path, -float('inf')):
                self.edit_sources[path] = source
                self.last_edits[path] = self.time - max(0., now - source)
                self.edit_revision += 1
        for path in list(self.last_edits):
            if path not in self.layout.ids:
                del self.last_edits[path]
                self.edit_sources.pop(path, None)
                self.edit_revision += 1
        cord_stagger = {}
        for e in self.dedupe.fresh(data['events']):
            aid, path = e['agent_id'], e['path']
            if e.get('activity_only') or e.get('ok') is False or e['op'] not in ('read', 'write'):
                continue
            # Source age, not arrival time: a two-hour-old event never flashes on startup.
            try:
                age = max(0., float(server_now) - float(e['t'])) if server_now is not None else 0.
            except (TypeError, ValueError):
                age = 0.
            if age <= 10:
                idx = cord_stagger.get(aid, 0)
                cord_stagger[aid] = idx + 1
                delay = min(0.9, idx * 0.18)
                try:
                    self.agent_ring.trigger_pulse(aid, op=e['op'], now_time=self.time, stagger=delay)
                except TypeError:
                    self.agent_ring.trigger_pulse(aid, op=e['op'], now_time=self.time)
                self._agent_rw_times[aid] = (self.time, e['op'])
            if path not in self.layout.ids or age >= 120:
                continue
            try:
                ev_t = float(e.get('t', 0.0))
            except (TypeError, ValueError):
                ev_t = 0.0
            if not math.isfinite(ev_t):
                ev_t = 0.0
            if ev_t >= self._agent_work_event_t.get(aid, -float('inf')):
                self._agent_work_event_t[aid] = ev_t
                self.agent_work_files[aid] = path
            if aid not in self.agent_slots:
                self.agent_slots[aid] = len(self.agent_points)
                self.agent_points = np.vstack((self.agent_points, np.zeros(3)))
            slot = self.web_cursor
            self.web_cursor = (slot + 1) % 1500
            self.web_count = min(1500, self.web_count + 1)
            self.web_paths[slot] = path
            self.web_writing[slot] = e['op'] != 'read'
            self.web[slot, :, 3:6] = 1.  # white activity lines; family colour belongs to beads
            self.web[slot, :, 6] = .08 if e['op'] == 'read' else .16
            born = self.time - age
            self.web[slot, :, 7] = born
            self.web[slot, :, 8] = self.agent_slots[aid]
            self.recent.setdefault(aid, deque(maxlen=32)).append((path, born))
            if age > 10:
                continue   # a backlog after pause/resume keeps its guide, not a fresh animation
            if e['op'] == 'write':
                self.flashes[path] = self.time
            for j in range(5):   # one short directional bead train per fresh action
                self.particles.append((e, self.time + j * .10, 2.8))
        self.web_targets = np.array([self.layout.ids.get(p, -1) for p in self.web_paths])
        self.web_revision += 1
        self._sync_work_cords()
        return changed

    def step(self, dt, spin=True):
        self.time += dt
        self.layout.step(dt)
        for a in self.data['agents']:
            aid = a['id']
            recent = self.recent.get(aid, ())
            indices = [self.layout.ids[p] for p, t in recent
                       if self.time - t < 600 and p in self.layout.ids]
            idx = self.layout.ids.get(a.get('target'))
            if not indices and idx is not None:
                indices = [idx]
            if indices:
                target = self.layout.pos[indices].mean(axis=0)
                slot = self.agent_slots[aid]
                self.agent_points[slot] += (target - self.agent_points[slot]) * (1 - math.exp(-dt * 2))
        self.flashes = {p: t for p, t in self.flashes.items() if self.time - t < 1.2}
        self.web_revision += 1
        self.particles = deque((p for p in self.particles if self.time - p[1] < p[2]), maxlen=600)
        self.agent_ring.step(dt, spin=spin, hovered=self.ring_hover if self.ring_enabled else None)
        self._step_work_cords(dt)
        if isinstance(self.epoch, (int, float)) and math.isfinite(dt) and dt > 0:
            self.epoch += dt

    @staticmethod
    def _is_idle_agent(agent):
        if not isinstance(agent, dict):
            return True
        return agent.get('status') == 'idle' or agent.get('state') in IDLE_STATES

    def _ensure_lane_index(self):
        if self.data is None or self.layout is None:
            return None
        key = (id(self.layout), len(self.data['nodes']), len(self.data['clusters']))
        if key == self._lane_index_key and self._lane_index is not None:
            return self._lane_index
        nodes = self.data['nodes']
        clusters = self.data['clusters']
        node_cluster = {n['id']: n['cluster'] for n in nodes}
        cluster_ids = {c['id']: c['id'] for c in clusters}
        cluster_lower = {c['id'].lower(): c['id'] for c in clusters}
        cluster_labels_lower = {
            str(c['label']).lower(): c['id']
            for c in clusters if c.get('label')
        }
        dir_counts = {}
        for n in nodes:
            nid = n['id']
            cid = n['cluster']
            if '/' not in nid:
                continue
            p = PurePosixPath(nid).parent
            while True:
                s = str(p)
                if s in ('', '/', '.'):
                    break
                counts = dir_counts.get(s)
                if counts is None:
                    counts = Counter()
                    dir_counts[s] = counts
                counts[cid] += 1
                if p.parent == p:
                    break
                p = p.parent
        pure_dirs = {}
        dom_dirs = {}
        for d, counts in dir_counts.items():
            depth = len(PurePosixPath(d).parts)
            if len(counts) == 1:
                pure_dirs[d] = next(iter(counts))
            elif depth >= 3:
                top_cid, top_n = counts.most_common(1)[0]
                if top_n * 2 > sum(counts.values()):
                    dom_dirs[d] = top_cid
        self._lane_index = dict(
            node_cluster=node_cluster,
            cluster_ids=cluster_ids,
            cluster_lower=cluster_lower,
            cluster_labels_lower=cluster_labels_lower,
            pure_dirs=pure_dirs,
            dom_dirs=dom_dirs,
        )
        self._lane_index_key = key
        return self._lane_index

    def cluster_centroids_xz(self):
        """Unrotated (x, z) centroid of each cluster's layout nodes, falling back to cluster anchor."""
        if self.data is None or self.layout is None:
            return {}
        key = (id(self.layout), len(self.data['nodes']), len(self.data['clusters']))
        if key != self._cluster_centroids_key:
            clusters = self.data['clusters']
            c_ids = [c['id'] for c in clusters]
            c_idx = {cid: i for i, cid in enumerate(c_ids)}
            node_c = np.array([c_idx[n['cluster']] for n in self.data['nodes']], dtype=int) if self.data['nodes'] else np.empty(0, dtype=int)
            counts = np.bincount(node_c, minlength=len(c_ids)).astype(float)
            anchors = np.array([[float((c.get('anchor') or [0, 0, 0])[0]), float((c.get('anchor') or [0, 0, 0])[2])] for c in clusters], dtype=float).reshape(-1, 2)
            self._cluster_centroids = (c_ids, node_c, counts, anchors)
            self._cluster_centroids_key = key
        c_ids, node_c, counts, anchors = self._cluster_centroids
        if not c_ids:
            return {}
        pos = self.layout.pos
        if len(node_c) and len(pos) == len(node_c):
            sx = np.bincount(node_c, weights=pos[:, 0], minlength=len(c_ids))
            sz = np.bincount(node_c, weights=pos[:, 2], minlength=len(c_ids))
            out = {}
            for i, cid in enumerate(c_ids):
                if counts[i] > 0:
                    out[cid] = np.array([sx[i] / counts[i], sz[i] / counts[i]], dtype=float)
                else:
                    out[cid] = anchors[i].copy()
            return out
        return {cid: anchors[i].copy() for i, cid in enumerate(c_ids)}

    def resolve_path_cluster(self, value):
        """Resolve a file path, directory, lane_id, cwd, or lane label to a known cluster id."""
        if not value or not isinstance(value, str):
            return None
        idx = self._ensure_lane_index()
        if idx is None:
            return None
        raw = value.strip().rstrip('/')
        if not raw:
            return None
        if raw in idx['cluster_ids']:
            return idx['cluster_ids'][raw]
        low = raw.lower()
        if low in idx['cluster_lower']:
            return idx['cluster_lower'][low]
        if low in idx['cluster_labels_lower']:
            return idx['cluster_labels_lower'][low]
        if raw in idx['node_cluster']:
            return idx['node_cluster'][raw]
        if raw in idx['pure_dirs']:
            return idx['pure_dirs'][raw]
        if raw in idx['dom_dirs']:
            return idx['dom_dirs'][raw]
        p = PurePosixPath(raw)
        name = p.name
        if name:
            if name in idx['cluster_ids']:
                return idx['cluster_ids'][name]
            nlow = name.lower()
            if nlow in idx['cluster_lower']:
                return idx['cluster_lower'][nlow]
            if nlow in idx['cluster_labels_lower']:
                return idx['cluster_labels_lower'][nlow]
        for parent in p.parents:
            ps = str(parent)
            if ps in ('', '/', '.'):
                break
            if ps in idx['pure_dirs']:
                return idx['pure_dirs'][ps]
            if len(parent.parts) >= 3 and ps in idx['dom_dirs']:
                return idx['dom_dirs'][ps]
        return None

    def agent_work_file(self, aid, agent=None):
        """Latest drawable file path the agent is working on (read/write/target)."""
        if self.layout is None:
            return None
        ids = self.layout.ids
        path = self.agent_work_files.get(aid)
        if path in ids:
            return path
        if agent is None and self.data is not None:
            agent = next((a for a in self.data['agents'] if a['id'] == aid), None)
        if isinstance(agent, dict):
            tgt = agent.get('target')
            if tgt in ids:
                return tgt
        for p, t in reversed(self.recent.get(aid, ())):
            if self.time - t < 600 and p in ids:
                return p
        return None

    def agent_lane_cluster(self, aid, agent):
        """Cluster id for an agent's lane cord: cluster of files it's working in, else its lane cluster."""
        idx = self._ensure_lane_index()
        if idx is None or not isinstance(agent, dict):
            return None
        node_cluster = idx['node_cluster']
        working_clusters = []
        for p, t in reversed(self.recent.get(aid, ())):
            if self.time - t < 600 and p in node_cluster:
                working_clusters.append(node_cluster[p])
        wf = self.agent_work_files.get(aid)
        if wf in node_cluster:
            working_clusters.insert(0, node_cluster[wf])
        tgt = agent.get('target')
        if tgt in node_cluster:
            working_clusters.append(node_cluster[tgt])
        if working_clusters:
            counts = Counter(working_clusters)
            # Most frequent cluster among working files; tie-break by most recent (lowest index).
            return max(counts, key=lambda cid: (counts[cid], -working_clusters.index(cid)))
        for cand in (agent.get('lane_id'), agent.get('cwd')):
            cid = self.resolve_path_cluster(cand)
            if cid is not None:
                return cid
        lane = agent.get('lane')
        if lane and lane != 'Unknown lane':
            cid = self.resolve_path_cluster(lane)
            if cid is not None:
                return cid
        if tgt:
            cid = self.resolve_path_cluster(tgt)
            if cid is not None:
                return cid
        return None

    def agent_lane_anchor_xz(self, aid, agent):
        """Unrotated (x, z) anchor for agent's lane cord, or None if unanchored."""
        cid = self.agent_lane_cluster(aid, agent)
        if cid is None:
            return None
        return self.cluster_centroids_xz().get(cid)

    def _desired_work_anchor(self, aid, agent):
        """Return (target_xz, mode, target_path) for an agent's magnetic work cord."""
        is_idle = self._is_idle_agent(agent)
        if not is_idle and self.layout is not None:
            wf = self.agent_work_file(aid, agent)
            if wf is not None and wf in self.layout.ids:
                idx = self.layout.ids[wf]
                return self.layout.pos[idx, [0, 2]].astype(float).copy(), 'work', wf
        lane_xz = self.agent_lane_anchor_xz(aid, agent)
        if lane_xz is not None:
            return lane_xz.copy(), 'lane', None
        return None, 'none', None

    def _live_agents_map(self):
        agents = {}
        for aid, (agent, _born, _gone) in self.ring_agents.items():
            agents[aid] = agent
        for aid, entry in self.agent_ring._entries.items():
            agents.setdefault(aid, entry.agent)
        if self.data is not None:
            for a in self.data.get('agents', ()):
                agents[a['id']] = a
        return agents

    def _sync_work_cords(self):
        if self.data is None or self.layout is None:
            return
        agents = self._live_agents_map()
        for aid in list(self.work_cords):
            if aid not in agents:
                del self.work_cords[aid]
        for aid, agent in agents.items():
            target_xz, mode, target_path = self._desired_work_anchor(aid, agent)
            state = self.work_cords.get(aid)
            if target_xz is None:
                if state is not None:
                    state['mode'] = 'none'
                    state['target_path'] = None
                continue
            if state is None or state.get('pos') is None:
                self.work_cords[aid] = dict(
                    pos=target_xz.copy(),
                    vel=np.zeros(2, dtype=float),
                    target=target_xz.copy(),
                    work_blend=1.0 if mode == 'work' else 0.0,
                    mode=mode,
                    target_path=target_path,
                    clung=True,
                )
            else:
                switched = (state['mode'] != mode) or (state['target_path'] != target_path)
                state['target'] = target_xz.copy()
                state['mode'] = mode
                state['target_path'] = target_path
                if switched:
                    state['clung'] = False
                elif state.get('clung'):
                    state['pos'] = target_xz.copy()
                    state['vel'] = np.zeros(2, dtype=float)

    def _step_work_cords(self, dt):
        if self.data is None or self.layout is None or not math.isfinite(dt) or dt <= 0.0:
            return
        self._sync_work_cords()
        dt_c = min(float(dt), 0.1)
        omega = 9.0
        zeta = 0.78
        substeps = max(1, int(math.ceil(dt_c / 0.025)))
        h = dt_c / substeps
        k_up = 1.0 - math.exp(-dt_c * 8.0)
        k_down = 1.0 - math.exp(-dt_c * 3.2)
        for state in self.work_cords.values():
            if state['mode'] == 'none' or state.get('pos') is None:
                continue
            pos = state['pos']
            vel = state['vel']
            target = state['target']
            if state.get('clung'):
                pos = target.copy()
                vel = np.zeros(2, dtype=float)
            else:
                for _ in range(substeps):
                    acc = (target - pos) * (omega * omega) - vel * (2.0 * zeta * omega)
                    vel = vel + acc * h
                    pos = pos + vel * h
                if float(np.linalg.norm(target - pos)) < 1e-4 and float(np.linalg.norm(vel)) < 1e-4:
                    pos = target.copy()
                    vel = np.zeros(2, dtype=float)
                    state['clung'] = True
            state['pos'] = pos
            state['vel'] = vel
            tgt_blend = 1.0 if state['mode'] == 'work' else 0.0
            k = k_up if tgt_blend > state['work_blend'] else k_down
            diff = tgt_blend - state['work_blend']
            if abs(diff) < 1e-3:
                state['work_blend'] = tgt_blend
            else:
                state['work_blend'] += diff * k

    def cord_targets(self, rotation_time=None):
        """Compute active lane/work cord endpoints (rotated to world XZ) and style params per agent."""
        if self.data is None or self.layout is None:
            return {}
        rot = getattr(self, 'rotation_time', self.time) if rotation_time is None else rotation_time
        agents = self._live_agents_map()
        out = {}
        if self.activity_mode != 'cord':
            if not self.lane_cords_enabled:
                return out
            for aid, agent in agents.items():
                anchor = self.agent_lane_anchor_xz(aid, agent)
                if anchor is None:
                    continue
                out[aid] = dict(
                    target_xz=rotate_xz(anchor, rot),
                    mode='lane',
                    work_blend=0.0,
                    rw_boost=0.0,
                    alpha_scale=1.0,
                    target_path=None,
                )
            return out

        self._sync_work_cords()
        for aid, agent in agents.items():
            state = self.work_cords.get(aid)
            if state is None or state['mode'] == 'none' or state.get('pos') is None:
                continue
            work_blend = float(state['work_blend'])
            is_work = state['mode'] == 'work'
            if not self.lane_cords_enabled and not is_work and work_blend <= 0.01:
                continue
            alpha_scale = 1.0 if (self.lane_cords_enabled or is_work) else work_blend
            rw_boost = 0.0
            rw_info = self._agent_rw_times.get(aid)
            if rw_info is not None:
                age = self.time - rw_info[0]
                if 0.0 <= age <= 2.5:
                    rw_boost = math.exp(-age / 0.85)
            out[aid] = dict(
                target_xz=rotate_xz(state['pos'], rot),
                mode=state['mode'],
                work_blend=work_blend,
                rw_boost=rw_boost,
                alpha_scale=alpha_scale,
                target_path=state['target_path'],
            )
        return out

    def agent_positions(self):
        result = {}
        for i, a in enumerate(self.data['agents']):
            idx = self.layout.ids.get(a.get('target'))
            base = self.layout.pos[idx] if idx is not None else np.zeros(3)
            phase = i * 2.4 + self.time * .18
            result[a['id']] = base + np.array([math.cos(phase) * .6, .55, math.sin(phase) * .6])
        return result

    def ring_opacity(self, aid):
        _, born, gone = self.ring_agents[aid]
        opacity = max(0., min(1., (self.time - born) / .4)) if gone is None else max(0., 1. - (self.time - gone) / 1.5)
        return opacity * self.ring_agents[aid][0].get('decay_opacity', 1.)

    def flat_agent_positions(self):
        """Vectorized angular interpolation; departed slots never delay ring closure."""
        if self.ring_enabled:
            segs = self.agent_ring.layout()
            for seg in segs:
                if seg.aid not in self.agent_slots:
                    self.agent_slots[seg.aid] = len(self.agent_points)
                    self.agent_points = np.vstack((self.agent_points, np.zeros(3)))
            r_ship = ship_radius(self.galaxy_radius())
            order = [seg.aid for seg in segs]
            xyz = np.array(
                [[r_ship * math.cos(seg.bubble_angle), 0.0, r_ship * math.sin(seg.bubble_angle)] for seg in segs],
                dtype=float,
            ).reshape(-1, 3)
            alphas = np.array([seg.alpha for seg in segs], dtype=float)
            self._ring_ids = order
            self._ring_xyz = xyz
            self._ring_colors = np.array([rgb(seg.agent.get('family', 'gpt')) for seg in segs], dtype=float).reshape(-1, 3)
            self._ring_slots = np.array([self.agent_slots[aid] for aid in order], dtype=int)
            self._ring_born = np.array([self.ring_agents.get(aid, (None, self.time, None))[1] for aid in order], dtype=float)
            self._ring_gone = np.array([
                self.ring_agents[aid][2] if aid in self.ring_agents and self.ring_agents[aid][2] is not None else np.inf
                for aid in order
            ], dtype=float)
            self._ring_fly = np.array([aid in self.flying for aid in order], dtype=float)
            self._ring_alphas = alphas
            self._ring_positions = dict(zip(order, xyz))
            layout_rev = self.layout.revision if self.layout is not None else 0
            self._ring_key = ('ring', self.agent_ring.revision, layout_rev)
            return self._ring_positions
        from hud import ordered_agents
        if self.time >= self._ring_expiry:
            self.ring_agents = {k: v for k, v in self.ring_agents.items()
                                if v[2] is None or self.time - v[2] < 1.5}
            self._ring_expiry = min((v[2] + 1.5 for v in self.ring_agents.values()
                                     if v[2] is not None), default=float('inf'))
            self._ring_revision += 1
        key = (id(self.layout), self.layout.revision, self._ring_revision)
        if key != self._ring_key:
            order = [a['id'] for a, _ in ordered_agents(sorted(
                (v[0] for v in self.ring_agents.values() if v[2] is None), key=lambda a: a['id']))]
            order += [k for k, v in self.ring_agents.items() if v[2] is not None]
            radius = max(.5, float(np.linalg.norm(self.layout.pos[:, [0, 2]], axis=1).max())
                         if len(self.layout.pos) else 0) + .65
            n = sum(v[2] is None for v in self.ring_agents.values())
            self._assign_slots([self.ring_agents[k][0] for k in order[:n]])
            # Persistent lane-sector slots: angles never depend on feed order or worker count.
            target = np.array([math.pi / 2 + 2 * math.pi * self.slots.get(k, (0, 0))[1] / self.RING_SLOTS
                               for k in order])
            bands = np.array([self.slots.get(k, (0, 0))[0] for k in order], dtype=float)
            previous = np.array([self._ring_positions.get(k, [radius * math.cos(t), 0, radius * math.sin(t)])
                                 for k, t in zip(order, target)]).reshape(-1, 3)
            start = np.arctan2(previous[:, 2], previous[:, 0])
            target[n:] = start[n:]
            self._ring_angles = start
            self._ring_delta = (target - start + np.pi) % (2 * np.pi) - np.pi
            self._ring_radii = np.linalg.norm(previous, axis=1)
            self._ring_targets = radius + bands * .35
            self._ring_targets[n:] = self._ring_radii[n:]
            self._ring_fly = np.array([k in self.flying for k in order], dtype=float)
            self._ring_ids = order
            self._ring_born = np.array([self.ring_agents[k][1] for k in order])
            self._ring_gone = np.array([self.ring_agents[k][2] if self.ring_agents[k][2] is not None else np.inf for k in order])
            self._ring_colors = np.array([rgb(self.ring_agents[k][0]['family']) for k in order]).reshape(-1, 3)
            self._ring_slots = np.array([self.agent_slots[k] for k in order], dtype=int)
            self._ring_started = self.time
            self._ring_key = key
        u = np.clip(self.time - self._ring_started, 0, 1)
        ease = u * u * (3 - 2 * u)
        angle = self._ring_angles + ease * self._ring_delta
        radius = self._ring_radii + ease * (self._ring_targets - self._ring_radii)
        self._ring_xyz = np.column_stack((radius * np.cos(angle), np.zeros(len(angle)), radius * np.sin(angle)))
        self._ring_positions = dict(zip(self._ring_ids, self._ring_xyz))
        return self._ring_positions

    def ring_motion(self, reach):
        """Small array only: flight distance accounts for zoom, aspect and panning."""
        if self.ring_enabled:
            xyz = self._ring_xyz
            alphas = getattr(self, '_ring_alphas', np.ones(len(xyz), dtype=float))
            alphas = alphas * np.asarray([self.ring_agents.get(aid, ({},))[0].get('decay_opacity', 1.) for aid in self._ring_ids])
            norm = np.maximum(np.linalg.norm(xyz, axis=1)[:, None], .001) if len(xyz) else np.zeros((0, 1))
            direction = xyz / norm if len(xyz) else xyz * 0
            return xyz, alphas, 0.5 + 0.5 * alphas, direction, np.zeros(len(xyz))
        departing = np.isfinite(self._ring_gone)
        fade = np.clip((self.time - self._ring_gone) / 1.5, 0, 1)
        fly = getattr(self, '_ring_fly', np.ones(len(fade)))
        # Only a confirmed finish flies out; any other departure fades in place.
        progress = fade * fly
        arrival = 1 - np.clip((self.time - self._ring_born) / .8, 0, 1)
        distance = np.where(departing, progress ** 2, arrival ** 3) * reach
        direction = self._ring_xyz / np.maximum(np.linalg.norm(self._ring_xyz, axis=1)[:, None], .001)
        xyz = self._ring_xyz + direction * distance[:, None]
        opacity = np.where(departing, 1 - fade, np.clip((self.time - self._ring_born) / .4, 0, 1))
        opacity *= np.asarray([self.ring_agents[aid][0].get('decay_opacity', 1.) for aid in self._ring_ids])
        shrink = np.where(departing, 1 - .9 * progress, 1 - .5 * arrival)
        return xyz, opacity, shrink, direction, progress


    def web_vertices(self):
        valid = self.web_targets >= 0
        if len(self.agent_points):
            self.web[:, 0, :3] = self.agent_points[self.web[:, 0, 8].astype(int)]
        if len(self.layout.pos):
            self.web[valid, 1, :3] = self.layout.pos[self.web_targets[valid]]
        self.web[~valid, :, 6] = 0
        return self.web.reshape(-1, 9)

    def bead_vertices(self):
        """Poll-time metadata only; endpoints and interpolation live on the GPU.

        Coincident ring records share one bead train, newest first under the cap.
        """
        groups = {}
        for offset in range(self.web_count):
            slot = (self.web_cursor - 1 - offset) % 1500
            record = self.web[slot, 0]
            if self.time - record[7] >= 120 or self.web_targets[slot] < 0:
                continue
            key = (int(record[8]), self.web_paths[slot])
            groups.setdefault(key, []).append(slot)
        families = {self.agent_slots[k]: v[0]['family'] for k, v in self.ring_agents.items()}
        rows = []
        for (owner, path), slots in groups.items():
            slot = slots[0]
            record = self.web[slot, 0]
            count = min(3, len(slots))
            for j in range(count):
                rows.append([slot, j / count, record[7], owner,
                             float(self.web_writing[slot]), *rgb(families.get(owner, 'gpt'))])
                if len(rows) == 2000:
                    return np.asarray(rows, dtype='f4')
        return np.asarray(rows, dtype='f4').reshape(-1, 8)

    def particle_vertices(self, flat=False):
        agents = {a['id']: a for a in self.data['agents']}
        positions = self.flat_agent_positions() if flat else self.agent_positions()
        live = [(e, start, duration) for e, start, duration in self.particles
                if 0 <= self.time - start <= duration and e['agent_id'] in positions
                and e['op'] in ('read', 'write') and e['path'] in self.layout.ids]
        if not live:
            return np.empty((0, 8), dtype='f4')
        u = np.asarray([(self.time - start) / duration for e, start, duration in live])[:, None]
        files = self.layout.pos[[self.layout.ids[e['path']] for e, _, _ in live]]
        targets = np.asarray([positions[e['agent_id']] for e, _, _ in live])
        reads = np.asarray([e['op'] == 'read' for e, _, _ in live])[:, None]
        source, dest = np.where(reads, files, targets), np.where(reads, targets, files)
        pos = (1 - u) * source + u * dest + (0 if flat else np.sin(u * np.pi) * [.15, .55, .35])
        colors = {aid: rgb(a['family']) for aid, a in agents.items()}
        return np.column_stack((pos, [colors[e['agent_id']] for e, _, _ in live],
                                np.full(len(live), .85), np.full(len(live), 2. if flat else 7.))).astype('f4')
