#!/usr/bin/env python3
"""Read-only, loopback Brain v2 telemetry."""
import sys
sys.dont_write_bytecode = True
import argparse
import gzip
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import threading
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import graphdata
from graphwatch import GraphWatch
from unreal import unreal_test_running
from usage import Usage
from collectors import agy, hermes, codex, claude, dot, requests
from collectors.git_heads import GitHeads
from mission import Mission
from startup_metrics import stage
from urllib.parse import unquote, parse_qs, urlsplit
from agent_editor import open_agent_async, resolve_directory

from brain_config import HOME, enabled
COLORS = {'hermes': '#FFD400', 'gpt': '#FFFFFF', 'claude': '#FF8A00', 'agy': '#2F8BFF'}
AGENT_DEFAULTS = dict(task=None, cwd=None, branch=None, lane=None, lane_id=None, action=None,
                      task_started=None, task_clock='task', last_evidence=None, ended_at=None,
                      state=None, state_reason=None, needs_you=False, stale=False)
QUIET_STATES = ('ready', 'quiet', 'lost', 'finished', 'cancelled')
RECEIPTS_KEPT = 40
STALE_GRACE = 300
FILE_DECAY_SECONDS = 7200
AGENT_DORMANT_SECONDS = 1800
AGENT_DECAY_SECONDS = 7200
FILES_PER_CLUSTER = 150


def valid_file_touches(value):
    """Ignore malformed local cache entries; timestamps are finite numbers only."""
    if not isinstance(value, dict):
        return {}
    return {path: stamp for path, stamp in value.items()
            if isinstance(path, str) and type(stamp) in (int, float) and math.isfinite(stamp)}


def expire_built(built, now, exists=os.path.exists):
    for path, item in list(built.items()):
        if now-item['last_t'] > 86400:
            del built[path]
        elif exists(path):
            item['exists'] = True
            item.pop('_gone', None)
        else:
            item['exists'] = False
            item.setdefault('_gone', now)
            if now-item['_gone'] >= 10:
                del built[path]


def isolated_graph():
    """Release source/AST allocator arenas after each infrequent map build."""
    result = subprocess.run([sys.executable, '-c',
        'import graphdata,json; from startup_metrics import stage; '
        '\nwith stage("build_graph_child"): graph = graphdata.build_graph()'
        '\nprint(json.dumps(graph))'],
        cwd=Path(__file__).resolve().parent, capture_output=True, check=True)
    graphdata._roots = graphdata.discover_checkouts()
    return json.loads(result.stdout)


def lane_label(root):
    """Display label for a checkout directory."""
    root = Path(root)
    return graphdata.cluster_label(root)


def resolve_lane(cwd, roots):
    """(label, root) for the deepest known checkout containing cwd."""
    if not isinstance(cwd, str) or not cwd.startswith('/'):
        return 'Unknown lane', None
    path = Path(cwd)
    if path.is_relative_to(graphdata.VAULT):
        return 'Vault', str(graphdata.VAULT)
    best = None
    for root in roots:
        root = Path(root)
        if path.is_relative_to(root) and (best is None or len(root.parts) > len(best.parts)):
            best = root
    if best is not None and best in graphdata.EXTRA_ROOTS and path != best and not (best / '.git').exists():
        best = None
    return (lane_label(best), str(best)) if best else (path.name or str(path), str(path))


def normalize_agent(agent):
    for key, value in AGENT_DEFAULTS.items():
        agent.setdefault(key, value)
    if agent['state'] is None:
        agent['state'] = 'working' if agent.get('status') == 'working' else 'quiet'
    agent.setdefault('provider', {'gpt': 'openai', 'claude': 'anthropic', 'agy': 'google'}.get(agent.get('family'), agent.get('family')))
    agent.setdefault('model', None)
    if 'alive' in agent:
        state = agent['state']
        if state in ('finished', 'cancelled') or (not agent['alive'] and state == 'ready'):
            agent['state'] = 'done'
        elif not agent['alive']:
            agent['state'] = 'dead'
        elif state in ('ready', 'quiet', 'lost'):
            agent['state'] = 'waiting'
    agent['status'] = 'working' if agent['state'] == 'working' else 'idle'
    agent['needs_you'] = bool(agent['needs_you']) and agent['state'] not in ('done', 'dead')
    return agent


def event_id(event):
    return event.get('id') or f"{event['agent_id']}:{event['t']}:{event['op']}:{event['path']}"


def visible_agents(agents, now):
    """Expose active workers; keep terminal history in receipts and mission data.

    A collector poll or process placeholder is not evidence of file activity.
    Finished rollouts and dead PIDs never become representative map nodes.
    """
    visible = []
    for agent in agents:
        if agent.get('stale') or agent.get('state') in (
                'done', 'dead', 'finished', 'failed', 'cancelled', 'lost'):
            continue
        recent = max((agent.get(k) or 0) for k in ('last_evidence', 'started', 'liveness_at'))
        age = now - recent
        if age < AGENT_DECAY_SECONDS or agent.get('needs_you'):
            row = dict(agent)
            if age >= AGENT_DORMANT_SECONDS and not agent.get('needs_you'):
                row['state'] = 'dormant'
                row['status'] = 'idle'
                row['decay_opacity'] = max(0.15, 1 - (age - AGENT_DORMANT_SECONDS) / (AGENT_DECAY_SECONDS - AGENT_DORMANT_SECONDS))
            visible.append(row)
    present = {a['id'] for a in visible}
    for agent in visible:
        if agent.get('parent') not in present:
            agent['parent'] = None
    return visible


class Brain:
    def __init__(self, collectors=None, watch=None, build=None, heads=None, isfile=os.path.isfile, mission=None,
                 graph_cache=None, state_cache=None, snapshot_cache=None):
        self.collectors = collectors if collectors is not None else {
            name: module.Collector(home=str(HOME)) for name, module in
            [('agy', agy), ('hermes', hermes), ('codex', codex), ('claude', claude), ('dot', dot), ('requests', requests)] if enabled(name)}
        self.watch = watch if watch is not None else GraphWatch([], recursive=False)
        self.build = build or isolated_graph
        self.heads = heads
        self.mission = mission
        self.graph = dict(clusters=[], nodes=[], links=[])
        self.snapshot_cache = Path(snapshot_cache) if snapshot_cache else (HOME / '.cache/brain/last-snapshot.json.gz' if collectors is None else None)
        self.graph_cache = Path(graph_cache) if graph_cache else (HOME / '.cache/brain/graph.json' if collectors is None else None)
        self.state_cache = Path(state_cache) if state_cache else (HOME / '.cache/brain/state.json' if collectors is None else None)
        self._collected_once = False
        self._cached_state = None
        self._state_saved_at = 0.0
        self._state_saved_key = None
        self.map_at = None
        self.graph_worker = None
        self.graph_ready = None
        self.graph_failure = None
        self.events = []
        self.file_touches = {}
        self.activity = {}
        self.activity_seen = {}
        self.output_seen = {}
        self.collector_seconds = {}
        self.built = {}
        self.agents = {}
        self.rows = {}            # aid -> [row, collector name, last poll that reported it]
        self.receipts = {}        # receipt id -> receipt (insertion order = arrival order)
        self.pins = {}            # needs-you id -> pin
        self.relationships = {}   # relationship id -> relationship
        self.isfile = isfile
        self.event_ids = {}       # event id -> t (dedupe across polls)
        self.attempts = {}        # (owner, call) -> [write events awaiting their result]
        self.early = {}           # (owner, call) -> (ok, t) result that arrived before its request
        self.results_seen = {}    # (owner, call) -> t (a duplicate result changes nothing)
        self.graph_errors = []
        self.dynamic_paths = {}
        self.dynamic_counts = Counter()
        self.usage = Usage(HOME)
        self.usage_data = {}
        persisted = self._load_snapshot_cache()
        if persisted is not None:
            self.graph = persisted['graph']
            self._cached_state = persisted['state']
            if isinstance(self._cached_state.get('usage'), dict):
                self.usage_data = self._cached_state['usage']
        if not self.graph['nodes'] and self.graph_cache is not None:
            try:
                cached = json.loads(self.graph_cache.read_text())
                if all(isinstance(cached.get(k), list) for k in ('nodes', 'links', 'clusters')):
                    self.graph = cached
            except (OSError, ValueError):
                pass
        if self._cached_state is None and self.state_cache is not None:
            try:
                cached = json.loads(self.state_cache.read_text())
                ts = cached.get('ts') if isinstance(cached, dict) else None
                if (isinstance(cached, dict)
                        and isinstance(cached.get('agents'), list)
                        and (ts is None or (isinstance(ts, (int, float))
                                            and not isinstance(ts, bool)
                                            and math.isfinite(ts)))):
                    self._cached_state = {
                        'agents': [dict(a) for a in cached['agents'] if isinstance(a, dict) and 'id' in a],
                        'file_touches': valid_file_touches(cached.get('file_touches')),
                        'events': cached.get('events') if isinstance(cached.get('events'), list) else [],
                        'built': cached.get('built') if isinstance(cached.get('built'), list) else [],
                        'relationships': cached.get('relationships') if isinstance(cached.get('relationships'), list) else [],
                        'receipts': cached.get('receipts') if isinstance(cached.get('receipts'), list) else [],
                        'needs_you': cached.get('needs_you') if isinstance(cached.get('needs_you'), list) else [],
                        'usage': cached.get('usage') if isinstance(cached.get('usage'), dict) else {},
                        'mission': cached.get('mission') if isinstance(cached.get('mission'), dict) else None,
                        'crons': cached.get('crons') if isinstance(cached.get('crons'), list) else None,
                    }
                    if isinstance(cached.get('usage'), dict):
                        self.usage_data = cached['usage']
            except (OSError, ValueError, TypeError):
                pass
        self.nodes = {n['id']: n for n in self.graph['nodes'] if isinstance(n, dict) and 'id' in n}
        self.file_touches.update(valid_file_touches((self._cached_state or {}).get('file_touches')))
        self.file_touches.update({n['id']: n['last_touch'] for n in self.graph['nodes'] if type(n.get('last_touch')) in (int, float) and math.isfinite(n['last_touch'])})
        self.snapshot = json.dumps(self.payload(time.time(), False, self.usage_data,
            [dict(collector='graphdata', error='initializing')]), separators=(',', ':')).encode()

    def _load_snapshot_cache(self):
        if self.snapshot_cache is None:
            return None
        try:
            raw = self.snapshot_cache.read_bytes()
            if raw.startswith(b'\x1f\x8b'):
                raw = gzip.decompress(raw)
            cached = json.loads(raw)
        except (OSError, ValueError, TypeError, EOFError):
            return None
        if not isinstance(cached, dict):
            return None
        if not all(isinstance(cached.get(k), list) for k in ('nodes', 'links', 'clusters', 'agents')):
            return None
        if not all(isinstance(c, dict) and 'id' in c for c in cached['clusters']):
            return None
        if not all(isinstance(n, dict) and 'id' in n and 'cluster' in n for n in cached['nodes']):
            return None
        if not all(isinstance(l, dict) and 's' in l and 't' in l for l in cached['links']):
            return None
        return {
            'graph': {
                'clusters': cached['clusters'],
                'nodes': cached['nodes'],
                'links': cached['links'],
            },
            'state': {
                'agents': [dict(a) for a in cached['agents'] if isinstance(a, dict) and 'id' in a],
                'file_touches': valid_file_touches(cached.get('file_touches')),
                'events': cached.get('events') if isinstance(cached.get('events'), list) else [],
                'built': cached.get('built') if isinstance(cached.get('built'), list) else [],
                'relationships': cached.get('relationships') if isinstance(cached.get('relationships'), list) else [],
                'receipts': cached.get('receipts') if isinstance(cached.get('receipts'), list) else [],
                'needs_you': cached.get('needs_you') if isinstance(cached.get('needs_you'), list) else [],
                'usage': cached.get('usage') if isinstance(cached.get('usage'), dict) else {},
                'mission': cached.get('mission') if isinstance(cached.get('mission'), dict) else None,
                'crons': cached.get('crons') if isinstance(cached.get('crons'), list) else None,
            },
        }

    def payload(self, now, paused, usage, errors):
        use_cache = not self._collected_once and self._cached_state is not None and not self.agents
        cached = self._cached_state if use_cache else {}
        mission = None
        if use_cache and isinstance(cached.get('mission'), dict):
            mission = cached['mission']
        elif getattr(self, 'mission', None) is not None:
            try:
                mission = self.mission.snapshot(now, self.agents.values(), list(self.receipts.values()),
                                                list(self.pins.values()), usage)
            except Exception as exc:
                errors = errors + [dict(collector='mission', error=type(exc).__name__)]
        if use_cache and isinstance(cached.get('crons'), list):
            crons = cached['crons']
        else:
            crons = (mission.get('crons') or {}).get('rows', []) if mission else []
        events_for_age = self.events or (cached.get('events', []) if use_cache else [])
        touches = dict(valid_file_touches(cached.get('file_touches')))
        touches.update(self.file_touches)
        for event in events_for_age:
            path, stamp = event.get('path'), event.get('t')
            if event.get('op') in ('read', 'write') and isinstance(path, str) and type(stamp) in (int,float) and math.isfinite(stamp):
                touches[path] = max(touches.get(path, 0), stamp)
        # Pins may contain paths in either their structured fields or detail text.
        pin_text = json.dumps(list(self.pins.values()) + (mission.get('needs', []) if mission else []) + (cached.get('needs_you', []) if use_cache else []))
        cluster_ids = {c['id'] for c in self.graph['clusters']}
        candidates = [n for n in self.graph['nodes'] if n['cluster'] in cluster_ids and
                      (n['id'] in touches and now - touches[n['id']] < FILE_DECAY_SECONDS or n['id'] in pin_text)]
        candidates.sort(key=lambda n: (n['id'] in pin_text, touches.get(n['id'], 0)), reverse=True)
        counts = Counter()
        nodes = []
        for n in candidates:
            pinned = n['id'] in pin_text
            if not pinned and counts[n['cluster']] >= FILES_PER_CLUSTER:
                continue
            counts[n['cluster']] += 1
            nodes.append(dict(n, last_touch=touches.get(n['id'], 0), pinned=pinned))
        node_ids = {n['id'] for n in nodes}
        graph = dict(self.graph, nodes=nodes, links=[l for l in self.graph['links']
                                                   if l['s'] in node_ids and l['t'] in node_ids])
        agents = [dict(a, stale=True) for a in cached.get('agents', []) if isinstance(a, dict)] if use_cache else visible_agents(self.agents.values(), now)
        events = self.events or (cached.get('events', []) if use_cache else [])
        built = [{k: v for k, v in b.items() if not k.startswith('_')} for b in self.built.values()] if self.built else (cached.get('built', []) if use_cache else [])
        relationships = list(self.relationships.values()) if self.relationships else (cached.get('relationships', []) if use_cache else [])
        receipts = list(self.receipts.values())[-RECEIPTS_KEPT:] if self.receipts else (cached.get('receipts', [])[-RECEIPTS_KEPT:] if use_cache else [])
        needs_you = mission.get('needs', []) if mission else sorted(self.pins.values(), key=lambda p: p['t'] or 0)
        if use_cache and not self.pins and not (mission and mission.get('needs')):
            needs_you = cached.get('needs_you', [])
        return dict(ts=now, unreal_test_running=paused, stale=bool(use_cache), usage=usage, mission=mission, crons=crons, **graph,
                    agents=agents, events=events, built=built, relationships=relationships,
                    receipts=receipts, needs_you=needs_you, errors=errors)

    def eligible(self, path):
        """A real file, outside state/excluded directories (cluster matching is by path components)."""
        if not isinstance(path, str) or graphdata.is_state_path(path):
            return False
        if any(part in graphdata.EXCLUDED for part in Path(path).parts):
            return False
        return self.watch.exists(path) and self.isfile(path)

    def add_node(self, path):
        if path in self.nodes or not self.eligible(path):
            return
        cluster = graphdata.cluster_for_path(path, self.graph['clusters'])
        if cluster:
            # Watcher bursts (such as a checkout) must not grow the map without bound.
            if path not in self.dynamic_paths:
                if self.dynamic_counts[cluster] >= graphdata.NODE_LIMIT:
                    return
                self.dynamic_paths[path] = cluster
                self.dynamic_counts[cluster] += 1
            self.watch.add_roots([str(Path(path).parent)])
            self.nodes[path] = dict(id=path, cluster=cluster, label=Path(path).name, deg=0)

    def add_receipt(self, receipt):
        """Collectors emit a receipt once; keep it, and pin unresolved failures."""
        rid = receipt.get('id')
        if not rid:
            return False
        if receipt.get('lane_id') is None and receipt.get('cwd'):
            receipt['lane'], receipt['lane_id'] = resolve_lane(
                receipt['cwd'], [str(r) for r in graphdata.discover_checkouts_cached()])
        old = self.receipts.pop(rid, None)
        fresh = old is None or old.get('text') != receipt.get('text')
        self.receipts[rid] = receipt
        while len(self.receipts) > RECEIPTS_KEPT:
            self.receipts.pop(next(iter(self.receipts)))
        if receipt.get('level') == 'fail' or receipt.get('needs_you'):
            self.pins[rid] = dict(id=rid, t=receipt.get('t'), kind=receipt.get('kind'), text=receipt.get('text'),
                                  agent_id=receipt.get('agent_id'), lane_id=receipt.get('lane_id'),
                                  path=receipt.get('path'), paths=receipt.get('paths'))
        else:
            self.pins.pop(rid, None)   # only the same job's later verdict resolves its pin
        if fresh and receipt.get('kind') == 'job':
            for path in receipt.get('files') or []:
                self.admit(path, receipt.get('agent_id'), receipt.get('t') or 0, 'changed', 'job-reported')
        return fresh

    def admit(self, path, aid, t, change, evidence, from_path=None):
        """Changed files: confirmed results, completed FileChanges and job verdicts only."""
        if not isinstance(path, str) or graphdata.is_state_path(path):
            return
        item = self.built.get(path)
        if item is None:
            item = self.built[path] = dict(path=path, agent_id=aid, first_t=t, last_t=t, exists=True,
                                           change=change or 'changed', evidence=evidence, from_path=from_path)
        else:
            item['first_t'] = min(item['first_t'], t)
            if t >= item['last_t']:
                item.update(last_t=t, agent_id=aid, change=change or item.get('change') or 'changed',
                            evidence=evidence, from_path=from_path or item.get('from_path'))
        if from_path:
            self.built.pop(from_path, None)

    def apply_aliases(self, aliases):
        """A worker identified late (e.g. a rollout matched to its coder job): rename, never replay."""
        if not aliases:
            return
        for event in self.events:
            event['agent_id'] = aliases.get(event['agent_id'], event['agent_id'])
        for item in self.built.values():
            item['agent_id'] = aliases.get(item['agent_id'], item['agent_id'])
        for table in (self.attempts, self.early, self.results_seen):
            for key in [k for k in table if k[0] in aliases]:
                table[(aliases[key[0]], key[1])] = table.pop(key)
        for rel in self.relationships.values():
            rel['source'] = aliases.get(rel['source'], rel['source'])
            rel['target'] = aliases.get(rel['target'], rel['target'])

    def ingest(self, now, incoming, results):
        """Dedupe events by id, pair write attempts with results, admit confirmed changes."""
        fresh = []
        for event in incoming:
            eid = event['id'] = event_id(event)
            if eid in self.event_ids:
                continue
            self.event_ids[eid] = now
            fresh.append(event)
        for event in fresh:
            if event['op'] != 'write':
                continue
            evidence, ok = event.get('evidence'), event.get('ok')
            if evidence == 'confirmed' and ok is not False:
                self.admit(event['path'], event['agent_id'], event['t'], event.get('change'), 'confirmed',
                           event.get('from_path'))
            elif evidence == 'attempt' and event.get('call'):
                key = (event['agent_id'], event['call'])
                if key in self.early:
                    self.settle(event, self.early[key][0])
                else:
                    self.attempts.setdefault(key, []).append(event)
        for result in results:
            key = (result.get('agent_id'), result.get('call'))
            if key[1] is None or key in self.results_seen:
                continue
            self.results_seen[key] = now
            waiting = self.attempts.pop(key, None)
            if waiting is None:
                self.early[key] = (result.get('ok'), now)
                continue
            for event in waiting:
                self.settle(event, result.get('ok'))
        for table in (self.event_ids, self.results_seen):
            if len(table) > 20000:
                for key in [k for k, t in table.items() if now - t > 10800]:
                    del table[key]
        for key in [k for k, v in self.early.items() if now - v[1] > 3600]:
            del self.early[key]
        for key in [k for k, v in self.attempts.items() if now - v[-1]['t'] > 3600]:
            del self.attempts[key]
        return fresh

    def settle(self, event, ok):
        event['ok'] = ok   # the same dict as in self.events: the outcome updates in place
        if ok is True:
            event['evidence'] = 'confirmed'
            self.admit(event['path'], event['agent_id'], event['t'], event.get('change'), 'confirmed',
                       event.get('from_path'))

    def merge_agents(self, now, reports):
        """reports: name -> result or None. A failed collector's rows stay, marked stale."""
        roots = [str(r) for r in graphdata.discover_checkouts_cached()]
        for name, result in reports.items():
            if result is None:
                for entry in self.rows.values():
                    if entry[1] == name:
                        entry[0]['stale'] = True
                continue
            reported = set()
            for row in result.get('agents', []):
                row = normalize_agent(dict(row))
                if row.get('alive') and row['state'] == 'working' and now - (row.get('transcript_mtime') or row.get('last_evidence') or now) > 90:
                    row.update(state='waiting', status='idle', state_reason='no recent transcript activity')
                previous = self.rows.get(row['id'])
                if row['state'] in ('dead', 'done') and not row.get('ended_at'):
                    row['ended_at'] = (previous[0].get('ended_at') if previous else None) or (now if previous and previous[0].get('alive') else row.get('last_evidence'))
                reported.add(row['id'])
                self.rows[row['id']] = [row, name, now]
            partial = bool(result.get('errors'))
            for aid, entry in list(self.rows.items()):
                if entry[1] != name or aid in reported:
                    continue
                if partial and now - entry[2] < STALE_GRACE:
                    entry[0]['stale'] = True
                elif 'alive' in entry[0] and not any(r.get('pid') and r.get('pid') == entry[0].get('pid') for r in result.get('agents', [])):
                    row = entry[0]
                    if row.get('alive'):
                        row.update(alive=False, state='done' if row['state'] == 'waiting' else 'dead',
                                   status='idle', ended_at=now)
                    if now - (row.get('ended_at') or row.get('last_evidence') or entry[2]) >= 1800:
                        del self.rows[aid]
                else:
                    del self.rows[aid]
        for aid, entry in list(self.rows.items()):
            if entry[0]['stale'] and now - entry[2] >= STALE_GRACE:
                del self.rows[aid]
        agents = {}
        for aid, (row, _name, _t) in self.rows.items():
            evidence = row.get('last_evidence') or row.get('started') or now
            if 'alive' not in row and row['state'] in QUIET_STATES and not row['needs_you'] and now - evidence >= AGENT_DECAY_SECONDS:
                continue
            if row.get('lane_id') is None:
                row['lane'], row['lane_id'] = resolve_lane(row.get('cwd'), roots)
            agents[aid] = row
        # A directory is a lane, not a session identity. Concurrent agents stay.
        for aid, row in list(agents.items()):
            terminal = row['state'] in ('done', 'dead', 'lost', 'failed', 'cancelled', 'finished')
            if terminal and now - (row.get('ended_at') or row.get('last_evidence') or now) >= 1800:
                del agents[aid]
        # Include external working directories even when the source graph has no files there.
        self.graph['clusters'] = [c for c in self.graph['clusters'] if not c.get('agent_lane')]
        for row in agents.values():
            cwd = row.get('cwd')
            if cwd and (row.get('lane_id') not in roots or not graphdata.cluster_for_path(cwd, self.graph['clusters'])):
                lane = row.get('lane_id') or cwd
                if not any(c['id'] == lane for c in self.graph['clusters']):
                    self.graph['clusters'].append(dict(id=lane, label=row['lane'], kind='project',
                                                       anchor=[4 + len(self.graph['clusters']) * 1.5, 0, 3], root=lane, agent_lane=True))
        explicit = ('listen:', 'cli:')
        tracked = {(a.get('family'), a['pid']): a for a in agents.values()
                   if a['id'].startswith(explicit) and a.get('pid')}
        # The exact spawned PID owns a CLI request until a real *visible*
        # provider session has contemporaneous transcript evidence. A stale
        # same-directory transcript or terminal child cannot erase an active
        # request. Retain legitimate transcript identity/activity when it exists.
        real = set()
        visible_ids = {a['id'] for a in visible_agents(agents.values(), now)}
        for a in agents.values():
            key = (a.get('family'), a.get('pid'))
            request = tracked.get(key)
            if not request or a['id'].startswith(explicit) or ':pid:' in a['id']:
                continue
            if (a['id'] in visible_ids and a.get('alive') is True and
                    (a.get('last_evidence') or 0) >= (request.get('started') or now) - 2):
                real.add(key)
        placeholders_by_pid = {(a.get('family'), a.get('pid')): a for a in agents.values()
                               if ':pid:' in a['id']}
        for aid, row in list(agents.items()):
            key = (row.get('family'), row.get('pid'))
            if aid.startswith(explicit):
                if key in real:
                    del agents[aid]
                else:
                    # A process placeholder provides its actual working
                    # directory and ancestry, not transcript/file activity.
                    proc = placeholders_by_pid.get(key)
                    if proc:
                        row['cwd'] = row.get('cwd') or proc.get('cwd')
                        row['lane'], row['lane_id'] = resolve_lane(row.get('cwd'), roots)
                        row['ancestors'] = proc.get('ancestors', [])
            elif key in tracked and (':pid:' in aid or key not in real):
                del agents[aid]
        by_pid = {a.get('pid'): a['id'] for a in agents.values() if a.get('pid') and a.get('alive')}
        for agent in agents.values():
            if not agent.get('parent'):
                agent['parent'] = next((by_pid[pid] for pid in agent.get('ancestors', []) if pid in by_pid and by_pid[pid] != agent['id']), None)
        receipted = {p['agent_id'] for p in self.pins.values() if p['kind'] != 'ask'}
        for agent in agents.values():
            if agent['parent'] is not None and agent['parent'] not in agents:
                agent['parent'] = None
            if agent['needs_you'] and agent['id'] not in receipted:
                pid = 'ask:' + agent['id']
                self.pins[pid] = dict(id=pid, t=agent.get('last_evidence') or now, kind='ask',
                                      text=agent.get('state_reason') or 'needs you', agent_id=agent['id'],
                                      lane_id=agent.get('lane_id'))
        for pid in [p for p in self.pins if p.startswith('ask:')]:
            agent = agents.get(pid[4:])
            if agent is None or not agent['needs_you']:
                del self.pins[pid]
        # A confirmed finish the merger watched happen gets a stable transition
        # receipt, so a viewer that skips the last live snapshot still sees it.
        observed = self.__dict__.setdefault('observed', {})
        for aid, agent in agents.items():
            before = observed.get(aid)
            if agent['state'] in ('finished', 'done') and before not in (None, 'finished', 'done', 'failed', 'cancelled'):
                t = agent.get('ended_at') or agent.get('last_evidence') or now
                self.add_receipt(dict(id=f'finish:{aid}', t=t, kind='finish', level='ok', outcome='Finished',
                                      text=f"{agent.get('task') or agent.get('label') or aid} · Finished",
                                      agent_id=aid, lane=agent.get('lane'), lane_id=agent.get('lane_id'),
                                      job=agent.get('job')))
            observed[aid] = agent['state']
        for aid in [a for a in observed if a not in self.rows]:
            del observed[aid]
        self.agents = agents

    def merge_relationships(self, now, incoming):
        for rel in incoming:
            if rel.get('id') and rel.get('source') and rel.get('target'):
                self.relationships[rel['id']] = dict(rel)
        for rid, rel in list(self.relationships.items()):
            if now - (rel.get('t') or now) > 21600:
                del self.relationships[rid]

    def collect(self, now, errors, live_clock=False):
        reports, incoming, results, rels = {}, [], [], []
        for name, collector in self.collectors.items():
            try:
                started = time.monotonic()
                with stage('collector_' + name):
                    # A heavy preceding collector may take >30s under a native build.
                    # Each live read gets its actual time, while tests retain injected clocks.
                    result = collector.poll(time.time() if live_clock else now)
                self.collector_seconds[name] = time.monotonic() - started
                live = getattr(collector, '_live', getattr(collector, '_live_processes', []))
                by_pid = {p['pid']: p for p in live} if isinstance(live, list) else {}
                for row in result.get('agents', []):
                    process = by_pid.get(row.get('pid'), {})
                    row.setdefault('ancestors', process.get('ancestors', []))
                    row['model'] = process.get('model') or row.get('model')
                reports[name] = result
                self.apply_aliases(result.get('aliases'))
                incoming.extend(result['events'])
                results.extend(result.get('results', []))
                rels.extend(result.get('relationships', []))
                for receipt in result.get('receipts', []):
                    self.add_receipt(dict(receipt))
                for rid in result.get('resolved', []):
                    self.pins.pop(rid, None)
                errors.extend(result['errors'])
            except Exception as exc:
                reports[name] = None
                errors.append(dict(collector=name, error=type(exc).__name__))
        if self.heads is not None:
            try:
                for receipt in self.heads.poll(now):
                    self.add_receipt(receipt)
            except Exception as exc:
                errors.append(dict(collector='git', error=type(exc).__name__))
        return reports, incoming, results, rels

    def update_activity(self, now, events, results):
        """Thirty 4-second bins: distinct calls, replies and observed output updates.

        No invented busy waveform. Event time preserves gaps in batched transcripts.
        Output evidence is counted once per newer timestamp (never per UI refresh).
        """
        end = int(now // 4)
        def add(aid, t, key):
            if key in self.activity_seen or not isinstance(t, (int, float)):
                return
            self.activity_seen[key] = now
            bucket = int(t // 4)
            if end - 29 <= bucket <= end:
                bins = self.activity.setdefault(aid, {})
                bins[bucket] = bins.get(bucket, 0) + 1
        for event in events:
            aid = event['agent_id']
            add(aid, event['t'], ('call', aid, event.get('call') or event_id(event)))
        for result in results:
            add(result.get('agent_id'), result.get('t', now),
                ('reply', result.get('agent_id'), result.get('call')))
        for aid, agent in self.agents.items():
            evidence = agent.get('last_evidence')
            previous = self.output_seen.get(aid)
            if evidence and previous is not None and evidence > previous:
                add(aid, evidence, ('output', aid, evidence))
            self.output_seen[aid] = evidence
            bins = self.activity.setdefault(aid, {})
            self.activity[aid] = {b: v for b, v in bins.items() if b >= end - 29}
            agent['activity'] = dict(start=(end - 29) * 4, step=4,
                values=[self.activity[aid].get(b, 0) / 4 for b in range(end - 29, end + 1)])
        self.activity = {a: b for a, b in self.activity.items() if a in self.agents}
        self.output_seen = {a: t for a, t in self.output_seen.items() if a in self.agents}
        self.activity_seen = {k: t for k, t in self.activity_seen.items() if now - t < 120}

    def poll(self, now=None):
        live_clock = now is None
        now = time.time() if live_clock else now
        errors = []
        due = self.map_at is None or now - self.map_at >= 600
        if self.build is isolated_graph:
            if due and self.graph_worker is None:
                def build_background():
                    try:
                        self.graph_ready = self.build()
                    except Exception as exc:
                        self.graph_failure = type(exc).__name__
                self.graph_worker = threading.Thread(target=build_background, daemon=True)
                self.graph_worker.start()
            due = self.graph_worker is not None and not self.graph_worker.is_alive()
        if due:
            try:
                with stage('build_graph_subprocess'):
                    if self.build is isolated_graph:
                        self.graph_worker = None
                        if self.graph_failure:
                            self.graph_failure = None
                            raise RuntimeError('graph build failed')
                        self.graph, self.graph_ready = self.graph_ready, None
                    else:
                        self.graph = self.build()
                    try:
                        if self.graph_cache is None or not (self.graph or {}).get('nodes'):
                            raise OSError('no cacheable graph')
                        self.graph_cache.parent.mkdir(parents=True, exist_ok=True)
                        temporary = self.graph_cache.with_suffix(f'.{os.getpid()}.tmp')
                        temporary.write_text(json.dumps(self.graph, separators=(',', ':')))
                        temporary.replace(self.graph_cache)
                    except OSError:
                        pass
                self.nodes = {n['id']: n for n in self.graph['nodes'] if not graphdata.is_state_path(n['id'])}
                # Only bootstrap needs this early payload. Later rebuilds retain the
                # last complete telemetry snapshot until reconciliation finishes.
                if self.map_at is None:
                    self.snapshot = json.dumps(self.payload(now, False, self.usage_data, []),
                                               separators=(',', ':')).encode()
                self.watch.add_roots({str(Path(n['id']).parent) for n in self.nodes.values()})
                self.graph_errors = []
            except Exception as exc:
                self.graph_errors = [dict(collector='graphdata', error=type(exc).__name__)]
            self.map_at = now
        errors.extend(self.graph_errors)
        for path in list(self.dynamic_paths):
            if path not in self.nodes and self.watch.exists(path):
                self.add_node(path)
        reports, incoming, results, rels = self.collect(now, errors, live_clock=True) if live_clock else self.collect(now, errors)
        if live_clock:
            now = time.time()
        self.merge_agents(now, reports)
        if not reports or any(result is not None for result in reports.values()):
            self._collected_once = True
            self._cached_state = None
        self.merge_relationships(now, rels)
        self.update_activity(now, incoming, results)
        incoming = self.ingest(now, incoming, results)
        self.events = sorted(self.events + incoming, key=lambda e: e['t'])[-300:]
        self.file_touches = {p: t for p, t in self.file_touches.items() if now - t < FILE_DECAY_SECONDS}
        for event in incoming:
            if event['op'] in ('read', 'write') and isinstance(event.get('path'), str):
                self.file_touches[event['path']] = max(self.file_touches.get(event['path'], 0), event['t'])
                self.add_node(event['path'])
        try:
            changes = self.watch.changes()
            for path in changes['added']:
                self.add_node(path)
            for path in changes['removed']:
                for child in list(self.nodes):
                    if child == path or child.startswith(path + os.sep):
                        self.nodes.pop(child, None)
                        cluster = self.dynamic_paths.pop(child, None)
                        if cluster is not None:
                            self.dynamic_counts[cluster] -= 1
                for child, item in self.built.items():
                    if child == path or child.startswith(path + os.sep):
                        item.update(exists=False)
                        item.setdefault('_gone', now)
            expire_built(self.built, now, self.watch.exists)
        except Exception as exc:
            errors.append(dict(collector='graphwatch', error=type(exc).__name__))
        self.graph['nodes'] = list(self.nodes.values())
        self.graph['links'] = [l for l in self.graph['links'] if l['s'] in self.nodes and l['t'] in self.nodes]
        degrees = Counter(p for l in self.graph['links'] for p in (l['s'], l['t']))
        for node in self.graph['nodes']:
            node['deg'] = degrees[node['id']]
        try:
            paused = unreal_test_running()
        except Exception as exc:
            paused = False
            errors.append(dict(collector='unreal', error=type(exc).__name__))
        with stage('usage'):
            self.usage_data = self.usage.poll(now)
        if live_clock:
            now = time.time()
        data = self.payload(now, paused, self.usage_data, errors)
        raw = json.dumps(data, separators=(',', ':')).encode()
        self.snapshot = raw
        if self._collected_once and not data.get('stale'):
            self._save_snapshot_cache(raw)
            self._save_state_cache(now, data)

    def poll_safely(self, now=None):
        """poll() that never raises: a failure is reported, never hidden.

        An unguarded exception used to end the polling thread silently, freezing
        /api/brain (age grows, stale false, errors empty) while the server stayed up.
        On failure the last successful ts is kept and the snapshot is marked stale.
        """
        # Preserve None for the live-clock path; deterministic callers pass a timestamp.
        try:
            self.poll(now)
            return True
        except Exception as exc:
            error = dict(collector='brain', error=type(exc).__name__)
        try:
            data = json.loads(self.snapshot)
            data.update(stale=True, errors=[e for e in data.get('errors', []) if e.get('collector') != 'brain'
                                        and e.get('error') != 'initializing'] + [error])
            self.snapshot = json.dumps(data, separators=(',', ':')).encode()
        except (ValueError, TypeError, AttributeError):
            pass
        return False

    def _save_snapshot_cache(self, raw):
        if self.snapshot_cache is None:
            return
        temporary = self.snapshot_cache.with_name(f'{self.snapshot_cache.name}.{os.getpid()}.{threading.get_ident()}.tmp')
        try:
            self.snapshot_cache.parent.mkdir(parents=True, exist_ok=True)
            payload = gzip.compress(raw, compresslevel=1, mtime=0) if self.snapshot_cache.suffix == '.gz' else raw
            temporary.write_bytes(payload)
            temporary.replace(self.snapshot_cache)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _save_state_cache(self, now, data):
        if self.state_cache is None:
            return
        key = tuple((a['id'], a.get('state')) for a in data['agents'])
        if key == self._state_saved_key and now - self._state_saved_at < 5:
            return
        state = {
            'ts': data['ts'],
            'file_touches': self.file_touches,
            'agents': data['agents'],
            'events': data['events'],
            'built': data['built'],
            'relationships': data['relationships'],
            'receipts': data['receipts'],
            'needs_you': data['needs_you'],
            'usage': data['usage'],
        }
        try:
            self.state_cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_cache.with_suffix(f'.{os.getpid()}.tmp')
            temporary.write_text(json.dumps(state, separators=(',', ':')))
            temporary.replace(self.state_cache)
            self._state_saved_at = now
            self._state_saved_key = key
        except OSError:
            pass


def make_handler(brain, static):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            prefix = '/api/open-agent/'
            if not self.path.startswith(prefix):
                self.send_error(404)
                return
            # This is a local desktop action; reject cross-origin browser requests.
            origin = self.headers.get('Origin')
            if origin and origin != 'http://' + self.headers.get('Host', ''):
                self.send_error(403)
                return
            aid = unquote(self.path[len(prefix):].split('?', 1)[0])
            agent = next((a for a in json.loads(brain.snapshot).get('agents', []) if a['id'] == aid), None)
            if agent is None:
                self.send_error(404, 'Unknown agent')
                return
            try:
                resolve_directory(agent)
            except ValueError as exc:
                self.send_error(409, str(exc))
                return
            open_agent_async(agent)
            self.send_response(202)
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == '/api/brain':
                body, mime = brain.snapshot, 'application/json'
                # Opt-in compact polling leaves the frozen full-snapshot contract
                # intact for existing web and third-party clients.
                query = parse_qs(parsed.query, keep_blank_values=True)
                if 'topology' in query:
                    data = json.loads(body)
                    topology = {k: data[k] for k in ('clusters', 'nodes', 'links')}
                    version = hashlib.sha256(json.dumps(topology, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                    data['topology_version'] = version
                    if query['topology'][0] == version:
                        for key in topology:
                            del data[key]
                    body = json.dumps(data, separators=(',', ':')).encode()
            elif path in ('/', '/2d', '/brain.js', '/static/brain3d.js'):
                name = {'/': 'brain3d.html', '/2d': 'brain.html', '/brain.js': 'brain.js', '/static/brain3d.js': 'brain3d.js'}[path]
                body = (static/name).read_bytes()
                mime = 'text/html; charset=utf-8' if name.endswith('.html') else 'text/javascript; charset=utf-8'
            else:
                self.send_error(404)
                return
            compressed = False
            if path == '/api/brain':
                for coding in self.headers.get('Accept-Encoding', '').split(','):
                    parts = [part.strip() for part in coding.split(';')]
                    if parts[0].lower() == 'gzip':
                        try:
                            quality = next((float(p[2:]) for p in parts[1:] if p.lower().startswith('q=')), 1.0)
                        except ValueError:
                            quality = 0
                        if quality > 0:
                            body = gzip.compress(body, mtime=0)
                            compressed = True
                        break
            self.send_response(200)
            self.send_header('Content-Type', mime)
            if path == '/api/brain':
                self.send_header('Vary', 'Accept-Encoding')
            if compressed:
                self.send_header('Content-Encoding', 'gzip')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Security-Policy', "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8791)
    args = parser.parse_args()
    heads = GitHeads() if enabled('git') else None
    mission = Mission() if enabled('mission') else None
    brain = Brain(heads=heads, mission=mission)
    stop = threading.Event()
    def polling():
        brain.poll_safely()
        if mission:
            mission.start()
        # Watch source-bearing directories after the initial map is ready.
        roots = {str(Path(n['id']).parent) for n in brain.graph['nodes']}
        roots.update(map(str, graphdata.discover_checkouts_cached()))
        roots.add(str(graphdata.VAULT))
        if stop.is_set():
            return
        brain.watch = GraphWatch(roots, recursive=False)
        def start_watch():
            if stop.is_set():
                return
            with stage('graphwatch_start'):
                brain.watch.start()
        threading.Thread(target=start_watch, daemon=True).start()
        if stop.wait(2):
            return
        while not stop.is_set():
            started = time.monotonic()
            brain.poll_safely()
            # Poll at most every two seconds, including time spent collecting.
            if stop.wait(max(0, 2 - (time.monotonic() - started))):
                return
    static = Path(__file__).parent/'static'
    Handler = make_handler(brain, static)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    threading.Thread(target=polling, daemon=True).start()
    print(f'Brain: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        if mission:
            mission.stop.set()
        brain.watch.stop()
        server.server_close()


if __name__ == '__main__':
    main()
