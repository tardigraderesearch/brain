"""Read-only, standard-library graph collector for the Brain v2 contract."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import math
import time
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

from brain_config import HOME, PROJECTS, VAULT, WORKTREES, EXTRA_ROOTS
WORKTREES = WORKTREES or (PROJECTS / '.brain-worktrees')
CHECKOUTS = ()
READ_LIMIT = 256 * 1024
NODE_LIMIT = 400
SUFFIXES = {'.h', '.hpp', '.cpp', '.py', '.md', '.ini', '.json'}
SOURCE_DIRS = {'Source', 'tools', 'docs', 'Config'}


STATE_DIRS = {'.gemini', '.hermes', '.codex', '.claude'}
EXCLUDED = {'.git', 'Intermediate', 'Binaries', 'Saved', 'DerivedDataCache',
            '__pycache__', 'node_modules', '.venv', 'venv', '.lane', 'Content', 'Engine', '.obsidian', '.trash'} | STATE_DIRS


def is_state_path(path):
    return any(part in STATE_DIRS for part in str(path).split('/'))


def discover_checkouts():
    found = set()
    try:
        roots = list(PROJECTS.iterdir())
    except OSError:
        roots = []
    for p in roots:
        if p.is_dir() and not is_state_path(p) and (p / '.git').exists():
            found.add(p)
    if WORKTREES and WORKTREES.is_dir():
        try:
            for p in WORKTREES.iterdir():
                if p.is_dir() and not is_state_path(p) and (p / '.git').exists():
                    found.add(p)
        except OSError:
            pass
    for p in EXTRA_ROOTS:
        if p.is_dir() and not is_state_path(p):
            found.add(p)
    return sorted(found)


def cluster_label(root):
    return Path(root).name


def cluster_for_path(path, clusters):
    if is_state_path(path):
        return None
    path = Path(path)
    for c in sorted((c for c in clusters if c.get('agent_lane')), key=lambda c: len(c['root']), reverse=True):
        if path.is_relative_to(c['root']):
            return c['id']
    ids = {c['id'] for c in clusters}
    if path.is_relative_to(VAULT):
        return 'vault' if 'vault' in ids else None
    for root in sorted(discover_checkouts_cached(), key=lambda p: len(p.parts), reverse=True):
        label = cluster_label(root)
        if path.is_relative_to(root) and label in ids:
            return label
    return None


# Refresh this root index alongside the ten-minute graph build, not per event.
_roots = None
def discover_checkouts_cached():
    global _roots
    if _roots is None:
        _roots = discover_checkouts()
    return _roots


def _loose_project(root, roots):
    paths = []
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED
                         and Path(directory, d) not in roots
                         and not Path(directory, d).is_symlink())
        paths.extend(Path(directory, f) for f in sorted(files)
                     if Path(f).suffix.lower() in SUFFIXES)
        if len(paths) >= NODE_LIMIT:
            break
    paths = paths[:NODE_LIMIT]
    return paths, {str(p): read_text(p) for p in paths}


def read_text(path):
    """Bound IO, including for oversized or undecodable source files."""
    try:
        with Path(path).open('rb') as stream:
            return stream.read(READ_LIMIT).decode('utf-8', errors='ignore')
    except OSError:
        return ''


def parse_wikilinks(text):
    return [target for match in re.finditer(r'\[\[([^\[\]\n]+)\]\]', text)
            if (target := re.split(r'[|#]', match[1], maxsplit=1)[0].strip())]


def _note_index(paths, root):
    exact, basenames = {}, defaultdict(list)
    for path in paths:
        relative = path.relative_to(root).as_posix()
        exact[relative] = exact[relative[:-3]] = str(path)
        basenames[path.stem.casefold()].append(str(path))
    return exact, basenames


def resolve_wikilink(target, exact, basenames):
    """Prefer a case-sensitive vault-relative path, then an unambiguous stem."""
    target = target.strip()
    if target in exact:
        return exact[target]
    name = Path(target).name
    if name.lower().endswith('.md'):
        name = name[:-3]
    matches = basenames.get(name.casefold(), ())
    return matches[0] if len(matches) == 1 else None


def extract_includes(text):
    return re.findall(r'^\s*#\s*include\s*"([^"\n]+)"', text, re.MULTILINE)


def extract_imports(text):
    """Return module names, including relative imports and from . import x."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = '.' * node.level
            if node.module:
                modules.append(prefix + node.module)
            else:
                modules.extend(prefix + alias.name for alias in node.names)
    return modules


def project_anchors(labels, weights=None, worktrees=()):
    """Four logarithmic arms, with the busiest/largest clusters inward."""
    weights = weights or {}
    worktrees = set(worktrees or ())
    groups = [[], [], [], []]
    for label in sorted(labels):
        if worktrees:
            arm = 0 if label in worktrees else 1 + (sum(label.encode()) % 3)
        else:
            arm = sum(label.encode()) % 4
        groups[arm].append(label)
    anchors = {}
    for arm, names in enumerate(groups):
        names.sort(key=lambda name: (-weights.get(name, 0), name))
        for i, label in enumerate(names):
            radius = 1.15 + min(3.65, .28 * i + .08 * arm)
            angle = arm * math.pi / 2 + 4.0 * math.log(radius / 1.15)
            anchors[label] = [radius * math.cos(angle),
                              .08 * math.sin(i * 2.4 + arm), radius * math.sin(angle)]
    return anchors


def mentions_project(text, label, root):
    # Label boundaries avoid matching e.g. demo-old or my-app-copy.
    if label.casefold() not in text.casefold() and str(root).rstrip('/') + '/' not in text:
        return False
    return bool(re.search(r'(?<![\w-])' + re.escape(label) + r'(?![\w-])',
                          text, re.IGNORECASE)
                or re.search(r'(?<![\w/.-])' + re.escape(str(root).rstrip('/'))
                             + r'/', text))


def _git(root, *args):
    try:
        result = subprocess.run(['git', '-C', str(root), *args],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=10, check=True)
        return result.stdout.decode('utf-8', errors='ignore')
    except (OSError, subprocess.SubprocessError):
        return ''


def _project(root):
    # Filter in Git before capturing output: asset-heavy worktrees have millions of entries.
    specs = [f':(icase,glob)**/*{suffix}' for suffix in sorted(SUFFIXES)]
    specs += [f':(exclude,glob)**/{name}/**' for name in sorted(EXCLUDED)]
    tracked = _git(root, 'ls-files', '-z', '--', *specs).split('\0')
    eligible = sorted({name for name in tracked if name and
                       Path(name).suffix.lower() in SUFFIXES})
    # Small checkouts commonly keep their modules at the root.
    if len(eligible) > NODE_LIMIT:
        eligible = [name for name in eligible if Path(name).parts[0] in SOURCE_DIRS]
    if len(eligible) > NODE_LIMIT:
        recent = _git(root, 'log', '-n', '100', '--since=30.days', '--format=', '--name-only', '-z', '--', *specs)
        rank = {}
        for name in recent.split('\0'):
            name = name.lstrip('\n')
            if name:
                rank.setdefault(name, len(rank))
        eligible.sort(key=lambda name: (rank.get(name, len(rank)), name))
    paths = [root / name for name in eligible[:NODE_LIMIT]
             if (root / name).is_file() and not is_state_path(name)]
    return paths, {str(path): read_text(path) for path in paths}


def _project_links(paths, texts):
    by_name = defaultdict(list)
    ids = {str(path) for path in paths}
    for path in paths:
        by_name[path.name].append(str(path))
    for path in paths:
        source = str(path)
        text = texts[source]
        if path.suffix.lower() in {'.h', '.hpp', '.cpp'}:
            for include in extract_includes(text):
                matches = by_name.get(Path(include).name, ())
                if len(matches) == 1:
                    yield source, matches[0], 'include'
        elif path.suffix.lower() == '.py':
            for module in extract_imports(text):
                level = len(module) - len(module.lstrip('.'))
                base = path.parent
                for _ in range(max(0, level - 1)):
                    base = base.parent
                stem = base.joinpath(*module.lstrip('.').split('.'))
                for candidate in (stem.with_suffix('.py'), stem / '__init__.py'):
                    if str(candidate) in ids:
                        yield source, str(candidate), 'import'
                        break
        elif path.suffix.lower() == '.md':
            for match in re.finditer(r'(?<!!)\[[^\]\n]*\]\(\s*(<[^>]+>|[^\s)]+)(?:\s+[^)]*)?\)', text):
                try:
                    url = urlsplit(match[1].strip('<>'))
                except ValueError:
                    continue
                target = unquote(url.path)
                if url.scheme or url.netloc or not target.lower().endswith('.md') or target.startswith('/'):
                    continue
                candidate = os.path.abspath(path.parent / target)
                if candidate in ids:
                    yield source, candidate, 'mdlink'


def build_graph(*, vault=VAULT, projects=None):
    """Return exactly clusters/nodes/links; optional roots support isolated tests.

    Missing/unreadable checkouts are skipped. Each subprocess has a 10 s timeout;
    checkout bodies are released after each extraction. No filesystem writes are performed.
    """
    vault = Path(os.path.abspath(vault))
    global _roots
    defaults = projects is None
    projects = discover_checkouts() if defaults else projects
    roots = sorted({Path(os.path.abspath(p)) for p in projects
                    if Path(p).is_dir() and (not defaults or not is_state_path(p))
                    and (defaults or (Path(p) / '.git').exists())},
                   key=lambda p: (p.name, str(p)))
    _roots = roots
    labels = {root: cluster_label(root) for root in roots}
    anchors = project_anchors(set(labels.values()))
    clusters = [{'id': 'vault', 'label': 'vault', 'kind': 'vault', 'anchor': [0, 0, 0]}]
    nodes, links, seen = [], [], set()

    def add_link(s, t, kind):
        key = (min(s, t), max(s, t), kind)
        if key not in seen and s != t:
            seen.add(key)
            links.append({'s': s, 't': t, 'kind': kind})

    notes = []
    for directory, dirs, files in os.walk(vault):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED and not d.startswith('.'))
        notes.extend(Path(directory) / f for f in sorted(files) if f.endswith('.md'))
    exact, basenames = _note_index(notes, vault)
    note_texts = {str(path): read_text(path) for path in notes}
    for path in notes:
        nodes.append({'id': str(path), 'cluster': 'vault', 'label': path.name, 'deg': 0})
        for target in parse_wikilinks(note_texts[str(path)]):
            resolved = resolve_wikilink(target, exact, basenames)
            if resolved:
                add_link(str(path), resolved, 'wikilink')

    collected = []
    activity = Counter()
    recent_cutoff = time.time() - 86400
    for root in roots:
        paths, texts = _project(root) if (root / '.git').exists() else _loose_project(root, roots)
        collected.append((paths, None))
        for path in paths:
            try:
                activity[labels[root]] += 3 * (path.stat().st_mtime >= recent_cutoff)
            except OSError:
                pass
        if not any(c['id'] == labels[root] for c in clusters):
            clusters.append({'id': labels[root], 'label': labels[root], 'kind': 'project',
                             'anchor': anchors[labels[root]]})
        nodes.extend({'id': str(p), 'cluster': labels[root], 'label': p.name, 'deg': 0}
                     for p in paths)
        for link in _project_links(paths, texts):
            add_link(*link)
        texts.clear()  # File bodies are not part of the retained graph.
    degrees = Counter(endpoint for link in links for endpoint in (link['s'], link['t']))
    hubs = {}
    for root, (paths, _) in zip(roots, collected):
        if paths:
            hubs[root.name] = min(map(str, paths), key=lambda p: (-degrees[p], p))
    for note, text in note_texts.items():
        count = 0
        for root in roots:
            if root.name in hubs and mentions_project(text, root.name, root):
                add_link(note, hubs[root.name], 'cross')
                count += 1
                if count == 3:
                    break
    degrees = Counter(endpoint for link in links for endpoint in (link['s'], link['t']))
    for node in nodes:
        node['deg'] = degrees[node['id']]
    anchors = project_anchors(set(labels.values()), Counter(n['cluster'] for n in nodes) + activity,
                              {labels[root] for root in roots if WORKTREES and root.is_relative_to(WORKTREES)})
    for cluster in clusters:
        if cluster['kind'] != 'vault':
            cluster['anchor'] = anchors[cluster['id']]
    return {'clusters': clusters, 'nodes': nodes, 'links': links}
