import json
import math
from pathlib import Path
import subprocess
from collections import Counter

import graphdata as g


def write(root, name, text=''):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return str(path)


def repo(root):
    root.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    return root


def track(root):
    subprocess.run(['git', '-C', str(root), 'add', '.'], check=True)


def test_wikilinks(tmp_path):
    vault = tmp_path / 'vault'
    a = write(vault, 'a.md', '[[folder/b.md|alias]] [[folder/b#heading]] [[B]] [[duplicate]] [[missing]]')
    b = write(vault, 'folder/b.md', '[[a]]')
    write(vault, 'one/duplicate.md')
    write(vault, 'two/duplicate.md')
    for folder in ('.notes-meta', '.git', '.trash'):
        write(vault, folder + '/ignored.md')
    assert g.parse_wikilinks('[[foo]] [[bar|alias]] [[baz#heading|name]] [[#local]]') == ['foo', 'bar', 'baz']
    graph = g.build_graph(vault=vault, projects=[])
    assert len(graph['nodes']) == 4
    assert graph['links'] == [{'s': a, 't': b, 'kind': 'wikilink'}]
    exact, names = g._note_index([Path(n['id']) for n in graph['nodes']], vault)
    assert g.resolve_wikilink('one/duplicate.md', exact, names) == str(vault / 'one/duplicate.md')
    assert g.resolve_wikilink('b.MD', exact, names) == b
    assert g.resolve_wikilink('duplicate', exact, names) is None


def test_extraction_and_project_links(tmp_path):
    assert g.extract_includes('#include "Thing.h"\n # include "dir/Other.hpp"\n#include <vector>') == ['Thing.h', 'dir/Other.hpp']
    assert set(g.extract_imports('import sibling as s, other\nfrom . import local\nfrom sibling import x\nfrom ..up import y')) == {'sibling', 'other', '.local', '..up'}
    root = repo(tmp_path / 'project')
    cpp = write(root, 'Source/main.cpp', '#include "Thing.h"\n#include "duplicate.h"')
    header = write(root, 'Source/Thing.h')
    write(root, 'Source/a/duplicate.h')
    write(root, 'Source/b/duplicate.h')
    py = write(root, 'tools/main.py', 'import helper\nfrom . import helper\nimport missing')
    helper = write(root, 'tools/helper.py')
    doc = write(root, 'docs/start.md', '[Next](../docs/end.md#heading) [web](https://example.com/end.md)')
    end = write(root, 'docs/end.md')
    track(root)
    write(root, 'untracked.py')
    graph = g.build_graph(vault=tmp_path / 'absent', projects=[root])
    assert {(l['s'], l['t'], l['kind']) for l in graph['links']} == {(cpp, header, 'include'), (py, helper, 'import'), (doc, end, 'mdlink')}
    assert len(graph['nodes']) == 8


def test_cross_links_and_degrees(tmp_path):
    roots = []
    for name in ['delta', 'alpha', 'gamma', 'beta']:
        root = repo(tmp_path / name)
        write(root, 'a.py', 'import hub')
        write(root, 'b.py', 'import hub')
        write(root, 'hub.py')
        track(root)
        roots.append(root)
    vault = tmp_path / 'vault'
    note = write(vault, 'note.md', 'alpha beta gamma delta')
    graph = g.build_graph(vault=vault, projects=roots)
    cross = [l for l in graph['links'] if l['kind'] == 'cross']
    assert len(cross) == 3
    assert all(l['s'] == note and l['t'].endswith('/hub.py') for l in cross)
    deg = Counter(p for l in graph['links'] for p in (l['s'], l['t']))
    assert all(n['deg'] == deg[n['id']] for n in graph['nodes'])
    assert g.mentions_project('see /checkout/hidden/Source/a.cpp', 'different', Path('/checkout/hidden'))
    assert not g.mentions_project('see /checkout/hidden-other/a.cpp and alpha-old', 'alpha', Path('/checkout/hidden'))


def test_anchors():
    a = g.project_anchors(['z', 'b', 'a'])
    assert a == g.project_anchors(['a', 'z', 'b'])
    assert g.project_anchors([]) == {}
    assert all(abs(anchor[1]) < .1 for anchor in a.values())
    assert len({round(math.hypot(v[0], v[2]), 3) for v in a.values()}) > 1
    weighted = g.project_anchors(['proj-main', 'proj-review'], {'proj-review': 100}, worktrees={'proj-main', 'proj-review'})
    assert math.hypot(*weighted['proj-review'][::2]) < math.hypot(*weighted['proj-main'][::2])


def test_recent_cap_and_read_limit(tmp_path):
    root = repo(tmp_path / 'large')
    for i in range(405):
        write(root, f'Source/{i:03}.py')
    write(root, 'ignored.py')
    track(root)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'initial'], check=True)
    write(root, 'Source/404.py', 'recent = True')
    track(root)
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-qm', 'recent'], check=True)
    graph = g.build_graph(vault=tmp_path / 'missing', projects=[root])
    assert len(graph['nodes']) == 400
    assert any(n['label'] == '404.py' for n in graph['nodes'])
    assert all(n['label'] != 'ignored.py' for n in graph['nodes'])
    big = Path(write(tmp_path, 'big.md', 'x' * (g.READ_LIMIT + 10)))
    assert len(g.read_text(big)) == g.READ_LIMIT


def test_fixture():
    data = json.loads((Path(__file__).parent / 'fixtures/brain_v2_sample.json').read_text())
    assert set(data) == {'ts', 'unreal_test_running', 'clusters', 'nodes', 'links', 'agents', 'events', 'built', 'errors'}
    assert len(data['clusters']) == 4
    assert len(data['nodes']) == 150
    assert len(data['agents']) == 4
    assert len(data['events']) == 30
    assert len(data['built']) == 5
    ids = {n['id'] for n in data['nodes']}
    counts = Counter(p for link in data['links'] for p in (link['s'], link['t']))
    assert all(l['s'] in ids and l['t'] in ids for l in data['links'])
    assert all(n['deg'] == counts[n['id']] for n in data['nodes'])
    assert dict((a['family'], a['color']) for a in data['agents']) == dict(hermes='#FFD400', gpt='#FFFFFF', claude='#FF8A00', agy='#2F8BFF')


def test_named_clusters_and_state_exclusion(monkeypatch):
    import tempfile
    with tempfile.TemporaryDirectory(dir='/tmp') as directory:
        home = Path(directory)
        projects = home / 'Projects'
        projects.mkdir()
        monkeypatch.setattr(g, 'HOME', home)
        monkeypatch.setattr(g, 'PROJECTS', projects)
        monkeypatch.setattr(g, 'WORKTREES', projects / 'worktrees')
        monkeypatch.setattr(g, 'EXTRA_ROOTS', (projects / 'docs-hub', home / 'Tools'))
        monkeypatch.setattr(g, 'CHECKOUTS', ())
        app_files = []
        for name in ('app-a', 'app-b'):
            root = repo(projects / name)
            app_files.append(write(root, 'a.py'))
            track(root)
        doc_file = write(projects, 'docs-hub/task.md')
        tool_file = write(home, 'Tools/bin/tool.py')
        write(home, 'Tools/.codex/private.json')
        graph = g.build_graph(vault=home / 'vault')
        assert {c['id'] for c in graph['clusters']} == {'vault', 'app-a', 'app-b', 'docs-hub', 'Tools'}
        for path, cluster in [(doc_file, 'docs-hub'), (tool_file, 'Tools'), (app_files[0], 'app-a')]:
            assert g.cluster_for_path(path, graph['clusters']) == cluster
        assert not any(g.is_state_path(n['id']) for n in graph['nodes'])
        assert len([n for n in graph['nodes'] if n['cluster'] in ('app-a', 'app-b')]) == 2


def test_lane_arm():
    anchors = g.project_anchors(['wt1', 'wt2', 'other'], worktrees={'wt1', 'wt2'})
    for name in ('wt1', 'wt2'):
        x, y, z = anchors[name]
        arm_angle = math.atan2(z, x) - 4.0 * math.log(math.hypot(x, z) / 1.15)
        assert abs(math.sin(arm_angle)) < 1e-10
        assert math.cos(arm_angle) > .99


def test_compact_arm_spacing():
    labels = [f'proj-{i:02}' for i in range(12)]
    anchors = g.project_anchors(labels, worktrees=set(labels))
    radii = [math.hypot(*anchors[name][::2]) for name in labels]
    assert radii[0] == 1.15
    assert max(radii) < 4.5
    for a, b in zip(labels, labels[1:]):
        assert math.dist(anchors[a], anchors[b]) < 1.2
    angles = [4 * math.log(r / 1.15) for r in radii]
    assert angles[-1] - angles[0] > math.pi * 1.5


def test_tracked_generated_trees_excluded_before_capture(tmp_path):
    root = repo(tmp_path / 'assets')
    write(root, 'Source/main.cpp', 'int main() {}')
    for directory in ('Content', 'Intermediate', 'Saved', 'DerivedDataCache', '.lane'):
        write(root, f'proj/{directory}/large.json', '{}')
    track(root)
    paths, _ = g._project(root)
    assert paths == [root / 'Source/main.cpp']


def test_configured_loose_project_is_discovered(monkeypatch):
    import tempfile
    with tempfile.TemporaryDirectory(dir='/tmp') as directory:
        home = Path(directory)
        root = home / 'Documents/reports/systems'
        root.mkdir(parents=True)
        (root / 'report.md').write_text('report')
        monkeypatch.setattr(g, 'HOME', home)
        monkeypatch.setattr(g, 'CHECKOUTS', ())
        monkeypatch.setattr(g, 'PROJECTS', home / 'Projects')
        monkeypatch.setattr(g, 'WORKTREES', home / 'worktrees')
        monkeypatch.setattr(g, 'EXTRA_ROOTS', (root,))
        graph = g.build_graph(vault=home / 'vault')
        assert root in g.discover_checkouts()
        assert any(c['id'] == 'systems' and len(c['anchor']) == 3 for c in graph['clusters'])
        assert any(n['cluster'] == 'systems' for n in graph['nodes'])
