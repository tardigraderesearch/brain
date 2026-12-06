import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import pytest
import agent_editor as editor


def test_directories(tmp_path):
    worktrees = tmp_path / 'Projects/worktrees'
    wt = worktrees / 'alpha'
    other = tmp_path / 'transcript-cwd'
    for path in (wt, other):
        path.mkdir(parents=True)
    for agent, expected in [
        ({'lane': 'alpha', 'cwd': str(other)}, wt),
        ({'lane_id': str(wt), 'cwd': str(other)}, wt),
        ({'cwd': str(other)}, other),
    ]:
        assert editor.resolve_directory(agent, tmp_path) == expected
    with pytest.raises(ValueError):
        editor.resolve_directory({}, tmp_path)
    with pytest.raises(ValueError):
        editor.resolve_directory({'cwd': '/does/not/exist'}, tmp_path)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / 'repo with spaces'
    repo.mkdir()
    def git(*args):
        return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
    git('init')
    git('config', 'user.email', 'test@example.com')
    git('config', 'user.name', 'Test')
    (repo / 'code.py').write_text('old\n')
    git('add', '.')
    git('commit', '-m', 'initial')
    return repo, git


def test_live_diff_and_detached_launch(repo, tmp_path):
    root, git = repo
    work = root / 'code.py'
    work.write_text('new\n')
    assets = root / 'Content'
    assets.mkdir()
    (assets / 'huge.uasset').write_text('ignored')
    commands = editor.build_commands(root, tmp_path / 'exports')
    settings = json.loads(Path(commands[0][-1]).read_text())
    assert settings['folders'] == [{'path': str(root)}]
    assert settings['settings']['git.autoRepositoryDetection'] is False
    assert settings['settings']['git.ignoredRepositories'] == []
    for kind in ('files.watcherExclude', 'search.exclude'):
        assert all(settings['settings'][kind][f'**/{name}/**'] for name in editor.ASSETS)
    assert commands[1][:3] == [editor.CODE, '--reuse-window', '--diff']
    assert commands[1][-1] == str(work)
    assert Path(commands[1][-2]).read_text() == 'old\n'
    work.write_text('saved again\n')
    assert Path(commands[1][-1]).read_text() == 'saved again\n'
    with patch.object(editor, 'resolve_directory', return_value=root), patch.object(
            editor, 'build_commands', return_value=commands), patch.object(editor.subprocess, 'Popen') as popen:
        editor.open_agent({'cwd': str(root)})
    assert [call.args[0] for call in popen.call_args_list] == commands
    assert all(call.kwargs['start_new_session'] for call in popen.call_args_list)


def test_latest_commit(repo, tmp_path):
    root, git = repo
    (root / 'code.py').write_text('committed\n')
    git('commit', '-am', 'edit')
    commands = editor.build_commands(root, tmp_path / 'exports')
    before, after = map(Path, commands[1][-2:])
    assert before.read_text() == 'old\n'
    assert after.read_text() == 'committed\n'
    assert after != root / 'code.py'


def test_initial_commit_and_untracked(repo, tmp_path):
    root, _ = repo
    commands = editor.build_commands(root, tmp_path / 'initial')
    assert Path(commands[1][-2]).read_bytes() == b''
    assert Path(commands[1][-1]).read_text() == 'old\n'
    new = root / 'new file.py'
    new.write_text('new file\n')
    commands = editor.build_commands(root, tmp_path / 'untracked')
    assert Path(commands[1][-2]).read_bytes() == b''
    assert commands[1][-1] == str(new)


def test_deleted_file(repo, tmp_path):
    root, _ = repo
    (root / 'code.py').unlink()
    commands = editor.build_commands(root, tmp_path / 'deleted')
    assert Path(commands[1][-2]).read_text() == 'old\n'
    assert Path(commands[1][-1]).read_bytes() == b''


def test_non_git_and_lane_fallback(tmp_path):
    commands = editor.build_commands(tmp_path, tmp_path / 'workspace')
    assert len(commands) == 1
    data = {'mission': {'worktrees': [{'id': 'alpha', 'path': str(tmp_path), 'agent': {'id': 'a'}}]},
            'agents': [{'id': 'a', 'cwd': str(tmp_path)}]}
    assert editor.lane_agent(data, 'alpha') == data['agents'][0]
    data['agents'] = []
    assert editor.lane_agent(data, 'alpha')['cwd'] == str(tmp_path)
    assert editor.lane_agent(data, 'missing') is None


def test_api_dispatch(tmp_path):
    import http.client
    from http.server import ThreadingHTTPServer
    from types import SimpleNamespace
    import threading
    from brain import make_handler
    snapshot = SimpleNamespace(snapshot=json.dumps({'agents': [{'id': 'a:1', 'cwd': str(tmp_path)}]}).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(snapshot, tmp_path))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with patch('brain.open_agent_async') as launch:
            client = http.client.HTTPConnection(*server.server_address)
            for route, origin, expected in [('/api/open-agent/a%3A1', None, 202),
                                             ('/api/open-agent/missing', None, 404),
                                             ('/api/open-agent/a%3A1', 'https://other.example', 403)]:
                client.request('POST', route, headers={'Origin': origin} if origin else {})
                response = client.getresponse()
                assert response.status == expected
                response.read()
            launch.assert_called_once_with({'id': 'a:1', 'cwd': str(tmp_path)})
            client.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_async_does_not_wait():
    import threading
    entered, release = threading.Event(), threading.Event()
    def slow(agent):
        entered.set()
        assert release.wait(2)
    with patch.object(editor, 'open_agent', side_effect=slow):
        thread = editor.open_agent_async({'id': 'slow'})
        try:
            assert entered.wait(1)
            assert thread.is_alive()
        finally:
            release.set()
            thread.join(2)
    assert not thread.is_alive()


def test_staged_initial_file(tmp_path):
    subprocess.run(['git', 'init', str(tmp_path)], check=True, capture_output=True)
    work = tmp_path / 'first.py'
    work.write_text('first\n')
    subprocess.run(['git', '-C', str(tmp_path), 'add', 'first.py'], check=True)
    commands = editor.build_commands(tmp_path, tmp_path.parent / 'initial-exports')
    assert commands[1][-1] == str(work)
    assert Path(commands[1][-2]).read_bytes() == b''
