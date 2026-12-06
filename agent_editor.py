"""Detached, asset-bounded VS Code inspection for Brain agents."""
import json
import logging
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from brain_config import EDITOR_CMD, WORKTREES

ASSETS = ('Content', 'Intermediate', 'Saved', 'DerivedDataCache')
CODE = shutil.which(EDITOR_CMD or 'code') or (EDITOR_CMD or 'code')


def resolve_directory(agent, home=None, worktrees_dir=None):
    wt_root = (
        Path(worktrees_dir)
        if worktrees_dir is not None
        else (WORKTREES if home is None else Path(home) / 'Projects/worktrees')
    )
    if agent.get('lane_id') and Path(agent['lane_id']).is_absolute():
        path = Path(agent['lane_id'])
    elif agent.get('lane') and wt_root is not None and (wt_root / agent['lane']).is_dir():
        path = wt_root / agent['lane']
    elif agent.get('cwd'):
        path = Path(agent['cwd']).expanduser()
    else:
        raise ValueError('Agent has no working directory')
    if not path.is_absolute() or not path.is_dir():
        raise ValueError(f'Working directory unavailable: {path}')
    return path.resolve()


def git(directory, *args, missing_ok=False):
    result = subprocess.run(['git', '-C', str(directory), *args], capture_output=True, timeout=15)
    if result.returncode and not missing_ok:
        raise ValueError(result.stderr.decode(errors='replace').strip())
    return result.stdout if result.returncode == 0 else b''


def build_commands(directory, scratch=None):
    """Keep the working side real, so VS Code's diff follows subsequent saves."""
    directory = Path(directory)
    scratch = Path(scratch or tempfile.mkdtemp(prefix='brain-code-'))
    scratch.mkdir(parents=True, exist_ok=True)
    excludes = {f'**/{name}/**': True for name in ASSETS}
    workspace = scratch / 'agent.code-workspace'
    workspace.write_text(json.dumps({'folders': [{'path': str(directory)}], 'settings': {
        'git.autoRepositoryDetection': False, 'git.repositoryScanMaxDepth': 0,
        'git.openRepositoryInParentFolders': 'never', 'git.ignoredRepositories': [],
        'files.watcherExclude': excludes, 'search.exclude': excludes,
        'git.untrackedChanges': 'hidden', 'git.autorefresh': True,
    }}, indent=2))
    # Opening the workspace opens its folder with exclusions active from the outset.
    commands = [[CODE, '--reuse-window', str(workspace)]]
    if not git(directory, 'rev-parse', '--show-toplevel', missing_ok=True):
        return commands
    root = Path(git(directory, 'rev-parse', '--show-toplevel').decode().strip())
    paths = ['.', *(f':(exclude,glob)**/{name}/**' for name in ASSETS),
             *(f':(exclude){name}' for name in ASSETS)]
    changed = git(root, 'diff', '--name-only', '-z', 'HEAD', '--', *paths, missing_ok=True)
    if not git(root, 'rev-parse', '--verify', 'HEAD', missing_ok=True):
        changed += git(root, 'ls-files', '--cached', '-z', '--', *paths)
    changed += git(root, 'ls-files', '--others', '--exclude-standard', *(f'--exclude={name}/' for name in ASSETS), '-z', '--', *paths)
    names = list(dict.fromkeys(p.decode(errors='surrogateescape') for p in changed.split(b'\0') if p))
    live = bool(names)
    if not live:
        names = [p.decode(errors='surrogateescape') for p in git(
            root, 'diff-tree', '--root', '--no-commit-id', '--name-only', '-r', '-z',
            'HEAD', '--', *paths, missing_ok=True).split(b'\0') if p]
    if not names:
        return commands
    def modified(name):
        try:
            return (root / name).stat().st_mtime_ns
        except OSError:
            return 0
    name = max(names, key=modified)
    left = scratch / ('before-' + Path(name).name)
    left.write_bytes(git(root, 'show', f'{"HEAD" if live else "HEAD^"}:{name}', missing_ok=True))
    right = root / name
    if not live or not right.is_file():
        right = scratch / ('after-' + Path(name).name)
        right.write_bytes(git(root, 'show', f'HEAD:{name}', missing_ok=True) if not live else b'')
    commands.append([CODE, '--reuse-window', '--diff', str(left), str(right)])
    return commands


def open_agent(agent):
    directory = resolve_directory(agent)
    for command in build_commands(directory):
        subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def open_agent_async(agent):
    def launch():
        try:
            open_agent(agent)
        except (OSError, ValueError, subprocess.SubprocessError):
            logging.exception('Could not open agent in VS Code')
    thread = threading.Thread(target=launch, daemon=True, name='agent-editor')
    thread.start()
    return thread


def lane_agent(data, lane_id):
    card = next((c for c in data.get('mission', {}).get('worktrees', []) if c['id'] == lane_id), None)
    if not card:
        return None
    aid = (card.get('agent') or {}).get('id')
    return next((a for a in data.get('agents', []) if a['id'] == aid), None) or (
        {'id': lane_id, 'cwd': card['path']} if card.get('path') else None)
