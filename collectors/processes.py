"""Read-only Linux process identity and transcript ownership (no shell parsing)."""
import os
from pathlib import Path


def hermes_gateway_pids(root=Path('/proc'), home=None):
    """Identify Hermes gateway launchers, including the Python bootstrap."""
    pids = set()
    marker = str(Path(home) / '.hermes') if home is not None and root == Path('/proc') else '.hermes'
    for proc in root.glob('[0-9]*'):
        try:
            argv = [os.fsdecode(a) for a in (proc / 'cmdline').read_bytes().split(b'\0') if a]
            if not argv:
                continue
            stat = proc / 'stat'
            if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                continue
            exe = Path(argv[0]).name
            has_gateway = any(a == 'gateway' or ('\n' not in a and Path(a).name in ('gateway.py', 'gateway')) for a in argv)
            if not has_gateway:
                continue
            if exe.startswith('python') and any(marker in a for a in argv):
                pids.add(int(proc.name))
            elif exe == 'hermes' and (home is None or root != Path('/proc') or any(marker in a for a in argv)):
                pids.add(int(proc.name))
        except (OSError, ValueError, IndexError):
            continue
    return pids


def inventory(family, root=Path('/proc')):
    rows = []
    try:
        boot = next(float(line.split()[1]) for line in (root / 'stat').read_text().splitlines()
                    if line.startswith('btime '))
    except (OSError, ValueError, StopIteration):
        boot = None
    for proc in root.glob('[0-9]*'):
        try:
            argv = [os.fsdecode(a) for a in (proc / 'cmdline').read_bytes().split(b'\0') if a]
            if not argv:
                continue
            name = Path(argv[0]).name
            executable = name
            if name in ('node', 'nodejs', 'python', 'python3') and len(argv) > 1:
                executable = Path(argv[1]).name
                if family == 'hermes' and argv[1:3] == ['-m', 'hermes_cli.main']:
                    executable = 'hermes'
            matches = {'gpt': ('codex', 'codex-cli', 'codex.js'),
                       'claude': ('claude', 'cli.js'),
                       'agy': ('agy', 'antigravity', 'antigravity-cli', 'language_server_linux_x64', 'language_server_linux_arm'),
                       'hermes': ('hermes', 'hermes_cli.py', 'cli.py', 'main.py')}
            if executable not in matches[family]:
                continue
            if executable in ('cli.js', 'cli.py', 'main.py') and family not in argv[1]:
                continue
            if 'app-server' in argv or 'exec-server' in argv or '--chrome-native-host' in argv:
                continue
            stat = proc / 'stat'
            if stat.exists() and stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z':
                continue
            cwd = os.readlink(proc / 'cwd')
            if family == 'gpt':
                for i, arg in enumerate(argv[1:], 1):
                    if arg in ('-C', '--cd') and i + 1 < len(argv):
                        cwd = os.path.abspath(os.path.join(cwd, argv[i + 1]))
                    elif arg.startswith('--cd='):
                        cwd = os.path.abspath(os.path.join(cwd, arg[5:]))
            files = set()
            for fd in (proc / 'fd').glob('*'):
                try:
                    target = os.readlink(fd)
                    if target.endswith('.jsonl'):
                        files.add(target)
                except OSError:
                    pass
            sid = None
            for i, arg in enumerate(argv):
                if arg in ('--resume', '--session-id', '--conversation', 'resume') and i + 1 < len(argv):
                    sid = argv[i + 1]
                elif arg.startswith(('--resume=', '--session-id=', '--conversation=')):
                    sid = arg.split('=', 1)[1]
            model = next((argv[i + 1] for i, arg in enumerate(argv[:-1]) if arg in ('-m', '--model')), None)
            model = model or next((arg.split('=', 1)[1] for arg in argv if arg.startswith('--model=')), None)
            ancestors, parent = [], int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[1]) if stat.exists() else None
            while parent and parent not in ancestors:
                ancestors.append(parent)
                try:
                    parent = int((root / str(parent) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
                except (OSError, ValueError, IndexError):
                    break
            started = boot + float(stat.read_text().rsplit(')', 1)[1].split()[19]) / os.sysconf('SC_CLK_TCK') if boot is not None and stat.exists() else None
            rows.append(dict(started=started, no_session_persistence=family == 'claude' and '--no-session-persistence' in argv, wrapper=name in ('node', 'nodejs') and executable == 'codex.js', model=model, ancestors=ancestors, pid=int(proc.name), ppid=int((proc / 'stat').read_text().rsplit(')', 1)[1].split()[1]) if stat.exists() else None, cwd=cwd, files=files, sid=sid,
                             telegram=any('plugin:telegram' in a for a in argv)))
        except (OSError, ValueError, IndexError):
            continue
    parents = {p['ppid'] for p in rows}
    return [p for p in rows if not (p['wrapper'] and p['pid'] in parents)]


def bind(processes, sessions):
    """Assign each process one session: open file, explicit id, then newest cwd.

    sessions maps identity to cwd/path/sid/mtime. Exact evidence precedes the
    cwd fallback, so two live sessions in a directory cannot hide each other.
    """
    assigned, used = {}, set()
    for exact in (True, False):
        for p in processes:
            if p['pid'] in used:
                continue
            candidates = [(key, s) for key, s in sessions.items() if key not in assigned and
                          ((s.get('path') in p['files'] or (p['sid'] and p['sid'] == s.get('sid')))
                           if exact else (not p.get('no_session_persistence') and (not p['sid'] or not any(v.get('sid') == p['sid'] for v in sessions.values())) and s.get('cwd') == p['cwd']))]
            if candidates:
                key, _ = max(candidates, key=lambda pair: pair[1]['mtime'])
                assigned[key] = p
                used.add(p['pid'])
    return assigned


def placeholders(processes, agents, family, now):
    """Processes that have not created a readable transcript must still be visible."""
    used = {a.get('pid') for a in agents}
    colors = {'gpt': '#FFFFFF', 'claude': '#FF8A00', 'hermes': '#FFD400', 'agy': '#2F8BFF'}
    for p in processes:
        if p['pid'] in used:
            continue
        agents.append(dict(id=f"{family}:pid:{p['pid']}", family=family,
                           color=colors[family], label=family.upper() + ' · ' + Path(p['cwd']).name,
                           cwd=p['cwd'], pid=p['pid'], alive=True, parent=None,
                           state='waiting', status='idle', state_reason='no transcript yet',
                           task=None, model=p.get('model'), ancestors=p.get('ancestors', []), provider={'gpt': 'openai', 'claude': 'anthropic'}.get(family, family),
                           started=p.get('started') or now, elapsed_s=max(0, now - (p.get('started') or now)), last_evidence=None))
