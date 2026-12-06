"""Live HTTP/RSS acceptance check against local data; no production restart.

python tests/measure_startup.py [--profile-startup /tmp/brain-profile]
"""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request


def tree_rss(pid):
    pending, seen, rss = [pid], set(), 0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            proc = Path('/proc') / str(pid)
            rss += int((proc / 'statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
            for task in (proc / 'task').glob('*/children'):
                pending.extend(map(int, task.read_text().split()))
        except (OSError, ProcessLookupError):
            pass
    return rss / 1048576


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile-startup')
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    command = [sys.executable, 'brain.py', '--port', str(port)]
    if args.profile_startup:
        command += ['--profile-startup', args.profile_startup]
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                               start_new_session=True)
    first, peak, data = None, 0, {}
    try:
        while time.monotonic() - started < (120 if args.profile_startup else 65):
            peak = max(peak, tree_rss(process.pid))
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/brain', timeout=2) as response:
                    data = json.load(response)
                if first is None and len(data.get('nodes', [])) > 1000:
                    first = time.monotonic() - started
                    print(f'First graph: {first:.2f}s, {len(data["nodes"])} nodes', flush=True)
            except OSError:
                pass
            if process.poll() is not None:
                raise RuntimeError('server exited')
            time.sleep(.25)
        print(json.dumps(dict(first_graph_s=first, peak_tree_rss_mb=peak,
                              nodes=len(data.get('nodes', [])), agents=len(data.get('agents', [])),
                              errors=data.get('errors'))), flush=True)
        assert first is not None, 'graph did not arrive'
        if not args.profile_startup:
            assert first < 45, 'graph missed 45-second target'
        assert peak < 800, 'process tree exceeded 800 MiB RSS'
    finally:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


if __name__ == '__main__':
    main()
